"""Autonomous driving perception pipeline.

Modules:
  - Lane detection (YOLOP via ONNX Runtime)
  - Lane analysis (polynomial fitting, curvature, position)
  - Vehicle detection & tracking (YOLO11n + ByteTrack)
"""

import os
import site

# Avoid OpenMP runtime conflicts
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

# Dynamically add PyTorch DLL path for ONNX Runtime CUDA support
try:
    import torch

    torch_lib_path = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.exists(torch_lib_path):
        os.add_dll_directory(torch_lib_path)
except Exception:
    pass

import cv2
import numpy as np
from ultralytics import YOLO
import onnxruntime as ort

from src.config import Config
from src.lane_detector import (
    letterbox,
    preprocess_for_yolop,
    create_roi_mask,
    extract_lane_mask,
    remove_padding_and_resize,
)
from src.lane_analyzer import (
    fit_polynomial,
    curvature_radius,
    evaluate_polynomial,
    calculate_lane_distances,
    find_lane_pixels,
    compute_meters_per_pixel,
    ema_smooth,
)
from src.visualizer import draw_lane_overlay, draw_vehicle_boxes, draw_info_panel


def main():
    cfg = Config()

    # Paths (run from project root: python src/main.py)
    input_video_path = "project_video.mp4"
    output_video_path = "outputs/final_output.mp4"
    yolo_model_path = "models/yolo11n.pt"
    yolop_model_path = "models/yolop-640-640.onnx"

    # ---- 1. Initialize models ----
    print("Loading YOLO11 and YOLOP models...")
    yolo_model = YOLO(yolo_model_path)
    ort_session = ort.InferenceSession(
        yolop_model_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    print("Models loaded.")

    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print("Cannot open video file!")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    print(f"Processing video: {width}x{height}, {fps} fps")

    # ---- 2. Precompute ROI mask ----
    roi_mask = create_roi_mask(width, height)

    # ---- 3. Temporal smoothing state ----
    smoothed = {
        "left_coeffs": None,
        "right_coeffs": None,
        "left_x": None,
        "right_x": None,
        "curvature": None,
    }
    alpha = cfg.SMOOTHING_ALPHA
    center_x = width // 2

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        # ==========================================
        # Module A: YOLOP Lane Segmentation
        # ==========================================
        img_resized, ratio, (dw, dh) = letterbox(
            frame, new_shape=cfg.YOLOP_INPUT_SIZE
        )
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_tensor = preprocess_for_yolop(img_rgb)

        ort_inputs = {ort_session.get_inputs()[0].name: img_tensor}
        outputs = ort_session.run(None, ort_inputs)
        lane_mask_640 = extract_lane_mask(outputs[2])

        lane_mask_original = remove_padding_and_resize(
            lane_mask_640.astype(np.uint8), dw, dh, width, height
        )

        lane_mask_final = cv2.bitwise_and(
            lane_mask_original, lane_mask_original, mask=roi_mask
        )

        draw_lane_overlay(frame, lane_mask_final)

        # ==========================================
        # Module B: Lane Analysis (polynomial fitting + curvature + position)
        # ==========================================
        left_pts, right_pts = find_lane_pixels(lane_mask_final)

        left_x = right_x = None
        left_coeffs = right_coeffs = None
        curvature_m = None

        if len(left_pts[0]) >= 3:
            left_coeffs = fit_polynomial(left_pts[0], left_pts[1])
        if len(right_pts[0]) >= 3:
            right_coeffs = fit_polynomial(right_pts[0], right_pts[1])

        # EMA smoothing
        left_coeffs = ema_smooth(left_coeffs, smoothed["left_coeffs"], alpha)
        right_coeffs = ema_smooth(right_coeffs, smoothed["right_coeffs"], alpha)
        smoothed["left_coeffs"] = left_coeffs
        smoothed["right_coeffs"] = right_coeffs

        scan_y = height  # car position at bottom of image
        if left_coeffs is not None:
            left_x = float(evaluate_polynomial(left_coeffs, scan_y))
        if right_coeffs is not None:
            right_x = float(evaluate_polynomial(right_coeffs, scan_y))

        # Fallback: histogram method when polynomial fitting fails
        if left_x is None or right_x is None:
            scan_y_top = int(height * cfg.SCAN_BAND_TOP_RATIO)
            scan_y_bottom = int(height * cfg.SCAN_BAND_BOTTOM_RATIO)
            scan_band = lane_mask_final[scan_y_top:scan_y_bottom, :]
            histogram = np.sum(scan_band, axis=0)

            if left_x is None:
                left_half = histogram[:center_x]
                peak = np.argmax(left_half)
                if np.max(left_half) > 0:
                    left_x = float(peak)
            if right_x is None:
                right_half = histogram[center_x:]
                peak = np.argmax(right_half)
                if np.max(right_half) > 0:
                    right_x = float(peak + center_x)

        left_x = ema_smooth(left_x, smoothed["left_x"], alpha)
        right_x = ema_smooth(right_x, smoothed["right_x"], alpha)
        smoothed["left_x"] = left_x
        smoothed["right_x"] = right_x

        if left_x is not None and right_x is not None and right_x > left_x:
            lane_width_px = right_x - left_x
            xm_per_pix = compute_meters_per_pixel(lane_width_px, cfg.LANE_WIDTH_M)

            left_dist_m, right_dist_m, offset_m = calculate_lane_distances(
                left_x, right_x, center_x, xm_per_pix
            )

            # Curvature: average of left + right
            curvature_values = []
            for coeffs in [left_coeffs, right_coeffs]:
                if coeffs is not None:
                    a, b = coeffs[0], coeffs[1]
                    r = curvature_radius(a, b, scan_y, xm_per_pix)
                    if r != float("inf"):
                        curvature_values.append(r)

            if curvature_values:
                curvature_m = sum(curvature_values) / len(curvature_values)
                curvature_m = ema_smooth(
                    curvature_m, smoothed["curvature"], alpha
                )
                smoothed["curvature"] = curvature_m

            # Reference lines
            scan_y_top = int(height * cfg.SCAN_BAND_TOP_RATIO)
            scan_y_bottom = int(height * cfg.SCAN_BAND_BOTTOM_RATIO)
            cv2.line(
                frame,
                (int(left_x), scan_y_top),
                (int(left_x), scan_y_bottom),
                (255, 255, 0),
                2,
            )
            cv2.line(
                frame,
                (int(right_x), scan_y_top),
                (int(right_x), scan_y_bottom),
                (255, 255, 0),
                2,
            )
            cv2.circle(
                frame,
                (center_x, int((scan_y_top + scan_y_bottom) / 2)),
                5,
                (0, 255, 255),
                -1,
            )

            draw_info_panel(
                frame,
                lane_width_m=cfg.LANE_WIDTH_M,
                left_dist_m=left_dist_m,
                right_dist_m=right_dist_m,
                center_offset_m=offset_m,
                curvature_radius_m=curvature_m,
            )

        # ==========================================
        # Module C: YOLO11 + ByteTrack Vehicle Detection & Tracking
        # ==========================================
        results = yolo_model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=cfg.VEHICLE_CLASSES,
            verbose=False,
        )
        result = results[0]

        if result.boxes is not None and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy().astype(int)
            track_ids = result.boxes.id.cpu().numpy().astype(int)
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)

            vehicles = []
            for box, track_id, conf, cls_id in zip(
                boxes, track_ids, confs, cls_ids
            ):
                cls_name = yolo_model.names[cls_id]
                vehicles.append(
                    (box.tolist(), int(track_id), float(conf), cls_name)
                )

            draw_vehicle_boxes(frame, vehicles)

        out.write(frame)
        if frame_count % 100 == 0:
            print(f"Processed {frame_count} frames...")

    cap.release()
    out.release()
    print("Video processing complete. Saved to:", output_video_path)


if __name__ == "__main__":
    main()
