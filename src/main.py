"""Autonomous driving perception pipeline.

Modules:
  - Lane detection (YOLOP via ONNX Runtime)
  - Lane analysis (polynomial fitting, curvature, position)
  - Vehicle detection & tracking (YOLO11n + ByteTrack)
"""

import logging
import math
import os
import sys

# Avoid OpenMP runtime conflicts
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

# Dynamically add PyTorch DLL path for ONNX Runtime CUDA support
try:
    import torch

    torch_lib_path = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.exists(torch_lib_path):
        os.add_dll_directory(torch_lib_path)
except ImportError:
    pass  # torch not available, CUDA DLL setup skipped

# Add project root to sys.path so `from src.xxx` works regardless of entry point
_src_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_src_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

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

logger = logging.getLogger(__name__)


def _setup_models(yolo_path, yolop_path):
    """Load YOLO11 detection model and YOLOP ONNX session.

    Args:
        yolo_path: Path to YOLO11 .pt weights file.
        yolop_path: Path to YOLOP .onnx model file.

    Returns:
        Tuple (yolo_model, ort_session).
    """
    logger.info("Loading YOLO11 and YOLOP models...")
    yolo_model = YOLO(yolo_path)
    ort_session = ort.InferenceSession(
        yolop_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    logger.info("Models loaded.")
    return yolo_model, ort_session


def _setup_video_io(input_path, output_path):
    """Open video capture and writer.

    Args:
        input_path: Path to input video file.
        output_path: Path to output video file.

    Returns:
        Tuple (cap, out, width, height, fps), or None if video cannot be opened.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        logger.error("Cannot open video file: %s", input_path)
        return None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    logger.info("Processing video: %dx%d, %.2f fps", width, height, fps)
    return cap, out, width, height, fps


def _process_frame(frame, yolo_model, ort_session, cfg, roi_mask, smoothed, alpha,
                   center_x, height):
    """Process a single frame: lane detection, analysis, vehicle tracking.

    Modifies frame in-place with overlays.

    Args:
        frame: BGR image (H, W, 3), modified in place.
        yolo_model: YOLO11 model for vehicle detection.
        ort_session: ONNX Runtime session for YOLOP.
        cfg: Config instance.
        roi_mask: Precomputed ROI mask for lane clipping.
        smoothed: Dict of temporally smoothed state.
        alpha: EMA smoothing factor.
        center_x: Vehicle center x-coordinate (pixels).
        height: Frame height (pixels).
    """
    # ---- Module A: YOLOP Lane Segmentation ----
    img_resized, ratio, (dw, dh) = letterbox(frame, new_shape=cfg.YOLOP_INPUT_SIZE)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_tensor = preprocess_for_yolop(img_rgb)

    ort_inputs = {ort_session.get_inputs()[0].name: img_tensor}
    outputs = ort_session.run(None, ort_inputs)
    lane_mask_640 = extract_lane_mask(outputs[2])

    lane_mask_original = remove_padding_and_resize(
        lane_mask_640.astype(np.uint8), dw, dh, frame.shape[1], frame.shape[0]
    )

    lane_mask_final = cv2.bitwise_and(
        lane_mask_original, lane_mask_original, mask=roi_mask
    )

    draw_lane_overlay(frame, lane_mask_final)

    # ---- Module B: Lane Analysis ----
    left_pts, right_pts = find_lane_pixels(lane_mask_final)

    left_x = right_x = None
    left_coeffs = right_coeffs = None
    curvature_m = None

    if len(left_pts[0]) >= 3:
        left_coeffs = fit_polynomial(left_pts[0], left_pts[1])
    if len(right_pts[0]) >= 3:
        right_coeffs = fit_polynomial(right_pts[0], right_pts[1])

    left_coeffs = ema_smooth(left_coeffs, smoothed["left_coeffs"], alpha)
    right_coeffs = ema_smooth(right_coeffs, smoothed["right_coeffs"], alpha)
    smoothed["left_coeffs"] = left_coeffs
    smoothed["right_coeffs"] = right_coeffs

    # Evaluate at bottom of image (car position). Polynomial is extrapolated
    # beyond ROI region; near-field extrapolation error is acceptable.
    scan_y = height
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

        # Curvature: average of left + right lane curvatures
        curvature_values = []
        for coeffs in [left_coeffs, right_coeffs]:
            if coeffs is not None:
                a, b = coeffs[0], coeffs[1]
                r = curvature_radius(a, b, scan_y, xm_per_pix)
                if not math.isinf(r):
                    curvature_values.append(r)

        if curvature_values:
            curvature_m = sum(curvature_values) / len(curvature_values)
            curvature_m = ema_smooth(curvature_m, smoothed["curvature"], alpha)
            smoothed["curvature"] = curvature_m

        # Reference lines
        scan_y_top = int(height * cfg.SCAN_BAND_TOP_RATIO)
        scan_y_bottom = int(height * cfg.SCAN_BAND_BOTTOM_RATIO)
        cv2.line(frame, (int(left_x), scan_y_top),
                 (int(left_x), scan_y_bottom), (255, 255, 0), 2)
        cv2.line(frame, (int(right_x), scan_y_top),
                 (int(right_x), scan_y_bottom), (255, 255, 0), 2)
        cv2.circle(frame, (center_x, int((scan_y_top + scan_y_bottom) / 2)),
                   5, (0, 255, 255), -1)

        draw_info_panel(frame, lane_width_m=cfg.LANE_WIDTH_M,
                        left_dist_m=left_dist_m, right_dist_m=right_dist_m,
                        center_offset_m=offset_m, curvature_radius_m=curvature_m)

    # ---- Module C: YOLO11 + ByteTrack Vehicle Detection & Tracking ----
    results = yolo_model.track(
        frame, persist=True, tracker="bytetrack.yaml",
        classes=cfg.VEHICLE_CLASSES, verbose=False,
    )
    result = results[0]

    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        track_ids = result.boxes.id.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)

        vehicles = []
        for box, track_id, conf, cls_id in zip(boxes, track_ids, confs, cls_ids):
            cls_name = yolo_model.names[cls_id]
            vehicles.append((box.tolist(), int(track_id), float(conf), cls_name))

        draw_vehicle_boxes(frame, vehicles)


def main():
    """Run the perception pipeline on a video file."""
    cfg = Config()

    input_video_path = "project_video.mp4"
    output_video_path = "outputs/final_output.mp4"
    yolo_model_path = "models/yolo11n.pt"
    yolop_model_path = "models/yolop-640-640.onnx"

    # Setup
    yolo_model, ort_session = _setup_models(yolo_model_path, yolop_model_path)
    io_result = _setup_video_io(input_video_path, output_video_path)
    if io_result is None:
        return
    cap, out, width, height, fps = io_result

    roi_mask = create_roi_mask(
        width, height,
        top_ratio=cfg.ROI_TOP_HEIGHT_RATIO,
        top_left=cfg.ROI_TOP_LEFT_RATIO,
        top_right=cfg.ROI_TOP_RIGHT_RATIO,
        bottom_left=cfg.ROI_BOTTOM_LEFT_RATIO,
        bottom_right=cfg.ROI_BOTTOM_RIGHT_RATIO,
    )

    # Temporal smoothing state
    smoothed = {"left_coeffs": None, "right_coeffs": None,
                "left_x": None, "right_x": None, "curvature": None}
    alpha = cfg.SMOOTHING_ALPHA
    center_x = width // 2

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        _process_frame(frame, yolo_model, ort_session, cfg, roi_mask,
                       smoothed, alpha, center_x, height)

        out.write(frame)
        if frame_count % 100 == 0:
            logger.info("Processed %d frames...", frame_count)

    cap.release()
    out.release()
    logger.info("Video processing complete. Saved to: %s", output_video_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
