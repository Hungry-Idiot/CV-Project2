"""Visualizer: drawing functions for lane overlay, vehicle boxes, info panel."""

import cv2
import numpy as np


def draw_lane_overlay(frame, lane_mask):
    """Overlay lane segmentation mask as red on the frame.

    Modifies frame in-place.

    Args:
        frame: BGR image (H, W, 3), modified in place.
        lane_mask: Binary mask (H, W), uint8, 1=lane pixel.
    """
    frame[lane_mask == 1] = [0, 0, 255]


def draw_vehicle_boxes(frame, vehicles):
    """Draw green bounding boxes and labels for tracked vehicles.

    Modifies frame in-place.

    Args:
        frame: BGR image (H, W, 3), modified in place.
        vehicles: List of (box, track_id, conf, cls_name) tuples where
                  box is [x1, y1, x2, y2].
    """
    for box, track_id, conf, cls_name in vehicles:
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{cls_name} ID:{track_id} Conf:{conf:.2f}"
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        cv2.rectangle(
            frame,
            (x1, y1 - 20 - text_height),
            (x1 + text_width, y1),
            (0, 255, 0),
            -1,
        )
        cv2.putText(
            frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
        )


def draw_info_panel(
    frame,
    lane_width_m,
    left_dist_m,
    right_dist_m,
    center_offset_m,
    curvature_radius_m,
):
    """Draw semi-transparent info panel with lane metrics in top-left corner.

    Modifies frame in-place.

    Args:
        frame: BGR image (H, W, 3), modified in place.
        lane_width_m: Assumed lane width in meters.
        left_dist_m: Distance to left lane boundary (m).
        right_dist_m: Distance to right lane boundary (m).
        center_offset_m: Vehicle offset from lane center (m).
        curvature_radius_m: Curvature radius in meters, or None if unavailable.
    """
    offset_direction = "Right" if center_offset_m > 0 else "Left"

    lines = [
        f"Lane Width: {lane_width_m}m (Assumed)",
        f"Left Dist: {left_dist_m:.2f} m",
        f"Right Dist: {right_dist_m:.2f} m",
        f"Center Offset: {abs(center_offset_m):.2f} m {offset_direction}",
    ]
    if curvature_radius_m is not None:
        lines.append(f"Curvature Radius: {curvature_radius_m:.1f} m")

    overlay = frame.copy()
    panel_height = 30 + len(lines) * 30
    # Dynamic width based on longest text line plus padding
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    max_text_width = 0
    for line in lines:
        (tw, _), _ = cv2.getTextSize(line, font, font_scale, thickness)
        max_text_width = max(max_text_width, tw)
    panel_width = 40 + max_text_width + 20  # left padding + text + right padding
    cv2.rectangle(overlay, (20, 20), (panel_width, panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    for i, text in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (40, 50 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
