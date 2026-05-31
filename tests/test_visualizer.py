"""Tests for visualizer — drawing and overlay functions."""

import numpy as np
import pytest


class TestLaneOverlay:
    """User Journey: Overlay lane detection results on frame."""

    def test_draw_lane_overlay_applies_color(self, sample_frame, sample_lane_mask):
        """Lane pixels in mask should be colored red on the frame."""
        from src.visualizer import draw_lane_overlay

        draw_lane_overlay(sample_frame, sample_lane_mask)

        lane_rows, lane_cols = np.where(sample_lane_mask == 1)
        if len(lane_rows) > 0:
            r, c = lane_rows[0], lane_cols[0]
            assert sample_frame[r, c, 2] == 255, "Lane pixels should be red"
            assert tuple(sample_frame[r, c]) == (0, 0, 255), "Lane color should be pure red BGR"

    def test_draw_lane_overlay_preserves_non_lane_pixels(self, sample_frame, sample_lane_mask):
        """Non-lane pixels should remain unchanged."""
        from src.visualizer import draw_lane_overlay

        original = sample_frame.copy()
        draw_lane_overlay(sample_frame, sample_lane_mask)

        non_lane_mask = sample_lane_mask == 0
        if np.any(non_lane_mask):
            rows, cols = np.where(non_lane_mask)
            r, c = rows[0], cols[0]
            assert np.array_equal(sample_frame[r, c], original[r, c])


class TestVehicleBoxes:
    """User Journey: Draw vehicle detection bounding boxes."""

    def test_draw_vehicle_box(self, sample_frame):
        """Should draw a green rectangle and label for each vehicle."""
        from src.visualizer import draw_vehicle_boxes

        sample_data = [([100, 300, 200, 450], 1, 0.95, "car")]
        draw_vehicle_boxes(sample_frame, sample_data)

        # Verify frame was modified (rectangle drawn)
        assert sample_frame[350, 150, 1] != 0 or sample_frame[350, 150, 0] != 0

    def test_draw_multiple_vehicles(self, sample_frame, sample_vehicle_boxes):
        """All vehicles in the list should be drawn without error."""
        from src.visualizer import draw_vehicle_boxes

        draw_vehicle_boxes(sample_frame, sample_vehicle_boxes)
        assert True  # no crash = pass


class TestInfoPanel:
    """User Journey: Render information panel with lane metrics."""

    def test_draw_info_panel(self, sample_frame):
        """Panel should be drawn with semi-transparent background and white text."""
        from src.visualizer import draw_info_panel

        original = sample_frame.copy()
        draw_info_panel(
            sample_frame,
            lane_width_m=3.7,
            left_dist_m=2.0,
            right_dist_m=1.7,
            center_offset_m=0.15,
            curvature_radius_m=500.0,
        )

        # Panel area (top-left) should be modified
        assert not np.array_equal(
            sample_frame[20:160, 20:400], original[20:160, 20:400]
        )

    def test_draw_info_panel_with_none_curvature(self, sample_frame):
        """Should not crash when curvature is None."""
        from src.visualizer import draw_info_panel

        draw_info_panel(
            sample_frame,
            lane_width_m=3.7,
            left_dist_m=1.5,
            right_dist_m=2.2,
            center_offset_m=-0.35,
            curvature_radius_m=None,
        )
        assert True
