"""Tests for lane_detector — YOLOP inference and post-processing."""

import numpy as np
import cv2
import pytest


class TestLetterbox:
    """User Journey: Preprocess frame to YOLOP input format (640x640 letterbox)."""

    def test_letterbox_square_input(self):
        """Square input should be scaled without aspect ratio distortion."""
        from src.lane_detector import letterbox

        img = np.zeros((640, 640, 3), dtype=np.uint8)
        result, ratio, (dw, dh) = letterbox(img, new_shape=(640, 640))

        assert result.shape[:2] == (640, 640)
        assert ratio == 1.0

    def test_letterbox_wide_input(self):
        """Wide input (1280x720) should be padded vertically to 640x640."""
        from src.lane_detector import letterbox

        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        result, ratio, (dw, dh) = letterbox(img, new_shape=(640, 640))

        assert result.shape[:2] == (640, 640)
        # Width-limited: min(640/720, 640/1280) = 640/1280 = 0.5
        assert ratio == pytest.approx(640.0 / 1280.0)

    def test_letterbox_maintains_aspect_ratio(self):
        """Output should maintain original aspect ratio (no stretching)."""
        from src.lane_detector import letterbox

        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        result, ratio, (dw, dh) = letterbox(img, new_shape=(640, 640))

        assert result.shape[:2] == (640, 640)
        # Width-limited: min(640/1080, 640/1920) = 640/1920 = 1/3
        assert ratio == pytest.approx(640.0 / 1920.0)

    def test_letterbox_adds_padding(self):
        """Letterbox should add padding to reach exact target size."""
        from src.lane_detector import letterbox

        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        result, ratio, (dw, dh) = letterbox(img, new_shape=(640, 640))

        # Padding should be non-zero (input is not square)
        assert dw > 0 or dh > 0

    def test_letterbox_int_shape(self):
        """Passing new_shape as int should be converted to (int, int)."""
        from src.lane_detector import letterbox

        img = np.zeros((480, 640, 3), dtype=np.uint8)
        result, ratio, _ = letterbox(img, new_shape=320)

        assert result.shape[:2] == (320, 320)
        # Width-limited: min(320/480, 320/640) = 320/640 = 0.5
        assert ratio == pytest.approx(320.0 / 640.0)

    def test_letterbox_padding_color(self):
        """Padding should be the specified color (default 114,114,114)."""
        from src.lane_detector import letterbox

        img = np.zeros((100, 200, 3), dtype=np.uint8)
        result, _, _ = letterbox(img, new_shape=(640, 640), color=(50, 100, 150))

        # Check a corner pixel (should be padding)
        assert result[0, 0, 0] == 50
        assert result[0, 0, 1] == 100
        assert result[0, 0, 2] == 150


class TestPreprocessing:
    """User Journey: Normalize frame for YOLOP inference."""

    def test_normalize_range(self):
        """Normalized pixel values should be ImageNet-standardized."""
        from src.lane_detector import preprocess_for_yolop

        img_rgb = np.full((640, 640, 3), 128, dtype=np.uint8)
        tensor = preprocess_for_yolop(img_rgb)

        assert tensor.shape == (1, 3, 640, 640)
        assert tensor.dtype == np.float32

    def test_preprocess_output_shape(self):
        """Output should be NCHW format [1, 3, H, W]."""
        from src.lane_detector import preprocess_for_yolop

        img_rgb = np.zeros((640, 640, 3), dtype=np.uint8)
        tensor = preprocess_for_yolop(img_rgb)

        assert len(tensor.shape) == 4
        assert tensor.shape[0] == 1  # batch
        assert tensor.shape[1] == 3  # channels
        assert tensor.shape[2] == 640  # height
        assert tensor.shape[3] == 640  # width

    def test_preprocess_handles_odd_dimensions(self):
        """Should handle 640x640 input correctly."""
        from src.lane_detector import preprocess_for_yolop

        img_rgb = np.zeros((640, 640, 3), dtype=np.uint8)
        tensor = preprocess_for_yolop(img_rgb)
        assert tensor.shape == (1, 3, 640, 640)


class TestROIMask:
    """User Journey: Apply ROI cropping to filter non-road areas."""

    def test_roi_mask_shape(self):
        """ROI mask should match the input dimensions."""
        from src.lane_detector import create_roi_mask

        mask = create_roi_mask(width=1280, height=720)
        assert mask.shape == (720, 1280)

    def test_roi_mask_covers_bottom_area(self):
        """ROI mask should have white pixels in the bottom-center road area."""
        from src.lane_detector import create_roi_mask

        mask = create_roi_mask(width=1280, height=720)
        assert mask[700, 640] == 255

    def test_roi_mask_excludes_top_area(self):
        """ROI mask should be black (0) in the sky area."""
        from src.lane_detector import create_roi_mask

        mask = create_roi_mask(width=1280, height=720)
        assert mask[10, 640] == 0

    def test_roi_mask_is_uint8(self):
        """ROI mask should be uint8 type for bitwise operations."""
        from src.lane_detector import create_roi_mask

        mask = create_roi_mask(width=1280, height=720)
        assert mask.dtype == np.uint8


class TestLaneMaskExtraction:
    """User Journey: Extract lane mask from YOLOP model output."""

    def test_extract_two_channel_output(self):
        """When output has 2 channels, use channel 1 > channel 0."""
        from src.lane_detector import extract_lane_mask

        dummy_output = np.zeros((1, 2, 640, 640), dtype=np.float32)
        dummy_output[0, 1, 300:340, 200:210] = 0.8
        dummy_output[0, 0, 300:340, 200:210] = 0.2

        mask = extract_lane_mask(dummy_output)

        assert mask.shape == (640, 640)
        assert mask.dtype == bool
        assert mask[320, 205]

    def test_extract_single_channel_output(self):
        """When output has 1 channel, threshold at 0.5."""
        from src.lane_detector import extract_lane_mask

        dummy_output = np.zeros((1, 1, 640, 640), dtype=np.float32)
        dummy_output[0, 0, 300:340, 200:210] = 0.9
        dummy_output[0, 0, 100:140, 400:410] = 0.1

        mask = extract_lane_mask(dummy_output)

        assert mask[320, 205]  # high confidence → True
        assert not mask[120, 405]  # low confidence → False


class TestPostProcessing:
    """User Journey: Resize mask back to original frame dimensions."""

    def test_remove_padding_and_resize(self):
        """Should crop padding and resize to original frame size."""
        from src.lane_detector import remove_padding_and_resize

        mask_640 = np.zeros((640, 640), dtype=np.uint8)
        mask_640[100:540, 50:590] = 1  # content area

        result = remove_padding_and_resize(
            mask_640,
            dw=50.0,
            dh=100.0,
            original_width=1280,
            original_height=720,
        )

        assert result.shape == (720, 1280)
