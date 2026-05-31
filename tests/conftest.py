"""Shared test fixtures for autonomous driving perception tests."""

import numpy as np
import pytest


@pytest.fixture
def sample_left_lane_points():
    """Generate synthetic points for a straight left lane line.

    Returns (y_points, x_points) arrays representing lane pixels.
    Lane is at x=300, spanning y from 200 to 700.
    """
    y = np.linspace(200, 700, 50).astype(np.int32)
    x = np.full_like(y, 300).astype(np.int32)
    return y, x


@pytest.fixture
def sample_right_lane_points():
    """Generate synthetic points for a straight right lane line.

    Lane is at x=900, spanning y from 200 to 700.
    """
    y = np.linspace(200, 700, 50).astype(np.int32)
    x = np.full_like(y, 900).astype(np.int32)
    return y, x


@pytest.fixture
def sample_curved_left_lane_points():
    """Generate synthetic points for a left-curving lane.

    x = 300 + 0.0002 * (y - 450)^2  (parabola opening right)
    """
    y = np.linspace(200, 700, 50).astype(np.int32)
    a = 0.0002
    y_mid = 450.0
    x = (300 + a * (y.astype(float) - y_mid) ** 2).astype(np.int32)
    return y, x


@pytest.fixture
def sample_curved_right_lane_points():
    """Generate synthetic points for a right lane that curves with its neighbor.

    x = 900 + 0.0002 * (y - 450)^2
    """
    y = np.linspace(200, 700, 50).astype(np.int32)
    a = 0.0002
    y_mid = 450.0
    x = (900 + a * (y.astype(float) - y_mid) ** 2).astype(np.int32)
    return y, x


@pytest.fixture
def sample_lane_mask():
    """Generate a synthetic lane segmentation mask (720, 1280).

    Left lane at x~300, right lane at x~900.
    Each lane is ~10 pixels wide.
    """
    h, w = 720, 1280
    mask = np.zeros((h, w), dtype=np.uint8)
    # Left lane: column 295-305
    mask[200:700, 295:305] = 1
    # Right lane: column 895-905
    mask[200:700, 895:905] = 1
    return mask


@pytest.fixture
def sample_frame():
    """Generate a sample BGR frame (720, 1280, 3) with road-like colors."""
    h, w = 720, 1280
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    # Gray road in bottom half
    frame[360:, :] = [100, 100, 100]
    # Sky in top half
    frame[:360, :] = [200, 150, 100]
    return frame


@pytest.fixture
def sample_vehicle_boxes():
    """Generate sample vehicle detection results.

    Returns list of (box, track_id, conf, cls_name) tuples.
    """
    return [
        ([100, 300, 200, 450], 1, 0.95, "car"),
        ([500, 250, 650, 400], 2, 0.87, "truck"),
        ([800, 350, 950, 500], 3, 0.72, "car"),
    ]
