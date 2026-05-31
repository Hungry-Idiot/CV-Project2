"""Lane analysis: polynomial fitting, curvature, position, temporal smoothing."""

import numpy as np


def fit_polynomial(y, x):
    """Fit quadratic polynomial x = a*y^2 + b*y + c to lane pixels.

    Args:
        y: Array of y coordinates (shape N,).
        x: Array of x coordinates (shape N,).

    Returns:
        numpy array [a, b, c] of polynomial coefficients, or None if
        insufficient points.

    Raises:
        ValueError: If y and x have different lengths.
    """
    if len(y) != len(x):
        raise ValueError(
            f"y and x must have same length, got {len(y)} and {len(x)}"
        )
    if len(y) < 3:
        return None
    coeffs = np.polyfit(y.astype(np.float64), x.astype(np.float64), deg=2)
    return coeffs.astype(np.float64)


def curvature_radius(a, b, y_eval, xm_per_pix):
    """Calculate curvature radius in meters from polynomial coefficients.

    Formula: R = (1 + (2*a*y_eval + b)^2)^(3/2) / |2*a|

    Note: This uses the image coordinate system where y increases from
    top (far) to bottom (near). The polynomial x = a*y^2 + b*y + c is
    fitted in pixel space. The curvature is then converted to meters
    using xm_per_pix. For road-space curvature with y increasing forward,
    a coordinate transform would be needed, but the current approach is
    standard for camera-based lane curvature estimation (cf. Udacity SDC).

    Args:
        a: Quadratic coefficient in pixel space (x = a*y^2 + b*y + c).
        b: Linear coefficient in pixel space.
        y_eval: Y position (in pixels) where to evaluate curvature.
        xm_per_pix: Meters per pixel conversion factor.

    Returns:
        Curvature radius in meters (always positive).
    """
    # Convert a from pixel space to metric space (a_m = a / xm_per_pix)
    a_m = a / xm_per_pix
    y_eval_m = y_eval * xm_per_pix

    derivative = 2.0 * a_m * y_eval_m + b
    numerator = (1.0 + derivative ** 2) ** 1.5
    denominator = abs(2.0 * a_m)

    if denominator < 1e-12:
        return float("inf")

    return float(numerator / denominator)


def evaluate_polynomial(coeffs, y):
    """Evaluate x = a*y^2 + b*y + c at given y.

    Args:
        coeffs: numpy array [a, b, c] from fit_polynomial.
        y: Y coordinate (scalar).

    Returns:
        X coordinate at the given y.
    """
    a, b, c = coeffs
    return float(a * y ** 2 + b * y + c)


def calculate_lane_distances(left_x, right_x, center_x, xm_per_pix):
    """Compute distances from vehicle center to left/right lane boundaries.

    Args:
        left_x: X coordinate of left lane line (pixels).
        right_x: X coordinate of right lane line (pixels).
        center_x: X coordinate of vehicle center (pixels).
        xm_per_pix: Meters per pixel conversion factor.

    Returns:
        Tuple (left_distance_m, right_distance_m, center_offset_m).
        Positive offset means vehicle is right of lane center.
    """
    left_distance_m = (center_x - left_x) * xm_per_pix
    right_distance_m = (right_x - center_x) * xm_per_pix
    lane_center_x = (left_x + right_x) / 2.0
    offset_m = (center_x - lane_center_x) * xm_per_pix
    return float(left_distance_m), float(right_distance_m), float(offset_m)


def find_lane_pixels(mask):
    """Extract left and right lane pixel coordinates from a binary mask.

    Pixels in the left half are assigned to left lane,
    pixels in the right half to right lane.

    Assumes the ego vehicle is approximately centered in the camera view
    and the lane center is near the image midpoint. This simple split works
    for highway scenarios but may misclassify pixels on sharp curves or
    when the camera is offset from vehicle center.

    Args:
        mask: Binary lane segmentation mask (H, W) of type uint8.

    Returns:
        Tuple ((left_y, left_x), (right_y, right_x)) where each is a
        tuple of numpy arrays. Empty arrays if no pixels found.
    """
    mid_x = mask.shape[1] // 2

    left_ys, left_xs = np.where(mask[:, :mid_x] == 1)
    right_ys, right_xs = np.where(mask[:, mid_x:] == 1)
    right_xs = right_xs + mid_x

    return (left_ys, left_xs), (right_ys, right_xs)


def compute_meters_per_pixel(lane_width_px, lane_width_m=3.7):
    """Compute meters-per-pixel conversion from known lane width.

    Args:
        lane_width_px: Lane width in pixels.
        lane_width_m: Assumed physical lane width in meters (default 3.7).

    Returns:
        Meters per pixel scale factor.

    Raises:
        ValueError: If lane_width_px is zero or negative.
    """
    if lane_width_px <= 0:
        raise ValueError(f"lane_width_px must be positive, got {lane_width_px}")
    return lane_width_m / lane_width_px


def ema_smooth(new_value, prev_value, alpha):
    """Exponential moving average for temporal smoothing.

    Args:
        new_value: Current frame's value (scalar or None).
        prev_value: Previous smoothed value (scalar or None).
        alpha: Smoothing factor (0 = no update, 1 = instant).

    Returns:
        Smoothed value.
    """
    if new_value is None:
        return prev_value
    if prev_value is None:
        return new_value
    return alpha * new_value + (1.0 - alpha) * prev_value
