"""Tests for lane_analyzer — polynomial fitting, curvature, position, smoothing."""

import numpy as np
import pytest


class TestPolynomialFitting:
    """User Journey: Fit quadratic polynomial to lane line pixels."""

    def test_fit_polynomial_straight_left_lane(self, sample_left_lane_points):
        """Straight lane points should fit a polynomial with a ≈ 0."""
        from src.lane_analyzer import fit_polynomial

        y, x = sample_left_lane_points
        coeffs = fit_polynomial(y, x)

        assert coeffs is not None
        assert len(coeffs) == 3  # quadratic: a*y² + b*y + c
        a, b, c = coeffs
        # For straight lane at x=300: a ≈ 0, c ≈ 300
        assert abs(a) < 1e-6, f"Expected a ≈ 0 for straight lane, got {a}"
        assert abs(c - 300.0) < 5.0, f"Expected c ≈ 300, got {c}"

    def test_fit_polynomial_straight_right_lane(self, sample_right_lane_points):
        """Straight right lane at x=900 should fit polynomial with c ≈ 900."""
        from src.lane_analyzer import fit_polynomial

        y, x = sample_right_lane_points
        coeffs = fit_polynomial(y, x)

        assert coeffs is not None
        a, b, c = coeffs
        assert abs(a) < 1e-6, f"Expected a ≈ 0 for straight lane, got {a}"
        assert abs(c - 900.0) < 5.0, f"Expected c ≈ 900, got {c}"

    def test_fit_polynomial_curved_lane(self, sample_curved_left_lane_points):
        """Curved lane should return non-zero quadratic coefficient."""
        from src.lane_analyzer import fit_polynomial

        y, x = sample_curved_left_lane_points
        coeffs = fit_polynomial(y, x)

        assert coeffs is not None
        a, b, c = coeffs
        # Curved lane: a should be non-zero and positive (opening right)
        assert a > 0.0, f"Expected a > 0 for right-opening curve, got {a}"

    def test_fit_polynomial_returns_none_for_insufficient_points(self):
        """Less than 3 points should return None (cannot fit quadratic)."""
        from src.lane_analyzer import fit_polynomial

        y = np.array([100, 200])
        x = np.array([300, 300])
        result = fit_polynomial(y, x)
        assert result is None

    def test_fit_polynomial_returns_none_for_empty_points(self):
        """Empty input should return None."""
        from src.lane_analyzer import fit_polynomial

        y = np.array([])
        x = np.array([])
        result = fit_polynomial(y, x)
        assert result is None

    def test_fit_polynomial_with_mismatched_lengths(self):
        """y and x arrays of different lengths should raise ValueError."""
        from src.lane_analyzer import fit_polynomial

        y = np.array([100, 200, 300])
        x = np.array([300, 300])
        with pytest.raises(ValueError):
            fit_polynomial(y, x)


class TestCurvatureRadius:
    """User Journey: Calculate curvature radius from polynomial coefficients."""

    def test_curvature_straight_lane_is_large(self):
        """Straight lane (a ≈ 0) should have very large curvature radius (> 10000m)."""
        from src.lane_analyzer import curvature_radius

        a, b = 0.0, 0.0
        y_eval = 700.0  # evaluate near bottom of image
        xm_per_pix = 3.7 / 600.0  # typical meters/pixel

        radius = curvature_radius(a, b, y_eval, xm_per_pix)
        # Straight line → radius should be very large
        assert radius > 10000.0, f"Expected large radius for straight lane, got {radius}"

    def test_curvature_gentle_curve(self):
        """Gentle curve should return plausible radius (hundreds of meters)."""
        from src.lane_analyzer import curvature_radius

        # a = 5e-6 px⁻¹ → a_m = 5e-6 / 0.006167 ≈ 8.1e-4 → R ≈ 617m
        a, b = 5e-6, 0.01
        y_eval = 700.0
        xm_per_pix = 3.7 / 600.0

        radius = curvature_radius(a, b, y_eval, xm_per_pix)
        assert 200.0 < radius < 5000.0, f"Expected reasonable radius, got {radius}"

    def test_curvature_sharp_curve_small_radius(self):
        """Sharp curve should return small radius (< 200m)."""
        from src.lane_analyzer import curvature_radius

        # a = 5e-4 px⁻¹ → a_m ≈ 0.081 → R ≈ 11m (sharp curve, R < 50m)
        a, b = 5e-4, 0.0
        y_eval = 700.0
        xm_per_pix = 3.7 / 600.0

        radius = curvature_radius(a, b, y_eval, xm_per_pix)
        assert radius < 50.0, f"Expected small radius for sharp curve, got {radius}"

    def test_curvature_returns_positive_value(self):
        """Curvature radius should always be positive (absolute value)."""
        from src.lane_analyzer import curvature_radius

        # Negative a (left curve)
        radius = curvature_radius(-0.001, 0.0, 700.0, 3.7 / 600.0)
        assert radius > 0.0


class TestLanePosition:
    """User Journey: Compute lane line positions and distances."""

    def test_evaluate_polynomial_at_y(self):
        """Given coefficients, compute x at a specific y value."""
        from src.lane_analyzer import evaluate_polynomial

        # x = 300 + 0 * y + 0 * y^2 = 300 (constant)
        coeffs = np.array([0.0, 0.0, 300.0])  # a, b, c
        x = evaluate_polynomial(coeffs, y=500.0)
        assert x == pytest.approx(300.0)

    def test_evaluate_polynomial_quadratic(self):
        """Quadratic evaluation with non-zero a."""
        from src.lane_analyzer import evaluate_polynomial

        # x = 0.001*y² + 0.0*y + 100.0
        coeffs = np.array([0.001, 0.0, 100.0])
        x = evaluate_polynomial(coeffs, y=0.0)
        assert x == pytest.approx(100.0)
        x = evaluate_polynomial(coeffs, y=100.0)
        # x = 0.001*10000 + 100 = 110
        assert x == pytest.approx(110.0)

    def test_calculate_distances(self):
        """Given left/right lane x and center x, compute distances."""
        from src.lane_analyzer import calculate_lane_distances

        left_x, right_x = 300.0, 900.0
        center_x = 640.0
        xm_per_pix = 3.7 / 600.0  # 600px = 3.7m

        left_dist, right_dist, offset = calculate_lane_distances(
            left_x, right_x, center_x, xm_per_pix
        )

        expected_left = (640.0 - 300.0) * xm_per_pix
        assert left_dist == pytest.approx(expected_left, rel=1e-3)
        expected_right = (900.0 - 640.0) * xm_per_pix
        assert right_dist == pytest.approx(expected_right, rel=1e-3)
        lane_center = (300.0 + 900.0) / 2.0
        expected_offset = (640.0 - lane_center) * xm_per_pix
        assert offset == pytest.approx(expected_offset, rel=1e-3)

    def test_calculate_distances_vehicle_centered(self):
        """When vehicle is exactly at lane center, offset should be 0."""
        from src.lane_analyzer import calculate_lane_distances

        left_x, right_x = 300.0, 900.0
        center_x = 600.0  # exact center of lane
        xm_per_pix = 3.7 / 600.0

        left_dist, right_dist, offset = calculate_lane_distances(
            left_x, right_x, center_x, xm_per_pix
        )

        assert offset == pytest.approx(0.0, abs=1e-6)
        assert left_dist == pytest.approx(right_dist, rel=1e-3)

    def test_calculate_distances_negative_offset_left(self):
        """Vehicle left of lane center should produce negative offset."""
        from src.lane_analyzer import calculate_lane_distances

        left_x, right_x = 300.0, 900.0
        center_x = 500.0  # left of lane center
        xm_per_pix = 3.7 / 600.0

        left_dist, right_dist, offset = calculate_lane_distances(
            left_x, right_x, center_x, xm_per_pix
        )

        assert offset < 0.0, "Expected negative offset (vehicle left of center)"


class TestLanePixelExtraction:
    """User Journey: Extract lane pixel coordinates from a segmentation mask."""

    def test_find_left_lane_pixels(self, sample_lane_mask):
        """Should find left lane pixels in the left half of the mask."""
        from src.lane_analyzer import find_lane_pixels

        left_points, right_points = find_lane_pixels(sample_lane_mask)

        assert len(left_points[0]) > 0, "Should find left lane pixels"
        assert len(right_points[0]) > 0, "Should find right lane pixels"
        # Left lane x should be around 300
        assert 250 < np.mean(left_points[1]) < 350
        # Right lane x should be around 900
        assert 850 < np.mean(right_points[1]) < 950

    def test_find_lane_pixels_empty_mask(self):
        """Empty mask should return empty arrays."""
        from src.lane_analyzer import find_lane_pixels

        empty_mask = np.zeros((720, 1280), dtype=np.uint8)
        left_points, right_points = find_lane_pixels(empty_mask)

        assert len(left_points[0]) == 0
        assert len(right_points[0]) == 0

    def test_find_lane_pixels_right_only(self):
        """Mask with only right lane should return empty left, non-empty right."""
        from src.lane_analyzer import find_lane_pixels

        mask = np.zeros((720, 1280), dtype=np.uint8)
        mask[200:700, 895:905] = 1  # only right lane

        left_points, right_points = find_lane_pixels(mask)

        assert len(left_points[0]) == 0
        assert len(right_points[0]) > 0


class TestMetersPerPixel:
    """Compute meters-per-pixel conversion factor."""

    def test_mpp_from_lane_width(self):
        """Given known lane width and pixel width, compute scale correctly."""
        from src.lane_analyzer import compute_meters_per_pixel

        lane_width_px = 600.0
        mpp = compute_meters_per_pixel(lane_width_px, lane_width_m=3.7)
        assert mpp == pytest.approx(3.7 / 600.0)

    def test_mpp_zero_width_raises(self):
        """Zero lane width should raise ValueError."""
        from src.lane_analyzer import compute_meters_per_pixel

        with pytest.raises(ValueError):
            compute_meters_per_pixel(0.0)


class TestTemporalSmoothing:
    """User Journey: Smooth lane detections over time to reduce jitter."""

    def test_ema_smoothing_initial_value(self):
        """First call should return the input value unchanged."""
        from src.lane_analyzer import ema_smooth

        result = ema_smooth(new_value=300.0, prev_value=None, alpha=0.3)
        assert result == pytest.approx(300.0)

    def test_ema_smoothing_converges(self):
        """Repeated calls should converge toward the input."""
        from src.lane_analyzer import ema_smooth

        prev = 100.0
        for _ in range(10):
            prev = ema_smooth(new_value=200.0, prev_value=prev, alpha=0.3)
        # After 10 steps, should be close to 200
        assert 180.0 < prev < 200.0

    def test_ema_smoothing_with_alpha_one(self):
        """alpha=1.0 should return new value immediately."""
        from src.lane_analyzer import ema_smooth

        result = ema_smooth(new_value=500.0, prev_value=100.0, alpha=1.0)
        assert result == pytest.approx(500.0)

    def test_ema_smoothing_none_input_returns_previous(self):
        """If new_value is None, return previous value."""
        from src.lane_analyzer import ema_smooth

        result = ema_smooth(new_value=None, prev_value=250.0, alpha=0.3)
        assert result == pytest.approx(250.0)
