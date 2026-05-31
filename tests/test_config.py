"""Tests for config module — centralized parameter management."""


class TestConfig:
    def test_config_contains_lane_parameters(self):
        """Config should include lane width and ROI parameters."""
        from src.config import Config

        cfg = Config()
        assert hasattr(cfg, "LANE_WIDTH_M")
        assert cfg.LANE_WIDTH_M == 3.7

    def test_config_contains_roi_parameters(self):
        """Config should define the trapezoid ROI crop ratios."""
        from src.config import Config

        cfg = Config()
        assert hasattr(cfg, "ROI_TOP_HEIGHT_RATIO")
        assert hasattr(cfg, "ROI_TOP_LEFT_RATIO")
        assert hasattr(cfg, "ROI_TOP_RIGHT_RATIO")
        assert hasattr(cfg, "ROI_BOTTOM_LEFT_RATIO")
        assert hasattr(cfg, "ROI_BOTTOM_RIGHT_RATIO")
        assert 0.0 < cfg.ROI_TOP_HEIGHT_RATIO < 1.0

    def test_config_contains_scan_band_params(self):
        """Config should define scan band vertical range."""
        from src.config import Config

        cfg = Config()
        assert hasattr(cfg, "SCAN_BAND_TOP_RATIO")
        assert hasattr(cfg, "SCAN_BAND_BOTTOM_RATIO")
        assert cfg.SCAN_BAND_BOTTOM_RATIO > cfg.SCAN_BAND_TOP_RATIO

    def test_config_contains_smoothing_params(self):
        """Config should define EMA smoothing alpha."""
        from src.config import Config

        cfg = Config()
        assert hasattr(cfg, "SMOOTHING_ALPHA")
        assert 0.0 <= cfg.SMOOTHING_ALPHA <= 1.0

    def test_config_contains_yolop_params(self):
        """Config should define YOLOP input/output size."""
        from src.config import Config

        cfg = Config()
        assert hasattr(cfg, "YOLOP_INPUT_SIZE")
        assert cfg.YOLOP_INPUT_SIZE == (640, 640)

    def test_config_contains_vehicle_classes(self):
        """Config should list vehicle COCO class IDs."""
        from src.config import Config

        cfg = Config()
        assert hasattr(cfg, "VEHICLE_CLASSES")
        assert 2 in cfg.VEHICLE_CLASSES  # car
        assert 3 in cfg.VEHICLE_CLASSES  # motorcycle
        assert 5 in cfg.VEHICLE_CLASSES  # bus
        assert 7 in cfg.VEHICLE_CLASSES  # truck

    def test_config_instances_are_independent(self):
        """Multiple Config instances should be independent (no shared mutable state)."""
        from src.config import Config

        cfg1 = Config()
        cfg2 = Config()
        assert cfg1 is not cfg2
