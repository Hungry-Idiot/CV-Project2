"""Centralized configuration for autonomous driving perception pipeline."""

from collections.abc import Sequence


class Config:
    """All tunable parameters in one place.

    Each instance is independent — no shared mutable state.
    All sequence attributes use immutable tuple types.
    """

    # Lane geometry
    LANE_WIDTH_M: float = 3.7

    # ROI trapezoid crop ratios (p63 clipping)
    ROI_TOP_HEIGHT_RATIO: float = 0.63
    ROI_TOP_LEFT_RATIO: float = 0.40
    ROI_TOP_RIGHT_RATIO: float = 0.60
    ROI_BOTTOM_LEFT_RATIO: float = 0.16
    ROI_BOTTOM_RIGHT_RATIO: float = 0.90

    # Scan band (vertical range for lane line histogram search)
    SCAN_BAND_TOP_RATIO: float = 0.80
    SCAN_BAND_BOTTOM_RATIO: float = 0.90

    # Temporal smoothing
    SMOOTHING_ALPHA: float = 0.3

    # YOLOP model
    YOLOP_INPUT_SIZE: tuple[int, int] = (640, 640)

    # Vehicle classes (COCO dataset IDs)
    VEHICLE_CLASSES: Sequence[int] = (2, 3, 5, 7)  # car, motorcycle, bus, truck
