"""Shared constants for SurfaceGuard AI steel-strip defect segmentation."""

from __future__ import annotations

DEFAULT_IMAGE_HEIGHT: int = 128
DEFAULT_IMAGE_WIDTH: int = 800
H: int = DEFAULT_IMAGE_HEIGHT
W: int = DEFAULT_IMAGE_WIDTH
IMAGE_SHAPE: tuple[int, int] = (DEFAULT_IMAGE_HEIGHT, DEFAULT_IMAGE_WIDTH)

CLASSES: tuple[str, ...] = ("defect_a", "defect_b", "defect_c", "defect_d")
NUM_CLASSES: int = len(CLASSES)

# 5th-percentile ground-truth connected-component areas (pixels) across 7,201 masks.
DEFAULT_MIN_AREA: dict[str, int] = {
    "defect_a": 55,
    "defect_b": 98,
    "defect_c": 84,
    "defect_d": 266,
}

# Anchored positive-class BCE weights addressing 97.25% empty defect_b imbalance.
DEFAULT_POS_WEIGHT: tuple[float, float, float, float] = (3.0, 10.0, 1.0, 1.0)

# RGB visualization colors for defect_a..defect_d overlays.
OVERLAY_PALETTE: tuple[tuple[int, int, int], ...] = (
    (239, 68, 68),   # defect_a: Red
    (250, 204, 21),  # defect_b: Yellow
    (6, 182, 212),   # defect_c: Cyan
    (34, 197, 94),   # defect_d: Green
)

SUPPORTED_BACKBONES: tuple[str, ...] = (
    "seresnext50_32x4d",
    "efficientnet_b4",
    "resnet50",
    "resnet34",
    "densenet201",
)
