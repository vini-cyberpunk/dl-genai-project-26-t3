"""SurfaceGuard AI — Modular PyTorch steel-strip defect segmentation package."""

from surfaceguard.config import PipelineConfig, load_config
from surfaceguard.constants import (
    CLASSES,
    DEFAULT_MIN_AREA,
    DEFAULT_POS_WEIGHT,
    IMAGE_SHAPE,
    NUM_CLASSES,
    H,
    W,
)
from surfaceguard.models.registry import build_model, list_models

__all__ = [
    "CLASSES",
    "DEFAULT_MIN_AREA",
    "DEFAULT_POS_WEIGHT",
    "H",
    "IMAGE_SHAPE",
    "NUM_CLASSES",
    "PipelineConfig",
    "W",
    "build_model",
    "list_models",
    "load_config",
]
