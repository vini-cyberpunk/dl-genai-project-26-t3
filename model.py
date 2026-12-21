"""Backwards-compatibility shim re-exporting SurfaceGuard models and inference utilities."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from surfaceguard.constants import CLASSES, DEFAULT_MIN_AREA, H, W  # noqa: E402
from surfaceguard.data.rle import rle_encode  # noqa: E402
from surfaceguard.inference.checkpoint import (  # noqa: E402
    download_checkpoint,
    infer_arch_and_backbone,
    load_best_model,
    unwrap_state_dict,
)
from surfaceguard.inference.predictor import predict_logits, render_overlay  # noqa: E402
from surfaceguard.models.blocks import (  # noqa: E402
    AnisotropicStripPooling,
    DecoderBlockSCSE,
    SCSEModule,
)
from surfaceguard.models.edge_unet import EdgeContrastPlusUNet  # noqa: E402
from surfaceguard.models.strip_hyper_unet import (  # noqa: E402
    StripSCSEHyperPlusUNet,
    StripSCSEHyperUNet,
)
from surfaceguard.models.strip_unet import StripSCSEPlusUNet  # noqa: E402
from surfaceguard.postprocess.morphology import filter_small_components  # noqa: E402

__all__ = [
    "AnisotropicStripPooling",
    "CLASSES",
    "DEFAULT_MIN_AREA",
    "DecoderBlockSCSE",
    "EdgeContrastPlusUNet",
    "H",
    "SCSEModule",
    "StripSCSEHyperPlusUNet",
    "StripSCSEHyperUNet",
    "StripSCSEPlusUNet",
    "W",
    "download_checkpoint",
    "filter_small_components",
    "infer_arch_and_backbone",
    "load_best_model",
    "predict_logits",
    "render_overlay",
    "rle_encode",
    "unwrap_state_dict",
]
