"""Training losses, competition metrics, and single-model training engine."""

from surfaceguard.training.losses import (
    BatchSoftDiceLoss,
    BCESoftDiceLoss,
    CompoundLoss,
    EmptyHingeLoss,
    PresentDiceLoss,
    WeightedBCELoss,
    build_loss,
)
from surfaceguard.training.metrics import compute_metric
from surfaceguard.training.trainer import (
    evaluate_model,
    fit,
    resolve_device,
    seed_everything,
    train_one_epoch,
)

__all__ = [
    "BCESoftDiceLoss",
    "BatchSoftDiceLoss",
    "CompoundLoss",
    "EmptyHingeLoss",
    "PresentDiceLoss",
    "WeightedBCELoss",
    "build_loss",
    "compute_metric",
    "evaluate_model",
    "fit",
    "resolve_device",
    "seed_everything",
    "train_one_epoch",
]
