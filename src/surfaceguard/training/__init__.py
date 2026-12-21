"""Training losses, competition metrics, and single-model training engine."""

from surfaceguard.training.losses import (
    BatchSoftDiceLoss,
    BCESoftDiceLoss,
    CompoundLoss,
    EmptyHingeLoss,
    LovaszHingeLoss,
    PresentDiceLoss,
    UnifiedBoundaryLoss,
    WeightedBCELoss,
    build_loss,
)
from surfaceguard.training.metrics import (
    compute_metric,
    compute_metric_from_areas,
    decompose_errors,
)
from surfaceguard.training.optim import (
    ModelEMA,
    atomic_torch_save,
    build_llrd_param_groups,
    set_backbone_trainable,
)
from surfaceguard.training.trainer import (
    evaluate_model,
    fit,
    resolve_device,
    seed_everything,
    train_one_epoch,
)
from surfaceguard.training.trainer_v2 import (
    evaluate_v2,
    train_one_epoch_v2,
    train_v2,
)

__all__ = [
    "BCESoftDiceLoss",
    "BatchSoftDiceLoss",
    "CompoundLoss",
    "EmptyHingeLoss",
    "LovaszHingeLoss",
    "ModelEMA",
    "PresentDiceLoss",
    "UnifiedBoundaryLoss",
    "WeightedBCELoss",
    "atomic_torch_save",
    "build_llrd_param_groups",
    "build_loss",
    "compute_metric",
    "compute_metric_from_areas",
    "decompose_errors",
    "evaluate_model",
    "evaluate_v2",
    "fit",
    "resolve_device",
    "seed_everything",
    "set_backbone_trainable",
    "train_one_epoch",
    "train_one_epoch_v2",
    "train_v2",
]
