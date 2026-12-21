"""Loss functions for imbalanced multi-label defect segmentation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from surfaceguard.config import LossConfig
from surfaceguard.constants import DEFAULT_POS_WEIGHT


class WeightedBCELoss(nn.Module):
    """Binary cross-entropy with logits and optional per-class positive weights."""

    pos_weight: torch.Tensor | None

    def __init__(self, pos_weight: Sequence[float] | None = None) -> None:
        super().__init__()
        if pos_weight is not None:
            pw = torch.tensor(list(pos_weight), dtype=torch.float32).view(1, -1, 1, 1)
            self.register_buffer("pos_weight", pw)
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        pw = self.pos_weight.to(dtype=torch.float32) if self.pos_weight is not None else None
        return F.binary_cross_entropy_with_logits(logits.float(), targets.float(), pos_weight=pw)


class BatchSoftDiceLoss(nn.Module):
    """Batch-level Soft-Dice loss across all samples (baseline E0 formulation)."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits.float())
        tgt = targets.float()
        inter = (probs * tgt).sum(dim=(0, 2, 3))
        union = probs.sum(dim=(0, 2, 3)) + tgt.sum(dim=(0, 2, 3))
        dice = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class BCESoftDiceLoss(nn.Module):
    """Weighted combination of BCEWithLogits and batch Soft-Dice loss."""

    def __init__(
        self,
        pos_weight: Sequence[float] | None = None,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce = WeightedBCELoss(pos_weight=pos_weight)
        self.dice = BatchSoftDiceLoss(smooth=smooth)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return cast(
            torch.Tensor,
            self.bce_weight * self.bce(logits, targets)
            + self.dice_weight * self.dice(logits, targets),
        )


class PresentDiceLoss(nn.Module):
    """Decoupled Soft-Dice computed strictly over present (image, class) mask pairs."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits.float())
        tgt = targets.float()
        present_mask = tgt.sum(dim=(2, 3)) > 0.0
        if not bool(present_mask.any()):
            return logits.float().sum() * 0.0

        probs_p = probs[present_mask]
        tgt_p = tgt[present_mask]
        inter = (probs_p * tgt_p).sum(dim=1)
        denom = probs_p.sum(dim=1) + tgt_p.sum(dim=1)
        dice_per_pair = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice_per_pair.mean()


class EmptyHingeLoss(nn.Module):
    """Penalizes logits above a negative margin on completely clean (image, class) pairs."""

    def __init__(self, margin: float = -2.0) -> None:
        super().__init__()
        self.margin = margin

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        empty_mask = targets.float().sum(dim=(2, 3)) == 0.0
        if not bool(empty_mask.any()):
            return logits.float().sum() * 0.0
        empty_logits = logits.float()[empty_mask]
        return F.relu(empty_logits - self.margin).mean()


class CompoundLoss(nn.Module):
    """Decoupled competition loss: 0.50*wBCE + 0.35*PresentDice + 0.15*EmptyHinge."""

    def __init__(
        self,
        pos_weight: Sequence[float] | None = DEFAULT_POS_WEIGHT,
        bce_weight: float = 0.50,
        dice_weight: float = 0.35,
        empty_hinge_weight: float = 0.15,
        empty_margin: float = -2.0,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce = WeightedBCELoss(pos_weight=pos_weight)
        self.present_dice = PresentDiceLoss(smooth=smooth)
        self.empty_hinge = EmptyHingeLoss(margin=empty_margin)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.empty_hinge_weight = empty_hinge_weight

    def forward_components(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return total loss and individual weighted/unweighted loss components."""
        l_bce = self.bce(logits, targets)
        l_dice = self.present_dice(logits, targets)
        l_hinge = self.empty_hinge(logits, targets)
        total = (
            self.bce_weight * l_bce
            + self.dice_weight * l_dice
            + self.empty_hinge_weight * l_hinge
        )
        return {
            "total": total,
            "bce": l_bce,
            "present_dice": l_dice,
            "empty_hinge": l_hinge,
        }

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.forward_components(logits, targets)["total"]


def build_loss(loss_cfg: LossConfig) -> nn.Module:
    """Instantiate a loss module from LossConfig."""
    name = loss_cfg.name.strip().lower()
    if name == "bce":
        return WeightedBCELoss(pos_weight=None)
    if name in {"pos_weight_bce", "wbce", "weighted_bce"}:
        return WeightedBCELoss(pos_weight=loss_cfg.pos_weight)
    if name in {"bce_soft_dice", "bce_dice"}:
        return BCESoftDiceLoss(
            pos_weight=None,
            bce_weight=loss_cfg.bce_weight,
            dice_weight=loss_cfg.dice_weight,
            smooth=loss_cfg.smooth,
        )
    if name in {"compound", "compound_loss"}:
        return CompoundLoss(
            pos_weight=loss_cfg.pos_weight,
            bce_weight=loss_cfg.bce_weight,
            dice_weight=loss_cfg.dice_weight,
            empty_hinge_weight=loss_cfg.empty_hinge_weight,
            empty_margin=loss_cfg.empty_margin,
            smooth=loss_cfg.smooth,
        )
    raise ValueError(f"Unsupported loss name: '{loss_cfg.name}'")
