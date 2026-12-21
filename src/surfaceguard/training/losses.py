"""Loss functions for imbalanced multi-label defect segmentation and boundary supervision."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from surfaceguard.config import LossConfig
from surfaceguard.constants import DEFAULT_POS_WEIGHT
from surfaceguard.models.unified_boundary_net import compute_boundary_targets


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

    class_weights: torch.Tensor | None

    def __init__(
        self,
        smooth: float = 1.0,
        class_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.smooth = smooth
        if class_weights is not None:
            cw = torch.tensor(list(class_weights), dtype=torch.float32)
            if cw.ndim != 1 or cw.numel() == 0 or bool((cw <= 0.0).any()):
                raise ValueError("class_weights must be a 1D sequence of strictly positive floats")
            self.register_buffer("class_weights", cw)
        else:
            self.class_weights = None

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        from_probs: bool = False,
    ) -> torch.Tensor:
        probs = inputs.float() if from_probs else torch.sigmoid(inputs.float())
        tgt = targets.float()
        present_mask = tgt.sum(dim=(2, 3)) > 0.0
        if not bool(present_mask.any()):
            return inputs.float().sum() * 0.0

        probs_p = probs[present_mask]
        tgt_p = tgt[present_mask]
        inter = (probs_p * tgt_p).sum(dim=(1, 2))
        denom = probs_p.sum(dim=(1, 2)) + tgt_p.sum(dim=(1, 2))
        dice_loss_per_pair = 1.0 - (2.0 * inter + self.smooth) / (denom + self.smooth)
        if self.class_weights is not None:
            if self.class_weights.numel() != tgt.shape[1]:
                raise ValueError(
                    f"class_weights length {self.class_weights.numel()} does not match "
                    f"target channels {tgt.shape[1]}"
                )
            cw = self.class_weights.to(device=probs.device, dtype=torch.float32)
            pair_weights = cw.view(1, -1).expand_as(present_mask)[present_mask]
            return (dice_loss_per_pair * pair_weights).sum() / pair_weights.sum().clamp(min=1e-8)
        return dice_loss_per_pair.mean()


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1.0 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union.clamp(min=1e-6)
    if jaccard.numel() > 1:
        jaccard[1:] = jaccard[1:] - jaccard[:-1]
    return jaccard


class LovaszHingeLoss(nn.Module):
    """Binary Lovasz-Hinge loss computed per present (image, class) pair."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        lg = logits.float()
        tgt = targets.float()
        present_mask = tgt.sum(dim=(2, 3)) > 0.0
        if not bool(present_mask.any()):
            return lg.sum() * 0.0

        losses: list[torch.Tensor] = []
        lg_p = lg[present_mask].flatten(1)
        tgt_p = tgt[present_mask].flatten(1)
        for idx in range(lg_p.shape[0]):
            signs = 2.0 * tgt_p[idx] - 1.0
            errors = 1.0 - lg_p[idx] * signs
            errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
            gt_sorted = tgt_p[idx][perm]
            grad = _lovasz_grad(gt_sorted)
            losses.append(torch.dot(F.relu(errors_sorted), grad))
        return torch.stack(losses).mean()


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
        """Return total loss and individual loss components."""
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


class UnifiedBoundaryLoss(nn.Module):
    """Combined segmentation + morphological boundary + image-level presence loss."""

    def __init__(
        self,
        pos_weight: Sequence[float] | None = (2.0, 4.0, 1.0, 1.0),
        bce_weight: float = 0.50,
        dice_weight: float = 0.35,
        empty_hinge_weight: float = 0.0,
        empty_margin: float = -2.0,
        boundary_weight: float = 0.20,
        presence_weight: float = 0.15,
        boundary_kernel_size: int = 3,
        seg_region_loss: str = "present_dice",
        dice_class_weights: Sequence[float] | None = None,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.bce = WeightedBCELoss(pos_weight=pos_weight)
        region_key = seg_region_loss.strip().lower()
        if region_key == "lovasz_hinge":
            self.region_loss: nn.Module = LovaszHingeLoss()
        elif region_key == "present_dice":
            self.region_loss = PresentDiceLoss(smooth=smooth, class_weights=dice_class_weights)
        else:
            raise ValueError(
                f"Unsupported seg_region_loss '{seg_region_loss}': expected 'present_dice' or 'lovasz_hinge'"
            )
        self.empty_hinge = EmptyHingeLoss(margin=empty_margin)
        self.boundary_dice = PresentDiceLoss(smooth=smooth)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.empty_hinge_weight = empty_hinge_weight
        self.boundary_weight = boundary_weight
        self.presence_weight = presence_weight
        self.boundary_kernel_size = boundary_kernel_size

    def forward_components(
        self,
        outputs: torch.Tensor | Mapping[str, torch.Tensor],
        targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute total loss and per-head components from model output dict or raw logits."""
        if isinstance(outputs, Mapping):
            seg_logits = outputs["seg_logits"]
            bnd_logits = outputs.get("boundary_logits")
            pres_logits = outputs.get("presence_logits")
        else:
            seg_logits = outputs
            bnd_logits = None
            pres_logits = None

        tgt = targets.float()
        if seg_logits.shape[1] == tgt.shape[1] + 1:
            has_any = tgt.sum(dim=1) > 0.0
            cls_idx = tgt.argmax(dim=1) + 1
            target_idx = torch.where(has_any, cls_idx, torch.zeros_like(cls_idx)).long()
            ce_weight: torch.Tensor | None = None
            if self.bce.pos_weight is not None:
                pw_flat = self.bce.pos_weight.to(
                    device=seg_logits.device, dtype=torch.float32
                ).flatten()
                bg_w = torch.ones(1, device=seg_logits.device, dtype=torch.float32)
                ce_weight = torch.cat([bg_w, pw_flat], dim=0)
            l_bce = F.cross_entropy(seg_logits.float(), target_idx, weight=ce_weight)
            probs_fg = F.softmax(seg_logits.float(), dim=1)[:, 1:]
            if isinstance(self.region_loss, PresentDiceLoss):
                l_region = self.region_loss(probs_fg, tgt, from_probs=True)
            else:
                fg_logits = torch.logit(probs_fg.clamp(1e-5, 1.0 - 1e-5))
                l_region = cast(torch.Tensor, self.region_loss(fg_logits, tgt))
            l_hinge = (
                self.empty_hinge(torch.logit(probs_fg.clamp(1e-5, 1.0 - 1e-5)), tgt)
                if self.empty_hinge_weight > 0.0
                else seg_logits.float().sum() * 0.0
            )
        else:
            l_bce = self.bce(seg_logits, tgt)
            l_region = cast(torch.Tensor, self.region_loss(seg_logits, tgt))
            l_hinge = (
                self.empty_hinge(seg_logits, tgt)
                if self.empty_hinge_weight > 0.0
                else seg_logits.float().sum() * 0.0
            )

        if bnd_logits is not None and self.boundary_weight > 0.0:
            bnd_tgt = compute_boundary_targets(tgt, kernel_size=self.boundary_kernel_size)
            l_bnd_bce = F.binary_cross_entropy_with_logits(bnd_logits.float(), bnd_tgt)
            l_bnd_dice = self.boundary_dice(bnd_logits, bnd_tgt)
            l_bnd = 0.5 * l_bnd_bce + 0.5 * l_bnd_dice
        else:
            l_bnd = seg_logits.float().sum() * 0.0

        if pres_logits is not None and self.presence_weight > 0.0:
            pres_tgt = (tgt.sum(dim=(2, 3)) > 0.0).float()
            l_pres = F.binary_cross_entropy_with_logits(pres_logits.float(), pres_tgt)
        else:
            l_pres = seg_logits.float().sum() * 0.0

        total = (
            self.bce_weight * l_bce
            + self.dice_weight * l_region
            + self.empty_hinge_weight * l_hinge
            + self.boundary_weight * l_bnd
            + self.presence_weight * l_pres
        )
        return {
            "total": total,
            "seg_bce": l_bce,
            "seg_region": l_region,
            "empty_hinge": l_hinge,
            "boundary": l_bnd,
            "presence": l_pres,
        }

    def forward(
        self,
        outputs: torch.Tensor | Mapping[str, torch.Tensor],
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return self.forward_components(outputs, targets)["total"]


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
    if name in {"unified_boundary", "unified_boundary_loss"}:
        return UnifiedBoundaryLoss(
            pos_weight=loss_cfg.pos_weight,
            bce_weight=loss_cfg.bce_weight,
            dice_weight=loss_cfg.dice_weight,
            empty_hinge_weight=loss_cfg.empty_hinge_weight,
            empty_margin=loss_cfg.empty_margin,
            boundary_weight=loss_cfg.boundary_weight,
            presence_weight=loss_cfg.presence_weight,
            boundary_kernel_size=loss_cfg.boundary_kernel_size,
            seg_region_loss=loss_cfg.seg_region_loss,
            dice_class_weights=loss_cfg.dice_class_weights,
            smooth=loss_cfg.smooth,
        )
    raise ValueError(f"Unsupported loss name: '{loss_cfg.name}'")
