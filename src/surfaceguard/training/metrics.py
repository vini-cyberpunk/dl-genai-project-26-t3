"""Exact SurfaceGuard competition metric: 0.70 * Dice_present + 0.30 * Specificity_empty."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from surfaceguard.constants import CLASSES


def _to_bool_array(arr: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(bool)
    return np.asarray(arr, dtype=bool)


def compute_metric(
    pred_masks: np.ndarray | torch.Tensor,
    gt_masks: np.ndarray | torch.Tensor,
    classes: Sequence[str] = CLASSES,
) -> dict[str, Any]:
    """Compute exact SurfaceGuard competition metric, foreground Dice, and Macro F1."""
    pred_b = _to_bool_array(pred_masks)
    gt_b = _to_bool_array(gt_masks)
    if pred_b.shape != gt_b.shape:
        raise ValueError(f"Shape mismatch: pred {pred_b.shape} vs gt {gt_b.shape}")
    if pred_b.ndim != 4 or pred_b.shape[1] != len(classes):
        raise ValueError(
            f"Expected shape (N, {len(classes)}, H, W), got {pred_b.shape}"
        )

    gt_area = gt_b.sum(axis=(2, 3))
    pred_area = pred_b.sum(axis=(2, 3))
    inter_area = (pred_b & gt_b).sum(axis=(2, 3))

    present = gt_area > 0
    empty = ~present

    denom = float((pred_area[present] + gt_area[present]).sum())
    fg_dice = (2.0 * float(inter_area[present].sum()) / denom) if denom > 0.0 else 0.0
    empty_spec = float((pred_area[empty] == 0).mean()) if bool(empty.any()) else 1.0

    class_dice: dict[str, float] = {}
    for cls_idx, cls_name in enumerate(classes):
        pk = present[:, cls_idx]
        dk = float((pred_area[pk, cls_idx] + gt_area[pk, cls_idx]).sum())
        class_dice[cls_name] = (
            (2.0 * float(inter_area[pk, cls_idx].sum()) / dk) if dk > 0.0 else 0.0
        )

    score = 0.70 * fg_dice + 0.30 * empty_spec
    macro_f1 = float(np.mean(list(class_dice.values()))) if class_dice else 0.0

    return {
        "score": float(score),
        "fg_dice": float(fg_dice),
        "macro_f1": macro_f1,
        "empty_spec": float(empty_spec),
        "class_dice": class_dice,
        "present_pairs": int(present.sum()),
        "empty_pairs": int(empty.sum()),
        "missed_present_pairs": int((present & (pred_area == 0)).sum()),
        "fp_empty_pairs": int((empty & (pred_area > 0)).sum()),
    }
