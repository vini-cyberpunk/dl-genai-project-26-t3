"""Exact SurfaceGuard competition metric and 3-way error decomposition."""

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


def compute_metric_from_areas(
    pred_area: np.ndarray,
    gt_area: np.ndarray,
    inter_area: np.ndarray,
    classes: Sequence[str] = CLASSES,
) -> dict[str, Any]:
    """Compute exact competition score, per-class Dice, and 3-way error decomposition from (N, C) areas."""
    pa = np.asarray(pred_area, dtype=np.float64)
    ga = np.asarray(gt_area, dtype=np.float64)
    ia = np.asarray(inter_area, dtype=np.float64)
    if pa.shape != ga.shape or pa.shape != ia.shape:
        raise ValueError(f"Area shape mismatch: pred={pa.shape}, gt={ga.shape}, inter={ia.shape}")
    if pa.ndim != 2 or pa.shape[1] != len(classes):
        raise ValueError(f"Expected area arrays of shape (N, {len(classes)}), got {pa.shape}")

    present = ga > 0
    empty = ~present
    tp = present & (pa > 0)
    fn = present & (pa == 0)
    fp = empty & (pa > 0)

    denom = float((pa[present] + ga[present]).sum())
    fg_dice = (2.0 * float(ia[present].sum()) / denom) if denom > 0.0 else 0.0
    empty_spec = float((pa[empty] == 0).mean()) if bool(empty.any()) else 1.0

    class_dice: dict[str, float] = {}
    for cls_idx, cls_name in enumerate(classes):
        pk = present[:, cls_idx]
        dk = float((pa[pk, cls_idx] + ga[pk, cls_idx]).sum())
        class_dice[cls_name] = (2.0 * float(ia[pk, cls_idx].sum()) / dk) if dk > 0.0 else 0.0

    score = 0.70 * fg_dice + 0.30 * empty_spec
    macro_f1 = float(np.mean(list(class_dice.values()))) if class_dice else 0.0

    present_count = int(present.sum())
    empty_count = int(empty.sum())
    tp_count = int(tp.sum())
    fn_count = int(fn.sum())
    fp_count = int(fp.sum())

    if tp_count > 0:
        tp_pair_dice = (2.0 * ia[tp]) / np.maximum(pa[tp] + ga[tp], 1e-8)
        mean_tp_dice = float(tp_pair_dice.mean())
    else:
        mean_tp_dice = 0.0

    denom_oracle_tp = float(ga[tp].sum() + ga[present].sum())
    fg_dice_oracle_tp = (
        (2.0 * float(ga[tp].sum()) / denom_oracle_tp) if denom_oracle_tp > 0.0 else 0.0
    )
    denom_oracle_fn = float(pa[tp].sum() + ga[present].sum())
    fg_dice_oracle_fn = (
        (2.0 * float(ia[tp].sum() + ga[fn].sum()) / denom_oracle_fn)
        if denom_oracle_fn > 0.0
        else 0.0
    )

    error_decomposition = {
        "tp_boundary": {
            "count": tp_count,
            "total_present": present_count,
            "mean_dice": round(mean_tp_dice, 4),
            "score_impact": round(-0.70 * max(fg_dice_oracle_tp - fg_dice, 0.0), 5),
        },
        "fn_missed": {
            "count": fn_count,
            "total_present": present_count,
            "rate": round(fn_count / max(present_count, 1), 4),
            "score_impact": round(-0.70 * max(fg_dice_oracle_fn - fg_dice, 0.0), 5),
        },
        "fp_empty": {
            "count": fp_count,
            "total_empty": empty_count,
            "rate": round(fp_count / max(empty_count, 1), 4),
            "score_impact": round(-0.30 * (1.0 - empty_spec), 5),
        },
    }

    return {
        "score": float(score),
        "fg_dice": float(fg_dice),
        "macro_f1": macro_f1,
        "empty_spec": float(empty_spec),
        "class_dice": class_dice,
        "present_pairs": present_count,
        "empty_pairs": empty_count,
        "missed_present_pairs": fn_count,
        "fp_empty_pairs": fp_count,
        "error_decomposition": error_decomposition,
    }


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
        raise ValueError(f"Expected shape (N, {len(classes)}, H, W), got {pred_b.shape}")

    gt_area = gt_b.sum(axis=(2, 3))
    pred_area = pred_b.sum(axis=(2, 3))
    inter_area = (pred_b & gt_b).sum(axis=(2, 3))
    return compute_metric_from_areas(pred_area, gt_area, inter_area, classes=classes)


def decompose_errors(
    pred_masks: np.ndarray | torch.Tensor,
    gt_masks: np.ndarray | torch.Tensor,
    classes: Sequence[str] = CLASSES,
) -> dict[str, Any]:
    """Return the 3-way (FN / FP / TP boundary Dice) error breakdown."""
    metrics = compute_metric(pred_masks, gt_masks, classes=classes)
    return dict(metrics["error_decomposition"])
