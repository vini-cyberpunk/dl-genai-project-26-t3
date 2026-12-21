"""Reusable single-pass validation error analysis CLI for SurfaceGuard v2 checkpoints."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from surfaceguard.config import load_config  # noqa: E402
from surfaceguard.constants import CLASSES  # noqa: E402
from surfaceguard.data.dataset import SurfaceDataset, build_rle_lookup  # noqa: E402
from surfaceguard.inference.checkpoint import safe_torch_load, unwrap_state_dict  # noqa: E402
from surfaceguard.models.registry import build_model  # noqa: E402
from surfaceguard.models.unified_boundary_net import UnifiedStripBoundaryNet  # noqa: E402
from surfaceguard.postprocess.morphology import filter_small_components  # noqa: E402
from surfaceguard.training.metrics import compute_metric_from_areas  # noqa: E402
from surfaceguard.training.trainer import resolve_device  # noqa: E402

SIZE_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("<150px", 1, 150),
    ("150-500px", 150, 500),
    ("500-2000px", 500, 2001),
    (">2000px", 2001, None),
)
PRESENCE_GATES: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


_NEG_CSV_RE = re.compile(r"^-\d+(?:\.\d+)?(?:,\s*-?\d+(?:\.\d+)?)*$")


class _FloatCsvArgumentParser(argparse.ArgumentParser):
    """Allow comma-separated negative float lists (e.g. '-1.0,-0.5,0.0') as flag values."""

    def _parse_optional(self, arg_string: str) -> tuple[argparse.Action | None, str, str | None] | None:
        if _NEG_CSV_RE.match(arg_string.strip()):
            return None
        return super()._parse_optional(arg_string)


def build_parser() -> argparse.ArgumentParser:
    parser = _FloatCsvArgumentParser(
        description="Run single-pass validation error analysis on a SurfaceGuard v2 checkpoint."
    )
    parser.add_argument("--config", type=str, required=True, help="Path to v2 YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.pt).")
    parser.add_argument("--train-csv", type=str, default="./data/train.csv")
    parser.add_argument("--train-images-dir", type=str, default="./data/train")
    parser.add_argument("--folds-csv", type=str, default="./configs/v2/folds.csv")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--thresholds", type=str, default="-1.0,-0.5,0.0,0.5,1.0")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--use-highres-stem", dest="use_highres_stem", action="store_true", default=None)
    parser.add_argument("--no-highres-stem", dest="use_highres_stem", action="store_false")
    parser.add_argument(
        "--use-multiscale-presence",
        dest="use_multiscale_presence",
        action="store_true",
        default=None,
    )
    parser.add_argument("--no-multiscale-presence", dest="use_multiscale_presence", action="store_false")
    parser.add_argument("--use-input-norm", dest="use_input_norm", action="store_true", default=None)
    parser.add_argument("--no-input-norm", dest="use_input_norm", action="store_false")
    parser.add_argument("--vit-layer-mode", choices=["last4", "spaced"], default=None)
    parser.add_argument("--head-mode", choices=["sigmoid4", "softmax5"], default=None)
    return parser


def _parse_thresholds(raw: str) -> list[float]:
    vals = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals:
        raise ValueError(f"--thresholds must contain at least one float, got {raw!r}")
    return vals


def _resolve_flag(
    cli_val: Any,
    ckpt: Any,
    key: str,
    cfg_default: Any,
) -> Any:
    if cli_val is not None:
        return cli_val
    if isinstance(ckpt, dict) and ckpt.get(key) is not None:
        return ckpt[key]
    return cfg_default


def _sobel_mean_u8(img_01: np.ndarray) -> float:
    arr_u8 = np.clip(np.rint(img_01 * 255.0), 0.0, 255.0).astype(np.uint8)
    gx = cv2.Sobel(arr_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(arr_u8, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.sqrt(gx * gx + gy * gy).mean())


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if np.unique(y_true).size < 2:
        return None
    return round(float(roc_auc_score(y_true, y_score)), 5)


def _compute_per_class(
    pa: np.ndarray,
    ga: np.ndarray,
    ia: np.ndarray,
    pres_probs: np.ndarray | None,
) -> dict[str, dict[str, Any]]:
    per_class: dict[str, dict[str, Any]] = {}
    for cls_idx, cls_name in enumerate(CLASSES):
        p = pa[:, cls_idx].astype(np.float64)
        g = ga[:, cls_idx].astype(np.float64)
        inter = ia[:, cls_idx].astype(np.float64)
        present = g > 0
        empty = ~present
        tp = present & (p > 0)
        fn = present & (p == 0)
        fp = empty & (p > 0)

        denom = float((p[present] + g[present]).sum())
        fg_dice = (2.0 * float(inter[present].sum()) / denom) if denom > 0.0 else 0.0
        tp_dice = (
            float(((2.0 * inter[tp]) / np.maximum(p[tp] + g[tp], 1e-8)).mean())
            if bool(tp.any())
            else 0.0
        )
        spec = float((p[empty] == 0).mean()) if bool(empty.any()) else 1.0
        gt_pos = int(present.sum())
        tp_cnt = int(tp.sum())
        fn_cnt = int(fn.sum())
        fp_cnt = int(fp.sum())
        recall = (tp_cnt / gt_pos) if gt_pos > 0 else 0.0
        pres_auc = (
            _safe_auc(present.astype(np.int64), pres_probs[:, cls_idx])
            if pres_probs is not None
            else None
        )
        per_class[cls_name] = {
            "gt_pos": gt_pos,
            "tp": tp_cnt,
            "fn": fn_cnt,
            "fp": fp_cnt,
            "fg_dice": round(fg_dice, 5),
            "tp_dice": round(tp_dice, 5),
            "spec": round(spec, 5),
            "recall": round(recall, 5),
            "pres_auc": pres_auc,
        }
    return per_class


def _compute_size_buckets(
    pa: np.ndarray,
    ga: np.ndarray,
    ia: np.ndarray,
) -> dict[str, dict[str, Any]]:
    p = pa.astype(np.float64)
    g = ga.astype(np.float64)
    inter = ia.astype(np.float64)
    out: dict[str, dict[str, Any]] = {}
    for label, lo, hi in SIZE_BUCKETS:
        mask = g >= lo if hi is None else (g >= lo) & (g < hi)
        count = int(mask.sum())
        if count == 0:
            out[label] = {
                "count": 0,
                "tp": 0,
                "fn": 0,
                "recall": 0.0,
                "fg_dice": 0.0,
                "tp_dice": 0.0,
            }
            continue
        tp = mask & (p > 0)
        fn = mask & (p == 0)
        denom = float((p[mask] + g[mask]).sum())
        fg_dice = (2.0 * float(inter[mask].sum()) / denom) if denom > 0.0 else 0.0
        tp_dice = (
            float(((2.0 * inter[tp]) / np.maximum(p[tp] + g[tp], 1e-8)).mean())
            if bool(tp.any())
            else 0.0
        )
        tp_cnt = int(tp.sum())
        out[label] = {
            "count": count,
            "tp": tp_cnt,
            "fn": int(fn.sum()),
            "recall": round(tp_cnt / count, 5),
            "fg_dice": round(fg_dice, 5),
            "tp_dice": round(tp_dice, 5),
        }
    return out


def _compute_fp_source(pa: np.ndarray, ga: np.ndarray) -> dict[str, Any]:
    empty = ga == 0
    fp = empty & (pa > 0)
    clean_img = (ga.sum(axis=1) == 0)[:, None]
    on_clean = int((fp & clean_img).sum())
    on_other = int((fp & (~clean_img)).sum())
    total_fp = int(fp.sum())
    return {
        "total_fp": total_fp,
        "on_clean_steel": on_clean,
        "on_other_defect_img": on_other,
        "clean_steel_share": round(on_clean / max(total_fp, 1), 4) if total_fp > 0 else 0.0,
        "other_defect_img_share": round(on_other / max(total_fp, 1), 4) if total_fp > 0 else 0.0,
    }


def _compute_domain_slices(
    pa: np.ndarray,
    ga: np.ndarray,
    ia: np.ndarray,
    near_black_flags: np.ndarray,
    sobel_means: np.ndarray,
) -> dict[str, dict[str, Any]]:
    median_sobel = float(np.median(sobel_means)) if sobel_means.size else 0.0
    slices = {
        "near_black_strip": near_black_flags,
        "normal_border": ~near_black_flags,
        "sharp_sobel": sobel_means >= median_sobel,
        "smooth_sobel": sobel_means < median_sobel,
    }
    report: dict[str, dict[str, Any]] = {}
    for name, idx_mask in slices.items():
        n_imgs = int(idx_mask.sum())
        if n_imgs == 0:
            report[name] = {"num_images": 0, "score": 0.0, "fg_dice": 0.0, "empty_spec": 0.0}
            continue
        m = compute_metric_from_areas(pa[idx_mask], ga[idx_mask], ia[idx_mask])
        report[name] = {
            "num_images": n_imgs,
            "score": round(float(m["score"]), 5),
            "fg_dice": round(float(m["fg_dice"]), 5),
            "empty_spec": round(float(m["empty_spec"]), 5),
            "fn": int(m["missed_present_pairs"]),
            "fp": int(m["fp_empty_pairs"]),
        }
    report["sobel_median_threshold"] = {"value": round(median_sobel, 3)}
    return report


def _compute_presence_gate_sweep(
    pa: np.ndarray,
    ga: np.ndarray,
    ia: np.ndarray,
    pres_probs: np.ndarray | None,
) -> dict[str, Any]:
    if pres_probs is None:
        return {"available": False, "sweep": [], "best_gate": None, "best_score": None}
    sweep: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    for gate in PRESENCE_GATES:
        keep = pres_probs >= gate
        pa_g = np.where(keep, pa, 0)
        ia_g = np.where(keep, ia, 0)
        m = compute_metric_from_areas(pa_g, ga, ia_g)
        entry = {
            "gate": gate,
            "score": round(float(m["score"]), 5),
            "fg_dice": round(float(m["fg_dice"]), 5),
            "empty_spec": round(float(m["empty_spec"]), 5),
            "fn": int(m["missed_present_pairs"]),
            "fp": int(m["fp_empty_pairs"]),
        }
        sweep.append(entry)
        if best_entry is None or float(entry["score"]) > float(best_entry["score"]):
            best_entry = entry
    return {
        "available": True,
        "sweep": sweep,
        "best_gate": best_entry["gate"] if best_entry is not None else None,
        "best_score": best_entry["score"] if best_entry is not None else None,
    }


@torch.no_grad()
def analyze_checkpoint(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    infer_size: tuple[int, int],
    thresholds: Sequence[float],
    min_area: dict[str, int],
) -> dict[str, Any]:
    """Run a single validation pass and emit threshold sweep, slices, size buckets, and gating stats."""
    model.eval()
    is_unified = isinstance(model, UnifiedStripBoundaryNet)
    thresh_list = [float(t) for t in thresholds]
    prob_thresholds = [
        float(torch.sigmoid(torch.tensor(t, dtype=torch.float32)).item()) for t in thresh_list
    ]

    pred_by_t: dict[float, list[np.ndarray]] = {t: [] for t in thresh_list}
    inter_by_t: dict[float, list[np.ndarray]] = {t: [] for t in thresh_list}
    gt_areas_all: list[np.ndarray] = []
    pres_probs_all: list[np.ndarray] = []
    near_black_all: list[bool] = []
    sobel_all: list[float] = []

    for x, y in loader:
        x_dev = x.to(device)
        target_hw = (x.shape[2], x.shape[3])
        x_in = (
            F.interpolate(x_dev, size=infer_size, mode="bilinear", align_corners=False)
            if infer_size != target_hw
            else x_dev
        )
        if is_unified:
            aux = cast(dict[str, torch.Tensor], model(x_in, return_aux=True))
            logits = aux["seg_logits"]
            pres_logits = aux["presence_logits"]
            pres_probs_all.append(torch.sigmoid(pres_logits.float()).cpu().numpy())
        else:
            logits = cast(torch.Tensor, model(x_in))
        if logits.shape[2:] != target_hw:
            logits = F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)

        logits_f32 = logits.float()
        if logits_f32.shape[1] == len(CLASSES) + 1:
            scores_np = F.softmax(logits_f32, dim=1)[:, 1:].cpu().numpy()
            eff_thresholds = prob_thresholds
        else:
            scores_np = logits_f32.cpu().numpy()
            eff_thresholds = thresh_list

        x_np = x.numpy()
        gt_np = y.numpy() > 0.5
        batch_sz = scores_np.shape[0]
        gt_areas_all.append(gt_np.sum(axis=(2, 3)).astype(np.int64))

        for sample_idx in range(batch_sz):
            img_01 = x_np[sample_idx, 0]
            near_black_all.append(bool((img_01 <= (10.0 / 255.0)).mean() >= 0.30))
            sobel_all.append(_sobel_mean_u8(img_01))

        for t_raw, t_eff in zip(thresh_list, eff_thresholds, strict=True):
            pred_b = np.zeros_like(gt_np, dtype=bool)
            for sample_idx in range(batch_sz):
                for cls_idx, cls_name in enumerate(CLASSES):
                    raw_m = scores_np[sample_idx, cls_idx] >= t_eff
                    pred_b[sample_idx, cls_idx] = filter_small_components(
                        raw_m, int(min_area.get(cls_name, 0))
                    )
            pred_by_t[t_raw].append(pred_b.sum(axis=(2, 3)).astype(np.int64))
            inter_by_t[t_raw].append((pred_b & gt_np).sum(axis=(2, 3)).astype(np.int64))

    gt_arr = np.concatenate(gt_areas_all, axis=0)
    pres_arr = np.concatenate(pres_probs_all, axis=0) if pres_probs_all else None
    nb_arr = np.asarray(near_black_all, dtype=bool)
    sobel_arr = np.asarray(sobel_all, dtype=np.float64)

    sweep: list[dict[str, Any]] = []
    best_t = thresh_list[0]
    best_score = -1.0
    pa_map: dict[float, np.ndarray] = {}
    ia_map: dict[float, np.ndarray] = {}

    for t_raw in thresh_list:
        pa_t = np.concatenate(pred_by_t[t_raw], axis=0)
        ia_t = np.concatenate(inter_by_t[t_raw], axis=0)
        pa_map[t_raw] = pa_t
        ia_map[t_raw] = ia_t
        m = compute_metric_from_areas(pa_t, gt_arr, ia_t)
        score = float(m["score"])
        sweep.append(
            {
                "threshold": t_raw,
                "score": round(score, 5),
                "fg_dice": round(float(m["fg_dice"]), 5),
                "empty_spec": round(float(m["empty_spec"]), 5),
                "macro_f1": round(float(m["macro_f1"]), 5),
                "fn": int(m["missed_present_pairs"]),
                "fp": int(m["fp_empty_pairs"]),
            }
        )
        if score > best_score:
            best_score = score
            best_t = t_raw

    pa_best = pa_map[best_t]
    ia_best = ia_map[best_t]
    return {
        "num_images": int(gt_arr.shape[0]),
        "threshold_sweep": sweep,
        "best_threshold": best_t,
        "best_score": round(best_score, 5),
        "per_class": _compute_per_class(pa_best, gt_arr, ia_best, pres_arr),
        "size_buckets": _compute_size_buckets(pa_best, gt_arr, ia_best),
        "fp_source": _compute_fp_source(pa_best, gt_arr),
        "domain_slices": _compute_domain_slices(pa_best, gt_arr, ia_best, nb_arr, sobel_arr),
        "presence_head": _compute_presence_gate_sweep(pa_best, gt_arr, ia_best, pres_arr),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    device = resolve_device(cfg.inference.device)
    ckpt = safe_torch_load(args.checkpoint, device=device)

    use_highres_stem = bool(
        _resolve_flag(args.use_highres_stem, ckpt, "use_highres_stem", cfg.model.use_highres_stem)
    )
    use_multiscale_presence = bool(
        _resolve_flag(
            args.use_multiscale_presence,
            ckpt,
            "use_multiscale_presence",
            cfg.model.use_multiscale_presence,
        )
    )
    use_input_norm = bool(
        _resolve_flag(args.use_input_norm, ckpt, "use_input_norm", cfg.model.use_input_norm)
    )
    vit_layer_mode = cast(
        Literal["last4", "spaced"],
        _resolve_flag(args.vit_layer_mode, ckpt, "vit_layer_mode", cfg.model.vit_layer_mode),
    )
    head_mode = cast(
        Literal["sigmoid4", "softmax5"],
        _resolve_flag(args.head_mode, ckpt, "head_mode", cfg.model.head_mode),
    )
    decoder_channels_raw = (
        ckpt.get("decoder_channels") if isinstance(ckpt, dict) else None
    ) or cfg.model.decoder_channels
    decoder_channels = tuple(int(c) for c in decoder_channels_raw)
    if len(decoder_channels) != 4:
        raise ValueError(f"Expected 4 decoder channels, got {decoder_channels}")

    model = build_model(
        arch=cfg.model.arch,
        backbone=cfg.model.backbone,
        pretrained=False,
        in_chans=cfg.model.in_chans,
        num_classes=cfg.model.num_classes,
        base_channels=cfg.model.base_channels,
        decoder_channels=(
            decoder_channels[0],
            decoder_channels[1],
            decoder_channels[2],
            decoder_channels[3],
        ),
        drop_path_rate=0.0,
        grad_checkpointing=False,
        use_highres_stem=use_highres_stem,
        use_multiscale_presence=use_multiscale_presence,
        use_input_norm=use_input_norm,
        vit_layer_mode=vit_layer_mode,
        head_mode=head_mode,
    )
    model.load_state_dict(unwrap_state_dict(ckpt), strict=True)
    model.to(device).eval()

    train_df = pd.read_csv(args.train_csv, keep_default_na=False)
    folds_df = pd.read_csv(args.folds_csv)
    fold_col = "fold_balanced" if "fold_balanced" in folds_df.columns else "fold"
    val_ids = folds_df.loc[folds_df[fold_col] == args.fold, "image_id"].astype(str).tolist()
    rle_map = build_rle_lookup(train_df)
    shape = (cfg.data.image_height, cfg.data.image_width)
    val_ds = SurfaceDataset(
        val_ids, rle_map, args.train_images_dir, image_shape=shape, augment=False, seed=cfg.seed
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(cfg.train.batch_size, 1),
        shuffle=False,
        num_workers=min(cfg.train.num_workers, 2),
        pin_memory=(device.type == "cuda"),
    )

    report = analyze_checkpoint(
        model=model,
        loader=val_loader,
        device=device,
        infer_size=cfg.inference.infer_size,
        thresholds=_parse_thresholds(args.thresholds),
        min_area=cfg.inference.min_area,
    )
    report["checkpoint"] = str(args.checkpoint)
    report["config"] = str(args.config)
    report["fold"] = int(args.fold)
    report["model_flags"] = {
        "use_highres_stem": use_highres_stem,
        "use_multiscale_presence": use_multiscale_presence,
        "use_input_norm": use_input_norm,
        "vit_layer_mode": vit_layer_mode,
        "head_mode": head_mode,
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
