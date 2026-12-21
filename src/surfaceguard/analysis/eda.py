"""Reusable EDA, near-duplicate grouping, and leak-free fold generation computed purely from raw data."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from surfaceguard.constants import CLASSES, IMAGE_SHAPE
from surfaceguard.data.dataset import find_image_path
from surfaceguard.data.folds import (
    assign_stratified_group_folds,
    compute_strip_embeddings,
    group_similar_embeddings,
)
from surfaceguard.data.rle import rle_decode


def _with_has_defect(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "has_defect" not in out.columns:
        out["has_defect"] = out["mask_rle"].fillna("").astype(str).str.strip() != ""
    return out


def summarize_annotations(
    train_df: pd.DataFrame,
    sample_sub_df: pd.DataFrame | None = None,
    classes: Sequence[str] = CLASSES,
) -> dict[str, Any]:
    """Compute image counts, clean/multi-defect counts, class prevalence, and co-occurrence."""
    df = _with_has_defect(train_df)
    n_train = int(df["image_id"].astype(str).nunique())

    defects_per_img = df.groupby(df["image_id"].astype(str))["has_defect"].sum()
    n_clean = int((defects_per_img == 0).sum())
    n_defect = int((defects_per_img >= 1).sum())
    n_multi = int((defects_per_img >= 2).sum())

    per_class_positive: dict[str, int] = {}
    per_class_prevalence_pct: dict[str, float] = {}
    for cls_name in classes:
        cls_rows = df[df["defect_type"] == cls_name]
        pos = int(cls_rows["has_defect"].sum())
        per_class_positive[cls_name] = pos
        per_class_prevalence_pct[cls_name] = (
            round(100.0 * pos / max(n_train, 1), 2) if n_train > 0 else 0.0
        )

    pivot = (
        df.assign(image_id=df["image_id"].astype(str))
        .pivot(index="image_id", columns="defect_type", values="has_defect")
        .reindex(columns=list(classes), fill_value=False)
        .astype(int)
    )
    cls_list = list(classes)
    mat = pivot.to_numpy(dtype=np.int64)
    co_mat = mat.T @ mat
    co_occurrence: dict[str, dict[str, int]] = {
        row_cls: {col_cls: int(co_mat[i, j]) for j, col_cls in enumerate(cls_list)}
        for i, row_cls in enumerate(cls_list)
    }

    result: dict[str, Any] = {
        "train_csv_rows": int(len(df)),
        "unique_train_images": n_train,
        "clean_images": n_clean,
        "clean_images_pct": round(100.0 * n_clean / max(n_train, 1), 2) if n_train > 0 else 0.0,
        "defect_images": n_defect,
        "multi_defect_images": n_multi,
        "total_positive_masks": int(sum(per_class_positive.values())),
        "per_class_positive": per_class_positive,
        "per_class_prevalence_pct": per_class_prevalence_pct,
        "class_co_occurrence": co_occurrence,
    }
    if sample_sub_df is not None:
        result["test_csv_rows"] = int(len(sample_sub_df))
        result["unique_test_images"] = int(sample_sub_df["image_id"].astype(str).nunique())
    return result


def compute_mask_geometry_stats(
    train_df: pd.DataFrame,
    image_shape: tuple[int, int] = IMAGE_SHAPE,
    classes: Sequence[str] = CLASSES,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Compute cross-class pixel overlap and connected-component area percentiles."""
    df = _with_has_defect(train_df)
    img_ids = sorted(df["image_id"].astype(str).unique())
    if max_images is not None:
        img_ids = img_ids[:max_images]
        df = df[df["image_id"].astype(str).isin(img_ids)]

    by_image: dict[str, dict[str, str]] = {}
    for row in df.itertuples(index=False):
        if bool(row.has_defect):
            by_image.setdefault(str(row.image_id), {})[str(row.defect_type)] = str(row.mask_rle)

    overlap_pixels = 0
    images_with_overlap = 0
    cc_areas: dict[str, list[int]] = {cls_name: [] for cls_name in classes}
    total_mask_pixels = 0
    total_pixels_scanned = len(img_ids) * image_shape[0] * image_shape[1]

    for img_id in img_ids:
        cls_rles = by_image.get(img_id)
        if not cls_rles:
            continue
        occupied = np.zeros(image_shape, dtype=np.uint8)
        for cls_name, rle in cls_rles.items():
            if cls_name not in cc_areas:
                continue
            mask = rle_decode(rle, shape=image_shape)
            if not mask.any():
                continue
            total_mask_pixels += int(mask.sum())
            occupied += mask.astype(np.uint8)
            num_l, _, stats, _ = cv2.connectedComponentsWithStats(
                mask.astype(np.uint8), connectivity=8
            )
            for comp_id in range(1, num_l):
                cc_areas[cls_name].append(int(stats[comp_id, cv2.CC_STAT_AREA]))
        ov = int((occupied >= 2).sum())
        if ov > 0:
            overlap_pixels += ov
            images_with_overlap += 1

    percentiles: dict[str, dict[str, float]] = {}
    for cls_name, areas in cc_areas.items():
        if not areas:
            percentiles[cls_name] = {
                "count": 0.0,
                "min": 0.0,
                "p5": 0.0,
                "p25": 0.0,
                "p50": 0.0,
                "p75": 0.0,
                "p95": 0.0,
                "max": 0.0,
            }
            continue
        arr = np.asarray(areas, dtype=np.float64)
        percentiles[cls_name] = {
            "count": float(arr.size),
            "min": round(float(np.min(arr)), 2),
            "p5": round(float(np.percentile(arr, 5)), 2),
            "p25": round(float(np.percentile(arr, 25)), 2),
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p75": round(float(np.percentile(arr, 75)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "max": round(float(np.max(arr)), 2),
        }

    return {
        "image_shape": [image_shape[0], image_shape[1]],
        "images_scanned": len(img_ids),
        "pixel_overlap_between_classes": overlap_pixels,
        "images_with_pixel_overlap": images_with_overlap,
        "foreground_pixel_fraction": round(
            float(total_mask_pixels / max(total_pixels_scanned, 1)), 6
        ),
        "component_area_percentiles_px": percentiles,
    }


def compute_intensity_and_edge_stats(
    train_df: pd.DataFrame,
    img_dir: str | Path,
    image_shape: tuple[int, int] = IMAGE_SHAPE,
    classes: Sequence[str] = CLASSES,
    near_black_thresh: int = 10,
    near_black_frac: float = 0.30,
    hist_bins: int = 16,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Compute intensity histograms, Sobel edge stats, observed geometry, and near-black edge counts."""
    df = _with_has_defect(train_df)
    img_ids = sorted(df["image_id"].astype(str).unique())
    if max_images is not None:
        img_ids = img_ids[:max_images]
        df = df[df["image_id"].astype(str).isin(img_ids)]

    by_image: dict[str, list[str]] = {}
    for row in df.itertuples(index=False):
        if bool(row.has_defect) and str(row.defect_type) in classes:
            by_image.setdefault(str(row.image_id), []).append(str(row.mask_rle))

    base_dir = Path(img_dir)
    defect_sum = 0.0
    defect_sq_sum = 0.0
    defect_count = 0
    clean_sum = 0.0
    clean_sq_sum = 0.0
    clean_count = 0
    defect_edge_sum = 0.0
    clean_edge_sum = 0.0
    near_black_strips = 0
    defect_hist = np.zeros(hist_bins, dtype=np.float64)
    clean_hist = np.zeros(hist_bins, dtype=np.float64)
    edge_hist_bins = np.linspace(0.0, 256.0, hist_bins + 1)
    observed_shapes: dict[str, int] = {}

    for img_id in img_ids:
        img_path = find_image_path(base_dir, img_id)
        with Image.open(img_path) as im:
            gray = im.convert("L")
            shape_key = f"{gray.height}x{gray.width}"
            observed_shapes[shape_key] = observed_shapes.get(shape_key, 0) + 1
            if gray.size != (image_shape[1], image_shape[0]):
                gray = gray.resize((image_shape[1], image_shape[0]), Image.Resampling.BILINEAR)
            arr_u8 = np.asarray(gray, dtype=np.uint8)
        arr = arr_u8.astype(np.float64)

        gx = cv2.Sobel(arr_u8, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(arr_u8, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx * gx + gy * gy).astype(np.float64)

        if float((arr_u8 <= near_black_thresh).mean()) >= near_black_frac:
            near_black_strips += 1

        rles = by_image.get(img_id, [])
        if rles:
            fg = np.zeros(image_shape, dtype=bool)
            for rle in rles:
                fg |= rle_decode(rle, shape=image_shape)
            bg = ~fg
            if fg.any():
                vals = arr[fg]
                defect_sum += float(vals.sum())
                defect_sq_sum += float((vals * vals).sum())
                defect_count += int(vals.size)
                defect_edge_sum += float(grad_mag[fg].sum())
                defect_hist += np.histogram(vals, bins=edge_hist_bins)[0]
            if bg.any():
                vals_bg = arr[bg]
                clean_sum += float(vals_bg.sum())
                clean_sq_sum += float((vals_bg * vals_bg).sum())
                clean_count += int(vals_bg.size)
                clean_edge_sum += float(grad_mag[bg].sum())
                clean_hist += np.histogram(vals_bg, bins=edge_hist_bins)[0]
        else:
            clean_sum += float(arr.sum())
            clean_sq_sum += float((arr * arr).sum())
            clean_count += int(arr.size)
            clean_edge_sum += float(grad_mag.sum())
            clean_hist += np.histogram(arr, bins=edge_hist_bins)[0]

    def _mean_std(s: float, sq: float, n: int) -> tuple[float, float]:
        if n <= 0:
            return 0.0, 0.0
        mean = s / n
        var = max(sq / n - mean * mean, 0.0)
        return round(mean, 2), round(float(np.sqrt(var)), 2)

    def _normalize_hist(counts: np.ndarray) -> list[float]:
        total = float(counts.sum())
        if total <= 0.0:
            return [0.0 for _ in range(int(counts.size))]
        return [round(float(v / total), 6) for v in counts]

    def_mean, def_std = _mean_std(defect_sum, defect_sq_sum, defect_count)
    cln_mean, cln_std = _mean_std(clean_sum, clean_sq_sum, clean_count)
    return {
        "images_scanned": len(img_ids),
        "observed_image_shapes": observed_shapes,
        "defect_pixel_mean_u8": def_mean,
        "defect_pixel_std_u8": def_std,
        "clean_pixel_mean_u8": cln_mean,
        "clean_pixel_std_u8": cln_std,
        "defect_sobel_mean": round(defect_edge_sum / max(defect_count, 1), 2),
        "clean_sobel_mean": round(clean_edge_sum / max(clean_count, 1), 2),
        "intensity_hist_edges": [round(float(e), 1) for e in edge_hist_bins],
        "defect_intensity_hist": _normalize_hist(defect_hist),
        "clean_intensity_hist": _normalize_hist(clean_hist),
        "near_black_threshold_u8": near_black_thresh,
        "near_black_fraction_cutoff": near_black_frac,
        "strips_with_near_black_edges": near_black_strips,
        "strips_with_near_black_edges_pct": round(
            100.0 * near_black_strips / max(len(img_ids), 1), 2
        ),
    }


def audit_fold_split(
    folds_df: pd.DataFrame,
    train_df: pd.DataFrame | None = None,
    expected_n_splits: int = 5,
    classes: Sequence[str] = CLASSES,
) -> dict[str, Any]:
    """Verify zero duplicate image_ids, zero group leakage, and balanced fold class prevalence."""
    fold_col = "fold_balanced" if "fold_balanced" in folds_df.columns else "fold"
    group_col = "group" if "group" in folds_df.columns else "group_id"
    if fold_col not in folds_df.columns or group_col not in folds_df.columns:
        raise ValueError(
            f"Expected fold/group columns in folds DataFrame, got {list(folds_df.columns)}"
        )

    dup_images = int(folds_df["image_id"].astype(str).duplicated().sum())
    folds_per_group = folds_df.groupby(group_col)[fold_col].nunique()
    leaking_groups = int((folds_per_group > 1).sum())
    fold_counts = {
        str(k): int(v) for k, v in folds_df[fold_col].value_counts().sort_index().items()
    }

    report: dict[str, Any] = {
        "num_rows": int(len(folds_df)),
        "unique_images": int(folds_df["image_id"].astype(str).nunique()),
        "num_groups": int(folds_df[group_col].nunique()),
        "duplicate_image_ids": dup_images,
        "leaking_groups": leaking_groups,
        "fold_column": fold_col,
        "group_column": group_col,
        "n_folds_observed": len(fold_counts),
        "n_folds_expected": expected_n_splits,
        "fold_counts": fold_counts,
        "is_leak_free": (dup_images == 0 and leaking_groups == 0),
    }

    if train_df is not None:
        df = _with_has_defect(train_df)
        train_ids = set(df["image_id"].astype(str).unique())
        fold_ids = set(folds_df["image_id"].astype(str).unique())
        report["missing_from_folds"] = len(train_ids - fold_ids)
        report["extra_in_folds"] = len(fold_ids - train_ids)

        merged = df.assign(image_id=df["image_id"].astype(str)).merge(
            folds_df.assign(image_id=folds_df["image_id"].astype(str))[["image_id", fold_col]],
            on="image_id",
            how="inner",
        )
        per_fold_pos: dict[str, dict[str, int]] = {}
        for fold_val, sub in merged.groupby(fold_col):
            per_fold_pos[str(fold_val)] = {
                cls_name: int(sub.loc[sub["defect_type"] == cls_name, "has_defect"].sum())
                for cls_name in classes
            }
        report["per_fold_positive_counts"] = per_fold_pos

    return report


def run_eda_and_split_audit(
    train_csv: str | Path,
    folds_csv: str | Path | None = None,
    img_dir: str | Path | None = None,
    sample_sub_csv: str | Path | None = None,
    image_shape: tuple[int, int] = IMAGE_SHAPE,
    n_splits: int = 5,
    sim_thresh: float = 0.99,
    seed: int = 42,
    thumb_size: tuple[int, int] = (100, 16),
    out_summary_json: str | Path | None = None,
    out_folds_csv: str | Path | None = None,
    out_cv_manifest_json: str | Path | None = None,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Compute EDA stats from raw data, build or audit group-aware folds, and optionally save v2 artifacts."""
    train_df = pd.read_csv(train_csv, keep_default_na=False)
    sample_sub_df = (
        pd.read_csv(sample_sub_csv, keep_default_na=False)
        if sample_sub_csv is not None and Path(sample_sub_csv).exists()
        else None
    )

    df_flagged = _with_has_defect(train_df)
    img_ids = sorted(df_flagged["image_id"].astype(str).unique())
    if max_images is not None:
        img_ids = img_ids[:max_images]
        df_flagged = df_flagged[df_flagged["image_id"].astype(str).isin(img_ids)]

    folds_df: pd.DataFrame | None = None
    similar_pairs_count: int | None = None
    if folds_csv is not None and Path(folds_csv).exists():
        folds_df = pd.read_csv(folds_csv)
    elif img_dir is not None and Path(img_dir).exists():
        embeddings = compute_strip_embeddings(img_ids, img_dir=img_dir, thumb_size=thumb_size)
        unit = embeddings / np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8)
        sim = unit @ unit.T
        np.fill_diagonal(sim, -1.0)
        similar_pairs_count = int((sim >= sim_thresh).sum() // 2)
        _, group_ids = group_similar_embeddings(embeddings, sim_thresh=sim_thresh)

        pivot = (
            df_flagged.assign(image_id=df_flagged["image_id"].astype(str))
            .pivot(index="image_id", columns="defect_type", values="has_defect")
            .reindex(index=img_ids, columns=list(CLASSES), fill_value=False)
        )
        strat_keys = pivot.astype(int).astype(str).agg("".join, axis=1).tolist()
        folds = assign_stratified_group_folds(
            image_ids=img_ids,
            strat_keys=strat_keys,
            group_ids=group_ids,
            n_splits=n_splits,
            seed=seed,
        )
        folds_df = pd.DataFrame({"image_id": img_ids, "group": group_ids, "fold_balanced": folds})

    report: dict[str, Any] = {
        "source_train_csv": str(train_csv),
        "annotations": summarize_annotations(df_flagged, sample_sub_df=sample_sub_df),
        "mask_geometry": compute_mask_geometry_stats(
            df_flagged, image_shape=image_shape, max_images=max_images
        ),
    }
    if img_dir is not None and Path(img_dir).exists():
        report["intensity_and_edges"] = compute_intensity_and_edge_stats(
            df_flagged, img_dir=img_dir, image_shape=image_shape, max_images=max_images
        )

    cv_manifest: dict[str, Any] | None = None
    if folds_df is not None:
        fold_audit = audit_fold_split(folds_df, train_df=df_flagged, expected_n_splits=n_splits)
        report["fold_audit"] = fold_audit
        cv_manifest = {
            "source_train_csv": str(train_csv),
            "folds_csv": str(out_folds_csv or folds_csv or ""),
            "split_method": "StratifiedGroupKFold",
            "n_splits": n_splits,
            "seed": seed,
            "thumbnail_size_wh": list(thumb_size),
            "cosine_similarity_threshold": sim_thresh,
            "similar_pairs_grouped": similar_pairs_count,
            **fold_audit,
        }

    if out_folds_csv is not None and folds_df is not None:
        folds_out = Path(out_folds_csv)
        folds_out.parent.mkdir(parents=True, exist_ok=True)
        folds_df.to_csv(folds_out, index=False)
    if out_cv_manifest_json is not None and cv_manifest is not None:
        manifest_out = Path(out_cv_manifest_json)
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(cv_manifest, indent=2) + "\n", encoding="utf-8")
    if out_summary_json is not None:
        summary_out = Path(out_summary_json)
        summary_out.parent.mkdir(parents=True, exist_ok=True)
        summary_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report
