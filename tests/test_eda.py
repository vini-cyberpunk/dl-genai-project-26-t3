"""Tests for modular EDA functions, locked fold split audit, and thin audit notebook."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from surfaceguard.analysis import (
    audit_fold_split,
    compute_intensity_and_edge_stats,
    compute_mask_geometry_stats,
    run_eda_and_split_audit,
    summarize_annotations,
)
from surfaceguard.constants import CLASSES
from surfaceguard.data.rle import rle_encode


def test_eda_summary_geometry_and_intensity(tmp_path: Path) -> None:
    shape = (32, 64)
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()

    # img0: clean strip with 50% near-black pixels
    arr0 = np.full(shape, 120, dtype=np.uint8)
    arr0[:, :32] = 0
    Image.fromarray(arr0, mode="L").save(img_dir / "img0.png")

    # img1: multi-defect (a + c) with zero overlap
    arr1 = np.full(shape, 130, dtype=np.uint8)
    arr1[4:12, 10:20] = 80
    arr1[18:26, 30:44] = 90
    Image.fromarray(arr1, mode="L").save(img_dir / "img1.png")

    mask_a = np.zeros(shape, dtype=bool)
    mask_a[4:12, 10:20] = True
    mask_c = np.zeros(shape, dtype=bool)
    mask_c[18:26, 30:44] = True

    rows = []
    for img_id, mapping in [
        ("img0", {}),
        ("img1", {"defect_a": rle_encode(mask_a), "defect_c": rle_encode(mask_c)}),
    ]:
        for cls_name in CLASSES:
            rows.append(
                {
                    "ID": f"{img_id}_{cls_name}",
                    "image_id": img_id,
                    "defect_type": cls_name,
                    "mask_rle": mapping.get(cls_name, " "),
                }
            )
    train_df = pd.DataFrame(rows)

    ann = summarize_annotations(train_df)
    assert ann["unique_train_images"] == 2
    assert ann["clean_images"] == 1
    assert ann["clean_images_pct"] == 50.0
    assert ann["multi_defect_images"] == 1
    assert ann["total_positive_masks"] == 2
    assert ann["class_co_occurrence"]["defect_a"]["defect_c"] == 1

    geom = compute_mask_geometry_stats(train_df, image_shape=shape)
    assert geom["pixel_overlap_between_classes"] == 0
    assert geom["component_area_percentiles_px"]["defect_a"]["p50"] == float(mask_a.sum())
    assert geom["component_area_percentiles_px"]["defect_c"]["p50"] == float(mask_c.sum())

    intens = compute_intensity_and_edge_stats(train_df, img_dir=img_dir, image_shape=shape)
    assert intens["strips_with_near_black_edges"] == 1
    assert intens["defect_pixel_mean_u8"] < intens["clean_pixel_mean_u8"]

    # End-to-end runner generating fresh v2 summary, folds, and cv_manifest from raw inputs
    # Add two more distinct strips so each stratification class has 2 members for n_splits=2
    arr2 = np.full(shape, 100, dtype=np.uint8)
    arr2[:16, :] = 180
    Image.fromarray(arr2, mode="L").save(img_dir / "img2.png")
    arr3 = np.full(shape, 90, dtype=np.uint8)
    arr3[4:12, 10:20] = 40
    arr3[18:26, 30:44] = 200
    Image.fromarray(arr3, mode="L").save(img_dir / "img3.png")

    extra_rows = []
    for img_id, mapping in [
        ("img2", {}),
        ("img3", {"defect_a": rle_encode(mask_a), "defect_c": rle_encode(mask_c)}),
    ]:
        for cls_name in CLASSES:
            extra_rows.append(
                {
                    "ID": f"{img_id}_{cls_name}",
                    "image_id": img_id,
                    "defect_type": cls_name,
                    "mask_rle": mapping.get(cls_name, " "),
                }
            )
    train_csv = tmp_path / "train.csv"
    pd.concat([train_df, pd.DataFrame(extra_rows)], ignore_index=True).to_csv(train_csv, index=False)
    out_summary = tmp_path / "v2" / "eda_summary.json"
    out_folds = tmp_path / "v2" / "folds.csv"
    out_manifest = tmp_path / "v2" / "cv_manifest.json"

    full = run_eda_and_split_audit(
        train_csv,
        folds_csv=None,
        img_dir=img_dir,
        image_shape=shape,
        n_splits=2,
        out_summary_json=out_summary,
        out_folds_csv=out_folds,
        out_cv_manifest_json=out_manifest,
    )
    assert full["fold_audit"]["is_leak_free"] is True
    assert "intensity_and_edges" in full
    assert len(full["intensity_and_edges"]["defect_intensity_hist"]) == 16
    assert out_summary.exists() and out_folds.exists() and out_manifest.exists()
    manifest = json.loads(out_manifest.read_text(encoding="utf-8"))
    assert manifest["split_method"] == "StratifiedGroupKFold"
    assert manifest["is_leak_free"] is True


def test_archived_v1_folds_group099_has_zero_leakage() -> None:
    folds_df = pd.read_csv("archive/v1/configs/folds_group099.csv")
    report = audit_fold_split(folds_df, expected_n_splits=5)
    assert report["unique_images"] == 11393
    assert report["num_groups"] == 10801
    assert report["duplicate_image_ids"] == 0
    assert report["leaking_groups"] == 0
    assert report["is_leak_free"] is True
    assert report["fold_counts"] == {
        "0": 2279,
        "1": 2275,
        "2": 2280,
        "3": 2285,
        "4": 2274,
    }

    # Verify audit flags leaking groups
    bad_folds = pd.DataFrame(
        {"image_id": ["a", "b", "c"], "group": [0, 0, 1], "fold_balanced": [0, 1, 1]}
    )
    bad_report = audit_fold_split(bad_folds, expected_n_splits=2)
    assert bad_report["leaking_groups"] == 1
    assert bad_report["is_leak_free"] is False


def test_thin_eda_notebook_structure() -> None:
    nb_path = Path("notebooks/01_eda_and_split_audit.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    joined = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "surfaceguard.analysis" in joined
    assert "/kaggle/" not in joined
    assert "folds_group099" not in joined
    assert "artifacts/v2/eda_summary.json" in joined
    assert "configs/v2/folds.csv" in joined
    assert "configs/v2/cv_manifest.json" in joined
