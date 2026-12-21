"""Tests for modular EDA functions, locked fold split audit, and thin audit notebook."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from surfaceguard.analysis import (
    audit_fold_split,
    compute_chunked_cosine_nn,
    compute_intensity_and_edge_stats,
    compute_mask_geometry_stats,
    normalize_zero_mean_embeddings,
    run_eda_and_split_audit,
    run_train_test_shift_audit,
    summarize_annotations,
)
from surfaceguard.constants import CLASSES
from surfaceguard.data.folds import compute_strip_embeddings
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
    assert "artifacts/v2/test_shift_audit.json" in joined
    assert "run_train_test_shift_audit" in joined


def _make_synthetic_strip(
    rng: np.random.Generator,
    shape: tuple[int, int] = (32, 64),
    base_mean: float = 115.0,
    contrast: float = 1.0,
    left_border_cols: int = 0,
    blur_ksize: int = 0,
) -> np.ndarray:
    h, w = shape
    x = np.linspace(0.0, 2.0 * np.pi, w, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 2.0 * np.pi, h, dtype=np.float32)[:, None]
    phase_x = float(rng.uniform(0.0, 2.0 * np.pi))
    phase_y = float(rng.uniform(0.0, 2.0 * np.pi))
    freq_x = float(rng.uniform(1.0, 3.0))
    freq_y = float(rng.uniform(2.0, 5.0))
    pattern = 18.0 * np.sin(freq_x * x + phase_x) + 12.0 * np.cos(freq_y * y + phase_y)
    noise = rng.normal(0.0, 14.0, size=shape).astype(np.float32)
    arr = base_mean + contrast * (pattern + noise)
    if blur_ksize > 1:
        arr = cv2.GaussianBlur(arr, (blur_ksize, blur_ksize), sigmaX=1.8)
    arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    if left_border_cols > 0:
        arr[:, :left_border_cols] = 0
    return arr


def _write_strip_dir(
    target_dir: Path,
    images: list[tuple[str, np.ndarray]],
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for img_id, arr in images:
        Image.fromarray(arr, mode="L").save(target_dir / f"{img_id}.png")


def test_chunked_cosine_nn_matches_dense_and_folds_embedding(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    q = rng.normal(size=(23, 32)).astype(np.float32)
    r = rng.normal(size=(19, 32)).astype(np.float32)
    # Inject a near-exact match
    q[5] = r[11] * 2.5

    chunked = compute_chunked_cosine_nn(
        query_embeddings=q,
        ref_embeddings=r,
        thresholds=(0.50, 0.90, 0.99),
        chunk_size=6,
        exclude_self=False,
    )
    q_u = q / np.linalg.norm(q, axis=1, keepdims=True)
    r_u = r / np.linalg.norm(r, axis=1, keepdims=True)
    dense = q_u @ r_u.T
    assert chunked["thresholds"]["0.99"]["queries_with_match"] == int((dense.max(axis=1) >= 0.99).sum())
    assert chunked["thresholds"]["0.50"]["total_pairs"] == int((dense >= 0.50).sum())
    assert chunked["top_matches"][0]["query_id"] == "5"
    assert chunked["top_matches"][0]["ref_id"] == "11"

    # Self-exclusion parity
    self_chunked = compute_chunked_cosine_nn(
        query_embeddings=r,
        ref_embeddings=r,
        thresholds=(0.10, 0.50),
        chunk_size=5,
        exclude_self=True,
    )
    self_dense = r_u @ r_u.T
    np.fill_diagonal(self_dense, -np.inf)
    assert self_chunked["thresholds"]["0.10"]["total_pairs"] == int((self_dense >= 0.10).sum() // 2)
    assert np.isclose(
        self_chunked["nn_similarity_stats"]["max"],
        float(self_dense.max()),
        atol=1e-4,
    )

    # Zero-mean embedding parity with surfaceguard.data.folds.compute_strip_embeddings
    img_dir = tmp_path / "emb_imgs"
    imgs = [(f"s{i}", _make_synthetic_strip(rng, shape=(32, 64))) for i in range(4)]
    _write_strip_dir(img_dir, imgs)
    ids = [i for i, _ in imgs]
    ref_emb = compute_strip_embeddings(ids, img_dir=img_dir, thumb_size=(32, 8))
    thumbs = np.stack(
        [
            np.asarray(
                Image.open(img_dir / f"{i}.png").convert("L").resize((32, 8), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
            for i in ids
        ],
        axis=0,
    )
    got_emb = normalize_zero_mean_embeddings(thumbs)
    assert np.allclose(got_emb, ref_emb, atol=1e-6)


def test_shift_audit_in_distribution_vs_shifted_split(tmp_path: Path) -> None:
    shape = (32, 64)
    rng = np.random.default_rng(123)
    n_train = 80
    n_test = 80

    tr_imgs = [(f"tr_{i:03d}", _make_synthetic_strip(rng, shape=shape)) for i in range(n_train)]
    te_id_imgs = [(f"te_{i:03d}", _make_synthetic_strip(rng, shape=shape)) for i in range(n_test)]
    te_shift_imgs = [
        (
            f"sh_{i:03d}",
            _make_synthetic_strip(
                rng,
                shape=shape,
                base_mean=155.0,
                contrast=0.55,
                left_border_cols=14,
            ),
        )
        for i in range(n_test)
    ]

    tr_dir = tmp_path / "train"
    te_id_dir = tmp_path / "test_id"
    te_shift_dir = tmp_path / "test_shift"
    _write_strip_dir(tr_dir, tr_imgs)
    _write_strip_dir(te_id_dir, te_id_imgs)
    _write_strip_dir(te_shift_dir, te_shift_imgs)

    # Include unparseable mask_rle to confirm the audit never reads or leaks labels
    train_csv = tmp_path / "train.csv"
    pd.DataFrame(
        {
            "image_id": [img_id for img_id, _ in tr_imgs],
            "defect_type": ["defect_a"] * n_train,
            "mask_rle": ["NOT_READ_BY_SHIFT_AUDIT"] * n_train,
        }
    ).to_csv(train_csv, index=False)

    folds_csv = tmp_path / "folds.csv"
    pd.DataFrame(
        {
            "image_id": [img_id for img_id, _ in tr_imgs],
            "group": list(range(n_train)),
            "fold_balanced": [i % 4 for i in range(n_train)],
        }
    ).to_csv(folds_csv, index=False)

    out_id = tmp_path / "v2" / "id_shift_audit.json"
    id_report = run_train_test_shift_audit(
        train_img_dir=tr_dir,
        test_img_dir=te_id_dir,
        train_csv=train_csv,
        folds_csv=folds_csv,
        reference_shape=shape,
        thumb_size=(32, 8),
        chunk_size=16,
        n_splits=4,
        pca_components=12,
        seed=42,
        out_json=out_id,
    )
    assert out_id.exists()
    assert json.loads(out_id.read_text(encoding="utf-8"))["schema_version"] == "2.0"
    assert id_report["leakage_checks"]["labels_used"] is False
    assert id_report["leakage_checks"]["av_group_aware"] is True
    assert id_report["adversarial_validation"]["cv_scheme"] == "StratifiedGroupKFold"
    assert id_report["integrity_and_duplicates"]["has_integrity_issue"] is False
    assert id_report["integrity_and_duplicates"]["has_geometry_or_mode_shift"] is False
    assert id_report["adversarial_validation"]["summary_stats_image_only"]["max_oof_roc_auc"] < 0.70
    assert id_report["adversarial_validation"]["thumbnail_raw"]["max_oof_roc_auc"] < 0.70
    assert id_report["pooled_pixel_drift"]["all_pixels"]["severity"] in {"none", "low"}
    assert id_report["verdict"]["severities"]["borders_and_vignette"] in {"none", "low"}

    shift_report = run_train_test_shift_audit(
        train_img_dir=tr_dir,
        test_img_dir=te_shift_dir,
        train_csv=train_csv,
        folds_csv=folds_csv,
        reference_shape=shape,
        thumb_size=(32, 8),
        chunk_size=16,
        n_splits=4,
        pca_components=12,
        seed=42,
    )
    shift_codes = {f["code"] for f in shift_report["verdict"]["flags"]}
    assert shift_report["verdict"]["severities"]["overall"] == "high"
    assert shift_report["verdict"]["severities"]["exposure_and_intensity"] == "high"
    assert shift_report["verdict"]["severities"]["borders_and_vignette"] == "high"
    assert "ILLUMINATION_EXPOSURE_SHIFT" in shift_codes
    assert "BLACK_BORDER_OR_VIGNETTE_SHIFT" in shift_codes
    assert "ADVERSARIAL_VISUAL_SHIFT_DETECTED" in shift_codes
    assert shift_report["adversarial_validation"]["summary_stats_image_only"]["max_oof_roc_auc"] > 0.95
    assert shift_report["adversarial_validation"]["thumbnail_raw"]["max_oof_roc_auc"] > 0.95
    assert shift_report["pooled_pixel_drift"]["all_pixels"]["wasserstein_u8"] > 10.0
    assert (
        shift_report["pooled_pixel_drift"]["interior_pixels_gt_near_black"]["test_pixel_mean_u8"]
        > shift_report["pooled_pixel_drift"]["interior_pixels_gt_near_black"]["train_pixel_mean_u8"]
        + 25.0
    )


def test_shift_audit_detects_blur_duplicates_corrupt_and_geometry_anomalies(tmp_path: Path) -> None:
    shape = (32, 64)
    rng = np.random.default_rng(99)

    tr_imgs = [(f"tr_{i:03d}", _make_synthetic_strip(rng, shape=shape)) for i in range(24)]
    tr_dir = tmp_path / "train"
    te_dir = tmp_path / "test"
    _write_strip_dir(tr_dir, tr_imgs)

    te_imgs = [
        (f"te_{i:03d}", _make_synthetic_strip(rng, shape=shape, blur_ksize=5))
        for i in range(20)
    ]
    _write_strip_dir(te_dir, te_imgs)

    # Exact byte duplicate of tr_000
    (te_dir / "dup_exact.png").write_bytes((tr_dir / "tr_000.png").read_bytes())

    # Near-duplicate (brightness offset, cosine ~ 1.0 after zero-mean normalization)
    jittered = np.clip(tr_imgs[1][1].astype(np.int16) + 12, 0, 255).astype(np.uint8)
    Image.fromarray(jittered, mode="L").save(te_dir / "dup_near.png")

    # Horizontally flipped duplicate of tr_002
    hflipped = np.ascontiguousarray(tr_imgs[2][1][:, ::-1])
    Image.fromarray(hflipped, mode="L").save(te_dir / "dup_hflip.png")

    # Unseen shape and RGB mode with channel spread
    rgb = np.zeros((24, 48, 3), dtype=np.uint8)
    rgb[:, :, 0] = 180
    rgb[:, :, 1] = 90
    rgb[:, :, 2] = 40
    Image.fromarray(rgb, mode="RGB").save(te_dir / "weird_rgb.png")

    # Corrupt file
    (te_dir / "corrupt.png").write_bytes(b"not a valid png image")

    folds_csv = tmp_path / "folds.csv"
    pd.DataFrame(
        {
            "image_id": [img_id for img_id, _ in tr_imgs],
            "group": list(range(len(tr_imgs))),
            "fold_balanced": [i % 3 for i in range(len(tr_imgs))],
        }
    ).to_csv(folds_csv, index=False)

    report = run_train_test_shift_audit(
        train_img_dir=tr_dir,
        test_img_dir=te_dir,
        folds_csv=folds_csv,
        reference_shape=shape,
        thumb_size=(32, 8),
        chunk_size=8,
        n_splits=3,
        pca_components=8,
        seed=42,
        compute_flip_overlap=True,
    )
    codes = {f["code"] for f in report["verdict"]["flags"]}
    assert "CORRUPT_OR_MISSING_IMAGES" in codes
    assert "IMAGE_GEOMETRY_OR_MODE_SHIFT" in codes
    assert "EXACT_TRAIN_TEST_DUPLICATES" in codes
    assert "COIL_OVERLAP_TEST_TO_TRAIN" in codes
    assert "TEXTURE_OR_FREQUENCY_SHIFT" in codes

    integrity = report["integrity_and_duplicates"]
    assert integrity["test"]["corrupt_count"] == 1
    assert "24x48" in integrity["shapes"]["unseen_in_train"]
    assert "RGB" in integrity["modes"]["unseen_in_train"]
    assert integrity["exact_file_sha256"]["train_test_overlap"]["matched_test_images"] >= 1
    assert integrity["exact_pixel_blake2b"]["train_test_overlap"]["matched_test_images"] >= 1

    coil = report["coil_overlap"]
    assert coil["test_to_train"]["thresholds"]["0.99"]["queries_with_match"] >= 2
    assert coil["test_to_train_hflip"]["thresholds"]["0.99"]["queries_with_match"] >= 1
    assert sum(coil["matched_test_nearest_train_fold_counts"].values()) >= 2
    assert report["verdict"]["severities"]["texture_and_frequency"] == "high"
