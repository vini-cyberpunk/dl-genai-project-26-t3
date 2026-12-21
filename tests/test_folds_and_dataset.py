"""Tests for group-aware coil deduplication and SurfaceDataset loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from surfaceguard.constants import CLASSES, H, W
from surfaceguard.data.dataset import SurfaceDataset, build_rle_lookup
from surfaceguard.data.folds import build_group_aware_folds, group_similar_embeddings
from surfaceguard.data.rle import rle_encode


def test_group_similar_embeddings_clusters_near_duplicates() -> None:
    rng = np.random.default_rng(12)
    base = rng.normal(size=(6, 64)).astype(np.float32)
    # Pair (0, 1) are near-identical coil crops
    base[1] = base[0] + 1e-3 * rng.normal(size=64).astype(np.float32)
    n_groups, gids = group_similar_embeddings(base, sim_thresh=0.99)
    assert gids[0] == gids[1]
    assert n_groups < 6


def test_build_group_aware_folds_zero_leakage(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    # Build 12 spatially distinct strips so 16x100 embeddings are orthogonal unless paired
    y_grid, x_grid = np.mgrid[0:H, 0:W].astype(np.float32)
    distinct_patterns: list[np.ndarray] = []
    for k in range(10):
        freq_x = (k + 1) * 2.0 * np.pi / W
        freq_y = ((k % 4) + 1) * 2.0 * np.pi / H
        phase = k * 0.7
        wave = 127.0 + 90.0 * np.sin(freq_x * x_grid + phase) * np.cos(freq_y * y_grid)
        distinct_patterns.append(np.clip(wave, 0, 255).astype(np.uint8))

    # Strip 0 & 1 share pattern 0; strip 2 & 3 share pattern 1 (near-duplicate coil crops)
    strip_arrays = [
        distinct_patterns[0],
        np.clip(distinct_patterns[0].astype(np.int16) + rng.integers(-2, 3, size=(H, W)), 0, 255).astype(np.uint8),
        distinct_patterns[1],
        np.clip(distinct_patterns[1].astype(np.int16) + rng.integers(-2, 3, size=(H, W)), 0, 255).astype(np.uint8),
        *distinct_patterns[2:],
    ]

    records = []
    mask_demo = np.zeros((H, W), dtype=bool)
    mask_demo[20:40, 50:120] = True
    rle_demo = rle_encode(mask_demo)

    for i, arr in enumerate(strip_arrays):
        img_id = f"strip_{i:02d}"
        Image.fromarray(arr, mode="L").save(img_dir / f"{img_id}.png")

        # Keep 6 positives on defect_c and 6 all-clean so every class count >= n_splits=5
        has_c = i in {0, 1, 4, 6, 8, 10}
        for cls in CLASSES:
            rle = rle_demo if (has_c and cls == "defect_c") else " "
            records.append(
                {
                    "ID": f"{img_id}_{cls}",
                    "image_id": img_id,
                    "defect_type": cls,
                    "mask_rle": rle,
                }
            )

    train_df = pd.DataFrame(records)
    folds_df = build_group_aware_folds(train_df, img_dir=img_dir, n_splits=5, sim_thresh=0.99)
    assert len(folds_df) == 12
    assert set(folds_df.columns) == {"image_id", "group", "fold_balanced"}
    assert folds_df["group"].nunique() == 10

    # Every similarity group must stay in a single fold (no cross-fold leakage)
    for _, grp_rows in folds_df.groupby("group"):
        assert grp_rows["fold_balanced"].nunique() == 1

    # Duplicate pairs share group and fold
    by_id = folds_df.set_index("image_id")
    assert by_id.loc["strip_00", "group"] == by_id.loc["strip_01", "group"]
    assert by_id.loc["strip_00", "fold_balanced"] == by_id.loc["strip_01", "fold_balanced"]
    assert by_id.loc["strip_02", "group"] == by_id.loc["strip_03", "group"]
    assert by_id.loc["strip_02", "fold_balanced"] == by_id.loc["strip_03", "fold_balanced"]


def test_surface_dataset_loading_and_augmentation(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    img = np.full((H, W), 128, dtype=np.uint8)
    Image.fromarray(img, mode="L").save(img_dir / "sample_1.png")

    mask = np.zeros((H, W), dtype=bool)
    mask[30:50, 200:300] = True
    df = pd.DataFrame(
        [
            {"image_id": "sample_1", "defect_type": cls, "mask_rle": rle_encode(mask) if cls == "defect_a" else " "}
            for cls in CLASSES
        ]
    )
    rle_map = build_rle_lookup(df)

    ds_clean = SurfaceDataset(["sample_1"], rle_map, img_dir=img_dir, augment=False)
    x, y = ds_clean[0]
    assert x.shape == (1, H, W)
    assert y.shape == (4, H, W)
    assert x.dtype.is_floating_point
    assert int(y[0].sum()) == int(mask.sum())
    assert int(y[1:].sum()) == 0

    ds_aug = SurfaceDataset(["sample_1"], rle_map, img_dir=img_dir, augment=True, seed=99)
    xa, ya = ds_aug[0]
    assert xa.shape == (1, H, W)
    assert ya.shape == (4, H, W)
    assert float(xa.min()) >= 0.0 and float(xa.max()) <= 1.0
    assert int(ya[0].sum()) == int(mask.sum())
