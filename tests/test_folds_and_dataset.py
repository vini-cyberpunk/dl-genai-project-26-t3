"""Tests for group-aware coil deduplication and SurfaceDataset loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from surfaceguard.constants import CLASSES, H, W
from surfaceguard.data.dataset import (
    SurfaceDataset,
    apply_dark_border_jitter,
    apply_jpeg_compression,
    apply_unsharp_or_blur,
    build_rle_lookup,
    seed_worker,
)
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


def test_domain_shift_augmentations_preserve_shape_dtype_and_masks(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    y_grid, x_grid = np.mgrid[0:H, 0:W].astype(np.float32)
    base = 0.5 + 0.25 * np.sin(2.0 * np.pi * x_grid / 20.0) * np.cos(2.0 * np.pi * y_grid / 16.0)
    base = np.clip(base + rng.normal(0.0, 0.05, size=(H, W)), 0.0, 1.0).astype(np.float32)

    sharp = apply_unsharp_or_blur(base, np.random.default_rng(1), mode="sharpen")
    blur = apply_unsharp_or_blur(base, np.random.default_rng(1), mode="blur")
    for arr in (sharp, blur):
        assert arr.shape == (H, W) and arr.dtype == np.float32
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0
    grad_base = float(np.abs(np.diff(base, axis=1)).mean())
    assert float(np.abs(np.diff(sharp, axis=1)).mean()) > grad_base
    assert float(np.abs(np.diff(blur, axis=1)).mean()) < grad_base

    jpeg = apply_jpeg_compression(base, np.random.default_rng(2), quality_range=(70, 98))
    assert jpeg.shape == (H, W) and jpeg.dtype == np.float32
    assert float(jpeg.min()) >= 0.0 and float(jpeg.max()) <= 1.0
    assert not np.allclose(jpeg, base)

    bordered = apply_dark_border_jitter(np.full((H, W), 0.8, dtype=np.float32), np.random.default_rng(3), max_frac=0.06)
    assert bordered.shape == (H, W) and bordered.dtype == np.float32
    assert float(bordered.min()) < 0.3
    # Center interior must remain completely untouched by <=6% border darkening
    assert np.allclose(bordered[12 : H - 12, 60 : W - 60], 0.8)

    # Verify repeated SurfaceDataset(augment=True) draws keep mask area exact and tensors valid
    img_dir = tmp_path / "imgs_shift"
    img_dir.mkdir()
    Image.fromarray(np.clip(base * 255.0, 0, 255).astype(np.uint8), mode="L").save(img_dir / "s0.png")
    mask = np.zeros((H, W), dtype=bool)
    mask[32:56, 200:320] = True
    df = pd.DataFrame(
        [
            {"image_id": "s0", "defect_type": cls, "mask_rle": rle_encode(mask) if cls == "defect_c" else " "}
            for cls in CLASSES
        ]
    )
    ds = SurfaceDataset(["s0"], build_rle_lookup(df), img_dir=img_dir, augment=True, seed=11)
    for _ in range(12):
        xa, ya = ds[0]
        assert xa.shape == (1, H, W) and xa.dtype == torch.float32
        assert ya.shape == (4, H, W)
        assert float(xa.min()) >= 0.0 and float(xa.max()) <= 1.0
        assert int(ya[2].sum()) == int(mask.sum())
        assert int(ya[[0, 1, 3]].sum()) == 0


def test_seed_worker_produces_distinct_rng_sequences(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    class _DummyDataset:
        def __init__(self) -> None:
            self._rng = np.random.default_rng(42)

    ds_a = _DummyDataset()
    ds_b = _DummyDataset()

    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: types.SimpleNamespace(dataset=ds_a))
    monkeypatch.setattr(torch, "initial_seed", lambda: 1001)
    seed_worker(0)
    seq_a = ds_a._rng.random(5)

    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: types.SimpleNamespace(dataset=ds_b))
    monkeypatch.setattr(torch, "initial_seed", lambda: 1002)
    seed_worker(1)
    seq_b = ds_b._rng.random(5)

    assert not np.allclose(seq_a, seq_b)


def test_apply_dark_border_jitter_respects_defect_mask() -> None:
    img = np.full((H, W), 0.8, dtype=np.float32)

    # All 4 outer edges contain defect pixels -> image must remain completely unchanged.
    all_edges_mask = np.zeros((4, H, W), dtype=np.float32)
    all_edges_mask[0, 1, 20] = 1.0  # top
    all_edges_mask[1, H - 2, 20] = 1.0  # bottom
    all_edges_mask[2, H // 2, 2] = 1.0  # left
    all_edges_mask[3, H // 2, W - 3] = 1.0  # right
    unchanged = apply_dark_border_jitter(img, np.random.default_rng(10), max_frac=0.06, mask=all_edges_mask)
    assert np.array_equal(unchanged, img)

    # Only top/bottom/right contain defects -> left clean edge may darken, defect edges stay untouched.
    three_edges_mask = np.zeros((H, W), dtype=np.float32)
    three_edges_mask[1, 20] = 1.0  # top
    three_edges_mask[H - 2, 20] = 1.0  # bottom
    three_edges_mask[H // 2, W - 3] = 1.0  # right
    left_only = apply_dark_border_jitter(img, np.random.default_rng(11), max_frac=0.06, mask=three_edges_mask)
    max_tb = max(1, int(round(H * 0.06)))
    max_lr = max(1, int(round(W * 0.06)))
    assert np.allclose(left_only[:max_tb, max_lr:], 0.8)
    assert np.allclose(left_only[H - max_tb :, max_lr:], 0.8)
    assert np.allclose(left_only[:, W - max_lr :], 0.8)
    assert float(left_only[:, :max_lr].min()) < 0.3
