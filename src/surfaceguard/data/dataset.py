"""PyTorch Dataset and DataLoader builders for SurfaceGuard steel strips."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from surfaceguard.constants import CLASSES, IMAGE_SHAPE, NUM_CLASSES
from surfaceguard.data.rle import rle_decode

IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp")


def find_image_path(img_dir: str | Path, image_id: str) -> Path:
    """Locate an image file in a directory by exact filename or common image extensions."""
    base_dir = Path(img_dir)
    raw = str(image_id)
    direct = base_dir / raw
    if direct.exists():
        return direct
    for ext in IMAGE_EXTENSIONS:
        candidate = base_dir / f"{raw}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Image '{image_id}' not found in {base_dir}")


def build_rle_lookup(df: pd.DataFrame) -> dict[tuple[str, str], str]:
    """Build a fast (image_id, defect_type) -> RLE lookup dictionary from a CSV DataFrame."""
    lookup: dict[tuple[str, str], str] = {}
    for row in df.itertuples(index=False):
        rle_raw = getattr(row, "mask_rle", "")
        rle_str = "" if pd.isna(rle_raw) else str(rle_raw)
        lookup[(str(row.image_id), str(row.defect_type))] = rle_str
    return lookup


class SurfaceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Loads 1-channel grayscale steel strips and 4-channel binary defect masks."""

    def __init__(
        self,
        image_ids: Sequence[str],
        rle_map: Mapping[tuple[str, str], str] | None,
        img_dir: str | Path,
        image_shape: tuple[int, int] = IMAGE_SHAPE,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self.image_ids = [str(x) for x in image_ids]
        self.rle_map = rle_map or {}
        self.img_dir = Path(img_dir)
        self.image_shape = image_shape
        self.augment = augment
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.image_ids)

    def _apply_augmentations(
        self,
        img: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if float(self._rng.random()) < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            mask = np.ascontiguousarray(mask[:, :, ::-1])
        if float(self._rng.random()) < 0.5:
            img = np.ascontiguousarray(img[::-1, :])
            mask = np.ascontiguousarray(mask[:, ::-1, :])
        if float(self._rng.random()) < 0.5:
            shift = int(self._rng.integers(0, self.image_shape[1]))
            img = np.roll(img, shift=shift, axis=1)
            mask = np.roll(mask, shift=shift, axis=2)

        alpha = float(self._rng.uniform(0.85, 1.15))
        beta = float(self._rng.uniform(-0.08, 0.08))
        noise = self._rng.normal(0.0, 0.015, size=img.shape).astype(np.float32)
        img = np.clip(img * alpha + beta + noise, 0.0, 1.0).astype(np.float32)
        return np.ascontiguousarray(img), np.ascontiguousarray(mask)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_id = self.image_ids[idx]
        img_path = find_image_path(self.img_dir, img_id)
        height, width = self.image_shape
        with Image.open(img_path) as im:
            gray = im.convert("L")
            if gray.size != (width, height):
                gray = gray.resize((width, height), Image.Resampling.BILINEAR)
            img = np.asarray(gray, dtype=np.float32) / 255.0

        mask = np.zeros((NUM_CLASSES, height, width), dtype=np.float32)
        for cls_idx, cls_name in enumerate(CLASSES):
            rle = self.rle_map.get((img_id, cls_name), "")
            if rle.strip():
                mask[cls_idx] = rle_decode(rle, self.image_shape).astype(np.float32)

        if self.augment:
            img, mask = self._apply_augmentations(img, mask)

        return torch.from_numpy(img).unsqueeze(0), torch.from_numpy(mask)


def create_dataloader(
    dataset: SurfaceDataset,
    batch_size: int = 8,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Create a PyTorch DataLoader with consistent defaults."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
