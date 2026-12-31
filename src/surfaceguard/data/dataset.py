"""PyTorch Dataset and DataLoader builders for SurfaceGuard steel strips."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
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


def seed_worker(worker_id: int) -> None:
    """Re-seed each DataLoader worker's SurfaceDataset RNG after fork/spawn."""
    del worker_id
    info = torch.utils.data.get_worker_info()
    if info is None:
        return
    worker_seed = int(torch.initial_seed() % (2**32))
    dataset = info.dataset
    if hasattr(dataset, "_rng"):
        dataset._rng = np.random.default_rng(worker_seed)
    np.random.seed(worker_seed)


def apply_unsharp_or_blur(
    img: np.ndarray,
    rng: np.random.Generator,
    mode: str | None = None,
) -> np.ndarray:
    """Apply mild unsharp-mask sharpening (65%) or Gaussian blur (35%) to a float32 [0, 1] strip."""
    choice = mode
    if choice is None:
        choice = "sharpen" if float(rng.random()) < 0.65 else "blur"
    if choice == "sharpen":
        sigma = float(rng.uniform(0.6, 1.4))
        amount = float(rng.uniform(0.30, 1.05))
        blurred = np.asarray(cv2.GaussianBlur(img, (0, 0), sigmaX=sigma), dtype=np.float32)
        return np.asarray(np.clip(img + amount * (img - blurred), 0.0, 1.0), dtype=np.float32)
    sigma = float(rng.uniform(0.4, 1.0))
    blurred = np.asarray(cv2.GaussianBlur(img, (0, 0), sigmaX=sigma), dtype=np.float32)
    return np.asarray(np.clip(blurred, 0.0, 1.0), dtype=np.float32)


def apply_jpeg_compression(
    img: np.ndarray,
    rng: np.random.Generator,
    quality_range: tuple[int, int] = (70, 98),
) -> np.ndarray:
    """Simulate JPEG re-compression artifacts on a float32 [0, 1] grayscale strip."""
    q_lo, q_hi = quality_range
    quality = int(rng.integers(q_lo, q_hi + 1))
    arr_u8 = np.clip(np.rint(img * 255.0), 0.0, 255.0).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", arr_u8, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return img
    decoded = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if decoded is None:
        return img
    return np.asarray(np.asarray(decoded, dtype=np.float32) / 255.0, dtype=np.float32)


def _band_has_foreground(fg_mask: np.ndarray, side: str, band: int) -> bool:
    h, w = fg_mask.shape
    if side == "top":
        return bool(fg_mask[:band, :].any())
    if side == "bottom":
        return bool(fg_mask[h - band :, :].any())
    if side == "left":
        return bool(fg_mask[:, :band].any())
    return bool(fg_mask[:, w - band :].any())


def _darken_band(out: np.ndarray, side: str, band: int, factor: float) -> None:
    h, w = out.shape
    if side == "top":
        out[:band, :] *= factor
    elif side == "bottom":
        out[h - band :, :] *= factor
    elif side == "left":
        out[:, :band] *= factor
    else:
        out[:, w - band :] *= factor


def apply_dark_border_jitter(
    img: np.ndarray,
    rng: np.random.Generator,
    max_frac: float = 0.06,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Darken mild random bands (0 to max_frac) along edges containing no defect mask pixels."""
    fg_mask: np.ndarray | None = None
    if mask is not None:
        if mask.ndim == 3:
            fg_mask = mask.any(axis=0)
        elif mask.ndim == 2:
            fg_mask = mask > 0
        else:
            raise ValueError(f"Expected 2D or 3D mask, got shape {mask.shape}")

    out = img.copy()
    h, w = out.shape
    applied = False
    for side in ("top", "bottom", "left", "right"):
        if float(rng.random()) >= 0.5:
            continue
        frac = float(rng.uniform(0.0, max_frac))
        dim = h if side in {"top", "bottom"} else w
        band = int(round(dim * frac))
        if band <= 0:
            continue
        if fg_mask is not None and _band_has_foreground(fg_mask, side, band):
            continue
        factor = float(rng.uniform(0.0, 0.25))
        _darken_band(out, side, band, factor)
        applied = True

    if not applied:
        # Pick randomly among sides whose outer max_frac band is completely defect-free.
        eligible: list[tuple[str, int]] = []
        for side in ("top", "bottom", "left", "right"):
            dim = h if side in {"top", "bottom"} else w
            max_band = max(1, int(round(dim * max_frac)))
            if fg_mask is None or not _band_has_foreground(fg_mask, side, max_band):
                eligible.append((side, max_band))
        if not eligible:
            return np.asarray(np.clip(img.copy(), 0.0, 1.0), dtype=np.float32)
        pick_idx = int(rng.integers(0, len(eligible)))
        side, max_band = eligible[pick_idx]
        min_band = min(max_band, max(1, int(round((h if side in {"top", "bottom"} else w) * 0.01))))
        band = int(rng.integers(min_band, max_band + 1))
        factor = float(rng.uniform(0.0, 0.25))
        _darken_band(out, side, band, factor)

    return np.asarray(np.clip(out, 0.0, 1.0), dtype=np.float32)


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

        # Domain-shift image-only augmentations grounded in train-vs-test shift audit.
        if float(self._rng.random()) < 0.5:
            img = apply_unsharp_or_blur(img, self._rng)
        if float(self._rng.random()) < 0.35:
            img = apply_jpeg_compression(img, self._rng, quality_range=(70, 98))
        if float(self._rng.random()) < 0.40:
            img = apply_dark_border_jitter(img, self._rng, max_frac=0.06, mask=mask)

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
