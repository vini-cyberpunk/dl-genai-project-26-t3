"""Vectorized 1-based column-major (Fortran-order) RLE codecs and submission validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from surfaceguard.constants import CLASSES, IMAGE_SHAPE


def rle_encode(mask: np.ndarray) -> str:
    """Encode a 2D binary mask into 1-based column-major RLE (returns ' ' if empty)."""
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask for RLE encoding, got shape {mask.shape}")
    pixels = np.asarray(mask, dtype=bool).T.flatten().astype(np.uint8)
    if not pixels.any():
        return " "
    padded = np.concatenate([np.array([0], dtype=np.uint8), pixels, np.array([0], dtype=np.uint8)])
    runs = np.where(padded[1:] != padded[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(int(x)) for x in runs)


def rle_decode(rle: str | float | None, shape: tuple[int, int] = IMAGE_SHAPE) -> np.ndarray:
    """Decode a 1-based column-major RLE string into a boolean (H, W) mask."""
    height, width = shape
    if not isinstance(rle, str) or not rle.strip():
        return np.zeros((height, width), dtype=bool)
    nums = np.fromstring(rle.strip(), sep=" ", dtype=np.int64)
    if nums.size == 0:
        return np.zeros((height, width), dtype=bool)
    if nums.size % 2 != 0:
        raise ValueError(f"RLE token count must be even, got {nums.size}")
    starts = nums[0::2] - 1
    lengths = nums[1::2]
    max_pixels = height * width
    if np.any(starts < 0) or np.any(lengths <= 0) or np.any(starts + lengths > max_pixels):
        raise ValueError(f"RLE runs out of bounds for shape {shape}")
    flat = np.zeros(max_pixels, dtype=np.uint8)
    for start, length in zip(starts, lengths, strict=True):
        flat[start : start + length] = 1
    return flat.reshape((width, height)).T.astype(bool)


def validate_rle_string(rle: str, shape: tuple[int, int] = IMAGE_SHAPE) -> None:
    """Validate strict Kaggle 1-based sorted non-overlapping RLE invariants."""
    if not isinstance(rle, str):
        raise ValueError(f"Expected string RLE, got {type(rle).__name__}")
    stripped = rle.strip()
    if not stripped:
        return
    nums = np.fromstring(stripped, sep=" ", dtype=np.int64)
    if nums.size == 0 or nums.size % 2 != 0:
        raise ValueError(f"Invalid RLE token count: {nums.size}")
    starts = nums[0::2]
    lengths = nums[1::2]
    if np.any(starts < 1) or np.any(lengths < 1):
        raise ValueError("RLE indices and run lengths must be >= 1")
    ends = starts + lengths - 1
    max_pix = shape[0] * shape[1]
    if int(ends[-1]) > max_pix:
        raise ValueError(f"RLE run end {int(ends[-1])} exceeds {max_pix} pixels")
    if len(starts) > 1 and not np.all(starts[1:] > ends[:-1]):
        raise ValueError("Unsorted or overlapping RLE runs detected")


def verify_submission_dataframe(
    df: pd.DataFrame,
    expected_rows: int | None = None,
    shape: tuple[int, int] = IMAGE_SHAPE,
) -> dict[str, Any]:
    """Validate submission DataFrame structure, class ordering, and RLE integrity."""
    required_cols = ["ID", "image_id", "defect_type", "mask_rle"]
    if list(df.columns) != required_cols:
        raise ValueError(f"Expected columns {required_cols}, got {list(df.columns)}")
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(df)}")
    if len(df) % len(CLASSES) != 0:
        raise ValueError(f"Row count {len(df)} must be divisible by {len(CLASSES)}")
    if df["mask_rle"].isna().any():
        raise ValueError("NaN values found in mask_rle")
    if df.duplicated(subset=["image_id", "defect_type"]).any():
        raise ValueError("Duplicate (image_id, defect_type) rows found")

    cls_pattern = df["defect_type"].to_numpy().reshape(-1, len(CLASSES))
    if not np.all(cls_pattern == np.array(CLASSES)[None, :]):
        raise ValueError("Class ordering mismatch; expected defect_a..defect_d per image")

    per_class: dict[str, int] = {}
    for cls in CLASSES:
        per_class[cls] = int(
            (df[df["defect_type"] == cls]["mask_rle"].astype(str).str.strip() != "").sum()
        )

    for raw_rle in df["mask_rle"].astype(str):
        validate_rle_string(raw_rle, shape=shape)

    return {
        "rows": len(df),
        "non_empty_masks": sum(per_class.values()),
        "per_class": per_class,
        "rle_valid": True,
    }
