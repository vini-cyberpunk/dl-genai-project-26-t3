"""Connected-component and morphological binary mask operators."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=64)
def get_rect_kernel(dh: int, dw: int) -> np.ndarray:
    """Return a cached OpenCV rectangular structuring element of size (dh, dw)."""
    return np.asarray(cv2.getStructuringElement(cv2.MORPH_RECT, (dw, dh)), dtype=np.uint8)


def morph_close(mask_bool: np.ndarray, kernel_hw: tuple[int, int] | None) -> np.ndarray:
    """Apply morphological closing if a kernel shape is specified and the mask is non-empty."""
    if kernel_hw is None or not mask_bool.any():
        return mask_bool
    kernel = get_rect_kernel(int(kernel_hw[0]), int(kernel_hw[1]))
    closed = cv2.morphologyEx(mask_bool.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return closed.astype(bool)


def filter_small_components(mask_bool: np.ndarray, min_area: int) -> np.ndarray:
    """Drop 8-connected components strictly smaller than min_area pixels."""
    if min_area <= 1 or not mask_bool.any():
        return np.asarray(mask_bool, dtype=bool)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_bool.astype(np.uint8), connectivity=8
    )
    if num_l <= 1:
        return np.asarray(mask_bool, dtype=bool)
    keep = stats[1:, cv2.CC_STAT_AREA] >= min_area
    if not np.any(keep):
        return np.zeros_like(mask_bool, dtype=bool)
    valid_ids = np.where(keep)[0] + 1
    return np.isin(labels, valid_ids)


def fill_interior_holes(mask_bool: np.ndarray, max_hole_area: int = 400) -> np.ndarray:
    """Fill 4-connected interior background holes up to max_hole_area pixels."""
    if not mask_bool.any():
        return np.asarray(mask_bool, dtype=bool)
    inv = (~mask_bool).astype(np.uint8)
    num_l, lbl, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if num_l <= 2:
        return np.asarray(mask_bool, dtype=bool)
    border_ids = (
        set(np.unique(lbl[0, :]).tolist())
        | set(np.unique(lbl[-1, :]).tolist())
        | set(np.unique(lbl[:, 0]).tolist())
        | set(np.unique(lbl[:, -1]).tolist())
    )
    hole_ids = [
        cid
        for cid in range(1, num_l)
        if cid not in border_ids and int(stats[cid, cv2.CC_STAT_AREA]) <= max_hole_area
    ]
    if not hole_ids:
        return np.asarray(mask_bool, dtype=bool)
    return np.asarray(mask_bool | np.isin(lbl, hole_ids), dtype=bool)


def add_disconnected_secondary_components(
    m_base: np.ndarray,
    m_cand: np.ndarray,
    min_sec_area: int = 50,
) -> tuple[np.ndarray, int]:
    """Add candidate 8-connected components >= min_sec_area that do not overlap m_base."""
    if not m_cand.any():
        return m_base, 0
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(
        m_cand.astype(np.uint8), connectivity=8
    )
    if num_l <= 1:
        return m_base, 0
    out = m_base.copy()
    added_px = 0
    for lbl_id in range(1, num_l):
        area_c = int(stats[lbl_id, cv2.CC_STAT_AREA])
        if area_c < min_sec_area:
            continue
        comp_mask = labels == lbl_id
        if not bool((comp_mask & m_base).any()):
            out |= comp_mask
            added_px += area_c
    return out, added_px
