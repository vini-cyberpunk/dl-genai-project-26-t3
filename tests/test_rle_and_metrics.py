"""Tests for vectorized RLE codecs, submission verification, and competition metric invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from surfaceguard.constants import CLASSES, H, W
from surfaceguard.data.rle import (
    rle_decode,
    rle_encode,
    validate_rle_string,
    verify_submission_dataframe,
)
from surfaceguard.training.metrics import compute_metric


def test_rle_roundtrip_and_empty_encoding() -> None:
    empty = np.zeros((H, W), dtype=bool)
    assert rle_encode(empty) == " "
    assert np.array_equal(rle_decode(" ", (H, W)), empty)
    assert np.array_equal(rle_decode("", (H, W)), empty)
    assert np.array_equal(rle_decode(None, (H, W)), empty)

    mask = np.zeros((H, W), dtype=bool)
    mask[10:25, 100:220] = True
    mask[95:115, 700:785] = True
    mask[0, 0] = True
    mask[H - 1, W - 1] = True

    rle = rle_encode(mask)
    validate_rle_string(rle, (H, W))
    decoded = rle_decode(rle, (H, W))
    assert np.array_equal(mask, decoded)


def test_rle_validation_rejects_invalid_tokens() -> None:
    with pytest.raises(ValueError):
        validate_rle_string("1 5 10", (H, W))
    with pytest.raises(ValueError):
        validate_rle_string("0 5", (H, W))
    with pytest.raises(ValueError):
        validate_rle_string(f"{H * W} 5", (H, W))
    with pytest.raises(ValueError):
        validate_rle_string("10 5 12 3", (H, W))


def test_competition_metric_invariants() -> None:
    gt = np.zeros((10, 4, H, W), dtype=bool)
    gt[:3, 2, 20:50, 100:250] = True
    gt[3:5, 3, 40:80, 300:450] = True

    all_empty = np.zeros_like(gt)
    one_px = np.zeros_like(gt)
    one_px[:, :, 0, 0] = True

    m_empty = compute_metric(all_empty, gt)
    m_1px = compute_metric(one_px, gt)
    m_oracle = compute_metric(gt, gt)

    assert np.isclose(m_empty["score"], 0.3000, atol=1e-6)
    assert np.isclose(m_empty["fg_dice"], 0.0, atol=1e-6)
    assert np.isclose(m_empty["empty_spec"], 1.0, atol=1e-6)

    assert np.isclose(m_1px["score"], 0.0000, atol=1e-6)
    assert np.isclose(m_1px["empty_spec"], 0.0, atol=1e-6)

    assert np.isclose(m_oracle["score"], 1.0000, atol=1e-6)
    assert np.isclose(m_oracle["fg_dice"], 1.0, atol=1e-6)
    assert np.isclose(m_oracle["empty_spec"], 1.0, atol=1e-6)
    assert np.isclose(m_oracle["class_dice"]["defect_c"], 1.0, atol=1e-6)
    assert np.isclose(m_oracle["class_dice"]["defect_d"], 1.0, atol=1e-6)


def test_verify_submission_dataframe() -> None:
    mask = np.zeros((H, W), dtype=bool)
    mask[10:20, 10:30] = True
    rle = rle_encode(mask)
    rows = []
    for img_idx in range(2):
        img_id = f"img_{img_idx}"
        for cls in CLASSES:
            rows.append(
                {
                    "ID": f"{img_id}_{cls}",
                    "image_id": img_id,
                    "defect_type": cls,
                    "mask_rle": rle if (img_idx == 0 and cls == "defect_a") else " ",
                }
            )
    df = pd.DataFrame(rows)
    report = verify_submission_dataframe(df, expected_rows=8)
    assert report["rows"] == 8
    assert report["non_empty_masks"] == 1
    assert report["rle_valid"] is True
