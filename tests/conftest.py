"""Shared fast CPU fixtures for SurfaceGuard offline test suite."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from surfaceguard.constants import H, W
from surfaceguard.models import UNet


@pytest.fixture
def synthetic_strip_u8() -> np.ndarray:
    """Create a deterministic 128x800 grayscale strip with synthetic scratch & pit features."""
    rng = np.random.default_rng(7)
    strip = np.clip(115.0 + rng.normal(0.0, 5.0, size=(H, W)), 0.0, 255.0).astype(np.uint8)
    strip[46:50, 120:360] = 65
    strip[70:84, 520:590] = 80
    return strip


@pytest.fixture
def tiny_unet() -> UNet:
    """Lightweight UNet for fast CPU unit and API smoke tests."""
    torch.manual_seed(42)
    return UNet(in_ch=1, out_ch=4, base=8).eval()
