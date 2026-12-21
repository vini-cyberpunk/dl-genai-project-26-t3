"""4-level from-scratch U-Net baseline architecture."""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from surfaceguard.constants import NUM_CLASSES
from surfaceguard.models.blocks import DoubleConv


def _cat_skip(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    if up.shape[2:] != skip.shape[2:]:
        up = F.interpolate(up, size=skip.shape[2:], mode="bilinear", align_corners=False)
    return torch.cat([up, skip], dim=1)


class UNet(nn.Module):
    """4-level U-Net trained from scratch (7.76M params at base=32)."""

    def __init__(
        self,
        in_ch: int = 1,
        out_ch: int = NUM_CLASSES,
        base: int = 32,
    ) -> None:
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.head = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(_cat_skip(self.up4(b), e4))
        d3 = self.dec3(_cat_skip(self.up3(d4), e3))
        d2 = self.dec2(_cat_skip(self.up2(d3), e2))
        d1 = self.dec1(_cat_skip(self.up1(d2), e1))
        return cast(torch.Tensor, self.head(d1))
