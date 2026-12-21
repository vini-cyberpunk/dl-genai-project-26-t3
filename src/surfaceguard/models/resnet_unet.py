"""Pretrained timm encoder with 4-stage transposed-convolution U-Net decoder."""

from __future__ import annotations

from typing import Any, cast

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from surfaceguard.constants import NUM_CLASSES
from surfaceguard.models.blocks import DoubleConv


def _align_cat(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
    if up.shape[2:] != skip.shape[2:]:
        up = F.interpolate(up, size=skip.shape[2:], mode="bilinear", align_corners=False)
    return torch.cat([up, skip], dim=1)


class ResNetUNet(nn.Module):
    """Pretrained timm encoder (resnet34 / resnet50 / seresnext50_32x4d) with U-Net decoder."""

    def __init__(
        self,
        backbone_name: str = "resnet34",
        pretrained: bool = False,
        in_chans: int = 1,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        encoder: Any = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            in_chans=in_chans,
        )
        self.encoder = encoder
        chs = [int(c) for c in encoder.feature_info.channels()]
        if len(chs) < 5:
            raise ValueError(f"Expected 5 encoder stages for {backbone_name}, got {len(chs)}")

        self.up4 = nn.ConvTranspose2d(chs[4], 256, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(256 + chs[3], 256)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(128 + chs[2], 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(64 + chs[1], 64)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(32 + chs[0], 32)
        self.final_up = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.head = nn.Sequential(DoubleConv(16, 16), nn.Conv2d(16, num_classes, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f0, f1, f2, f3, f4 = self.encoder(x)
        d4 = self.dec4(_align_cat(self.up4(f4), f3))
        d3 = self.dec3(_align_cat(self.up3(d4), f2))
        d2 = self.dec2(_align_cat(self.up2(d3), f1))
        d1 = self.dec1(_align_cat(self.up1(d2), f0))
        out = cast(torch.Tensor, self.head(self.final_up(d1)))
        if out.shape[2:] != x.shape[2:]:
            out = F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)
        return out
