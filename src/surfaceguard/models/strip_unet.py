"""StripSCSEPlusUNet: Anisotropic strip pooling, scSE hypercolumn decoder, and zero-init refiner."""

from __future__ import annotations

from typing import Any, cast

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from surfaceguard.constants import NUM_CLASSES
from surfaceguard.models.blocks import AnisotropicStripPooling, DecoderBlockSCSE, SCSEModule


class StripSCSEPlusUNet(nn.Module):
    """Custom U-Net with strip pooling, scSE decoders, hypercolumn head, and zero-init refiner."""

    def __init__(
        self,
        backbone_name: str = "seresnext50_32x4d",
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

        self.strip = AnisotropicStripPooling(chs[4], 256)
        self.dec4 = DecoderBlockSCSE(256, chs[3], 256)
        self.dec3 = DecoderBlockSCSE(256, chs[2], 128)
        self.dec2 = DecoderBlockSCSE(128, chs[1], 64)
        self.dec1 = DecoderBlockSCSE(64, chs[0], 32)
        self.final_up = nn.Sequential(
            nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(32 + 128 + 256, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, 1),
        )
        self.aux_d4 = nn.Conv2d(256, num_classes, 1)
        self.aux_d3 = nn.Conv2d(128, num_classes, 1)

        in_ref = in_chans + 32 + num_classes
        self.ref_b1 = nn.Sequential(
            nn.Conv2d(in_ref, 16, 3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
        )
        self.ref_b2 = nn.Sequential(
            nn.Conv2d(in_ref, 16, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
        )
        self.ref_b4 = nn.Sequential(
            nn.Conv2d(in_ref, 16, 3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
        )
        self.ref_fuse = nn.Sequential(
            nn.Conv2d(48, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            SCSEModule(32, reduction=8),
            nn.Conv2d(32, num_classes, 1),
        )
        final_conv = self.ref_fuse[-1]
        assert isinstance(final_conv, nn.Conv2d)
        nn.init.zeros_(final_conv.weight)
        if final_conv.bias is not None:
            nn.init.zeros_(final_conv.bias)

    def forward_with_base(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute both the pre-refiner hypercolumn logits and the refined output logits."""
        f0, f1, f2, f3, f4 = self.encoder(x)
        b = self.strip(f4)
        d4 = self.dec4(b, f3)
        d3 = self.dec3(d4, f2)
        d2 = self.dec2(d3, f1)
        d1 = self.dec1(d2, f0)
        u0 = self.final_up(d1)
        if u0.shape[2:] != x.shape[2:]:
            u0 = F.interpolate(u0, size=x.shape[2:], mode="bilinear", align_corners=False)
        h_d3 = F.interpolate(d3, size=x.shape[2:], mode="bilinear", align_corners=False)
        h_d4 = F.interpolate(d4, size=x.shape[2:], mode="bilinear", align_corners=False)
        out_base = self.head(torch.cat([u0, h_d3, h_d4], dim=1))
        r_in = torch.cat([x, u0, out_base], dim=1)
        r_cat = torch.cat([self.ref_b1(r_in), self.ref_b2(r_in), self.ref_b4(r_in)], dim=1)
        refined = cast(torch.Tensor, out_base + self.ref_fuse(r_cat))
        return cast(torch.Tensor, out_base), refined

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, refined = self.forward_with_base(x)
        return refined
