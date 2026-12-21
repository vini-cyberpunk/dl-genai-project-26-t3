"""StripSCSEHyperUNet and StripSCSEHyperPlusUNet architectures for e31-family checkpoints."""

from __future__ import annotations

from typing import Any, cast

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from surfaceguard.constants import NUM_CLASSES
from surfaceguard.models.blocks import SCSEModule


class _HyperConvPair(nn.Module):
    """Double 3x3 Conv-BatchNorm-ReLU submodule exposing `.net` to match saved checkpoints."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.net(x))


class StripContextBlock(nn.Module):
    """Bottleneck context block with 1x1, 3x3, horizontal/vertical strip pooling, and scSE."""

    def __init__(self, in_ch: int, out_ch: int = 512) -> None:
        super().__init__()
        if out_ch % 4 != 0:
            raise ValueError(f"out_ch must be divisible by 4, got {out_ch}")
        mid = out_ch // 4
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.b_h = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=(3, 1), padding=(1, 0), bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.b_v = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(mid * 4, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            SCSEModule(out_ch, reduction=16),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2:]
        f1 = self.b1(x)
        f2 = self.b2(x)
        f_h = F.interpolate(
            self.b_h(F.adaptive_avg_pool2d(x, (h, 1))),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        f_v = F.interpolate(
            self.b_v(F.adaptive_avg_pool2d(x, (1, w))),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        return cast(torch.Tensor, self.project(torch.cat([f1, f2, f_h, f_v], dim=1)))


class HyperDecoderBlockSCSE(nn.Module):
    """2x bilinear upsampling decoder block using `conv.net` and scSE attention."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = _HyperConvPair(in_ch + skip_ch, out_ch)
        self.scse = SCSEModule(out_ch, reduction=16)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        if skip is not None:
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return cast(torch.Tensor, self.scse(self.conv(x)))


class StripSCSEHyperUNet(nn.Module):
    """Strip-context U-Net with scSE hypercolumn fusion and auxiliary decoder heads."""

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

        self.context = StripContextBlock(chs[4], out_ch=512)
        self.blocks = nn.ModuleList(
            [
                HyperDecoderBlockSCSE(512, chs[3], 256),
                HyperDecoderBlockSCSE(256, chs[2], 128),
                HyperDecoderBlockSCSE(128, chs[1], 64),
                HyperDecoderBlockSCSE(64, chs[0], 32),
            ]
        )
        self.final = HyperDecoderBlockSCSE(32, 0, 32)
        self.fuse = nn.Sequential(
            nn.Conv2d(32 + 32 + 64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            SCSEModule(64, reduction=16),
            nn.Conv2d(64, num_classes, kernel_size=1),
        )
        self.aux2 = nn.Conv2d(32, num_classes, kernel_size=1)
        self.aux4 = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return base logits, concatenated 128-ch hypercolumn features, and stride-8 features."""
        f0, f1, f2, f3, f4 = self.encoder(x)
        ctx = self.context(f4)
        d16 = self.blocks[0](ctx, f3)
        d8 = self.blocks[1](d16, f2)
        d4 = self.blocks[2](d8, f1)
        d2 = self.blocks[3](d4, f0)
        d1 = self.final(d2)

        target_hw = x.shape[2:]
        if d1.shape[2:] != target_hw:
            d1 = F.interpolate(d1, size=target_hw, mode="bilinear", align_corners=False)
        d2_up = F.interpolate(d2, size=target_hw, mode="bilinear", align_corners=False)
        d4_up = F.interpolate(d4, size=target_hw, mode="bilinear", align_corners=False)
        hyper = torch.cat([d1, d2_up, d4_up], dim=1)
        logits = cast(torch.Tensor, self.fuse(hyper))
        return logits, hyper, cast(torch.Tensor, d8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _, _ = self.forward_features(x)
        return logits


class StripSCSEHyperPlusUNet(nn.Module):
    """Wraps StripSCSEHyperUNet with a stride-8 projection and zero-init dilated refiner."""

    def __init__(
        self,
        base: StripSCSEHyperUNet | None = None,
        backbone_name: str = "seresnext50_32x4d",
        pretrained: bool = False,
        in_chans: int = 1,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.base = (
            base
            if base is not None
            else StripSCSEHyperUNet(
                backbone_name=backbone_name,
                pretrained=pretrained,
                in_chans=in_chans,
                num_classes=num_classes,
            )
        )
        self.proj8 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.ref_b1 = nn.Sequential(
            nn.Conv2d(160, 32, kernel_size=3, padding=1, dilation=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.ref_b2 = nn.Sequential(
            nn.Conv2d(160, 32, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.ref_b4 = nn.Sequential(
            nn.Conv2d(160, 32, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.ref_fuse = nn.Sequential(
            nn.Conv2d(96, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            SCSEModule(64, reduction=16),
        )
        self.ref_head = nn.Conv2d(64, num_classes, kernel_size=1)
        nn.init.zeros_(self.ref_head.weight)
        if self.ref_head.bias is not None:
            nn.init.zeros_(self.ref_head.bias)

    def forward_with_base(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pre-refiner base logits and refined output logits."""
        base_logits, hyper, d8 = self.base.forward_features(x)
        d8_up = F.interpolate(d8, size=x.shape[2:], mode="bilinear", align_corners=False)
        ref_in = torch.cat([hyper, self.proj8(d8_up)], dim=1)
        r_cat = torch.cat([self.ref_b1(ref_in), self.ref_b2(ref_in), self.ref_b4(ref_in)], dim=1)
        refined = cast(torch.Tensor, base_logits + self.ref_head(self.ref_fuse(r_cat)))
        return base_logits, refined

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, refined = self.forward_with_base(x)
        return refined
