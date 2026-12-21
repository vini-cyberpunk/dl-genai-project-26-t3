"""EdgeContrastPlusUNet: Local-contrast and Sobel edge residual refiner over StripSCSEPlusUNet."""

from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from surfaceguard.constants import NUM_CLASSES
from surfaceguard.models.blocks import SCSEModule
from surfaceguard.models.strip_unet import StripSCSEPlusUNet


class EdgeContrastPlusUNet(nn.Module):
    """Wraps StripSCSEPlusUNet with a zero-init local-contrast and Sobel edge residual head."""

    sobel_x: torch.Tensor
    sobel_y: torch.Tensor

    def __init__(
        self,
        base_plus: StripSCSEPlusUNet | None = None,
        backbone_name: str = "seresnext50_32x4d",
        pretrained: bool = False,
        in_chans: int = 1,
        num_classes: int = NUM_CLASSES,
    ) -> None:
        super().__init__()
        self.base = (
            base_plus
            if base_plus is not None
            else StripSCSEPlusUNet(
                backbone_name=backbone_name,
                pretrained=pretrained,
                in_chans=in_chans,
                num_classes=num_classes,
            )
        )
        edge_in_ch = num_classes + 6 * in_chans
        self.edge_ref = nn.Sequential(
            nn.Conv2d(edge_in_ch, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            SCSEModule(32, reduction=8),
            nn.Conv2d(32, num_classes, 1),
        )
        final_conv = self.edge_ref[-1]
        assert isinstance(final_conv, nn.Conv2d)
        nn.init.zeros_(final_conv.weight)
        if final_conv.bias is not None:
            nn.init.zeros_(final_conv.bias)

        sx = torch.tensor([[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]).unsqueeze(0) / 8.0
        sy = torch.tensor([[[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]]).unsqueeze(0) / 8.0
        self.register_buffer("sobel_x", sx)
        self.register_buffer("sobel_y", sy)

    def _edge_features(self, x: torch.Tensor) -> torch.Tensor:
        m31 = F.avg_pool2d(x, kernel_size=31, stride=1, padding=15)
        dev = x - m31
        std = torch.sqrt(torch.clamp(F.avg_pool2d(x * x, 31, 1, 15) - m31 * m31, min=1e-6))
        gx = F.conv2d(x, self.sobel_x.to(dtype=x.dtype), padding=1)
        gy = F.conv2d(x, self.sobel_y.to(dtype=x.dtype), padding=1)
        gmag = torch.sqrt(gx * gx + gy * gy + 1e-6)
        return torch.cat([x, dev, std, gx.abs(), gy.abs(), gmag], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_plus = self.base(x)
        ef = self._edge_features(x)
        return cast(torch.Tensor, out_plus + self.edge_ref(torch.cat([out_plus, ef], dim=1)))
