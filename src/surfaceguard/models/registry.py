"""Model factory registry and parameter inspection utilities."""

from __future__ import annotations

from typing import Literal

import torch.nn as nn

from surfaceguard.constants import NUM_CLASSES
from surfaceguard.models.edge_unet import EdgeContrastPlusUNet
from surfaceguard.models.resnet_unet import ResNetUNet
from surfaceguard.models.strip_hyper_unet import StripSCSEHyperPlusUNet, StripSCSEHyperUNet
from surfaceguard.models.strip_unet import StripSCSEPlusUNet
from surfaceguard.models.unet import UNet
from surfaceguard.models.unified_boundary_net import UnifiedStripBoundaryNet

_ARCH_ALIASES: dict[str, str] = {
    "unet": "unet",
    "scratch_unet": "unet",
    "resnetunet": "resnet_unet",
    "resnet_unet": "resnet_unet",
    "stripscsehyperunet": "strip_scse_hyper_unet",
    "strip_scse_hyper_unet": "strip_scse_hyper_unet",
    "stripscsehyperplusunet": "strip_scse_hyper_plus_unet",
    "strip_scse_hyper_plus_unet": "strip_scse_hyper_plus_unet",
    "stripscseplusunet": "strip_scse_plus_unet",
    "strip_scse_plus_unet": "strip_scse_plus_unet",
    "edgecontrastplusunet": "edge_contrast_plus_unet",
    "edge_contrast_plus_unet": "edge_contrast_plus_unet",
    "unifiedstripboundarynet": "unified_strip_boundary_net",
    "unified_strip_boundary_net": "unified_strip_boundary_net",
}

CANONICAL_ARCHITECTURES: tuple[str, ...] = (
    "unet",
    "resnet_unet",
    "strip_scse_hyper_unet",
    "strip_scse_hyper_plus_unet",
    "strip_scse_plus_unet",
    "edge_contrast_plus_unet",
    "unified_strip_boundary_net",
)


def normalize_arch_name(arch: str) -> str:
    """Resolve user-provided architecture names and class aliases to canonical keys."""
    key = arch.strip().lower().replace("-", "_")
    if key in _ARCH_ALIASES:
        return _ARCH_ALIASES[key]
    compact = key.replace("_", "")
    if compact in _ARCH_ALIASES:
        return _ARCH_ALIASES[compact]
    raise ValueError(
        f"Unknown architecture '{arch}'. Supported: {', '.join(CANONICAL_ARCHITECTURES)}"
    )


def list_models() -> list[str]:
    """Return canonical architecture names registered in SurfaceGuard."""
    return list(CANONICAL_ARCHITECTURES)


def build_model(
    arch: str,
    backbone: str = "seresnext50_32x4d",
    pretrained: bool = False,
    in_chans: int = 1,
    num_classes: int = NUM_CLASSES,
    base_channels: int = 32,
    decoder_channels: tuple[int, int, int, int] = (256, 128, 64, 32),
    drop_path_rate: float = 0.0,
    grad_checkpointing: bool = False,
    use_highres_stem: bool = False,
    use_multiscale_presence: bool = False,
    use_input_norm: bool = False,
    vit_layer_mode: Literal["last4", "spaced"] = "last4",
    head_mode: Literal["sigmoid4", "softmax5"] = "sigmoid4",
) -> nn.Module:
    """Instantiate a SurfaceGuard segmentation model from canonical name or class alias."""
    canonical = normalize_arch_name(arch)
    if canonical == "unet":
        return UNet(in_ch=in_chans, out_ch=num_classes, base=base_channels)
    if canonical == "resnet_unet":
        return ResNetUNet(
            backbone_name=backbone,
            pretrained=pretrained,
            in_chans=in_chans,
            num_classes=num_classes,
        )
    if canonical == "strip_scse_hyper_unet":
        return StripSCSEHyperUNet(
            backbone_name=backbone,
            pretrained=pretrained,
            in_chans=in_chans,
            num_classes=num_classes,
        )
    if canonical == "strip_scse_hyper_plus_unet":
        return StripSCSEHyperPlusUNet(
            backbone_name=backbone,
            pretrained=pretrained,
            in_chans=in_chans,
            num_classes=num_classes,
        )
    if canonical == "strip_scse_plus_unet":
        return StripSCSEPlusUNet(
            backbone_name=backbone,
            pretrained=pretrained,
            in_chans=in_chans,
            num_classes=num_classes,
        )
    if canonical == "unified_strip_boundary_net":
        return UnifiedStripBoundaryNet(
            backbone_name=backbone,
            pretrained=pretrained,
            in_chans=in_chans,
            num_classes=num_classes,
            decoder_channels=decoder_channels,
            drop_path_rate=drop_path_rate,
            grad_checkpointing=grad_checkpointing,
            use_highres_stem=use_highres_stem,
            use_multiscale_presence=use_multiscale_presence,
            use_input_norm=use_input_norm,
            vit_layer_mode=vit_layer_mode,
            head_mode=head_mode,
        )
    return EdgeContrastPlusUNet(
        backbone_name=backbone,
        pretrained=pretrained,
        in_chans=in_chans,
        num_classes=num_classes,
    )


def count_parameters(model: nn.Module) -> int:
    """Count total parameters in a PyTorch module."""
    return sum(int(p.numel()) for p in model.parameters())


def count_parameters_millions(model: nn.Module) -> float:
    """Return parameter count in millions rounded to 2 decimal places."""
    return round(count_parameters(model) / 1e6, 2)
