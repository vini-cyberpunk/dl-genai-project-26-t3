"""PyTorch model definitions and factory registry for SurfaceGuard AI."""

from surfaceguard.models.blocks import (
    AnisotropicStripPooling,
    DecoderBlockSCSE,
    DoubleConv,
    SCSEModule,
)
from surfaceguard.models.edge_unet import EdgeContrastPlusUNet
from surfaceguard.models.registry import (
    CANONICAL_ARCHITECTURES,
    build_model,
    count_parameters,
    count_parameters_millions,
    list_models,
    normalize_arch_name,
)
from surfaceguard.models.resnet_unet import ResNetUNet
from surfaceguard.models.strip_hyper_unet import (
    HyperDecoderBlockSCSE,
    StripContextBlock,
    StripSCSEHyperPlusUNet,
    StripSCSEHyperUNet,
)
from surfaceguard.models.strip_unet import StripSCSEPlusUNet
from surfaceguard.models.unet import UNet

__all__ = [
    "AnisotropicStripPooling",
    "CANONICAL_ARCHITECTURES",
    "DecoderBlockSCSE",
    "DoubleConv",
    "EdgeContrastPlusUNet",
    "HyperDecoderBlockSCSE",
    "ResNetUNet",
    "SCSEModule",
    "StripContextBlock",
    "StripSCSEHyperPlusUNet",
    "StripSCSEHyperUNet",
    "StripSCSEPlusUNet",
    "UNet",
    "build_model",
    "count_parameters",
    "count_parameters_millions",
    "list_models",
    "normalize_arch_name",
]
