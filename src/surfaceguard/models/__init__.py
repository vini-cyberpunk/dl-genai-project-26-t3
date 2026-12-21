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
from surfaceguard.models.unified_boundary_net import (
    BaseEncoderAdapter,
    HierarchicalTimmAdapter,
    SegformerEncoderAdapter,
    UnifiedStripBoundaryNet,
    ViTPatch16FPNAdapter,
    ViTPatchFPNAdapter,
    build_encoder_adapter,
    compute_boundary_targets,
)

__all__ = [
    "AnisotropicStripPooling",
    "BaseEncoderAdapter",
    "CANONICAL_ARCHITECTURES",
    "DecoderBlockSCSE",
    "DoubleConv",
    "EdgeContrastPlusUNet",
    "HierarchicalTimmAdapter",
    "HyperDecoderBlockSCSE",
    "ResNetUNet",
    "SCSEModule",
    "SegformerEncoderAdapter",
    "StripContextBlock",
    "StripSCSEHyperPlusUNet",
    "StripSCSEHyperUNet",
    "StripSCSEPlusUNet",
    "UNet",
    "UnifiedStripBoundaryNet",
    "ViTPatch16FPNAdapter",
    "ViTPatchFPNAdapter",
    "build_encoder_adapter",
    "build_model",
    "compute_boundary_targets",
    "count_parameters",
    "count_parameters_millions",
    "list_models",
    "normalize_arch_name",
]
