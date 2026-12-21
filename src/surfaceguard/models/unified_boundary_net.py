"""UnifiedStripBoundaryNet: pluggable hierarchical/ViT encoder with GroupNorm-scSE decoder and boundary/presence heads."""

from __future__ import annotations

import importlib
from typing import Any, Literal, cast, overload

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from surfaceguard.constants import NUM_CLASSES
from surfaceguard.models.blocks import SCSEModule


def _pick_gn_groups(channels: int, max_groups: int = 32) -> int:
    if channels <= 1:
        return 1
    upper = min(max_groups, channels // 2)
    for g in range(upper, 0, -1):
        if channels % g == 0:
            return g
    return 1


def _make_gn(channels: int, max_groups: int = 32) -> nn.GroupNorm:
    return nn.GroupNorm(_pick_gn_groups(channels, max_groups=max_groups), channels)


def compute_boundary_targets(masks: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """Compute morphological gradient boundary targets: dilate(mask) - erode(mask)."""
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be an odd integer >= 3, got {kernel_size}")
    pad = kernel_size // 2
    m = masks.float()
    dilated = F.max_pool2d(m, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = -F.max_pool2d(-m, kernel_size=kernel_size, stride=1, padding=pad)
    return (dilated - eroded).clamp(0.0, 1.0)


class ConvGNAct(nn.Module):
    """Convolution + GroupNorm + activation (SiLU or GELU), safe for small per-GPU batch sizes."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int = 1,
        padding: int | tuple[int, int] = 1,
        dilation: int = 1,
        act: Literal["silu", "gelu"] = "silu",
    ) -> None:
        super().__init__()
        activation: nn.Module = nn.GELU() if act == "gelu" else nn.SiLU(inplace=True)
        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            _make_gn(out_ch),
            activation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.block(x))


class StripPoolingGN(nn.Module):
    """Bottleneck anisotropic strip pooling using GroupNorm and scSE attention."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        mid = max(out_ch // 4, 16)
        self.b1 = ConvGNAct(in_ch, mid, kernel_size=1, padding=0)
        self.b2 = ConvGNAct(in_ch, mid, kernel_size=3, padding=1)
        self.b_h = ConvGNAct(in_ch, mid, kernel_size=(3, 1), padding=(1, 0))
        self.b_v = ConvGNAct(in_ch, mid, kernel_size=(1, 3), padding=(0, 1))
        self.b_g = nn.Sequential(
            nn.Conv2d(in_ch, mid, kernel_size=1, padding=0, bias=False),
            nn.GroupNorm(1, mid),
            nn.SiLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            ConvGNAct(mid * 5, out_ch, kernel_size=1, padding=0),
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
        f_g = F.interpolate(
            self.b_g(F.adaptive_avg_pool2d(x, (1, 1))),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        return cast(torch.Tensor, self.fuse(torch.cat([f1, f2, f_h, f_v, f_g], dim=1)))


class DecoderBlockGNSCSE(nn.Module):
    """Bilinear upsampling decoder block with GroupNorm convolutions and scSE attention."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            ConvGNAct(in_ch + skip_ch, out_ch, kernel_size=3, padding=1),
            ConvGNAct(out_ch, out_ch, kernel_size=3, padding=1),
        )
        self.scse = SCSEModule(out_ch, reduction=16)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        if skip is not None:
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return cast(torch.Tensor, self.scse(self.conv(x)))


class BaseEncoderAdapter(nn.Module):
    """Common interface exposing 4 hierarchical feature maps (s4, s8, s16, s32)."""

    out_channels: tuple[int, int, int, int]

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        """Toggle gradient checkpointing on the underlying backbone when supported."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class HierarchicalTimmAdapter(BaseEncoderAdapter):
    """Adapter for 4- or 5-stage hierarchical ConvNets and Transformers via timm."""

    def __init__(
        self,
        backbone_name: str,
        pretrained: bool = False,
        in_chans: int = 1,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        kwargs: dict[str, Any] = {
            "pretrained": pretrained,
            "features_only": True,
            "in_chans": in_chans,
        }
        if drop_path_rate > 0.0:
            kwargs["drop_path_rate"] = drop_path_rate
        try:
            backbone: Any = timm.create_model(backbone_name, **kwargs)
        except TypeError:
            kwargs.pop("drop_path_rate", None)
            backbone = timm.create_model(backbone_name, **kwargs)

        self.backbone = backbone
        all_chs = [int(c) for c in backbone.feature_info.channels()]
        if len(all_chs) < 4:
            raise ValueError(
                f"Expected at least 4 feature stages for '{backbone_name}', got {len(all_chs)}"
            )
        last4 = all_chs[-4:]
        self.out_channels = (last4[0], last4[1], last4[2], last4[3])

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        if hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(enable)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = list(self.backbone(x))
        s4, s8, s16, s32 = feats[-4], feats[-3], feats[-2], feats[-1]
        return (
            cast(torch.Tensor, s4),
            cast(torch.Tensor, s8),
            cast(torch.Tensor, s16),
            cast(torch.Tensor, s32),
        )


class ViTPatchFPNAdapter(BaseEncoderAdapter):
    """Multi-layer ViT-to-FPN pyramid adapter for patch-14 and patch-16 Vision Transformers."""

    def __init__(
        self,
        backbone_name: str,
        pretrained: bool = False,
        in_chans: int = 1,
        drop_path_rate: float = 0.0,
        out_indices: int | tuple[int, int, int, int] = 4,
        patch_size: int = 16,
        vit_layer_mode: Literal["last4", "spaced"] = "last4",
    ) -> None:
        super().__init__()
        if vit_layer_mode not in {"last4", "spaced"}:
            raise ValueError(
                f"Unsupported vit_layer_mode '{vit_layer_mode}': expected 'last4' or 'spaced'"
            )
        self.backbone_name = backbone_name
        self.patch_size = patch_size
        self.vit_layer_mode = vit_layer_mode
        kwargs: dict[str, Any] = {
            "pretrained": pretrained,
            "in_chans": in_chans,
            "num_classes": 0,
            "dynamic_img_size": True,
        }
        if drop_path_rate > 0.0:
            kwargs["drop_path_rate"] = drop_path_rate
        backbone: Any = timm.create_model(backbone_name, **kwargs)
        self.backbone = backbone

        self.out_indices: int | tuple[int, int, int, int]
        if vit_layer_mode == "spaced":
            if not hasattr(backbone, "blocks"):
                raise ValueError(
                    f"Backbone '{backbone_name}' has no 'blocks' attribute for vit_layer_mode='spaced'"
                )
            n_blocks = len(backbone.blocks)
            if n_blocks < 4:
                raise ValueError(
                    f"Expected at least 4 transformer blocks for vit_layer_mode='spaced', got {n_blocks}"
                )
            self.out_indices = (
                max(0, min(n_blocks - 1, int(round(1 * n_blocks / 4)) - 1)),
                max(0, min(n_blocks - 1, int(round(2 * n_blocks / 4)) - 1)),
                max(0, min(n_blocks - 1, int(round(3 * n_blocks / 4)) - 1)),
                max(0, min(n_blocks - 1, int(round(4 * n_blocks / 4)) - 1)),
            )
        else:
            self.out_indices = out_indices

        embed_dim = int(backbone.embed_dim)
        base = min(max(embed_dim // 2, 64), 256)
        c4, c8, c16, c32 = base, base * 2, base * 3, base * 4
        mid4 = max(embed_dim // 2, 64)

        self.fpn_s4 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, mid4, kernel_size=2, stride=2, bias=False),
            _make_gn(mid4),
            nn.GELU(),
            nn.ConvTranspose2d(mid4, c4, kernel_size=2, stride=2, bias=False),
            _make_gn(c4),
            nn.GELU(),
        )
        self.fpn_s8 = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, c8, kernel_size=2, stride=2, bias=False),
            _make_gn(c8),
            nn.GELU(),
        )
        self.fpn_s16 = ConvGNAct(embed_dim, c16, kernel_size=1, padding=0, act="gelu")
        self.fpn_s32 = ConvGNAct(embed_dim, c32, kernel_size=3, stride=2, padding=1, act="gelu")
        self.out_channels = (c4, c8, c16, c32)

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        if hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(enable)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ps = self.patch_size
        if x.shape[2] % ps != 0 or x.shape[3] % ps != 0:
            raise ValueError(
                f"Patch-{ps} ViT adapter requires input H and W divisible by {ps}, got {tuple(x.shape[2:])}"
            )
        feats = list(
            self.backbone.forward_intermediates(
                x,
                indices=self.out_indices,
                intermediates_only=True,
            )
        )
        if len(feats) != 4:
            raise ValueError(f"Expected 4 intermediate ViT layers, got {len(feats)}")
        s4 = self.fpn_s4(feats[0])
        s8 = self.fpn_s8(feats[1])
        s16 = self.fpn_s16(feats[2])
        s32 = self.fpn_s32(feats[3])
        return (
            cast(torch.Tensor, s4),
            cast(torch.Tensor, s8),
            cast(torch.Tensor, s16),
            cast(torch.Tensor, s32),
        )


class ViTPatch16FPNAdapter(ViTPatchFPNAdapter):
    """Backwards-compatible alias for patch-16 ViT-to-FPN adapter."""

    def __init__(
        self,
        backbone_name: str,
        pretrained: bool = False,
        in_chans: int = 1,
        drop_path_rate: float = 0.0,
        out_indices: int | tuple[int, int, int, int] = 4,
    ) -> None:
        super().__init__(
            backbone_name=backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            drop_path_rate=drop_path_rate,
            out_indices=out_indices,
            patch_size=16,
        )


class SegformerEncoderAdapter(BaseEncoderAdapter):
    """Optional Hugging Face transformers adapter for SegFormer MiT backbones (e.g. nvidia/mit-b5)."""

    def __init__(
        self,
        backbone_name: str = "nvidia/mit-b5",
        pretrained: bool = False,
        in_chans: int = 1,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        try:
            transformers_mod = importlib.import_module("transformers")
        except ImportError as exc:
            raise ImportError(
                f"Backbone '{backbone_name}' requires the optional 'transformers' package. "
                "Install it with `pip install transformers` or use a timm backbone."
            ) from exc

        segformer_cfg_cls: Any = transformers_mod.SegformerConfig
        segformer_model_cls: Any = transformers_mod.SegformerModel

        if pretrained:
            model: Any = segformer_model_cls.from_pretrained(
                backbone_name, output_hidden_states=True
            )
            if in_chans != int(model.config.num_channels):
                self._adapt_first_conv(model, in_chans=in_chans)
        else:
            cfg = segformer_cfg_cls(
                num_channels=in_chans,
                num_encoder_blocks=4,
                depths=[3, 6, 40, 3],
                sr_ratios=[8, 4, 2, 1],
                hidden_sizes=[64, 128, 320, 512],
                patch_sizes=[7, 3, 3, 3],
                strides=[4, 2, 2, 2],
                num_attention_heads=[1, 2, 5, 8],
                mlp_ratios=[4, 4, 4, 4],
                drop_path_rate=drop_path_rate,
                output_hidden_states=True,
            )
            model = segformer_model_cls(cfg)

        self.backbone = model
        hidden = [int(c) for c in model.config.hidden_sizes]
        self.out_channels = (hidden[0], hidden[1], hidden[2], hidden[3])

    @staticmethod
    def _adapt_first_conv(model: Any, in_chans: int) -> None:
        old_conv: nn.Conv2d = model.encoder.patch_embeddings[0].proj
        new_conv = nn.Conv2d(
            in_chans,
            old_conv.out_channels,
            kernel_size=cast(tuple[int, int], old_conv.kernel_size),
            stride=cast(tuple[int, int], old_conv.stride),
            padding=cast(tuple[int, int], old_conv.padding),
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            if in_chans == 1:
                new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
            else:
                repeats = (in_chans + old_conv.in_channels - 1) // old_conv.in_channels
                scaled = old_conv.weight.repeat(1, repeats, 1, 1)[:, :in_chans]
                new_conv.weight.copy_(scaled * (old_conv.in_channels / float(in_chans)))
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        model.encoder.patch_embeddings[0].proj = new_conv
        model.config.num_channels = in_chans

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        if enable and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()
        elif not enable and hasattr(self.backbone, "gradient_checkpointing_disable"):
            self.backbone.gradient_checkpointing_disable()

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.backbone(pixel_values=x, output_hidden_states=True)
        hidden = list(out.hidden_states)[-4:]
        return (
            cast(torch.Tensor, hidden[0]),
            cast(torch.Tensor, hidden[1]),
            cast(torch.Tensor, hidden[2]),
            cast(torch.Tensor, hidden[3]),
        )


def build_encoder_adapter(
    backbone_name: str,
    pretrained: bool = False,
    in_chans: int = 1,
    drop_path_rate: float = 0.0,
    grad_checkpointing: bool = False,
    vit_layer_mode: Literal["last4", "spaced"] = "last4",
) -> BaseEncoderAdapter:
    """Select and construct the appropriate encoder adapter for a backbone identifier."""
    lower = backbone_name.strip().lower()
    adapter: BaseEncoderAdapter
    if lower.startswith("nvidia/mit-") or lower.startswith("segformer"):
        adapter = SegformerEncoderAdapter(
            backbone_name=backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            drop_path_rate=drop_path_rate,
        )
    elif ("vit_" in lower and "patch16" in lower) or (
        ("eva02_" in lower or "vit_" in lower) and "patch14" in lower
    ):
        patch_size = 14 if "patch14" in lower else 16
        adapter = ViTPatchFPNAdapter(
            backbone_name=backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            drop_path_rate=drop_path_rate,
            patch_size=patch_size,
            vit_layer_mode=vit_layer_mode,
        )
    else:
        adapter = HierarchicalTimmAdapter(
            backbone_name=backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            drop_path_rate=drop_path_rate,
        )

    if grad_checkpointing:
        adapter.set_grad_checkpointing(True)
    return adapter


class UnifiedStripBoundaryNet(nn.Module):
    """Unified segmentation model with GroupNorm-scSE decoder, boundary head, and presence head."""

    input_mean: torch.Tensor
    input_std: torch.Tensor

    def __init__(
        self,
        backbone_name: str = "convnextv2_large.fcmae_ft_in22k_in1k_384",
        pretrained: bool = False,
        in_chans: int = 1,
        num_classes: int = NUM_CLASSES,
        decoder_channels: tuple[int, int, int, int] = (256, 128, 64, 32),
        drop_path_rate: float = 0.0,
        grad_checkpointing: bool = False,
        use_highres_stem: bool = False,
        use_multiscale_presence: bool = False,
        use_input_norm: bool = False,
        vit_layer_mode: Literal["last4", "spaced"] = "last4",
        head_mode: Literal["sigmoid4", "softmax5"] = "sigmoid4",
    ) -> None:
        super().__init__()
        if head_mode not in {"sigmoid4", "softmax5"}:
            raise ValueError(
                f"Unsupported head_mode '{head_mode}': expected 'sigmoid4' or 'softmax5'"
            )
        if vit_layer_mode not in {"last4", "spaced"}:
            raise ValueError(
                f"Unsupported vit_layer_mode '{vit_layer_mode}': expected 'last4' or 'spaced'"
            )
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.use_highres_stem = use_highres_stem
        self.use_multiscale_presence = use_multiscale_presence
        self.use_input_norm = use_input_norm
        self.vit_layer_mode = vit_layer_mode
        self.head_mode = head_mode
        self.seg_out_channels = num_classes + 1 if head_mode == "softmax5" else num_classes

        if self.use_input_norm:
            self.register_buffer("input_mean", torch.tensor(0.449, dtype=torch.float32))
            self.register_buffer("input_std", torch.tensor(0.226, dtype=torch.float32))

        self.encoder = build_encoder_adapter(
            backbone_name=backbone_name,
            pretrained=pretrained,
            in_chans=in_chans,
            drop_path_rate=drop_path_rate,
            grad_checkpointing=grad_checkpointing,
            vit_layer_mode=vit_layer_mode,
        )
        c4, c8, c16, c32 = self.encoder.out_channels
        d0, d1, d2, d3 = decoder_channels

        self.strip = StripPoolingGN(c32, d0)
        self.dec16 = DecoderBlockGNSCSE(d0, c16, d0)
        self.dec8 = DecoderBlockGNSCSE(d0, c8, d1)
        self.dec4 = DecoderBlockGNSCSE(d1, c4, d2)

        if self.use_highres_stem:
            self.stem_s1 = ConvGNAct(in_chans, 16, kernel_size=3, stride=1, padding=1)
            self.stem_s2 = ConvGNAct(16, 32, kernel_size=3, stride=2, padding=1)
            self.up2 = nn.Sequential(
                nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False),
                ConvGNAct(d2, d3, kernel_size=3, padding=1),
            )
            self.up1 = nn.Sequential(
                ConvGNAct(d3 + 32, d3, kernel_size=3, padding=1),
                nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False),
                ConvGNAct(d3, d3, kernel_size=3, padding=1),
            )
            hyper_in = d3 + d2 + d1 + 16
        else:
            self.final_up = nn.Sequential(
                nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False),
                ConvGNAct(d2, d3, kernel_size=3, padding=1),
                nn.Upsample(scale_factor=2.0, mode="bilinear", align_corners=False),
                ConvGNAct(d3, d3, kernel_size=3, padding=1),
            )
            hyper_in = d3 + d2 + d1

        hyper_ch = d2
        bnd_ch = max(d3, 16)
        self.hyper_proj = ConvGNAct(hyper_in, hyper_ch, kernel_size=3, padding=1)

        self.boundary_feat = nn.Sequential(
            ConvGNAct(hyper_ch, bnd_ch, kernel_size=3, padding=1),
            ConvGNAct(bnd_ch, bnd_ch, kernel_size=3, padding=1),
        )
        self.boundary_head = nn.Conv2d(bnd_ch, num_classes, kernel_size=1)

        self.seg_head = nn.Sequential(
            ConvGNAct(hyper_ch + bnd_ch + num_classes, hyper_ch, kernel_size=3, padding=1),
            SCSEModule(hyper_ch, reduction=16),
            nn.Conv2d(hyper_ch, self.seg_out_channels, kernel_size=1),
        )

        pres_in = d0 * 2 + d2 if self.use_multiscale_presence else d0 * 2
        pres_mid = max(d0 // 2, 32)
        self.presence_head = nn.Sequential(
            nn.LayerNorm(pres_in),
            nn.Dropout(p=0.1),
            nn.Linear(pres_in, pres_mid),
            nn.SiLU(inplace=True),
            nn.Linear(pres_mid, num_classes),
        )

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        """Enable or disable gradient checkpointing on the encoder."""
        self.encoder.set_grad_checkpointing(enable)

    @overload
    def forward(self, x: torch.Tensor, return_aux: Literal[False] = False) -> torch.Tensor: ...

    @overload
    def forward(
        self, x: torch.Tensor, return_aux: Literal[True]
    ) -> dict[str, torch.Tensor]: ...

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        if self.use_input_norm:
            mean = self.input_mean.to(device=x.device, dtype=x.dtype)
            std = self.input_std.to(device=x.device, dtype=x.dtype)
            x_in = (x - mean) / std
        else:
            x_in = x

        s4, s8, s16, s32 = self.encoder(x_in)
        bottleneck = self.strip(s32)

        f16 = self.dec16(bottleneck, s16)
        f8 = self.dec8(f16, s8)
        f4 = self.dec4(f8, s4)

        target_hw = x_in.shape[2:]
        if self.use_highres_stem:
            stem1 = self.stem_s1(x_in)
            stem2 = self.stem_s2(stem1)
            u2 = cast(torch.Tensor, self.up2(f4))
            if u2.shape[2:] != stem2.shape[2:]:
                u2 = F.interpolate(u2, size=stem2.shape[2:], mode="bilinear", align_corners=False)
            u0 = cast(torch.Tensor, self.up1(torch.cat([u2, stem2], dim=1)))
        else:
            stem1 = None
            u0 = cast(torch.Tensor, self.final_up(f4))

        if u0.shape[2:] != target_hw:
            u0 = F.interpolate(u0, size=target_hw, mode="bilinear", align_corners=False)
        f4_up = F.interpolate(f4, size=target_hw, mode="bilinear", align_corners=False)
        f8_up = F.interpolate(f8, size=target_hw, mode="bilinear", align_corners=False)

        hyper_parts = [u0, f4_up, f8_up]
        if stem1 is not None:
            if stem1.shape[2:] != target_hw:
                stem1 = F.interpolate(stem1, size=target_hw, mode="bilinear", align_corners=False)
            hyper_parts.append(stem1)
        hyper = self.hyper_proj(torch.cat(hyper_parts, dim=1))
        bnd_feat = cast(torch.Tensor, self.boundary_feat(hyper))
        boundary_logits = cast(torch.Tensor, self.boundary_head(bnd_feat))

        seg_in = torch.cat([hyper, bnd_feat, torch.sigmoid(boundary_logits)], dim=1)
        seg_logits = cast(torch.Tensor, self.seg_head(seg_in))

        if not return_aux:
            return seg_logits

        p_avg = F.adaptive_avg_pool2d(bottleneck, 1).flatten(1)
        p_max = F.adaptive_max_pool2d(bottleneck, 1).flatten(1)
        pres_parts = [p_avg, p_max]
        if self.use_multiscale_presence:
            pres_parts.append(F.adaptive_max_pool2d(f4, 1).flatten(1))
        presence_logits = cast(torch.Tensor, self.presence_head(torch.cat(pres_parts, dim=1)))
        return {
            "seg_logits": seg_logits,
            "boundary_logits": boundary_logits,
            "presence_logits": presence_logits,
        }

    def forward_with_aux(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return segmentation, morphological boundary, and image presence logits."""
        return self.forward(x, return_aux=True)
