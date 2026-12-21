"""Tests for model registry, forward output shapes, and zero-init residual refiner identity."""

from __future__ import annotations

import pytest
import torch

from surfaceguard.models import (
    EdgeContrastPlusUNet,
    ResNetUNet,
    StripSCSEHyperPlusUNet,
    StripSCSEHyperUNet,
    StripSCSEPlusUNet,
    UNet,
    build_model,
    count_parameters,
    list_models,
)


def test_model_registry_lists_and_rejects_unknown() -> None:
    models = list_models()
    assert set(models) == {
        "unet",
        "resnet_unet",
        "strip_scse_hyper_unet",
        "strip_scse_hyper_plus_unet",
        "strip_scse_plus_unet",
        "edge_contrast_plus_unet",
        "unified_strip_boundary_net",
    }
    with pytest.raises(ValueError):
        build_model("unknown_arch")


@torch.no_grad()
@pytest.mark.parametrize(
    ("arch", "backbone", "expected_cls"),
    [
        ("unet", "none", UNet),
        ("resnet_unet", "resnet34", ResNetUNet),
        ("strip_scse_hyper_unet", "resnet34", StripSCSEHyperUNet),
        ("strip_scse_hyper_plus_unet", "resnet34", StripSCSEHyperPlusUNet),
        ("strip_scse_plus_unet", "resnet34", StripSCSEPlusUNet),
        ("edge_contrast_plus_unet", "resnet34", EdgeContrastPlusUNet),
    ],
)
def test_all_models_forward_shapes(
    arch: str,
    backbone: str,
    expected_cls: type,
) -> None:
    model = build_model(arch=arch, backbone=backbone, pretrained=False, base_channels=8).eval()
    assert isinstance(model, expected_cls)
    x = torch.randn(1, 1, 64, 128)
    out = model(x)
    assert out.shape == (1, 4, 64, 128)
    assert torch.isfinite(out).all()


def test_scratch_unet_param_count_matches_notebook() -> None:
    model = UNet(in_ch=1, out_ch=4, base=32)
    params_m = count_parameters(model) / 1e6
    assert abs(params_m - 7.76) < 0.05


@torch.no_grad()
def test_zero_init_residual_refiners_preserve_identity() -> None:
    torch.manual_seed(123)
    x = torch.randn(1, 1, 64, 128)

    strip_model = StripSCSEPlusUNet(backbone_name="resnet34", pretrained=False).eval()
    out_base, out_refined = strip_model.forward_with_base(x)
    assert torch.allclose(out_refined, out_base, atol=1e-6), (
        "StripSCSEPlusUNet zero-init residual refiner must equal base output at init"
    )

    edge_model = EdgeContrastPlusUNet(base_plus=strip_model).eval()
    out_edge = edge_model(x)
    assert torch.allclose(out_edge, out_refined, atol=1e-6), (
        "EdgeContrastPlusUNet zero-init edge_ref must preserve base output at init"
    )
