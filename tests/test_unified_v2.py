"""Fast offline CPU tests for UnifiedStripBoundaryNet, boundary loss, LLRD, EMA, and resume."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from surfaceguard.config import LossConfig, load_config
from surfaceguard.models import (
    UnifiedStripBoundaryNet,
    build_model,
    compute_boundary_targets,
)
from surfaceguard.training import (
    UnifiedBoundaryLoss,
    build_llrd_param_groups,
    build_loss,
    decompose_errors,
    set_backbone_trainable,
    train_v2,
)


def _has_batchnorm(module: nn.Module) -> bool:
    return any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) for m in module.modules())


@torch.no_grad()
@pytest.mark.parametrize(
    ("backbone", "hw"),
    [
        ("convnextv2_tiny", (128, 256)),
        ("pvt_v2_b0", (128, 256)),
        ("vit_tiny_patch16_dinov3_qkvb", (224, 448)),
        ("eva02_tiny_patch14_224", (224, 448)),
    ],
)
def test_unified_strip_boundary_net_shapes_and_gn_decoder(
    backbone: str,
    hw: tuple[int, int],
) -> None:
    model = build_model(
        arch="unified_strip_boundary_net",
        backbone=backbone,
        pretrained=False,
        decoder_channels=(64, 48, 32, 16),
        drop_path_rate=0.1,
        grad_checkpointing=True,
    ).eval()
    assert isinstance(model, UnifiedStripBoundaryNet)

    # Decoder and auxiliary heads must not depend on BatchNorm2d
    for head_name in ("strip", "dec16", "dec8", "dec4", "final_up", "hyper_proj", "boundary_feat", "seg_head", "presence_head"):
        assert not _has_batchnorm(getattr(model, head_name)), f"Found BatchNorm in {head_name}"

    x = torch.randn(1, 1, hw[0], hw[1])
    seg = model(x)
    assert seg.shape == (1, 4, hw[0], hw[1])
    assert torch.isfinite(seg).all()

    aux = model(x, return_aux=True)
    assert set(aux.keys()) == {"seg_logits", "boundary_logits", "presence_logits"}
    assert aux["seg_logits"].shape == (1, 4, hw[0], hw[1])
    assert aux["boundary_logits"].shape == (1, 4, hw[0], hw[1])
    assert aux["presence_logits"].shape == (1, 4)
    assert torch.allclose(aux["seg_logits"], seg, atol=1e-6)


def test_compute_boundary_targets_morphological_gradient() -> None:
    masks = torch.zeros(1, 4, 16, 16)
    masks[0, 1, 4:12, 4:12] = 1.0
    bnd = compute_boundary_targets(masks, kernel_size=3)
    assert bnd.shape == masks.shape
    assert bnd[0, 0].sum().item() == 0.0
    # Interior pixels strictly inside [5:11, 5:11] must be 0 on boundary map
    assert bnd[0, 1, 5:11, 5:11].sum().item() == 0.0
    # Boundary perimeter pixels must be strictly positive
    assert bnd[0, 1, 4, 4:12].min().item() == 1.0
    assert bnd[0, 1, 11, 4:12].min().item() == 1.0


@pytest.mark.parametrize("region_loss", ["present_dice", "lovasz_hinge"])
def test_unified_boundary_loss_finite_gradients(region_loss: str) -> None:
    seg = torch.randn(2, 4, 32, 64, requires_grad=True)
    bnd = torch.randn(2, 4, 32, 64, requires_grad=True)
    pres = torch.randn(2, 4, requires_grad=True)
    targets = torch.zeros(2, 4, 32, 64)
    targets[0, 2, 6:20, 10:40] = 1.0

    loss_fn = build_loss(
        LossConfig(
            name="unified_boundary",
            pos_weight=(2.0, 4.0, 1.0, 1.0),
            seg_region_loss=region_loss,
            boundary_weight=0.2,
            presence_weight=0.15,
        )
    )
    assert isinstance(loss_fn, UnifiedBoundaryLoss)
    parts = loss_fn.forward_components(
        {"seg_logits": seg, "boundary_logits": bnd, "presence_logits": pres},
        targets,
    )
    assert torch.isfinite(parts["total"])
    parts["total"].backward()
    for t in (seg, bnd, pres):
        assert t.grad is not None and torch.isfinite(t.grad).all()
        assert float(t.grad.abs().sum().item()) > 0.0


def test_llrd_param_groups_and_freeze_unfreeze() -> None:
    model = UnifiedStripBoundaryNet(
        backbone_name="convnextv2_tiny",
        pretrained=False,
        decoder_channels=(64, 48, 32, 16),
    )
    frozen_cnt = set_backbone_trainable(model, False)
    assert frozen_cnt > 0
    groups_frozen = build_llrd_param_groups(model, base_lr=1e-3, weight_decay=1e-2, layer_decay=0.8)
    assert groups_frozen
    assert all(g["lr"] == pytest.approx(1e-3) for g in groups_frozen)

    unfrozen_cnt = set_backbone_trainable(model, True)
    assert unfrozen_cnt == frozen_cnt
    groups = build_llrd_param_groups(model, base_lr=1e-3, weight_decay=1e-2, layer_decay=0.8)
    depths = [g["layer_depth"] for g in groups]
    assert min(depths) < max(depths)
    # Earliest backbone layer must have strictly smaller LR than decoder head
    min_depth_lr = min(g["lr"] for g in groups if g["layer_depth"] == min(depths))
    max_depth_lr = max(g["lr"] for g in groups if g["layer_depth"] == max(depths))
    assert min_depth_lr < max_depth_lr == pytest.approx(1e-3)
    # At least one no-decay group must exist for biases/norms
    assert any(g["weight_decay"] == 0.0 for g in groups)


def test_decompose_errors_counts_and_v2_yaml_configs() -> None:
    gt = torch.zeros(2, 4, 16, 16, dtype=torch.bool)
    gt[0, 0, 2:10, 2:10] = True  # TP with imperfect boundary
    gt[1, 1, 2:10, 2:10] = True  # FN missed

    pred = torch.zeros_like(gt)
    pred[0, 0, 2:8, 2:10] = True
    pred[0, 2, 0, 0] = True  # FP empty

    err = decompose_errors(pred, gt)
    assert err["tp_boundary"]["count"] == 1
    assert err["fn_missed"]["count"] == 1
    assert err["fp_empty"]["count"] == 1
    assert 0.0 < err["tp_boundary"]["mean_dice"] < 1.0
    assert err["fp_empty"]["score_impact"] < 0.0

    for cfg_file in (
        "configs/v2/convnextv2_large_f0.yaml",
        "configs/v2/dinov3_vitl16_f0.yaml",
        "configs/v2/eva02_large_f0.yaml",
        "configs/v2/segformer_mitb5_f0.yaml",
    ):
        cfg = load_config(cfg_file)
        assert cfg.model.arch == "unified_strip_boundary_net"
        assert cfg.loss.name == "unified_boundary"
        assert cfg.train.amp_dtype == "float16"
        assert cfg.data.folds_csv == Path("configs/v2/folds.csv")


def test_train_v2_staged_freeze_ema_and_resume_roundtrip(tmp_path: Path) -> None:
    x = torch.rand(4, 1, 64, 128)
    y = torch.zeros(4, 4, 64, 128)
    y[0, 0, 12:28, 20:60] = 1.0
    y[1, 2, 16:36, 40:80] = 1.0
    train_loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[:2], y[:2]), batch_size=2, shuffle=False)
    out_dir = tmp_path / "v2_resume"

    model_1 = UnifiedStripBoundaryNet(
        backbone_name="convnextv2_tiny",
        pretrained=False,
        decoder_channels=(32, 24, 16, 16),
    )
    cfg_1 = load_config(
        overrides={
            "model": {"arch": "unified_strip_boundary_net", "backbone": "convnextv2_tiny"},
            "loss": {"name": "unified_boundary", "pos_weight": [2.0, 4.0, 1.0, 1.0]},
            "train": {
                "epochs": 1,
                "batch_size": 2,
                "grad_accum_steps": 2,
                "freeze_backbone_epochs": 1,
                "layer_decay": 0.8,
                "ema_decay": 0.9,
                "use_amp": False,
                "infer_size": [64, 128],
                "output_dir": str(out_dir),
                "resume": False,
            },
            "inference": {
                "device": "cpu",
                "infer_size": [64, 128],
                "min_area": {"defect_a": 5, "defect_b": 5, "defect_c": 5, "defect_d": 5},
            },
        }
    )
    s1 = train_v2(cfg_1, train_loader=train_loader, val_loader=val_loader, model=model_1)
    assert Path(s1["last_checkpoint"]).exists()
    assert Path(s1["best_checkpoint"]).exists()
    assert len(s1["history"]) == 1
    assert "error_decomposition" in s1["history"][0]

    # Resume safely with weights_only=True through epoch 2 (triggers unfreeze + LLRD)
    raw_last = torch.load(s1["last_checkpoint"], map_location="cpu", weights_only=True)
    assert raw_last["epoch"] == 1

    model_2 = UnifiedStripBoundaryNet(
        backbone_name="convnextv2_tiny",
        pretrained=False,
        decoder_channels=(32, 24, 16, 16),
    )
    cfg_2 = cfg_1.model_copy(
        update={
            "train": cfg_1.train.model_copy(update={"epochs": 2, "resume": True}),
        }
    )
    s2 = train_v2(cfg_2, train_loader=train_loader, val_loader=val_loader, model=model_2)
    assert s2["start_epoch"] == 2
    assert len(s2["history"]) == 2
    assert s2["history"][1]["lr_backbone"] < s2["history"][1]["lr_head"]
