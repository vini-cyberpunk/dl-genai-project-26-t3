"""Tests for losses (BCE, pos_weight, CompoundLoss) and synthetic CPU training loop."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from surfaceguard.config import LossConfig, load_config
from surfaceguard.models import UNet
from surfaceguard.training.losses import CompoundLoss, EmptyHingeLoss, PresentDiceLoss, build_loss
from surfaceguard.training.trainer import fit


def test_compound_loss_components_and_invariants() -> None:
    logits = torch.full((2, 4, 32, 64), -3.0, requires_grad=True)
    targets = torch.zeros((2, 4, 32, 64))
    targets[0, 2, 5:15, 10:30] = 1.0

    # EmptyHinge should be 0 when all empty logits <= margin (-2.0)
    hinge = EmptyHingeLoss(margin=-2.0)
    assert hinge(logits, targets).item() == 0.0

    # PresentDice should stay finite and strictly positive when prediction disagrees with present mask
    pdice = PresentDiceLoss()
    d_val = pdice(logits, targets)
    assert d_val.item() > 0.5 and torch.isfinite(d_val)

    # CompoundLoss backward propagates finite gradients
    comp = CompoundLoss()
    parts = comp.forward_components(logits, targets)
    assert set(parts.keys()) == {"total", "bce", "present_dice", "empty_hinge"}
    parts["total"].backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # Factory coverage
    assert isinstance(build_loss(LossConfig(name="bce")), torch.nn.Module)
    assert isinstance(build_loss(LossConfig(name="pos_weight_bce")), torch.nn.Module)
    assert isinstance(build_loss(LossConfig(name="bce_soft_dice")), torch.nn.Module)
    assert isinstance(build_loss(LossConfig(name="compound")), CompoundLoss)


def test_synthetic_fit_runs_one_epoch_and_saves_checkpoint(tmp_path: Path) -> None:
    x = torch.rand(4, 1, 32, 64)
    y = torch.zeros(4, 4, 32, 64)
    y[0, 0, 8:16, 10:30] = 1.0
    train_loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[:2], y[:2]), batch_size=2, shuffle=False)

    cfg = load_config(
        overrides={
            "model": {"arch": "unet", "base_channels": 4},
            "train": {
                "epochs": 1,
                "batch_size": 2,
                "infer_size": [32, 64],
                "use_amp": False,
                "output_dir": str(tmp_path / "train_out"),
            },
            "inference": {
                "device": "cpu",
                "infer_size": [32, 64],
                "min_area": {"defect_a": 10, "defect_b": 10, "defect_c": 10, "defect_d": 10},
            },
        }
    )
    model = UNet(in_ch=1, out_ch=4, base=4)
    summary = fit(cfg, train_loader=train_loader, val_loader=val_loader, model=model)
    assert Path(summary["best_checkpoint"]).exists()
    assert len(summary["history"]) == 1
    assert 0.0 <= summary["best_val_score"] <= 1.0
