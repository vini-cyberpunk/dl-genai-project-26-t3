"""Fast offline CPU tests for UnifiedStripBoundaryNet, boundary loss, LLRD, EMA, and resume."""

from __future__ import annotations

import contextlib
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
    PresentDiceLoss,
    UnifiedBoundaryLoss,
    build_llrd_param_groups,
    build_loss,
    decompose_errors,
    evaluate_v2,
    set_backbone_trainable,
    train_one_epoch_v2,
    train_v2,
)
from surfaceguard.training.optim import ModelEMA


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
    head_names = (
        "strip",
        "dec16",
        "dec8",
        "dec4",
        "final_up",
        "hyper_proj",
        "boundary_feat",
        "seg_head",
        "presence_head",
    )
    for head_name in head_names:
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
    assert -0.70 <= err["tp_boundary"]["score_impact"] <= 0.0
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


def test_v2_stability_and_runtime_config_values() -> None:
    from scripts.train_ddp import _apply_rare_class_oversampling, build_parser

    expected_epochs = {
        "configs/v2/convnextv2_large_f0.yaml": (12, 4, 2, "last4"),
        "configs/v2/dinov3_convnext_large_f0.yaml": (15, 4, 2, "last4"),
        "configs/v2/dinov3_vitl16_f0.yaml": (11, 2, 4, "spaced"),
        "configs/v2/eva02_large_f0.yaml": (9, 2, 4, "spaced"),
    }
    for cfg_file, (ep, bs, accum, vit_mode) in expected_epochs.items():
        cfg = load_config(cfg_file)
        assert cfg.train.epochs == ep
        assert cfg.train.freeze_backbone_epochs == 2
        assert cfg.train.batch_size == bs
        assert cfg.train.grad_accum_steps == accum
        assert cfg.train.batch_size * cfg.train.grad_accum_steps * 2 == 16
        assert cfg.train.save_last_ckpt_every == 3
        assert cfg.train.rare_oversample_a == 2
        assert cfg.train.rare_oversample_b == 4
        assert cfg.train.max_runtime_minutes == pytest.approx(650.0)
        assert cfg.model.head_mode == "softmax5"
        assert cfg.model.use_multiscale_presence is True
        assert cfg.model.use_highres_stem is False
        assert cfg.model.use_input_norm is False
        assert cfg.model.vit_layer_mode == vit_mode
        assert cfg.loss.pos_weight == (5.0, 10.0, 1.0, 1.5)
        assert cfg.loss.dice_class_weights == (2.5, 4.0, 1.0, 1.3)
        assert cfg.loss.bce_weight == pytest.approx(0.40)
        assert cfg.loss.dice_weight == pytest.approx(0.45)
        assert cfg.loss.boundary_weight == pytest.approx(0.20)
        assert cfg.loss.presence_weight == pytest.approx(0.15)

    for cn_cfg in (
        "configs/v2/convnextv2_large_f0.yaml",
        "configs/v2/dinov3_convnext_large_f0.yaml",
    ):
        cfg = load_config(cn_cfg)
        assert cfg.train.lr == pytest.approx(8.0e-5)
        assert cfg.train.layer_decay == pytest.approx(0.75)
        assert cfg.train.grad_clip_norm == pytest.approx(0.5)

    eva02 = load_config("configs/v2/eva02_large_f0.yaml")
    assert eva02.data.train_csv == Path("data/train.csv")
    assert eva02.data.train_images_dir == Path("data/train")

    parsed = build_parser().parse_args(
        [
            "--config",
            "configs/v2/convnextv2_large_f0.yaml",
            "--max-runtime-minutes",
            "12.5",
            "--save-last-ckpt-every",
            "2",
            "--rare-oversample-a",
            "3",
            "--rare-oversample-b",
            "5",
            "--train-subset-frac",
            "0.25",
            "--freeze-backbone-epochs",
            "1",
            "--no-highres-stem",
            "--no-input-norm",
            "--no-multiscale-presence",
        ]
    )
    assert parsed.max_runtime_minutes == pytest.approx(12.5)
    assert parsed.save_last_ckpt_every == 2
    assert parsed.rare_oversample_a == 3
    assert parsed.rare_oversample_b == 5
    assert parsed.train_subset_frac == pytest.approx(0.25)
    assert parsed.freeze_backbone_epochs == 1
    assert parsed.use_highres_stem is False
    assert parsed.use_input_norm is False
    assert parsed.use_multiscale_presence is False

    # Verify rare-class oversampling repeats defect_b x4, remaining defect_a x2, and leaves others x1.
    import pandas as pd

    df = pd.DataFrame(
        [
            {"image_id": "img_clean", "defect_type": "defect_a", "mask_rle": ""},
            {"image_id": "img_a", "defect_type": "defect_a", "mask_rle": "1 2"},
            {"image_id": "img_b", "defect_type": "defect_b", "mask_rle": "1 2"},
            {"image_id": "img_ab", "defect_type": "defect_a", "mask_rle": "1 2"},
            {"image_id": "img_ab", "defect_type": "defect_b", "mask_rle": "1 2"},
            {"image_id": "img_c", "defect_type": "defect_c", "mask_rle": "1 2"},
        ]
    )
    oversampled = _apply_rare_class_oversampling(
        ["img_clean", "img_a", "img_b", "img_ab", "img_c"],
        df,
        repeat_a=2,
        repeat_b=4,
    )
    assert oversampled == [
        "img_clean",
        "img_a",
        "img_a",
        "img_b",
        "img_b",
        "img_b",
        "img_b",
        "img_ab",
        "img_ab",
        "img_ab",
        "img_ab",
        "img_c",
    ]


@pytest.mark.parametrize("enabled", [True, False])
def test_unified_strip_boundary_net_feature_flag_toggles(enabled: bool) -> None:
    model = build_model(
        arch="unified_strip_boundary_net",
        backbone="convnextv2_tiny",
        pretrained=False,
        decoder_channels=(64, 48, 32, 16),
        use_highres_stem=enabled,
        use_multiscale_presence=enabled,
        use_input_norm=enabled,
    )
    assert isinstance(model, UnifiedStripBoundaryNet)
    assert hasattr(model, "input_mean") is enabled
    assert hasattr(model, "input_std") is enabled
    assert hasattr(model, "stem_s1") is enabled
    assert hasattr(model, "stem_s2") is enabled
    assert hasattr(model, "up2") is enabled
    assert hasattr(model, "up1") is enabled
    assert hasattr(model, "final_up") is (not enabled)

    x = torch.rand(1, 1, 64, 128)
    out = model(x, return_aux=True)
    assert set(out.keys()) == {"seg_logits", "boundary_logits", "presence_logits"}
    assert out["seg_logits"].shape == (1, 4, 64, 128)
    assert out["boundary_logits"].shape == (1, 4, 64, 128)
    assert out["presence_logits"].shape == (1, 4)

    loss = out["seg_logits"].mean() + out["boundary_logits"].mean() + out["presence_logits"].mean()
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad on {name}"


def test_train_one_epoch_v2_float32_loss_and_nonfinite_guard(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _HalfOutModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(1, 4, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x).to(dtype=torch.float16)

    seen_dtypes: list[tuple[torch.dtype, torch.dtype]] = []

    class _CheckingLoss(nn.Module):
        def __init__(self, nan_steps: set[int]) -> None:
            super().__init__()
            self.nan_steps = nan_steps
            self.calls = 0

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            seen_dtypes.append((logits.dtype, targets.dtype))
            base = ((logits - targets) ** 2).mean()
            if self.calls in self.nan_steps:
                return base * float("nan")
            return base

    x = torch.rand(4, 1, 8, 8)
    y = torch.zeros(4, 4, 8, 8)
    y[:, 0, 2:6, 2:6] = 1.0
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)

    # All-NaN epoch must leave model and EMA weights untouched and finite.
    m_all_nan = _HalfOutModel()
    ema = ModelEMA(m_all_nan, decay=0.9)
    init_w = m_all_nan.conv.weight.detach().clone()
    init_ema_w = ema.ema.conv.weight.detach().clone()
    opt = torch.optim.AdamW(m_all_nan.parameters(), lr=1e-2)
    with caplog.at_level("WARNING"):
        loss_val = train_one_epoch_v2(
            model=m_all_nan,
            loader=loader,
            criterion=_CheckingLoss(nan_steps={1, 2}),
            optimizer=opt,
            device=torch.device("cpu"),
            use_amp=False,
            grad_accum_steps=1,
            ema=ema,
        )
    assert seen_dtypes == [(torch.float32, torch.float32), (torch.float32, torch.float32)]
    assert loss_val == 0.0
    assert torch.allclose(m_all_nan.conv.weight, init_w)
    assert torch.allclose(ema.ema.conv.weight, init_ema_w)
    assert any("Non-finite loss" in rec.message for rec in caplog.records)

    # Mixed [NaN, finite] accumulation window must skip NaN and step cleanly on finite batch.
    m_mixed = _HalfOutModel()
    init_mixed_w = m_mixed.conv.weight.detach().clone()
    opt_mixed = torch.optim.AdamW(m_mixed.parameters(), lr=1e-2)
    mixed_loss = train_one_epoch_v2(
        model=m_mixed,
        loader=loader,
        criterion=_CheckingLoss(nan_steps={1}),
        optimizer=opt_mixed,
        device=torch.device("cpu"),
        use_amp=False,
        grad_accum_steps=2,
    )
    assert mixed_loss > 0.0
    assert torch.isfinite(m_mixed.conv.weight).all()
    assert not torch.allclose(m_mixed.conv.weight, init_mixed_w)


def test_train_v2_max_runtime_minutes_clean_early_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import surfaceguard.training.trainer_v2 as trainer_v2_mod

    # Return controlled monotonic timestamps: run starts at 0s, epoch 1 takes 120s,
    # so before epoch 2 elapsed (120s) + est (120s) = 240s > budget (180s).
    ticks = iter([0.0, 0.0, 0.0, 120.0, 120.0, 120.0, 120.0])
    last_tick = [0.0]

    def _fake_monotonic() -> float:
        with contextlib.suppress(StopIteration):
            last_tick[0] = next(ticks)
        return last_tick[0]

    monkeypatch.setattr(trainer_v2_mod.time, "monotonic", _fake_monotonic)

    x = torch.rand(4, 1, 64, 128)
    y = torch.zeros(4, 4, 64, 128)
    y[0, 0, 12:28, 20:60] = 1.0
    train_loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
    val_loader = DataLoader(TensorDataset(x[:2], y[:2]), batch_size=2, shuffle=False)
    out_dir = tmp_path / "runtime_guard"

    model = UnifiedStripBoundaryNet(
        backbone_name="convnextv2_tiny",
        pretrained=False,
        decoder_channels=(32, 24, 16, 16),
    )
    cfg = load_config(
        overrides={
            "model": {"arch": "unified_strip_boundary_net", "backbone": "convnextv2_tiny"},
            "loss": {"name": "unified_boundary", "pos_weight": [2.0, 4.0, 1.0, 1.0]},
            "train": {
                "epochs": 4,
                "batch_size": 2,
                "max_runtime_minutes": 3.0,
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
    summary = train_v2(cfg, train_loader=train_loader, val_loader=val_loader, model=model)
    assert summary["stopped_early"] is True
    assert summary["stop_reason"] == "max_runtime_minutes"
    assert len(summary["history"]) == 1
    assert Path(summary["last_checkpoint"]).exists()
    assert Path(summary["best_checkpoint"]).exists()


def test_vit_layer_mode_spaced_indices_and_backward() -> None:
    from surfaceguard.models.unified_boundary_net import ViTPatchFPNAdapter

    model = build_model(
        arch="unified_strip_boundary_net",
        backbone="vit_tiny_patch16_dinov3_qkvb",
        pretrained=False,
        decoder_channels=(64, 48, 32, 16),
        vit_layer_mode="spaced",
    )
    assert isinstance(model, UnifiedStripBoundaryNet)
    assert isinstance(model.encoder, ViTPatchFPNAdapter)
    n_blocks = len(model.encoder.backbone.blocks)
    expected = tuple(
        max(0, min(n_blocks - 1, int(round((k + 1) * n_blocks / 4)) - 1)) for k in range(4)
    )
    assert model.encoder.out_indices == expected

    # Verify the spacing formula on 24-block ViT-L yields (5, 11, 17, 23).
    assert tuple(max(0, min(23, int(round((k + 1) * 24 / 4)) - 1)) for k in range(4)) == (5, 11, 17, 23)

    x = torch.rand(1, 1, 224, 224)
    out = model(x, return_aux=True)
    loss = out["seg_logits"].mean() + out["boundary_logits"].mean() + out["presence_logits"].mean()
    loss.backward()
    assert torch.isfinite(loss)
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Bad grad on {name}"
    assert model.encoder.backbone.blocks[0].norm1.weight.grad is not None
    assert model.seg_head[-1].weight.grad is not None
    assert model.boundary_head.weight.grad is not None
    assert model.presence_head[-1].weight.grad is not None


def test_softmax5_head_loss_and_evaluate_v2() -> None:
    model = build_model(
        arch="unified_strip_boundary_net",
        backbone="convnextv2_tiny",
        pretrained=False,
        decoder_channels=(32, 24, 16, 16),
        head_mode="softmax5",
    )
    assert isinstance(model, UnifiedStripBoundaryNet)
    x = torch.rand(2, 1, 64, 128)
    y = torch.zeros(2, 4, 64, 128)
    y[0, 1, 10:30, 20:50] = 1.0
    y[1, 3, 20:40, 60:90] = 1.0

    aux = model(x, return_aux=True)
    assert aux["seg_logits"].shape == (2, 5, 64, 128)
    assert aux["boundary_logits"].shape == (2, 4, 64, 128)
    assert aux["presence_logits"].shape == (2, 4)

    loss_fn = build_loss(
        LossConfig(
            name="unified_boundary",
            pos_weight=(4.0, 8.0, 1.0, 2.0),
            dice_class_weights=(1.8, 3.0, 1.0, 1.4),
        )
    )
    assert isinstance(loss_fn, UnifiedBoundaryLoss)
    parts = loss_fn.forward_components(aux, y)
    assert torch.isfinite(parts["total"])
    parts["total"].backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad on {name}"

    val_loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
    metrics = evaluate_v2(
        model=model,
        loader=val_loader,
        criterion=loss_fn,
        device=torch.device("cpu"),
        infer_size=(64, 128),
        logit_thresh=0.0,
        min_area={"defect_a": 1, "defect_b": 1, "defect_c": 1, "defect_d": 1},
    )
    assert 0.0 <= float(metrics["score"]) <= 1.0
    assert torch.isfinite(torch.tensor(metrics["val_loss"]))


def test_present_dice_loss_class_weights_and_from_probs() -> None:
    logits = torch.tensor(
        [
            [
                [[2.0, -2.0], [2.0, -2.0]],
                [[-2.0, -2.0], [-2.0, -2.0]],
                [[-5.0, -5.0], [-5.0, -5.0]],
                [[0.0, 0.0], [0.0, 0.0]],
            ]
        ],
        dtype=torch.float32,
    )
    targets = torch.zeros_like(logits)
    targets[0, 0, :, 0] = 1.0  # class 0 present, high dice
    targets[0, 1, :, 1] = 1.0  # class 1 present, low dice

    base_loss = PresentDiceLoss(smooth=1.0)
    l_from_logits = base_loss(logits, targets)
    l_from_probs = base_loss(torch.sigmoid(logits), targets, from_probs=True)
    assert torch.allclose(l_from_logits, l_from_probs, atol=1e-6)

    equal_w = PresentDiceLoss(smooth=1.0, class_weights=(2.0, 2.0, 2.0, 2.0))
    assert torch.allclose(equal_w(logits, targets), l_from_logits, atol=1e-6)

    heavy_c1 = PresentDiceLoss(smooth=1.0, class_weights=(1.0, 5.0, 1.0, 1.0))
    assert float(heavy_c1(logits, targets).item()) > float(l_from_logits.item())


def test_cli_parsers_new_ofat_flags_and_error_analysis() -> None:
    from scripts.error_analysis_v2 import analyze_checkpoint
    from scripts.error_analysis_v2 import build_parser as build_ea_parser
    from scripts.train_ddp import build_parser as build_train_parser

    tr_args = build_train_parser().parse_args(
        [
            "--config",
            "configs/v2/dinov3_vitl16_f0.yaml",
            "--vit-layer-mode",
            "spaced",
            "--head-mode",
            "softmax5",
            "--pos-weight",
            "4.0,8.0,1.0,2.0",
            "--dice-class-weights",
            "1.8,3.0,1.0,1.4",
        ]
    )
    assert tr_args.vit_layer_mode == "spaced"
    assert tr_args.head_mode == "softmax5"
    assert tr_args.pos_weight == "4.0,8.0,1.0,2.0"
    assert tr_args.dice_class_weights == "1.8,3.0,1.0,1.4"

    ea_args = build_ea_parser().parse_args(
        [
            "--config",
            "configs/v2/convnextv2_large_f0.yaml",
            "--checkpoint",
            "outputs/best_ckpt.pt",
            "--fold",
            "0",
            "--thresholds",
            "-0.5,0.0,0.5",
            "--output-json",
            "outputs/ea.json",
            "--head-mode",
            "softmax5",
            "--vit-layer-mode",
            "spaced",
        ]
    )
    assert ea_args.fold == 0
    assert ea_args.head_mode == "softmax5"
    assert ea_args.vit_layer_mode == "spaced"

    model = build_model(
        arch="unified_strip_boundary_net",
        backbone="convnextv2_tiny",
        pretrained=False,
        decoder_channels=(32, 24, 16, 16),
        head_mode="softmax5",
    )
    x = torch.rand(2, 1, 64, 128)
    y = torch.zeros(2, 4, 64, 128)
    y[0, 0, 10:25, 20:45] = 1.0
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
    report = analyze_checkpoint(
        model=model,
        loader=loader,
        device=torch.device("cpu"),
        infer_size=(64, 128),
        thresholds=(-0.5, 0.0, 0.5),
        min_area={"defect_a": 1, "defect_b": 1, "defect_c": 1, "defect_d": 1},
    )
    assert set(report["size_buckets"].keys()) == {"<150px", "150-500px", "500-2000px", ">2000px"}
    assert set(report["fp_source"].keys()) >= {"total_fp", "on_clean_steel", "on_other_defect_img"}
    assert set(report["domain_slices"].keys()) >= {
        "near_black_strip",
        "normal_border",
        "sharp_sobel",
        "smooth_sobel",
    }
    assert report["presence_head"]["available"] is True
    assert len(report["threshold_sweep"]) == 3


def test_save_last_ckpt_every_interval_and_final_epoch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import surfaceguard.training.trainer_v2 as trainer_v2_mod

    saved_last_epochs: list[int] = []
    real_save = trainer_v2_mod.atomic_torch_save

    def _recording_save(payload: dict[str, object], path: str | Path) -> Path:
        p = Path(path)
        if p.name == "last_ckpt.pt":
            saved_last_epochs.append(int(payload["epoch"]))  # type: ignore[arg-type]
        return real_save(payload, p)

    monkeypatch.setattr(trainer_v2_mod, "atomic_torch_save", _recording_save)

    x = torch.rand(2, 1, 64, 128)
    y = torch.zeros(2, 4, 64, 128)
    y[0, 0, 12:28, 20:60] = 1.0
    loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
    model = UnifiedStripBoundaryNet(
        backbone_name="convnextv2_tiny",
        pretrained=False,
        decoder_channels=(32, 24, 16, 16),
    )
    cfg = load_config(
        overrides={
            "model": {"arch": "unified_strip_boundary_net", "backbone": "convnextv2_tiny"},
            "loss": {"name": "unified_boundary"},
            "train": {
                "epochs": 4,
                "batch_size": 2,
                "save_last_ckpt_every": 3,
                "max_runtime_minutes": None,
                "use_amp": False,
                "infer_size": [64, 128],
                "output_dir": str(tmp_path / "ckpt_cadence"),
                "resume": False,
            },
            "inference": {
                "device": "cpu",
                "infer_size": [64, 128],
                "min_area": {"defect_a": 5, "defect_b": 5, "defect_c": 5, "defect_d": 5},
            },
        }
    )
    train_v2(cfg, train_loader=loader, val_loader=loader, model=model)
    assert saved_last_epochs == [3, 4]
