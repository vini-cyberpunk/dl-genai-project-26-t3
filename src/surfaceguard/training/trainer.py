"""Reproducible single-model PyTorch training and evaluation engine."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler
from torch.utils.data import DataLoader

from surfaceguard.config import PipelineConfig
from surfaceguard.constants import CLASSES, DEFAULT_MIN_AREA, IMAGE_SHAPE
from surfaceguard.models.registry import build_model
from surfaceguard.postprocess.morphology import filter_small_components
from surfaceguard.training.losses import build_loss
from surfaceguard.training.metrics import compute_metric


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_spec: str = "auto") -> torch.device:
    """Resolve 'auto', 'cpu', or 'cuda[:idx]' into a torch.device."""
    spec = device_spec.strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def _forward_at_size(
    model: nn.Module,
    x: torch.Tensor,
    infer_size: tuple[int, int] | None,
) -> torch.Tensor:
    target_hw = (x.shape[2], x.shape[3])
    x_in = (
        F.interpolate(x, size=infer_size, mode="bilinear", align_corners=False)
        if infer_size is not None and infer_size != target_hw
        else x
    )
    logits = cast(torch.Tensor, model(x_in))
    if logits.shape[2:] != target_hw:
        logits = F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)
    return logits


def _forward_with_tta(
    model: nn.Module,
    x: torch.Tensor,
    infer_size: tuple[int, int] | None,
    use_tta: bool,
) -> torch.Tensor:
    if not use_tta:
        return _forward_at_size(model, x, infer_size)
    views = (
        x,
        torch.flip(x, dims=[3]),
        torch.flip(x, dims=[2]),
        torch.flip(x, dims=[2, 3]),
    )
    preds: list[torch.Tensor] = []
    for idx, view in enumerate(views):
        out = _forward_at_size(model, view, infer_size)
        if idx == 1:
            out = torch.flip(out, dims=[3])
        elif idx == 2:
            out = torch.flip(out, dims=[2])
        elif idx == 3:
            out = torch.flip(out, dims=[2, 3])
        preds.append(out)
    return torch.stack(preds, dim=0).mean(dim=0)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    infer_size: tuple[int, int] | None = None,
    use_amp: bool = True,
    grad_clip_norm: float | None = 1.0,
) -> float:
    """Run one training epoch and return mean batch loss."""
    model.train()
    amp_enabled = use_amp and device.type == "cuda"
    total_loss = 0.0
    n_batches = 0

    for x, y in loader:
        x_dev = x.to(device, non_blocking=(device.type == "cuda"))
        y_dev = y.to(device, non_blocking=(device.type == "cuda"))
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = _forward_at_size(model, x_dev, infer_size)
            loss = criterion(logits, y_dev)

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    infer_size: tuple[int, int] | None = IMAGE_SHAPE,
    use_tta: bool = False,
    logit_thresh: float = -1.5,
    min_area: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate a segmentation model on a validation DataLoader using exact competition metrics."""
    model.eval()
    area_cfg = min_area if min_area is not None else DEFAULT_MIN_AREA
    total_loss = 0.0
    n_batches = 0
    pred_batches: list[np.ndarray] = []
    gt_batches: list[np.ndarray] = []

    for x, y in loader:
        x_dev = x.to(device, non_blocking=(device.type == "cuda"))
        y_dev = y.to(device, non_blocking=(device.type == "cuda"))
        logits = _forward_with_tta(model, x_dev, infer_size=infer_size, use_tta=use_tta)
        loss = criterion(logits, y_dev)
        total_loss += float(loss.item())
        n_batches += 1

        logits_np = logits.cpu().numpy()
        masks_np = np.zeros(logits_np.shape, dtype=bool)
        for sample_idx in range(logits_np.shape[0]):
            for cls_idx, cls_name in enumerate(CLASSES):
                raw_m = logits_np[sample_idx, cls_idx] >= logit_thresh
                min_px = int(area_cfg.get(cls_name, 0))
                masks_np[sample_idx, cls_idx] = filter_small_components(raw_m, min_px)

        pred_batches.append(masks_np)
        gt_batches.append(y.numpy() > 0.5)

    if not pred_batches:
        raise ValueError("Validation loader yielded zero batches")

    preds = np.concatenate(pred_batches, axis=0)
    gts = np.concatenate(gt_batches, axis=0)
    metrics = compute_metric(preds, gts)
    metrics["val_loss"] = total_loss / max(n_batches, 1)
    return metrics


def fit(
    cfg: PipelineConfig,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    model: nn.Module | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run full single-model training, checkpointing best competition validation score."""
    seed_everything(cfg.seed)
    dev = device if device is not None else resolve_device(cfg.inference.device)
    net = (
        model
        if model is not None
        else build_model(
            arch=cfg.model.arch,
            backbone=cfg.model.backbone,
            pretrained=cfg.model.pretrained,
            in_chans=cfg.model.in_chans,
            num_classes=cfg.model.num_classes,
            base_channels=cfg.model.base_channels,
        )
    )
    net.to(dev)

    criterion = build_loss(cfg.loss).to(dev)
    optimizer = AdamW(net.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler: LRScheduler = CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)
    scaler = torch.amp.GradScaler(dev.type, enabled=(cfg.train.use_amp and dev.type == "cuda"))

    output_dir = Path(cfg.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = output_dir / f"best_{cfg.model.arch}_fold{cfg.train.fold}.pt"
    history_path = output_dir / f"history_{cfg.model.arch}_fold{cfg.train.fold}.json"

    best_score = -1.0
    history: list[dict[str, Any]] = []

    for epoch in range(1, cfg.train.epochs + 1):
        train_loss = train_one_epoch(
            model=net,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=dev,
            scaler=scaler,
            infer_size=cfg.train.infer_size,
            use_amp=cfg.train.use_amp,
            grad_clip_norm=cfg.train.grad_clip_norm,
        )
        scheduler.step()

        val_metrics = evaluate_model(
            model=net,
            loader=val_loader,
            criterion=criterion,
            device=dev,
            infer_size=cfg.inference.infer_size,
            use_tta=cfg.inference.use_tta,
            logit_thresh=cfg.inference.logit_thresh,
            min_area=cfg.inference.min_area,
        )
        epoch_record: dict[str, Any] = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(train_loss),
            **val_metrics,
        }
        history.append(epoch_record)

        if float(val_metrics["score"]) > best_score:
            best_score = float(val_metrics["score"])
            torch.save(
                {
                    "model": net.state_dict(),
                    "epoch": epoch,
                    "val_score": best_score,
                    "arch": cfg.model.arch,
                    "backbone": cfg.model.backbone,
                },
                best_ckpt_path,
            )

    summary = {
        "arch": cfg.model.arch,
        "backbone": cfg.model.backbone,
        "fold": cfg.train.fold,
        "epochs": cfg.train.epochs,
        "best_val_score": best_score,
        "best_checkpoint": str(best_ckpt_path),
        "history": history,
    }
    history_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
