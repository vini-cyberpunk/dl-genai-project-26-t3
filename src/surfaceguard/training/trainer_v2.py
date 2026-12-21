"""Resumable DDP-ready v2 trainer (fp16 AMP, grad accum, staged freeze/LLRD, EMA, 3-way metrics)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from surfaceguard.config import PipelineConfig
from surfaceguard.constants import CLASSES, DEFAULT_MIN_AREA, IMAGE_SHAPE
from surfaceguard.models.registry import build_model
from surfaceguard.models.unified_boundary_net import UnifiedStripBoundaryNet
from surfaceguard.postprocess.morphology import filter_small_components
from surfaceguard.training.losses import UnifiedBoundaryLoss, build_loss
from surfaceguard.training.metrics import compute_metric_from_areas
from surfaceguard.training.optim import (
    ModelEMA,
    atomic_torch_save,
    build_llrd_param_groups,
    set_backbone_trainable,
)
from surfaceguard.training.trainer import resolve_device, seed_everything


def _is_dist() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def _rank() -> int:
    return dist.get_rank() if _is_dist() else 0


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model


def _resolve_amp_dtype(amp_dtype: str) -> torch.dtype:
    key = amp_dtype.strip().lower()
    if key in {"fp16", "float16", "half"}:
        return torch.float16
    if key in {"bf16", "bfloat16"}:
        return torch.bfloat16
    raise ValueError(f"Unsupported amp_dtype '{amp_dtype}': expected 'float16' or 'bfloat16'")


def _forward_model(
    model: nn.Module,
    x: torch.Tensor,
    infer_size: tuple[int, int] | None,
    return_aux: bool,
) -> tuple[torch.Tensor | dict[str, torch.Tensor], tuple[int, int]]:
    target_hw = (x.shape[2], x.shape[3])
    x_in = (
        F.interpolate(x, size=infer_size, mode="bilinear", align_corners=False)
        if infer_size is not None and infer_size != target_hw
        else x
    )
    raw = _unwrap_model(model)
    if return_aux and isinstance(raw, UnifiedStripBoundaryNet):
        out_dict = cast(dict[str, torch.Tensor], model(x_in, return_aux=True))
        seg = out_dict["seg_logits"]
        bnd = out_dict.get("boundary_logits")
        if seg.shape[2:] != target_hw:
            seg = F.interpolate(seg, size=target_hw, mode="bilinear", align_corners=False)
        if bnd is not None and bnd.shape[2:] != target_hw:
            bnd = F.interpolate(bnd, size=target_hw, mode="bilinear", align_corners=False)
        resized: dict[str, torch.Tensor] = {
            "seg_logits": seg,
            "presence_logits": out_dict["presence_logits"],
        }
        if bnd is not None:
            resized["boundary_logits"] = bnd
        return resized, target_hw

    logits = cast(torch.Tensor, model(x_in))
    if logits.shape[2:] != target_hw:
        logits = F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)
    return logits, target_hw


def train_one_epoch_v2(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    infer_size: tuple[int, int] | None = None,
    use_amp: bool = True,
    amp_dtype: torch.dtype = torch.float16,
    grad_accum_steps: int = 1,
    grad_clip_norm: float | None = 1.0,
    ema: ModelEMA | None = None,
) -> float:
    """Run one epoch with AMP, gradient accumulation, optional auxiliary heads, and EMA updates."""
    model.train()
    amp_enabled = use_amp and device.type == "cuda"
    use_scaler = scaler is not None and amp_enabled and amp_dtype == torch.float16
    use_aux = isinstance(criterion, UnifiedBoundaryLoss)
    accum = max(int(grad_accum_steps), 1)

    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    n_batches = 0
    num_loader_batches = max(len(loader), 1)

    for step_idx, (x, y) in enumerate(loader, start=1):
        x_dev = x.to(device, non_blocking=(device.type == "cuda"))
        y_dev = y.to(device, non_blocking=(device.type == "cuda"))

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            outputs, _ = _forward_model(model, x_dev, infer_size=infer_size, return_aux=use_aux)
            loss = cast(torch.Tensor, criterion(outputs, y_dev))
            scaled_loss = loss / float(accum)

        if use_scaler and scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        is_step = (step_idx % accum == 0) or (step_idx == num_loader_batches)
        if is_step:
            if use_scaler and scaler is not None:
                if grad_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                if grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)

        total_loss += float(loss.item())
        n_batches += 1

    mean_loss = total_loss / max(n_batches, 1)
    if _is_dist():
        loss_tensor = torch.tensor([total_loss, float(n_batches)], device=device, dtype=torch.float64)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        mean_loss = float((loss_tensor[0] / loss_tensor[1].clamp(min=1.0)).item())
    return mean_loss


@torch.no_grad()
def evaluate_v2(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    infer_size: tuple[int, int] | None = IMAGE_SHAPE,
    use_tta: bool = False,
    logit_thresh: float = -1.5,
    min_area: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate with exact pooled competition metric and 3-way error decomposition across ranks."""
    model.eval()
    area_cfg = min_area if min_area is not None else DEFAULT_MIN_AREA
    use_aux = isinstance(criterion, UnifiedBoundaryLoss)

    total_loss = 0.0
    n_batches = 0
    local_pred_areas: list[np.ndarray] = []
    local_gt_areas: list[np.ndarray] = []
    local_inter_areas: list[np.ndarray] = []

    for x, y in loader:
        x_dev = x.to(device, non_blocking=(device.type == "cuda"))
        y_dev = y.to(device, non_blocking=(device.type == "cuda"))

        if use_tta and not use_aux:
            views = (
                x_dev,
                torch.flip(x_dev, dims=[3]),
                torch.flip(x_dev, dims=[2]),
                torch.flip(x_dev, dims=[2, 3]),
            )
            preds_tta: list[torch.Tensor] = []
            for idx, view in enumerate(views):
                out_v, _ = _forward_model(model, view, infer_size=infer_size, return_aux=False)
                t_v = cast(torch.Tensor, out_v)
                if idx == 1:
                    t_v = torch.flip(t_v, dims=[3])
                elif idx == 2:
                    t_v = torch.flip(t_v, dims=[2])
                elif idx == 3:
                    t_v = torch.flip(t_v, dims=[2, 3])
                preds_tta.append(t_v)
            logits = torch.stack(preds_tta, dim=0).mean(dim=0)
            loss = cast(torch.Tensor, criterion(logits, y_dev))
        else:
            outputs, _ = _forward_model(model, x_dev, infer_size=infer_size, return_aux=use_aux)
            loss = cast(torch.Tensor, criterion(outputs, y_dev))
            logits = (
                outputs["seg_logits"]
                if isinstance(outputs, dict)
                else cast(torch.Tensor, outputs)
            )

        total_loss += float(loss.item())
        n_batches += 1

        logits_np = logits.float().cpu().numpy()
        gt_np = y.numpy() > 0.5
        batch_sz = logits_np.shape[0]
        pred_b = np.zeros_like(gt_np, dtype=bool)
        for sample_idx in range(batch_sz):
            for cls_idx, cls_name in enumerate(CLASSES):
                raw_m = logits_np[sample_idx, cls_idx] >= logit_thresh
                pred_b[sample_idx, cls_idx] = filter_small_components(
                    raw_m, int(area_cfg.get(cls_name, 0))
                )

        local_pred_areas.append(pred_b.sum(axis=(2, 3)).astype(np.int64))
        local_gt_areas.append(gt_np.sum(axis=(2, 3)).astype(np.int64))
        local_inter_areas.append((pred_b & gt_np).sum(axis=(2, 3)).astype(np.int64))

    pred_local = (
        np.concatenate(local_pred_areas, axis=0)
        if local_pred_areas
        else np.empty((0, len(CLASSES)), dtype=np.int64)
    )
    gt_local = (
        np.concatenate(local_gt_areas, axis=0)
        if local_gt_areas
        else np.empty((0, len(CLASSES)), dtype=np.int64)
    )
    inter_local = (
        np.concatenate(local_inter_areas, axis=0)
        if local_inter_areas
        else np.empty((0, len(CLASSES)), dtype=np.int64)
    )

    if _is_dist():
        payload = {
            "pred": pred_local,
            "gt": gt_local,
            "inter": inter_local,
            "loss_sum": total_loss,
            "batches": n_batches,
        }
        gathered: list[dict[str, Any]] = [{} for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered, payload)
        pred_all = np.concatenate([g["pred"] for g in gathered], axis=0)
        gt_all = np.concatenate([g["gt"] for g in gathered], axis=0)
        inter_all = np.concatenate([g["inter"] for g in gathered], axis=0)
        val_loss = sum(float(g["loss_sum"]) for g in gathered) / max(
            sum(int(g["batches"]) for g in gathered), 1
        )
    else:
        pred_all, gt_all, inter_all = pred_local, gt_local, inter_local
        val_loss = total_loss / max(n_batches, 1)

    if pred_all.shape[0] == 0:
        raise ValueError("Validation loader yielded zero samples")

    metrics = compute_metric_from_areas(pred_all, gt_all, inter_all)
    metrics["val_loss"] = float(val_loss)
    return metrics


def _build_optimizer_and_scheduler(
    model: nn.Module,
    cfg: PipelineConfig,
    remaining_epochs: int,
) -> tuple[AdamW, LRScheduler]:
    param_groups = build_llrd_param_groups(
        model,
        base_lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        layer_decay=cfg.train.layer_decay,
    )
    optimizer = AdamW(param_groups)
    scheduler: LRScheduler = CosineAnnealingLR(optimizer, T_max=max(remaining_epochs, 1))
    return optimizer, scheduler


def train_v2(
    cfg: PipelineConfig,
    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    model: nn.Module | None = None,
    device: torch.device | None = None,
    local_rank: int = 0,
) -> dict[str, Any]:
    """Run resumable single-GPU/CPU or multi-GPU DDP training with atomic checkpointing."""
    rank = _rank()
    seed_everything(cfg.seed + rank)
    dev = device if device is not None else resolve_device(cfg.inference.device)
    amp_dtype = _resolve_amp_dtype(cfg.train.amp_dtype)

    base_model = (
        model
        if model is not None
        else build_model(
            arch=cfg.model.arch,
            backbone=cfg.model.backbone,
            pretrained=cfg.model.pretrained,
            in_chans=cfg.model.in_chans,
            num_classes=cfg.model.num_classes,
            base_channels=cfg.model.base_channels,
            decoder_channels=cfg.model.decoder_channels,
            drop_path_rate=cfg.model.drop_path_rate,
            grad_checkpointing=cfg.model.grad_checkpointing,
        )
    )
    base_model.to(dev)

    output_dir = Path(cfg.train.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = output_dir / "last_ckpt.pt"
    best_ckpt_path = output_dir / "best_ckpt.pt"
    history_path = output_dir / "metrics_history.json"

    freeze_epochs = cfg.train.freeze_backbone_epochs
    if freeze_epochs > 0:
        set_backbone_trainable(base_model, False)

    active_model: nn.Module = base_model
    if _is_dist():
        active_model = nn.parallel.DistributedDataParallel(
            base_model,
            device_ids=[local_rank] if dev.type == "cuda" else None,
            output_device=local_rank if dev.type == "cuda" else None,
            find_unused_parameters=(freeze_epochs > 0),
        )

    ema = (
        ModelEMA(active_model, decay=cfg.train.ema_decay)
        if cfg.train.ema_decay is not None
        else None
    )
    criterion = build_loss(cfg.loss).to(dev)
    scaler = torch.amp.GradScaler(
        dev.type,
        enabled=(cfg.train.use_amp and dev.type == "cuda" and amp_dtype == torch.float16),
    )

    start_epoch = 1
    best_score = -1.0
    history: list[dict[str, Any]] = []

    resumed_state: dict[str, Any] | None = None
    if cfg.train.resume and last_ckpt_path.exists():
        resumed_state = cast(
            dict[str, Any],
            torch.load(str(last_ckpt_path), map_location=dev, weights_only=True),
        )
        _unwrap_model(active_model).load_state_dict(resumed_state["model"], strict=True)
        if ema is not None and "ema" in resumed_state and resumed_state["ema"] is not None:
            ema.load_state_dict(resumed_state["ema"])
        start_epoch = int(resumed_state["epoch"]) + 1
        best_score = float(resumed_state["best_score"])
        history = list(resumed_state.get("history", []))
        if "scaler" in resumed_state and scaler.is_enabled():
            scaler.load_state_dict(resumed_state["scaler"])

    is_backbone_frozen = start_epoch <= freeze_epochs
    set_backbone_trainable(active_model, not is_backbone_frozen)
    remaining_for_stage = (
        freeze_epochs - start_epoch + 1
        if is_backbone_frozen
        else cfg.train.epochs - start_epoch + 1
    )
    optimizer, scheduler = _build_optimizer_and_scheduler(
        active_model, cfg, remaining_epochs=remaining_for_stage
    )
    if resumed_state is not None and "optimizer" in resumed_state:
        saved_epoch = int(resumed_state["epoch"])
        if saved_epoch != freeze_epochs:
            optimizer.load_state_dict(resumed_state["optimizer"])
            scheduler.load_state_dict(resumed_state["scheduler"])

    for epoch in range(start_epoch, cfg.train.epochs + 1):
        if epoch == freeze_epochs + 1 and freeze_epochs > 0:
            set_backbone_trainable(active_model, True)
            optimizer, scheduler = _build_optimizer_and_scheduler(
                active_model,
                cfg,
                remaining_epochs=cfg.train.epochs - epoch + 1,
            )

        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)

        epoch_lr_head = float(optimizer.param_groups[-1]["lr"])
        epoch_lr_backbone = float(optimizer.param_groups[0]["lr"])

        train_loss = train_one_epoch_v2(
            model=active_model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=dev,
            scaler=scaler,
            infer_size=cfg.train.infer_size,
            use_amp=cfg.train.use_amp,
            amp_dtype=amp_dtype,
            grad_accum_steps=cfg.train.grad_accum_steps,
            grad_clip_norm=cfg.train.grad_clip_norm,
            ema=ema,
        )
        scheduler.step()

        eval_target = ema.ema if ema is not None else active_model
        val_metrics = evaluate_v2(
            model=eval_target,
            loader=val_loader,
            criterion=criterion,
            device=dev,
            infer_size=cfg.inference.infer_size,
            use_tta=cfg.inference.use_tta,
            logit_thresh=cfg.inference.logit_thresh,
            min_area=cfg.inference.min_area,
        )

        record: dict[str, Any] = {
            "epoch": epoch,
            "lr_head": epoch_lr_head,
            "lr_backbone": epoch_lr_backbone,
            "train_loss": float(train_loss),
            **val_metrics,
        }
        history.append(record)

        if rank == 0:
            score = float(val_metrics["score"])
            err = val_metrics["error_decomposition"]
            print(
                f"[Epoch {epoch:02d}/{cfg.train.epochs:02d}] "
                f"loss={train_loss:.4f} val_loss={val_metrics['val_loss']:.4f} "
                f"score={score:.5f} fg_dice={val_metrics['fg_dice']:.4f} "
                f"spec={val_metrics['empty_spec']:.4f} macro_f1={val_metrics['macro_f1']:.4f} "
                f"tp_dice={err['tp_boundary']['mean_dice']:.4f} "
                f"fn={err['fn_missed']['count']} fp={err['fp_empty']['count']}"
            )
            if score > best_score:
                best_score = score
                atomic_torch_save(
                    {
                        "model": _unwrap_model(eval_target).state_dict(),
                        "epoch": epoch,
                        "val_score": best_score,
                        "arch": cfg.model.arch,
                        "backbone": cfg.model.backbone,
                        "decoder_channels": list(cfg.model.decoder_channels),
                    },
                    best_ckpt_path,
                )

            atomic_torch_save(
                {
                    "model": _unwrap_model(active_model).state_dict(),
                    "ema": ema.state_dict() if ema is not None else None,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                    "epoch": epoch,
                    "best_score": best_score,
                    "history": history,
                    "arch": cfg.model.arch,
                    "backbone": cfg.model.backbone,
                },
                last_ckpt_path,
            )

    summary: dict[str, Any] = {
        "arch": cfg.model.arch,
        "backbone": cfg.model.backbone,
        "fold": cfg.train.fold,
        "epochs": cfg.train.epochs,
        "start_epoch": start_epoch,
        "best_val_score": best_score,
        "best_checkpoint": str(best_ckpt_path),
        "last_checkpoint": str(last_ckpt_path),
        "history": history,
    }
    if rank == 0:
        history_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
