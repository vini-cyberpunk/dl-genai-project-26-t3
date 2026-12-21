"""Fast Kaggle 2xT4 GPU verification for v2 configs (VRAM, fp16 stability, step speed, no_sync)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from surfaceguard.config import load_config  # noqa: E402
from surfaceguard.data.dataset import SurfaceDataset, build_rle_lookup, seed_worker  # noqa: E402
from surfaceguard.models.registry import build_model  # noqa: E402
from surfaceguard.models.unified_boundary_net import UnifiedStripBoundaryNet  # noqa: E402
from surfaceguard.training.losses import UnifiedBoundaryLoss, build_loss  # noqa: E402
from surfaceguard.training.optim import (  # noqa: E402
    ModelEMA,
    build_llrd_param_groups,
    set_backbone_trainable,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark real pretrained v2 models on GPU (VRAM, fp16 NaN count, speed, no_sync)."
    )
    parser.add_argument("--configs", nargs="+", required=True, help="One or more v2 YAML config paths.")
    parser.add_argument("--train-csv", type=str, default="./data/train.csv")
    parser.add_argument("--train-images-dir", type=str, default="./data/train")
    parser.add_argument("--folds-csv", type=str, default="./configs/v2/folds.csv")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--test-no-sync", action="store_true", default=False)
    return parser


def _init_dist() -> tuple[bool, int, int, torch.device]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for scripts/verify_v2_gpu.py")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    return world_size > 1, local_rank, world_size, torch.device(f"cuda:{local_rank}")


def _forward_and_loss(
    model: nn.Module,
    raw_model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
    infer_size: tuple[int, int],
    use_aux: bool,
) -> torch.Tensor:
    target_hw = (x.shape[2], x.shape[3])
    x_in = (
        F.interpolate(x, size=infer_size, mode="bilinear", align_corners=False)
        if infer_size != target_hw
        else x
    )
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
        if use_aux and isinstance(raw_model, UnifiedStripBoundaryNet):
            out = cast(dict[str, torch.Tensor], model(x_in, return_aux=True))
            seg = out["seg_logits"]
            bnd = out.get("boundary_logits")
            if seg.shape[2:] != target_hw:
                seg = F.interpolate(seg, size=target_hw, mode="bilinear", align_corners=False)
            if bnd is not None and bnd.shape[2:] != target_hw:
                bnd = F.interpolate(bnd, size=target_hw, mode="bilinear", align_corners=False)
            outputs: torch.Tensor | dict[str, torch.Tensor] = {
                "seg_logits": seg,
                "presence_logits": out["presence_logits"],
                **({"boundary_logits": bnd} if bnd is not None else {}),
            }
        else:
            logits = cast(torch.Tensor, model(x_in))
            if logits.shape[2:] != target_hw:
                logits = F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)
            outputs = logits

    with torch.amp.autocast(device_type="cuda", enabled=False):
        out_f32: torch.Tensor | dict[str, torch.Tensor] = (
            {k: v.float() for k, v in outputs.items()}
            if isinstance(outputs, dict)
            else outputs.float()
        )
        return cast(torch.Tensor, criterion(out_f32, y.float()))


def _verify_one_config(
    cfg_path: str,
    train_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    rle_map: dict[tuple[str, str], str],
    train_images_dir: str,
    steps: int,
    test_no_sync: bool,
    is_ddp: bool,
    local_rank: int,
    world_size: int,
    device: torch.device,
) -> dict[str, Any]:
    cfg = load_config(
        cfg_path,
        overrides={
            "data": {
                "train_images_dir": train_images_dir,
            }
        },
    )
    fold_col = "fold_balanced" if "fold_balanced" in folds_df.columns else "fold"
    all_train_ids = folds_df.loc[folds_df[fold_col] != cfg.train.fold, "image_id"].astype(str).tolist()
    needed = max(cfg.train.batch_size * world_size * 4, cfg.train.batch_size * world_size)
    subset_ids = all_train_ids[: min(len(all_train_ids), needed)]

    shape = (cfg.data.image_height, cfg.data.image_width)
    ds = SurfaceDataset(
        subset_ids,
        rle_map,
        cfg.data.train_images_dir,
        image_shape=shape,
        augment=cfg.train.augment,
        seed=cfg.seed + local_rank,
    )
    sampler: DistributedSampler[tuple[torch.Tensor, torch.Tensor]] | None = (
        DistributedSampler(ds, num_replicas=world_size, rank=local_rank, shuffle=True, seed=cfg.seed)
        if is_ddp
        else None
    )
    loader = DataLoader(
        ds,
        batch_size=cfg.train.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=min(cfg.train.num_workers, 2),
        pin_memory=True,
        drop_last=True,
        worker_init_fn=seed_worker,
    )

    base_model = build_model(
        arch=cfg.model.arch,
        backbone=cfg.model.backbone,
        pretrained=cfg.model.pretrained,
        in_chans=cfg.model.in_chans,
        num_classes=cfg.model.num_classes,
        base_channels=cfg.model.base_channels,
        decoder_channels=cfg.model.decoder_channels,
        drop_path_rate=cfg.model.drop_path_rate,
        grad_checkpointing=cfg.model.grad_checkpointing,
        use_highres_stem=cfg.model.use_highres_stem,
        use_multiscale_presence=cfg.model.use_multiscale_presence,
        use_input_norm=cfg.model.use_input_norm,
        vit_layer_mode=cfg.model.vit_layer_mode,
        head_mode=cfg.model.head_mode,
    ).to(device)
    set_backbone_trainable(base_model, True)

    active_model: nn.Module = base_model
    if is_ddp:
        active_model = nn.parallel.DistributedDataParallel(
            base_model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False,
        )
    ema = ModelEMA(active_model, decay=cfg.train.ema_decay or 0.995)
    criterion = build_loss(cfg.loss).to(device)
    use_aux = isinstance(criterion, UnifiedBoundaryLoss)
    optimizer = AdamW(
        build_llrd_param_groups(
            active_model,
            base_lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
            layer_decay=cfg.train.layer_decay,
        )
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    active_model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    data_iter = iter(loader)
    infer_size = cfg.train.infer_size
    non_finite_steps = 0

    def _next_batch() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal data_iter
        try:
            xb, yb = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            xb, yb = next(data_iter)
        return xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)

    torch.cuda.synchronize(device)
    t_start = time.monotonic()
    for _ in range(steps):
        xb, yb = _next_batch()
        loss = _forward_and_loss(
            model=active_model,
            raw_model=base_model,
            x=xb,
            y=yb,
            criterion=criterion,
            infer_size=infer_size,
            use_aux=use_aux,
        )
        loss_ok = bool(torch.isfinite(loss).item())
        if is_ddp:
            ok_t = torch.tensor(1 if loss_ok else 0, device=device, dtype=torch.int32)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
            loss_ok = int(ok_t.item()) == 1

        if not loss_ok:
            optimizer.zero_grad(set_to_none=True)
            non_finite_steps += 1
            continue

        prev_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        if cfg.train.grad_clip_norm is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(active_model.parameters(), cfg.train.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if scaler.get_scale() < prev_scale:
            non_finite_steps += 1
        else:
            ema.update(active_model)

    torch.cuda.synchronize(device)
    elapsed = time.monotonic() - t_start
    sec_per_step = elapsed / max(steps, 1)
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0**3))

    no_sync_ok: bool | None = None
    if test_no_sync and is_ddp:
        ddp_model = cast(nn.parallel.DistributedDataParallel, active_model)
        try:
            xb1, yb1 = _next_batch()
            with ddp_model.no_sync():
                l1 = _forward_and_loss(
                    model=ddp_model,
                    raw_model=base_model,
                    x=xb1,
                    y=yb1,
                    criterion=criterion,
                    infer_size=infer_size,
                    use_aux=use_aux,
                )
                scaler.scale(l1 / 2.0).backward()
            xb2, yb2 = _next_batch()
            l2 = _forward_and_loss(
                model=ddp_model,
                raw_model=base_model,
                x=xb2,
                y=yb2,
                criterion=criterion,
                infer_size=infer_size,
                use_aux=use_aux,
            )
            scaler.scale(l2 / 2.0).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            no_sync_ok = True
        except RuntimeError:
            optimizer.zero_grad(set_to_none=True)
            no_sync_ok = False

    if is_ddp:
        mem_t = torch.tensor(peak_vram_gb, device=device, dtype=torch.float32)
        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
        peak_vram_gb = float(mem_t.item())
        nf_t = torch.tensor(non_finite_steps, device=device, dtype=torch.int32)
        dist.all_reduce(nf_t, op=dist.ReduceOp.MAX)
        non_finite_steps = int(nf_t.item())

    steps_per_epoch = len(all_train_ids) / max(cfg.train.batch_size * world_size, 1)
    est_unfrozen_epoch_min = (steps_per_epoch * sec_per_step) / 60.0

    result: dict[str, Any] = {
        "config": cfg_path,
        "backbone": cfg.model.backbone,
        "batch_size": cfg.train.batch_size,
        "world_size": world_size,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "non_finite_steps": int(non_finite_steps),
        "sec_per_step": round(sec_per_step, 4),
        "est_unfrozen_epoch_min": round(est_unfrozen_epoch_min, 2),
        "no_sync_ok": no_sync_ok,
    }

    del ema, optimizer, scaler, active_model, base_model, criterion
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.steps <= 0:
        raise ValueError(f"--steps must be positive, got {args.steps}")

    is_ddp, local_rank, world_size, device = _init_dist()
    try:
        train_df = pd.read_csv(args.train_csv, keep_default_na=False)
        folds_df = pd.read_csv(args.folds_csv)
        rle_map = build_rle_lookup(train_df)

        results: list[dict[str, Any]] = []
        for cfg_path in args.configs:
            res = _verify_one_config(
                cfg_path=cfg_path,
                train_df=train_df,
                folds_df=folds_df,
                rle_map=rle_map,
                train_images_dir=args.train_images_dir,
                steps=args.steps,
                test_no_sync=args.test_no_sync,
                is_ddp=is_ddp,
                local_rank=local_rank,
                world_size=world_size,
                device=device,
            )
            results.append(res)
            if is_ddp:
                dist.barrier()

        if local_rank == 0:
            print(json.dumps(results, indent=2))
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
