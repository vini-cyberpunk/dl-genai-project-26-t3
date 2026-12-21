"""2xT4 DDP training launcher for SurfaceGuard v2 (`torchrun --nproc_per_node=2 scripts/train_ddp.py`)."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.distributed as dist
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from surfaceguard.config import load_config  # noqa: E402
from surfaceguard.constants import NUM_CLASSES  # noqa: E402
from surfaceguard.data.dataset import SurfaceDataset, build_rle_lookup, seed_worker  # noqa: E402
from surfaceguard.training.trainer import resolve_device  # noqa: E402
from surfaceguard.training.trainer_v2 import train_v2  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train UnifiedStripBoundaryNet with single-node DDP.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config under configs/v2/")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--train-csv", type=str, default=None)
    parser.add_argument("--train-images-dir", type=str, default=None)
    parser.add_argument("--folds-csv", type=str, default=None)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--max-runtime-minutes", type=float, default=None)
    parser.add_argument("--save-last-ckpt-every", type=int, default=None)
    parser.add_argument("--rare-oversample-a", type=int, default=None)
    parser.add_argument("--rare-oversample-b", type=int, default=None)
    parser.add_argument("--train-subset-frac", type=float, default=None)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=None)
    parser.add_argument("--use-highres-stem", dest="use_highres_stem", action="store_true", default=None)
    parser.add_argument("--no-highres-stem", dest="use_highres_stem", action="store_false")
    parser.add_argument("--use-input-norm", dest="use_input_norm", action="store_true", default=None)
    parser.add_argument("--no-input-norm", dest="use_input_norm", action="store_false")
    parser.add_argument(
        "--use-multiscale-presence",
        dest="use_multiscale_presence",
        action="store_true",
        default=None,
    )
    parser.add_argument("--no-multiscale-presence", dest="use_multiscale_presence", action="store_false")
    parser.add_argument("--vit-layer-mode", choices=["last4", "spaced"], default=None)
    parser.add_argument("--head-mode", choices=["sigmoid4", "softmax5"], default=None)
    parser.add_argument(
        "--pos-weight",
        type=str,
        default=None,
        help="Comma-separated positive class weights (e.g. '4.0,8.0,1.0,2.0').",
    )
    parser.add_argument(
        "--dice-class-weights",
        type=str,
        default=None,
        help="Comma-separated per-class PresentDice weights (e.g. '1.8,3.0,1.0,1.4').",
    )
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false", default=None)
    return parser


def _parse_float_tuple(raw: str, flag_name: str, expected_len: int = NUM_CLASSES) -> tuple[float, ...]:
    parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if len(parts) != expected_len:
        raise ValueError(
            f"{flag_name} must contain {expected_len} comma-separated floats, got {raw!r}"
        )
    values = tuple(float(tok) for tok in parts)
    if any(v <= 0.0 for v in values):
        raise ValueError(f"All values in {flag_name} must be strictly positive, got {values}")
    return values


def _stratified_subset_ids(
    train_ids: list[str],
    train_df: pd.DataFrame,
    frac: float,
    seed: int,
) -> list[str]:
    if not (0.0 < frac <= 1.0):
        raise ValueError(f"--train-subset-frac must be in (0, 1], got {frac}")
    if frac == 1.0:
        return train_ids

    df = train_df.assign(
        image_id=train_df["image_id"].astype(str),
        has_defect=train_df["mask_rle"].fillna("").astype(str).str.strip() != "",
    )
    any_pos = df.groupby("image_id")["has_defect"].any()
    c_pos = df.loc[df["defect_type"] == "defect_c"].groupby("image_id")["has_defect"].any()

    labels: list[int] = []
    for img_id in train_ids:
        if bool(c_pos.get(img_id, False)):
            labels.append(2)
        elif bool(any_pos.get(img_id, False)):
            labels.append(1)
        else:
            labels.append(0)

    counts = pd.Series(labels).value_counts()
    if len(counts) > 1 and int(counts.min()) >= 2:
        splitter = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=seed)
        keep_idx, _ = next(splitter.split(train_ids, labels))
        return [train_ids[int(i)] for i in sorted(keep_idx.tolist())]

    rng = torch.Generator().manual_seed(seed)
    n_keep = max(1, int(round(len(train_ids) * frac)))
    perm = torch.randperm(len(train_ids), generator=rng)[:n_keep].tolist()
    return [train_ids[int(i)] for i in sorted(perm)]


def _apply_rare_class_oversampling(
    train_ids: list[str],
    train_df: pd.DataFrame,
    repeat_a: int,
    repeat_b: int,
) -> list[str]:
    if repeat_a < 1 or repeat_b < 1:
        raise ValueError(
            f"rare oversample factors must be >= 1, got repeat_a={repeat_a}, repeat_b={repeat_b}"
        )
    if repeat_a == 1 and repeat_b == 1:
        return list(train_ids)

    df = train_df.assign(
        image_id=train_df["image_id"].astype(str),
        has_defect=train_df["mask_rle"].fillna("").astype(str).str.strip() != "",
    )
    b_ids = set(df.loc[(df["defect_type"] == "defect_b") & df["has_defect"], "image_id"].tolist())
    a_ids = set(df.loc[(df["defect_type"] == "defect_a") & df["has_defect"], "image_id"].tolist())

    oversampled: list[str] = []
    for img_id in train_ids:
        key = str(img_id)
        if key in b_ids:
            oversampled.extend([key] * repeat_b)
        elif key in a_ids:
            oversampled.extend([key] * repeat_a)
        else:
            oversampled.append(key)
    return oversampled


def _init_distributed() -> tuple[bool, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(minutes=30))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            return True, local_rank, world_size, torch.device(f"cuda:{local_rank}")
        return True, local_rank, world_size, torch.device("cpu")
    return False, 0, 1, resolve_device("auto")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides: dict[str, Any] = {"data": {}, "model": {}, "loss": {}, "train": {}}
    if args.data_dir is not None:
        overrides["data"]["data_dir"] = args.data_dir
    if args.train_csv is not None:
        overrides["data"]["train_csv"] = args.train_csv
    if args.train_images_dir is not None:
        overrides["data"]["train_images_dir"] = args.train_images_dir
    if args.folds_csv is not None:
        overrides["data"]["folds_csv"] = args.folds_csv
    if args.fold is not None:
        overrides["train"]["fold"] = args.fold
    if args.epochs is not None:
        overrides["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["train"]["batch_size"] = args.batch_size
    if args.grad_accum_steps is not None:
        overrides["train"]["grad_accum_steps"] = args.grad_accum_steps
    if args.lr is not None:
        overrides["train"]["lr"] = args.lr
    if args.output_dir is not None:
        overrides["train"]["output_dir"] = args.output_dir
    if args.resume is not None:
        overrides["train"]["resume"] = args.resume
    if args.max_runtime_minutes is not None:
        overrides["train"]["max_runtime_minutes"] = args.max_runtime_minutes
    if args.save_last_ckpt_every is not None:
        overrides["train"]["save_last_ckpt_every"] = args.save_last_ckpt_every
    if args.rare_oversample_a is not None:
        overrides["train"]["rare_oversample_a"] = args.rare_oversample_a
    if args.rare_oversample_b is not None:
        overrides["train"]["rare_oversample_b"] = args.rare_oversample_b
    if args.freeze_backbone_epochs is not None:
        overrides["train"]["freeze_backbone_epochs"] = args.freeze_backbone_epochs
    if args.use_highres_stem is not None:
        overrides["model"]["use_highres_stem"] = args.use_highres_stem
    if args.use_input_norm is not None:
        overrides["model"]["use_input_norm"] = args.use_input_norm
    if args.use_multiscale_presence is not None:
        overrides["model"]["use_multiscale_presence"] = args.use_multiscale_presence
    if args.vit_layer_mode is not None:
        overrides["model"]["vit_layer_mode"] = args.vit_layer_mode
    if args.head_mode is not None:
        overrides["model"]["head_mode"] = args.head_mode
    if args.pos_weight is not None:
        overrides["loss"]["pos_weight"] = _parse_float_tuple(args.pos_weight, "--pos-weight")
    if args.dice_class_weights is not None:
        overrides["loss"]["dice_class_weights"] = _parse_float_tuple(
            args.dice_class_weights, "--dice-class-weights"
        )
    if args.pretrained is not None:
        overrides["model"]["pretrained"] = args.pretrained

    cfg = load_config(args.config, overrides={k: v for k, v in overrides.items() if v})
    is_ddp, local_rank, world_size, device = _init_distributed()

    try:
        train_df = pd.read_csv(cfg.data.train_csv, keep_default_na=False)
        folds_df = pd.read_csv(cfg.data.folds_csv)
        fold_col = "fold_balanced" if "fold_balanced" in folds_df.columns else "fold"
        train_ids = folds_df.loc[folds_df[fold_col] != cfg.train.fold, "image_id"].astype(str).tolist()
        val_ids = folds_df.loc[folds_df[fold_col] == cfg.train.fold, "image_id"].astype(str).tolist()
        if args.train_subset_frac is not None:
            train_ids = _stratified_subset_ids(
                train_ids=train_ids,
                train_df=train_df,
                frac=args.train_subset_frac,
                seed=cfg.seed,
            )
            if local_rank == 0:
                print(
                    f"[Subset] Using stratified fraction {args.train_subset_frac:.3f}: "
                    f"{len(train_ids)} train images"
                )
        orig_train_count = len(train_ids)
        train_ids = _apply_rare_class_oversampling(
            train_ids=train_ids,
            train_df=train_df,
            repeat_a=cfg.train.rare_oversample_a,
            repeat_b=cfg.train.rare_oversample_b,
        )
        if local_rank == 0 and len(train_ids) != orig_train_count:
            print(
                f"[Oversample] train_ids {orig_train_count} -> {len(train_ids)} "
                f"(defect_a x{cfg.train.rare_oversample_a}, defect_b x{cfg.train.rare_oversample_b})"
            )
        rle_map = build_rle_lookup(train_df)

        shape = (cfg.data.image_height, cfg.data.image_width)
        train_ds = SurfaceDataset(
            train_ids, rle_map, cfg.data.train_images_dir, image_shape=shape, augment=cfg.train.augment, seed=cfg.seed + local_rank
        )
        val_ds = SurfaceDataset(
            val_ids, rle_map, cfg.data.train_images_dir, image_shape=shape, augment=False, seed=cfg.seed
        )

        train_sampler: DistributedSampler[tuple[torch.Tensor, torch.Tensor]] | None = (
            DistributedSampler(train_ds, num_replicas=world_size, rank=local_rank, shuffle=True, seed=cfg.seed)
            if is_ddp
            else None
        )
        val_sampler: DistributedSampler[tuple[torch.Tensor, torch.Tensor]] | None = (
            DistributedSampler(val_ds, num_replicas=world_size, rank=local_rank, shuffle=False)
            if is_ddp
            else None
        )

        pin = device.type == "cuda"
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.train.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=cfg.train.num_workers,
            pin_memory=pin,
            drop_last=is_ddp,
            worker_init_fn=seed_worker,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg.train.batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=cfg.train.num_workers,
            pin_memory=pin,
        )

        summary = train_v2(
            cfg,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            local_rank=local_rank,
        )
        if local_rank == 0:
            print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
