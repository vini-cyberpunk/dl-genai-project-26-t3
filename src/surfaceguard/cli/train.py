"""CLI entrypoint for single-model SurfaceGuard training (`surfaceguard-train`)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from surfaceguard.config import load_config
from surfaceguard.data.dataset import SurfaceDataset, build_rle_lookup, create_dataloader
from surfaceguard.data.folds import build_group_aware_folds
from surfaceguard.training.trainer import fit, resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a single SurfaceGuard segmentation fold.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--train-csv", type=str, default=None)
    parser.add_argument("--train-images-dir", type=str, default=None)
    parser.add_argument("--folds-csv", type=str, default=None)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--arch", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--pretrained", action="store_true", default=None)
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    overrides: dict[str, Any] = {"data": {}, "model": {}, "train": {}, "inference": {}}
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
    if args.arch is not None:
        overrides["model"]["arch"] = args.arch
    if args.backbone is not None:
        overrides["model"]["backbone"] = args.backbone
    if args.pretrained is not None:
        overrides["model"]["pretrained"] = args.pretrained
    if args.epochs is not None:
        overrides["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        overrides["train"]["lr"] = args.lr
    if args.output_dir is not None:
        overrides["train"]["output_dir"] = args.output_dir
    if args.device is not None:
        overrides["inference"]["device"] = args.device

    clean_overrides = {k: v for k, v in overrides.items() if v}
    cfg = load_config(args.config if Path(args.config).exists() else None, overrides=clean_overrides)

    train_df = pd.read_csv(cfg.data.train_csv, keep_default_na=False)
    if cfg.data.folds_csv.exists():
        folds_df = pd.read_csv(cfg.data.folds_csv)
    else:
        folds_df = build_group_aware_folds(
            train_df,
            img_dir=cfg.data.train_images_dir,
            n_splits=cfg.data.n_splits,
            sim_thresh=cfg.data.coil_sim_threshold,
            seed=cfg.seed,
        )

    fold_col = "fold_balanced" if "fold_balanced" in folds_df.columns else "fold"
    train_ids = folds_df.loc[folds_df[fold_col] != cfg.train.fold, "image_id"].astype(str).tolist()
    val_ids = folds_df.loc[folds_df[fold_col] == cfg.train.fold, "image_id"].astype(str).tolist()
    rle_map = build_rle_lookup(train_df)

    shape = (cfg.data.image_height, cfg.data.image_width)
    train_ds = SurfaceDataset(
        train_ids, rle_map, cfg.data.train_images_dir, image_shape=shape, augment=cfg.train.augment, seed=cfg.seed
    )
    val_ds = SurfaceDataset(
        val_ids, rle_map, cfg.data.train_images_dir, image_shape=shape, augment=False, seed=cfg.seed
    )

    device = resolve_device(cfg.inference.device)
    pin = device.type == "cuda"
    train_loader = create_dataloader(
        train_ds, batch_size=cfg.train.batch_size, shuffle=True, num_workers=cfg.train.num_workers, pin_memory=pin
    )
    val_loader = create_dataloader(
        val_ds, batch_size=cfg.train.batch_size, shuffle=False, num_workers=cfg.train.num_workers, pin_memory=pin
    )

    summary = fit(cfg, train_loader=train_loader, val_loader=val_loader, device=device)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
