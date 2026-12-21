"""CLI entrypoint for checkpoint fold evaluation and submission verification (`surfaceguard-eval`)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from surfaceguard.config import load_config
from surfaceguard.data.dataset import SurfaceDataset, build_rle_lookup, create_dataloader
from surfaceguard.data.rle import verify_submission_dataframe
from surfaceguard.inference.checkpoint import load_best_model
from surfaceguard.training.losses import build_loss
from surfaceguard.training.trainer import evaluate_model, resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint or verify a submission CSV.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pt checkpoint")
    parser.add_argument("--submission", type=str, default=None, help="Optional submission CSV to verify")
    parser.add_argument("--expected-rows", type=int, default=None)
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--tta", action="store_true", help="Enable 4-view flip TTA")
    parser.add_argument("--device", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.submission is not None:
        df = pd.read_csv(args.submission, keep_default_na=False)
        report = verify_submission_dataframe(df, expected_rows=args.expected_rows)
        print(json.dumps(report, indent=2))
        return 0

    if args.checkpoint is None:
        raise SystemExit("Provide either --checkpoint or --submission.")

    cfg = load_config(args.config if Path(args.config).exists() else None)
    fold = args.fold if args.fold is not None else cfg.train.fold
    device = resolve_device(args.device or cfg.inference.device)

    model, model_info = load_best_model(args.checkpoint, device=device)
    train_df = pd.read_csv(cfg.data.train_csv, keep_default_na=False)
    folds_df = pd.read_csv(cfg.data.folds_csv)
    fold_col = "fold_balanced" if "fold_balanced" in folds_df.columns else "fold"
    val_ids = folds_df.loc[folds_df[fold_col] == fold, "image_id"].astype(str).tolist()
    rle_map = build_rle_lookup(train_df)

    val_ds = SurfaceDataset(
        val_ids,
        rle_map,
        cfg.data.train_images_dir,
        image_shape=(cfg.data.image_height, cfg.data.image_width),
        augment=False,
    )
    val_loader = create_dataloader(val_ds, batch_size=cfg.train.batch_size, shuffle=False)
    criterion = build_loss(cfg.loss).to(device)
    metrics = evaluate_model(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        infer_size=cfg.inference.infer_size,
        use_tta=args.tta or cfg.inference.use_tta,
        logit_thresh=cfg.inference.logit_thresh,
        min_area=cfg.inference.min_area,
    )
    print(json.dumps({"model": model_info, "fold": fold, "metrics": metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
