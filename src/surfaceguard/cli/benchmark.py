"""CLI entrypoint for latency & memory benchmarking (`surfaceguard-benchmark`)."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence

from surfaceguard.inference.benchmark import benchmark_inference, write_benchmark_report
from surfaceguard.inference.checkpoint import download_checkpoint, load_best_model
from surfaceguard.models.registry import (
    build_model,
    count_parameters,
    count_parameters_millions,
    normalize_arch_name,
)
from surfaceguard.training.trainer import resolve_device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark SurfaceGuard inference latency and emit serving_benchmark.json."
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Local .pt/.pth checkpoint path")
    parser.add_argument(
        "--model-url",
        type=str,
        default=None,
        help="Remote checkpoint URL (e.g. Hugging Face .pt link; falls back to MODEL_URL env)",
    )
    parser.add_argument("--cache-dir", type=str, default=None, help="URL-hashed checkpoint cache dir")
    parser.add_argument("--arch", type=str, default="strip_scse_plus_unet")
    parser.add_argument("--backbone", type=str, default=None, help="Optional backbone override")
    parser.add_argument("--infer-size", type=int, nargs=2, default=[224, 1344], metavar=("H", "W"))
    parser.add_argument("--tta", action="store_true", help="Enable 4-view flip TTA")
    parser.add_argument("--apply-ramp", action="store_true", help="Include 4-boundary ramp post-processing")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=25)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default="artifacts/serving_benchmark.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dev = resolve_device(args.device)

    ckpt_path = args.checkpoint
    if ckpt_path is None:
        url = args.model_url or os.environ.get("MODEL_URL", "").strip()
        if url:
            ckpt_path = download_checkpoint(url, cache_dir=args.cache_dir)

    if ckpt_path is not None:
        model, model_info = load_best_model(
            ckpt_path,
            backbone_override=args.backbone,
            device=dev,
        )
    else:
        canonical = normalize_arch_name(args.arch)
        backbone = args.backbone or "seresnext50_32x4d"
        model = build_model(arch=canonical, backbone=backbone, pretrained=False)
        model_info = {
            "arch": type(model).__name__,
            "canonical_arch": canonical,
            "backbone": "none" if canonical == "unet" else backbone,
            "params": count_parameters(model),
            "params_m": count_parameters_millions(model),
            "missing_keys": 0,
            "unexpected_keys": 0,
            "checkpoint_path": "synthetic_uninitialized",
        }

    report = benchmark_inference(
        model=model,
        model_info=model_info,
        infer_size=(int(args.infer_size[0]), int(args.infer_size[1])),
        use_tta=bool(args.tta),
        apply_ramp=bool(args.apply_ramp),
        device=dev,
        warmup_runs=args.warmup,
        timed_runs=args.runs,
    )
    out_path = write_benchmark_report(report, args.output)
    print(json.dumps(report, indent=2))
    print(f"Benchmark report saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
