"""Inference, safe checkpoint loading, overlay rendering, and latency benchmarking."""

from surfaceguard.inference.benchmark import benchmark_inference, write_benchmark_report
from surfaceguard.inference.checkpoint import (
    cache_path_for_url,
    download_checkpoint,
    infer_arch_and_backbone,
    inspect_checkpoint_arch,
    load_best_model,
    safe_torch_load,
    unwrap_state_dict,
)
from surfaceguard.inference.predictor import (
    PredictionResult,
    SurfaceGuardPredictor,
    predict_logits,
    render_overlay,
)

__all__ = [
    "PredictionResult",
    "SurfaceGuardPredictor",
    "benchmark_inference",
    "cache_path_for_url",
    "download_checkpoint",
    "infer_arch_and_backbone",
    "inspect_checkpoint_arch",
    "load_best_model",
    "predict_logits",
    "render_overlay",
    "safe_torch_load",
    "unwrap_state_dict",
    "write_benchmark_report",
]
