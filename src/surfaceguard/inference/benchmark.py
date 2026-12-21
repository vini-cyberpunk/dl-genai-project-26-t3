"""Inference latency, throughput, and memory footprint benchmarking engine."""

from __future__ import annotations

import json
import os
import resource
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from surfaceguard.constants import H, W
from surfaceguard.inference.predictor import SurfaceGuardPredictor


def _synthetic_strip_u8(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    strip = np.clip(115.0 + rng.normal(0.0, 6.0, size=(H, W)), 0.0, 255.0).astype(np.uint8)
    strip[48:50, 140:380] = 70
    return strip


def benchmark_inference(
    model: nn.Module,
    model_info: dict[str, Any],
    infer_size: tuple[int, int] = (224, 1344),
    use_tta: bool = False,
    apply_ramp: bool = False,
    device: str | torch.device = "cpu",
    warmup_runs: int = 3,
    timed_runs: int = 15,
) -> dict[str, Any]:
    """Measure warmup-excluded per-strip inference latency, throughput, and peak memory."""
    dev = torch.device(device)
    predictor = SurfaceGuardPredictor(
        model=model,
        model_info=model_info,
        device=dev,
        default_infer_size=infer_size,
        default_use_tta=use_tta,
    )
    strip = _synthetic_strip_u8()

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    for _ in range(max(warmup_runs, 0)):
        predictor.predict(strip, infer_size=infer_size, use_tta=use_tta, apply_ramp=apply_ramp)

    latencies_ms: list[float] = []
    t_batch_start = time.perf_counter()
    for _ in range(max(timed_runs, 1)):
        res = predictor.predict(
            strip, infer_size=infer_size, use_tta=use_tta, apply_ramp=apply_ramp
        )
        latencies_ms.append(float(res.latency_ms))
    total_wall_s = max(time.perf_counter() - t_batch_start, 1e-9)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    # Linux reports ru_maxrss in KiB.
    peak_rss_mb = round(float(ru.ru_maxrss) / 1024.0, 2)
    cuda_peak_mb = (
        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2), 2)
        if dev.type == "cuda"
        else 0.0
    )

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model": model_info,
        "runtime": {
            "device": str(dev),
            "infer_size": list(infer_size),
            "use_tta": use_tta,
            "apply_ramp": apply_ramp,
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "torch_version": torch.__version__,
            "cpu_count": os.cpu_count(),
        },
        "latency_ms": {
            "mean": round(float(np.mean(lat_arr)), 3),
            "median": round(float(np.median(lat_arr)), 3),
            "p95": round(float(np.percentile(lat_arr, 95)), 3),
            "min": round(float(np.min(lat_arr)), 3),
            "max": round(float(np.max(lat_arr)), 3),
        },
        "throughput_img_per_s": round(float(len(lat_arr) / total_wall_s), 3),
        "memory": {
            "peak_rss_mb": peak_rss_mb,
            "cuda_peak_allocated_mb": cuda_peak_mb,
        },
    }


def write_benchmark_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Persist benchmark metrics JSON cleanly to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return out
