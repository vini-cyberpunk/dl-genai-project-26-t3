"""Secure checkpoint downloading, URL-hashed caching, and strict PyTorch loading."""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from surfaceguard.models.registry import (
    build_model,
    count_parameters,
    count_parameters_millions,
    normalize_arch_name,
)

_ALLOWED_SCHEMES = {"http", "https"}


def default_cache_dir() -> Path:
    """Return configurable checkpoint cache directory outside hardcoded system paths."""
    env_dir = os.environ.get("SURFACEGUARD_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path(tempfile.gettempdir()) / "surfaceguard_checkpoints"


def cache_path_for_url(url: str, cache_dir: str | Path | None = None) -> Path:
    """Derive a collision-free cache path from the SHA-256 digest of the checkpoint URL."""
    clean_url = url.strip()
    if not clean_url:
        raise ValueError("Checkpoint URL must not be empty")
    parsed = urllib.parse.urlparse(clean_url)
    suffix = Path(parsed.path).suffix.lower()
    if suffix not in {".pt", ".pth"}:
        suffix = ".pt"
    digest = hashlib.sha256(clean_url.encode("utf-8")).hexdigest()[:16]
    target_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    return target_dir / f"surfaceguard_{digest}{suffix}"


def download_checkpoint(
    url: str,
    cache_dir: str | Path | None = None,
    min_bytes: int = 1_000_000,
    timeout: float = 120.0,
    force: bool = False,
) -> str:
    """Download a checkpoint into a URL-hashed cache path with atomic write verification."""
    clean_url = url.strip()
    parsed = urllib.parse.urlparse(clean_url)
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES or not parsed.netloc:
        raise ValueError(
            f"Unsupported checkpoint URL '{url}': expected http:// or https:// URL"
        )

    cache_file = cache_path_for_url(clean_url, cache_dir=cache_dir)
    if not force and cache_file.exists() and cache_file.stat().st_size >= min_bytes:
        return str(cache_file)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = cache_file.with_name(f"{cache_file.name}.tmp.{os.getpid()}")
    request = urllib.request.Request(clean_url, headers={"User-Agent": "SurfaceGuard-AI/1.0"})

    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp, tmp_file.open("wb") as out:
            while chunk := resp.read(1024 * 1024):
                out.write(chunk)
        size = tmp_file.stat().st_size
        if size < min_bytes:
            raise ValueError(
                f"Downloaded checkpoint from '{clean_url}' is too small ({size} < {min_bytes} bytes)"
            )
        os.replace(tmp_file, cache_file)
    except Exception:
        if tmp_file.exists():
            tmp_file.unlink()
        raise

    return str(cache_file)


def safe_torch_load(ckpt_path: str | Path, device: str | torch.device = "cpu") -> Any:
    """Load a PyTorch checkpoint safely with weights_only=True."""
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(str(path), map_location=torch.device(device), weights_only=True)


def unwrap_state_dict(ckpt: Any) -> dict[str, torch.Tensor]:
    """Extract and normalize a PyTorch state_dict, stripping DDP 'module.' prefixes."""
    candidate = ckpt
    if isinstance(candidate, Mapping):
        for key in ("model", "state_dict", "model_state_dict", "net"):
            inner = candidate.get(key)
            if isinstance(inner, Mapping):
                candidate = inner
                break
    if not isinstance(candidate, Mapping):
        raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt).__name__}")

    cleaned: dict[str, torch.Tensor] = {}
    for key, val in candidate.items():
        if not isinstance(key, str) or not isinstance(val, torch.Tensor):
            raise ValueError(
                f"Expected tensor state_dict entries, found key={key!r} type={type(val).__name__}"
            )
        norm_key = key[7:] if key.startswith("module.") else key
        cleaned[norm_key] = val
    return cleaned


def inspect_checkpoint_arch(
    state_dict: Mapping[str, Any],
    fallback_backbone: str = "seresnext50_32x4d",
) -> tuple[str, str]:
    """Infer canonical architecture name and timm encoder backbone from state_dict keys."""
    keys = list(state_dict.keys())
    if any(k.startswith("edge_ref.") for k in keys):
        arch = "edge_contrast_plus_unet"
        prefix = "base.encoder."
    elif any(k.startswith("base.context.") for k in keys) and any(
        k.startswith("proj8.") or k.startswith("ref_head.") for k in keys
    ):
        arch = "strip_scse_hyper_plus_unet"
        prefix = "base.encoder."
    elif any(k.startswith("context.") for k in keys) and any(
        k.startswith("blocks.") or k.startswith("fuse.") for k in keys
    ):
        arch = "strip_scse_hyper_unet"
        prefix = "encoder."
    elif any(k.startswith("strip.") or k.startswith("ref_b1.") or k.startswith("ref_fuse.") for k in keys):
        arch = "strip_scse_plus_unet"
        prefix = "encoder."
    elif any(k.startswith("base.") for k in keys):
        arch = "edge_contrast_plus_unet"
        prefix = "base.encoder."
    elif any(k.startswith("encoder.") for k in keys):
        arch = "resnet_unet"
        prefix = "encoder."
    elif any(k.startswith("enc1.") for k in keys) and any(k.startswith("bottleneck.") for k in keys):
        return "unet", "none"
    else:
        arch = "strip_scse_plus_unet"
        prefix = "encoder."

    enc_keys = [k[len(prefix) :] for k in keys if k.startswith(prefix)]
    if any("denseblock" in k for k in enc_keys):
        backbone = "densenet201"
    elif any("blocks." in k or "conv_stem" in k for k in enc_keys):
        backbone = "efficientnet_b4"
    elif any(".se." in k for k in enc_keys):
        backbone = "seresnext50_32x4d"
    elif any(".conv3." in k for k in enc_keys):
        backbone = "resnet50"
    elif any("layer4." in k for k in enc_keys):
        backbone = "resnet34"
    else:
        backbone = fallback_backbone

    return arch, backbone


def infer_arch_and_backbone(
    state_dict: Mapping[str, Any],
    fallback_backbone: str = "seresnext50_32x4d",
) -> tuple[bool, str]:
    """Backwards-compatible helper returning (is_edge_contrast, backbone_name)."""
    arch, backbone = inspect_checkpoint_arch(state_dict, fallback_backbone=fallback_backbone)
    return arch == "edge_contrast_plus_unet", backbone


def load_best_model(
    ckpt_path: str | Path,
    backbone_override: str | None = None,
    arch_override: str | None = None,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Safely load a trained checkpoint with weights_only=True and strict state verification."""
    raw = safe_torch_load(ckpt_path, device=device)
    sd = unwrap_state_dict(raw)

    detected_arch, detected_backbone = inspect_checkpoint_arch(sd)
    arch = normalize_arch_name(arch_override) if arch_override else detected_arch
    backbone = backbone_override or detected_backbone

    model = build_model(arch=arch, backbone=backbone, pretrained=False)
    missing, unexpected = model.load_state_dict(sd, strict=strict)
    model.to(device).eval()

    display_arch = type(model).__name__
    return model, {
        "arch": display_arch,
        "canonical_arch": arch,
        "backbone": backbone,
        "params": count_parameters(model),
        "params_m": count_parameters_millions(model),
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
        "checkpoint_path": str(ckpt_path),
    }
