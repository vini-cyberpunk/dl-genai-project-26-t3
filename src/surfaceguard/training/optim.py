"""Layer-wise LR decay (LLRD), backbone freeze/unfreeze, EMA, and atomic checkpoint helpers."""

from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

_NO_DECAY_KEYWORDS = (
    "bias",
    "norm",
    "pos_embed",
    "cls_token",
    "reg_token",
    "gamma",
    "beta",
)

_DEPTH_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    # ViT blocks: encoder.backbone.blocks.<i>.* -> depth i + 1
    (re.compile(r"^encoder\.backbone\.blocks\.(\d+)\."), 1),
    # ConvNeXt / ConvNeXtV2 stages: encoder.backbone.stages.<i>.* or stages_<i>.* -> depth i + 1
    (re.compile(r"^encoder\.backbone\.stages[._](\d+)\."), 1),
    # ResNet / SEResNeXt: encoder.backbone.layer<i>.* -> depth i
    (re.compile(r"^encoder\.backbone\.layer(\d+)\."), 0),
    # SegFormer MiT encoder blocks: encoder.backbone.encoder.block.<i>.* -> depth i + 1
    (re.compile(r"^encoder\.backbone\.encoder\.block\.(\d+)\."), 1),
    # SegFormer MiT patch embeddings: encoder.backbone.encoder.patch_embeddings.<i>.* -> depth i + 1
    (re.compile(r"^encoder\.backbone\.encoder\.patch_embeddings\.(\d+)\."), 1),
)


def _is_encoder_backbone_param(name: str) -> bool:
    return name.startswith("encoder.backbone.") or name.startswith("base.encoder.")


def _infer_backbone_depth(name: str) -> int:
    for pattern, offset in _DEPTH_PATTERNS:
        match = pattern.search(name)
        if match is not None:
            return int(match.group(1)) + offset
    return 0


def _use_weight_decay(name: str, param: torch.Tensor) -> bool:
    if param.ndim <= 1:
        return False
    lower = name.lower()
    return not any(tok in lower for tok in _NO_DECAY_KEYWORDS)


def build_llrd_param_groups(
    model: nn.Module,
    base_lr: float,
    weight_decay: float,
    layer_decay: float = 0.85,
    head_lr_mult: float = 1.0,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with layer-wise LR decay across encoder depths."""
    raw_model = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
    trainable = [(n, p) for n, p in raw_model.named_parameters() if p.requires_grad]
    if not trainable:
        return []

    max_enc_depth = 0
    for name, _ in trainable:
        if _is_encoder_backbone_param(name):
            max_enc_depth = max(max_enc_depth, _infer_backbone_depth(name))
    head_depth = max_enc_depth + 1

    grouped: dict[tuple[int, bool], list[torch.nn.Parameter]] = {}
    for name, param in trainable:
        depth = _infer_backbone_depth(name) if _is_encoder_backbone_param(name) else head_depth
        decay = _use_weight_decay(name, param)
        grouped.setdefault((depth, decay), []).append(param)

    param_groups: list[dict[str, Any]] = []
    for (depth, decay), params in sorted(grouped.items()):
        if depth == head_depth:
            lr = base_lr * head_lr_mult
        else:
            lr = base_lr * (layer_decay ** (head_depth - depth))
        param_groups.append(
            {
                "params": params,
                "lr": float(lr),
                "weight_decay": float(weight_decay if decay else 0.0),
                "layer_depth": depth,
            }
        )
    return param_groups


def set_backbone_trainable(model: nn.Module, trainable: bool) -> int:
    """Freeze or unfreeze encoder backbone parameters while keeping FPN/decoder/heads trainable."""
    raw_model = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
    changed = 0
    for name, param in raw_model.named_parameters():
        if _is_encoder_backbone_param(name) and param.requires_grad != trainable:
            param.requires_grad = trainable
            changed += 1
    return changed


class ModelEMA:
    """Exponential moving average copy of model parameters and buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        raw = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
        self.decay = float(decay)
        self.ema = copy.deepcopy(raw).eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update EMA weights in-place from the active model."""
        raw = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
        ema_params = dict(self.ema.named_parameters())
        for name, param in raw.named_parameters():
            ema_p = ema_params[name]
            ema_p.data.mul_(self.decay).add_(param.data.to(device=ema_p.device, dtype=ema_p.dtype), alpha=1.0 - self.decay)
        ema_bufs = dict(self.ema.named_buffers())
        for name, buf in raw.named_buffers():
            ema_bufs[name].copy_(buf.to(device=ema_bufs[name].device, dtype=ema_bufs[name].dtype))

    def state_dict(self) -> dict[str, Any]:
        return self.ema.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.ema.load_state_dict(state_dict, strict=True)


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> Path:
    """Atomically write a PyTorch checkpoint via temporary file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, str(tmp))
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return target
