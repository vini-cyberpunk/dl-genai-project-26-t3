"""Inference predictor, TTA forward pass, overlay rendering, and structured results."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from surfaceguard.constants import CLASSES, DEFAULT_MIN_AREA, OVERLAY_PALETTE, H, W
from surfaceguard.data.rle import rle_encode
from surfaceguard.postprocess.ramp import (
    CCModeConfig,
    ClassRampConfig,
    RampScheduleParams,
    apply_single_model_postprocess,
)


@dataclass(slots=True)
class PredictionResult:
    """Structured single-strip inference output including per-request latency."""

    image_std: np.ndarray
    logits: np.ndarray
    probs: np.ndarray
    masks: np.ndarray
    latency_ms: float
    summary_rows: list[dict[str, Any]]
    rle_rows: list[dict[str, str]]
    has_any_defect: bool


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    gray_u8: np.ndarray,
    infer_size: tuple[int, int] = (224, 1344),
    use_tta: bool = True,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Run single-strip inference (with optional 4-view flip TTA) and return 128x800 logits."""
    if gray_u8.ndim == 3:
        gray_u8 = cv2.cvtColor(gray_u8, cv2.COLOR_RGB2GRAY)
    img_std = cv2.resize(gray_u8, (W, H), interpolation=cv2.INTER_LINEAR)
    x = (
        torch.from_numpy(img_std.astype(np.float32) / 255.0)
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device)
    )
    x_up = (
        F.interpolate(x, size=infer_size, mode="bilinear", align_corners=False)
        if infer_size != (H, W)
        else x
    )

    if use_tta:
        views = (
            x_up,
            torch.flip(x_up, dims=[3]),
            torch.flip(x_up, dims=[2]),
            torch.flip(x_up, dims=[2, 3]),
        )
        preds: list[torch.Tensor] = []
        for idx, view in enumerate(views):
            out = model(view)
            if idx == 1:
                out = torch.flip(out, dims=[3])
            elif idx == 2:
                out = torch.flip(out, dims=[2])
            elif idx == 3:
                out = torch.flip(out, dims=[2, 3])
            preds.append(out)
        logits = torch.stack(preds, dim=0).mean(dim=0)
    else:
        logits = model(x_up)

    if logits.shape[2:] != (H, W):
        logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    return img_std, logits.squeeze(0).cpu().numpy()


def render_overlay(
    gray_128x800: np.ndarray,
    masks_4chw: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Alpha-blend 4-class binary masks onto a 128x800 grayscale steel-strip image."""
    rgb = cv2.cvtColor(gray_128x800, cv2.COLOR_GRAY2RGB).astype(np.float32)
    out = rgb.copy()
    for cls_idx, color in enumerate(OVERLAY_PALETTE):
        mask = masks_4chw[cls_idx]
        if mask.any():
            out[mask] = (1.0 - alpha) * out[mask] + alpha * np.array(color, dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


class SurfaceGuardPredictor:
    """Stateless-per-request predictor wrapping a loaded PyTorch segmentation model."""

    def __init__(
        self,
        model: nn.Module,
        model_info: dict[str, Any],
        device: str | torch.device = "cpu",
        default_infer_size: tuple[int, int] = (224, 1344),
        default_use_tta: bool = False,
        default_logit_thresh: float = -1.5,
        default_min_area: dict[str, int] | None = None,
        ramp_configs: list[ClassRampConfig] | None = None,
        cc_modes: list[CCModeConfig] | None = None,
        ramp_params: RampScheduleParams | Sequence[RampScheduleParams] | None = None,
    ) -> None:
        self.model = model.to(device).eval()
        self.model_info = dict(model_info)
        self.device = torch.device(device)
        self.default_infer_size = default_infer_size
        self.default_use_tta = default_use_tta
        self.default_logit_thresh = default_logit_thresh
        self.default_min_area = (
            dict(default_min_area) if default_min_area is not None else dict(DEFAULT_MIN_AREA)
        )
        self.ramp_configs = ramp_configs
        self.cc_modes = cc_modes
        self.ramp_params = ramp_params

    def predict(
        self,
        gray_u8: np.ndarray,
        image_name: str = "strip.jpg",
        infer_size: tuple[int, int] | None = None,
        use_tta: bool | None = None,
        logit_thresh: float | None = None,
        min_area: dict[str, int] | None = None,
        apply_ramp: bool = False,
    ) -> PredictionResult:
        """Run end-to-end segmentation + post-processing + RLE encoding with latency timing."""
        size = infer_size if infer_size is not None else self.default_infer_size
        tta = use_tta if use_tta is not None else self.default_use_tta
        thresh = logit_thresh if logit_thresh is not None else self.default_logit_thresh
        areas = min_area if min_area is not None else self.default_min_area

        t_start = time.perf_counter()
        img_std, logits = predict_logits(
            self.model,
            gray_u8,
            infer_size=size,
            use_tta=tta,
            device=self.device,
        )
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        masks = apply_single_model_postprocess(
            logits,
            logit_thresh=thresh,
            min_area=areas,
            ramp_configs=self.ramp_configs if apply_ramp else None,
            cc_modes=self.cc_modes if apply_ramp else None,
            ramp_params=self.ramp_params if apply_ramp else None,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - t_start) * 1000.0

        summary_rows: list[dict[str, Any]] = []
        rle_rows: list[dict[str, str]] = []
        for cls_idx, cls_name in enumerate(CLASSES):
            cls_mask = masks[cls_idx]
            area_px = int(cls_mask.sum())
            rle = rle_encode(cls_mask)
            summary_rows.append(
                {
                    "Defect Class": cls_name,
                    "Status": "Defect Detected" if area_px > 0 else "Clean",
                    "Area (px)": area_px,
                    "Peak Prob": round(float(probs[cls_idx].max()), 4),
                    "Max Logit": round(float(logits[cls_idx].max()), 2),
                    "RLE": rle,
                }
            )
            rle_rows.append(
                {
                    "ID": f"{image_name}_{cls_name}",
                    "image_id": image_name,
                    "defect_type": cls_name,
                    "mask_rle": rle,
                }
            )

        return PredictionResult(
            image_std=img_std,
            logits=logits,
            probs=probs,
            masks=masks,
            latency_ms=round(latency_ms, 3),
            summary_rows=summary_rows,
            rle_rows=rle_rows,
            has_any_defect=any(row["Area (px)"] > 0 for row in summary_rows),
        )
