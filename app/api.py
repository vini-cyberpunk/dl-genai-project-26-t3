"""FastAPI inference service for SurfaceGuard AI (/health, /model-info, /predict)."""

from __future__ import annotations

import io
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from surfaceguard.constants import CLASSES, DEFAULT_MIN_AREA, H, W  # noqa: E402
from surfaceguard.inference.checkpoint import download_checkpoint, load_best_model  # noqa: E402
from surfaceguard.inference.predictor import SurfaceGuardPredictor  # noqa: E402
from surfaceguard.models.registry import list_models  # noqa: E402
from surfaceguard.postprocess.ensemble import load_postprocess_config  # noqa: E402
from surfaceguard.training.trainer import resolve_device  # noqa: E402


class DefectPrediction(BaseModel):
    """Per-class defect prediction entry returned by /predict."""

    defect_type: str
    detected: bool
    area_px: int
    peak_prob: float
    max_logit: float
    mask_rle: str


class PredictResponse(BaseModel):
    """Structured segmentation response for an uploaded steel-strip image."""

    image_name: str
    image_height: int
    image_width: int
    latency_ms: float
    has_any_defect: bool
    model: dict[str, Any]
    predictions: list[DefectPrediction]


def _load_predictor_from_env() -> SurfaceGuardPredictor | None:
    ckpt_path = os.environ.get("SURFACEGUARD_CHECKPOINT_PATH", "").strip()
    model_url = (
        os.environ.get("SURFACEGUARD_MODEL_URL", "").strip()
        or os.environ.get("MODEL_URL", "").strip()
    )
    if not ckpt_path and model_url:
        cache_dir = os.environ.get("SURFACEGUARD_CACHE_DIR", "").strip() or None
        ckpt_path = download_checkpoint(model_url, cache_dir=cache_dir)
    if not ckpt_path:
        return None

    device = resolve_device(os.environ.get("SURFACEGUARD_DEVICE", "auto"))
    backbone_override = os.environ.get("SURFACEGUARD_BACKBONE", "").strip() or None
    model, info = load_best_model(ckpt_path, backbone_override=backbone_override, device=device)

    ramp_configs = None
    cc_modes = None
    ramp_params = None
    pp_cfg_path = Path(
        os.environ.get("SURFACEGUARD_POSTPROCESS_CFG", "archive/v1/configs/postprocess_50a.yaml")
    )
    if pp_cfg_path.exists():
        pp_cfg = load_postprocess_config(pp_cfg_path)
        voter = pp_cfg.voters["v46a"]
        ramp_configs = voter.classes
        cc_modes = pp_cfg.cc_mode_by_class
        ramp_params = [pp_cfg.ramp_params.for_class(k) for k in range(len(CLASSES))]

    return SurfaceGuardPredictor(
        model=model,
        model_info=info,
        device=device,
        ramp_configs=ramp_configs,
        cc_modes=cc_modes,
        ramp_params=ramp_params,
    )


def create_app(predictor: SurfaceGuardPredictor | None = None) -> FastAPI:
    """Build the FastAPI service, optionally pre-wired with an injected predictor."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if getattr(application.state, "predictor", None) is None:
            application.state.predictor = _load_predictor_from_env()
        yield

    application = FastAPI(
        title="SurfaceGuard AI Serving API",
        version="1.0.0",
        description="4-class industrial steel-strip defect segmentation inference API.",
        lifespan=lifespan,
    )
    application.state.predictor = predictor

    @application.get("/health")
    async def health() -> dict[str, Any]:
        active: SurfaceGuardPredictor | None = application.state.predictor
        return {
            "status": "ok",
            "model_loaded": active is not None,
            "device": str(active.device) if active is not None else str(resolve_device("auto")),
            "arch": active.model_info.get("arch") if active is not None else None,
            "backbone": active.model_info.get("backbone") if active is not None else None,
        }

    @application.get("/model-info")
    async def model_info() -> dict[str, Any]:
        active: SurfaceGuardPredictor | None = application.state.predictor
        if active is None:
            return {
                "model_loaded": False,
                "supported_architectures": list_models(),
                "classes": list(CLASSES),
                "image_shape": [H, W],
                "default_min_area": DEFAULT_MIN_AREA,
            }
        return {
            "model_loaded": True,
            **active.model_info,
            "device": str(active.device),
            "default_infer_size": list(active.default_infer_size),
            "default_use_tta": active.default_use_tta,
            "default_logit_thresh": active.default_logit_thresh,
            "classes": list(CLASSES),
            "image_shape": [H, W],
            "default_min_area": active.default_min_area,
        }

    @application.post("/predict", response_model=PredictResponse)
    async def predict(
        file: Annotated[UploadFile, File(...)],
        infer_h: Annotated[int, Query(ge=32, le=1024)] = 224,
        infer_w: Annotated[int, Query(ge=32, le=4096)] = 1344,
        use_tta: Annotated[bool, Query()] = False,
        logit_thresh: Annotated[float, Query(ge=-10.0, le=10.0)] = -1.5,
        apply_ramp: Annotated[bool, Query()] = False,
    ) -> PredictResponse:
        active: SurfaceGuardPredictor | None = application.state.predictor
        if active is None:
            raise HTTPException(
                status_code=503,
                detail="Model checkpoint not loaded. Set SURFACEGUARD_CHECKPOINT_PATH or MODEL_URL.",
            )

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
        try:
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc

        image_name = file.filename or "strip.jpg"
        result = active.predict(
            gray,
            image_name=image_name,
            infer_size=(infer_h, infer_w),
            use_tta=use_tta,
            logit_thresh=logit_thresh,
            apply_ramp=apply_ramp,
        )
        predictions = [
            DefectPrediction(
                defect_type=str(row["Defect Class"]),
                detected=bool(row["Area (px)"] > 0),
                area_px=int(row["Area (px)"]),
                peak_prob=float(row["Peak Prob"]),
                max_logit=float(row["Max Logit"]),
                mask_rle=str(row["RLE"]),
            )
            for row in result.summary_rows
        ]
        return PredictResponse(
            image_name=image_name,
            image_height=H,
            image_width=W,
            latency_ms=result.latency_ms,
            has_any_defect=result.has_any_defect,
            model={
                "arch": active.model_info.get("arch"),
                "backbone": active.model_info.get("backbone"),
                "device": str(active.device),
                "infer_size": [infer_h, infer_w],
                "use_tta": use_tta,
            },
            predictions=predictions,
        )

    return application


app = create_app()
