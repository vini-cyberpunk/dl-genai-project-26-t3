"""Configuration schemas and YAML/environment loaders for SurfaceGuard AI."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from surfaceguard.constants import (
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    DEFAULT_MIN_AREA,
    DEFAULT_POS_WEIGHT,
    NUM_CLASSES,
)


class DataConfig(BaseModel):
    """Dataset, split, and image geometry configuration."""

    data_dir: Path = Path("./data")
    train_csv: Path = Path("./data/train.csv")
    train_images_dir: Path = Path("./data/train")
    sample_submission_csv: Path = Path("./data/sample_submission.csv")
    folds_csv: Path = Path("./configs/v2/folds.csv")
    image_height: int = DEFAULT_IMAGE_HEIGHT
    image_width: int = DEFAULT_IMAGE_WIDTH
    n_splits: int = Field(default=5, ge=2)
    coil_sim_threshold: float = Field(default=0.99, gt=0.0, le=1.0)


class ModelConfig(BaseModel):
    """Architecture and backbone configuration."""

    arch: str = "strip_scse_plus_unet"
    backbone: str = "seresnext50_32x4d"
    pretrained: bool = False
    in_chans: int = Field(default=1, ge=1)
    num_classes: int = Field(default=NUM_CLASSES, ge=1)
    base_channels: int = Field(default=32, ge=4)
    decoder_channels: tuple[int, int, int, int] = (256, 128, 64, 32)
    drop_path_rate: float = Field(default=0.0, ge=0.0, lt=1.0)
    grad_checkpointing: bool = False
    use_highres_stem: bool = False
    use_multiscale_presence: bool = False
    use_input_norm: bool = False
    vit_layer_mode: Literal["last4", "spaced"] = "last4"
    head_mode: Literal["sigmoid4", "softmax5"] = "sigmoid4"


class LossConfig(BaseModel):
    """Loss function configuration."""

    name: str = "compound"
    pos_weight: tuple[float, ...] = DEFAULT_POS_WEIGHT
    bce_weight: float = Field(default=0.50, ge=0.0)
    dice_weight: float = Field(default=0.35, ge=0.0)
    empty_hinge_weight: float = Field(default=0.15, ge=0.0)
    empty_margin: float = -2.0
    smooth: float = Field(default=1.0, gt=0.0)
    seg_region_loss: str = "present_dice"
    boundary_weight: float = Field(default=0.20, ge=0.0)
    presence_weight: float = Field(default=0.15, ge=0.0)
    boundary_kernel_size: int = Field(default=3, ge=3)
    dice_class_weights: tuple[float, ...] | None = None

    @field_validator("pos_weight")
    @classmethod
    def _validate_pos_weight(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if len(value) != NUM_CLASSES:
            raise ValueError(f"pos_weight must have {NUM_CLASSES} entries, got {len(value)}")
        if any(w <= 0.0 for w in value):
            raise ValueError("All pos_weight values must be strictly positive")
        return tuple(float(w) for w in value)

    @field_validator("dice_class_weights")
    @classmethod
    def _validate_dice_class_weights(
        cls, value: tuple[float, ...] | None
    ) -> tuple[float, ...] | None:
        if value is None:
            return None
        if len(value) != NUM_CLASSES:
            raise ValueError(
                f"dice_class_weights must have {NUM_CLASSES} entries, got {len(value)}"
            )
        if any(w <= 0.0 for w in value):
            raise ValueError("All dice_class_weights values must be strictly positive")
        return tuple(float(w) for w in value)


class TrainConfig(BaseModel):
    """Training loop hyperparameters and artifact paths."""

    fold: int = Field(default=0, ge=0)
    epochs: int = Field(default=25, ge=1)
    batch_size: int = Field(default=8, ge=1)
    grad_accum_steps: int = Field(default=1, ge=1)
    num_workers: int = Field(default=2, ge=0)
    lr: float = Field(default=3e-4, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    layer_decay: float = Field(default=1.0, gt=0.0, le=1.0)
    freeze_backbone_epochs: int = Field(default=0, ge=0)
    ema_decay: float | None = Field(default=None, gt=0.0, lt=1.0)
    amp_dtype: str = "float16"
    resume: bool = False
    infer_size: tuple[int, int] = (224, 1344)
    use_amp: bool = True
    grad_clip_norm: float | None = 1.0
    augment: bool = True
    max_runtime_minutes: float | None = Field(default=650.0, gt=0.0)
    save_last_ckpt_every: int = Field(default=3, ge=1)
    rare_oversample_a: int = Field(default=2, ge=1)
    rare_oversample_b: int = Field(default=4, ge=1)
    output_dir: Path = Path("./outputs")


class InferenceConfig(BaseModel):
    """Inference, TTA, checkpoint cache, and thresholding configuration."""

    checkpoint_path: Path | None = None
    model_url: str = ""
    cache_dir: Path = Path("./.cache/checkpoints")
    device: str = "auto"
    infer_size: tuple[int, int] = (224, 1344)
    use_tta: bool = False
    logit_thresh: float = -1.5
    min_area: dict[str, int] = Field(default_factory=lambda: dict(DEFAULT_MIN_AREA))


class PipelineConfig(BaseModel):
    """Top-level configuration composing data, model, loss, training, and inference."""

    seed: int = 42
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    loss: LossConfig = Field(default_factory=LossConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)


def _deep_merge(base: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in updates.items():
        if isinstance(val, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(dict(merged[key]), val)
        else:
            merged[key] = val
    return merged


def _parse_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
            val = val[1:-1]
        parsed[key] = val
    return parsed


def load_dotenv_if_present(dotenv_path: str | Path | None = None) -> dict[str, str]:
    """Load key=value entries from .env into os.environ without overwriting existing env vars."""
    path = Path(dotenv_path) if dotenv_path is not None else Path(".env")
    if not path.exists() or not path.is_file():
        return {}
    loaded: dict[str, str] = {}
    for key, val in _parse_dotenv_file(path).items():
        if key not in os.environ:
            os.environ[key] = val
            loaded[key] = val
    return loaded


def _env_overrides() -> dict[str, Any]:
    data_overrides: dict[str, Any] = {}
    if val := os.getenv("SURFACEGUARD_DATA_DIR"):
        data_overrides["data_dir"] = val
    if val := os.getenv("SURFACEGUARD_TRAIN_CSV"):
        data_overrides["train_csv"] = val
    if val := os.getenv("SURFACEGUARD_TRAIN_IMAGES_DIR"):
        data_overrides["train_images_dir"] = val
    if val := os.getenv("SURFACEGUARD_SAMPLE_SUB_CSV"):
        data_overrides["sample_submission_csv"] = val
    if val := os.getenv("SURFACEGUARD_FOLDS_CSV"):
        data_overrides["folds_csv"] = val

    train_overrides: dict[str, Any] = {}
    if val := os.getenv("SURFACEGUARD_OUTPUT_DIR"):
        train_overrides["output_dir"] = val

    inf_overrides: dict[str, Any] = {}
    if val := os.getenv("SURFACEGUARD_CHECKPOINT_PATH"):
        inf_overrides["checkpoint_path"] = val
    if val := os.getenv("SURFACEGUARD_MODEL_URL") or os.getenv("MODEL_URL"):
        inf_overrides["model_url"] = val
    if val := os.getenv("SURFACEGUARD_CACHE_DIR"):
        inf_overrides["cache_dir"] = val
    if val := os.getenv("SURFACEGUARD_DEVICE"):
        inf_overrides["device"] = val

    out: dict[str, Any] = {}
    if data_overrides:
        out["data"] = data_overrides
    if train_overrides:
        out["train"] = train_overrides
    if inf_overrides:
        out["inference"] = inf_overrides
    return out


def load_config(
    config_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    dotenv_path: str | Path | None = None,
) -> PipelineConfig:
    """Load pipeline config from YAML, optional .env, environment variables, and overrides."""
    load_dotenv_if_present(dotenv_path)
    raw: dict[str, Any] = {}
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected YAML mapping in {path}, got {type(loaded).__name__}")
        raw = loaded

    raw = _deep_merge(raw, _env_overrides())
    if overrides:
        raw = _deep_merge(raw, overrides)
    return PipelineConfig.model_validate(raw)
