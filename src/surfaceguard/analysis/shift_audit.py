"""Label-free Train-vs-Test covariate shift and data-forensics audit utilities."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from surfaceguard.constants import IMAGE_SHAPE
from surfaceguard.data.dataset import IMAGE_EXTENSIONS, find_image_path

SEVERITY_ORDER: dict[str, int] = {"none": 0, "low": 1, "moderate": 2, "high": 3}

FEATURE_DOMAINS: dict[str, tuple[str, ...]] = {
    "encoding": (
        "file_bytes",
        "bytes_per_pixel",
    ),
    "geometry": (
        "rgb_channel_spread_max",
    ),
    "exposure_and_intensity": (
        "mean",
        "std",
        "min",
        "max",
        "p01",
        "p05",
        "p25",
        "p50",
        "p75",
        "p95",
        "p99",
        "iqr",
        "dynamic_range",
        "skewness",
        "kurtosis",
        "entropy",
        "zero_frac",
        "near_black_frac",
        "near_white_frac",
        "saturated_255_frac",
        "interior_mean",
        "interior_std",
    ),
    "borders_and_vignette": (
        "left_border_black_frac",
        "right_border_black_frac",
        "border_black_total_frac",
        "top_bottom_edge_black_frac",
        "center_edge_mean_diff",
        "vertical_grad_mean_diff",
    ),
    "texture_and_frequency": (
        "sobel_x_mean",
        "sobel_y_mean",
        "sobel_mag_mean",
        "sobel_mag_std",
        "sobel_mag_p95",
        "sobel_anisotropy",
        "laplacian_var",
        "row_std_mean",
        "col_std_mean",
        "fft_low_ratio",
        "fft_mid_ratio",
        "fft_high_ratio",
        "fft_spectral_centroid",
        "fft_x_freq_energy_frac",
    ),
}

IMAGE_ONLY_FEATURES: tuple[str, ...] = (
    FEATURE_DOMAINS["exposure_and_intensity"]
    + FEATURE_DOMAINS["borders_and_vignette"]
    + FEATURE_DOMAINS["texture_and_frequency"]
)
ENCODING_INCLUDED_FEATURES: tuple[str, ...] = IMAGE_ONLY_FEATURES + FEATURE_DOMAINS["encoding"]
QUANTILE_PROBS: tuple[float, ...] = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
QUANTILE_NAMES: tuple[str, ...] = ("p01", "p05", "p25", "p50", "p75", "p95", "p99")
HORIZ_PROFILE_BINS = 16
VERT_PROFILE_BINS = 8


@dataclass(frozen=True)
class ShiftThresholds:
    """Effect-size thresholds for drift severity classification."""

    near_black_u8: int = 10
    near_black_strip_frac: float = 0.30
    near_white_u8: int = 245
    ks_low: float = 0.05
    ks_moderate: float = 0.10
    ks_high: float = 0.20
    smd_low: float = 0.10
    smd_moderate: float = 0.25
    smd_high: float = 0.50
    psi_low: float = 0.05
    psi_moderate: float = 0.10
    psi_high: float = 0.25
    av_auc_low: float = 0.55
    av_auc_moderate: float = 0.65
    av_auc_high: float = 0.75
    pixel_w1_low: float = 2.0
    pixel_w1_moderate: float = 5.0
    pixel_w1_high: float = 10.0
    pixel_jsd_low: float = 0.005
    pixel_jsd_moderate: float = 0.02
    pixel_jsd_high: float = 0.05
    coil_sim_thresholds: tuple[float, ...] = (0.90, 0.95, 0.97, 0.99)
    coil_group_threshold: float = 0.99
    profile_corr_low: float = 0.95
    profile_corr_moderate: float = 0.85
    profile_corr_high: float = 0.70
    profile_centered_diff_low: float = 4.0
    profile_centered_diff_moderate: float = 7.0
    profile_centered_diff_high: float = 12.0


DEFAULT_SHIFT_THRESHOLDS = ShiftThresholds()


@dataclass
class SplitForensics:
    """Streaming label-free forensics extracted from one image split."""

    split_name: str
    requested_count: int
    valid_ids: list[str]
    features_df: pd.DataFrame
    thumbs_u8: np.ndarray
    thumb_size: tuple[int, int]
    pixel_hist_u8: np.ndarray
    interior_hist_u8: np.ndarray
    horiz_profile_mean: np.ndarray
    vert_profile_mean: np.ndarray
    file_hashes: dict[str, str]
    pixel_hashes: dict[str, str]
    shape_counts: dict[str, int]
    aspect_ratio_counts: dict[str, int]
    mode_counts: dict[str, int]
    format_counts: dict[str, int]
    missing_ids: list[str]
    extra_files: list[str]
    duplicate_input_ids: int
    corrupt_images: list[dict[str, str]]
    near_black_strips: int
    all_black_strips: int
    constant_strips: int
    non_grayscale_strips: int
    zero_variance_thumbnails: int
    rgb_channel_spread_max_overall: float


class _FftAnalyzer:
    """Reusable 2D Hann-windowed radial and directional frequency analyzer."""

    def __init__(self, shape: tuple[int, int]) -> None:
        h, w = shape
        self.shape = (h, w)
        win_h = np.hanning(h).astype(np.float32) if h > 1 else np.ones(h, dtype=np.float32)
        win_w = np.hanning(w).astype(np.float32) if w > 1 else np.ones(w, dtype=np.float32)
        self.window = np.outer(win_h, win_w)

        fy = np.fft.fftfreq(h).astype(np.float32)[:, None]
        fx = np.fft.rfftfreq(w).astype(np.float32)[None, :]
        nyquist_norm = np.sqrt((fy / 0.5) ** 2 + (fx / 0.5) ** 2) / np.sqrt(2.0)
        self.r_grid = np.clip(nyquist_norm, 0.0, 1.0)

        weights = np.ones((h, fx.shape[1]), dtype=np.float32)
        if w > 2:
            end = -1 if w % 2 == 0 else None
            weights[:, 1:end] = 2.0
        weights[0, 0] = 0.0
        self.sym_weights = weights

        self.low_mask = (self.r_grid > 0.0) & (self.r_grid <= 0.15)
        self.mid_mask = (self.r_grid > 0.15) & (self.r_grid <= 0.45)
        self.high_mask = self.r_grid > 0.45
        self.x_freq_mask = np.abs(fx) > np.abs(fy)

    def analyze(self, arr_f32: np.ndarray) -> dict[str, float]:
        centered = arr_f32 - float(arr_f32.mean())
        if float(np.std(centered)) < 1e-6:
            return {
                "fft_low_ratio": 0.0,
                "fft_mid_ratio": 0.0,
                "fft_high_ratio": 0.0,
                "fft_spectral_centroid": 0.0,
                "fft_x_freq_energy_frac": 0.0,
            }
        spectrum = np.fft.rfft2(centered * self.window)
        power = (spectrum.real * spectrum.real + spectrum.imag * spectrum.imag) * self.sym_weights
        total = float(power.sum())
        if total <= 1e-12:
            return {
                "fft_low_ratio": 0.0,
                "fft_mid_ratio": 0.0,
                "fft_high_ratio": 0.0,
                "fft_spectral_centroid": 0.0,
                "fft_x_freq_energy_frac": 0.0,
            }
        return {
            "fft_low_ratio": float(power[self.low_mask].sum() / total),
            "fft_mid_ratio": float(power[self.mid_mask].sum() / total),
            "fft_high_ratio": float(power[self.high_mask].sum() / total),
            "fft_spectral_centroid": float((power * self.r_grid).sum() / total),
            "fft_x_freq_energy_frac": float(power[self.x_freq_mask].sum() / total),
        }


def _max_severity(severities: Sequence[str]) -> str:
    if not severities:
        return "none"
    return max(severities, key=lambda s: SEVERITY_ORDER.get(s, 0))


def _round_float(value: float, digits: int = 6) -> float:
    if not math.isfinite(value):
        return 0.0
    return round(float(value), digits)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pixel_blake2b(arr_u8: np.ndarray) -> str:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(f"{arr_u8.shape[0]}x{arr_u8.shape[1]}:".encode("ascii"))
    digest.update(np.ascontiguousarray(arr_u8).tobytes())
    return digest.hexdigest()


def _quantiles_from_hist(hist: np.ndarray, probs: Sequence[float]) -> list[float]:
    total = float(hist.sum())
    if total <= 0.0:
        return [0.0 for _ in probs]
    cdf = np.cumsum(hist, dtype=np.float64) / total
    out: list[float] = []
    for p in probs:
        idx = int(np.searchsorted(cdf, p, side="left"))
        out.append(float(min(max(idx, 0), 255)))
    return out


def _resample_1d(values: np.ndarray, out_len: int) -> np.ndarray:
    if values.size == 0:
        return np.zeros(out_len, dtype=np.float64)
    if values.size == 1:
        return np.full(out_len, float(values[0]), dtype=np.float64)
    if values.size == out_len:
        return values.astype(np.float64, copy=True)
    x_src = np.linspace(0.0, 1.0, values.size)
    x_dst = np.linspace(0.0, 1.0, out_len)
    return np.interp(x_dst, x_src, values.astype(np.float64))


def _resolve_split_entries(
    img_dir: Path,
    image_ids: Sequence[str] | None,
) -> tuple[list[tuple[str, Path]], list[str], list[str], int]:
    """Resolve (image_id, path) pairs plus missing IDs, extra directory files, and duplicate IDs."""
    disk_files = sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if image_ids is None:
        entries = [(p.stem, p) for p in disk_files]
        return entries, [], [], 0

    raw_ids = [str(i) for i in image_ids]
    dup_count = len(raw_ids) - len(set(raw_ids))
    unique_ids = sorted(set(raw_ids))

    entries = []
    missing_ids: list[str] = []
    used_paths: set[Path] = set()
    for img_id in unique_ids:
        try:
            path = find_image_path(img_dir, img_id)
        except FileNotFoundError:
            missing_ids.append(img_id)
            continue
        resolved = path.resolve()
        used_paths.add(resolved)
        entries.append((img_id, path))

    extra_files = [p.name for p in disk_files if p.resolve() not in used_paths]
    return entries, missing_ids, extra_files, dup_count


def _compute_image_features(
    arr_u8: np.ndarray,
    file_bytes: int,
    rgb_channel_spread_max: float,
    fft_analyzer: _FftAnalyzer,
    thresholds: ShiftThresholds,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, bool, bool]:
    """Compute summary stats, histograms, and luminance profiles for a single grayscale strip."""
    h, w = arr_u8.shape
    n_pix = max(h * w, 1)
    hist = np.bincount(arr_u8.ravel(), minlength=256).astype(np.uint64)
    probs = hist.astype(np.float64) / float(n_pix)
    bins = np.arange(256, dtype=np.float64)

    mean = float((probs * bins).sum())
    diff = bins - mean
    var = max(float((probs * diff * diff).sum()), 0.0)
    std = float(np.sqrt(var))
    is_constant = std < 1e-6

    if is_constant:
        skewness = 0.0
        kurtosis = 0.0
    else:
        z = diff / std
        skewness = float((probs * z * z * z).sum())
        kurtosis = float((probs * z * z * z * z).sum() - 3.0)

    nz = probs > 0.0
    entropy = float(-(probs[nz] * np.log2(probs[nz])).sum()) if nz.any() else 0.0

    q_vals = _quantiles_from_hist(hist, QUANTILE_PROBS)
    q_map = dict(zip(QUANTILE_NAMES, q_vals, strict=True))
    nz_bins = np.flatnonzero(hist)
    min_val = float(nz_bins[0]) if nz_bins.size else 0.0
    max_val = float(nz_bins[-1]) if nz_bins.size else 0.0

    near_black_count = int(hist[: thresholds.near_black_u8 + 1].sum())
    near_black_frac = float(near_black_count / n_pix)
    near_black_strip = near_black_frac >= thresholds.near_black_strip_frac
    zero_frac = float(hist[0] / n_pix)
    near_white_frac = float(hist[thresholds.near_white_u8 :].sum() / n_pix)
    saturated_255_frac = float(hist[255] / n_pix)

    interior_hist = hist.copy()
    interior_hist[: thresholds.near_black_u8 + 1] = 0
    interior_count = int(interior_hist.sum())
    all_black = interior_count == 0
    if all_black:
        interior_mean = 0.0
        interior_std = 0.0
    else:
        ip = interior_hist.astype(np.float64) / float(interior_count)
        interior_mean = float((ip * bins).sum())
        idiff = bins - interior_mean
        interior_std = float(np.sqrt(max(float((ip * idiff * idiff).sum()), 0.0)))

    arr_f32 = arr_u8.astype(np.float32)
    col_means = arr_f32.mean(axis=0)
    row_means = arr_f32.mean(axis=1)
    row_std_mean = float(arr_f32.std(axis=1).mean())
    col_std_mean = float(arr_f32.std(axis=0).mean())

    dark_cols = col_means <= float(thresholds.near_black_u8)
    if dark_cols.all():
        left_border_frac = 1.0
        right_border_frac = 0.0
    else:
        first_bright = int(np.argmax(~dark_cols))
        last_bright = int(w - 1 - np.argmax(~dark_cols[::-1]))
        left_border_frac = float(first_bright / max(w, 1))
        right_border_frac = float((w - 1 - last_bright) / max(w, 1))
    border_total_frac = left_border_frac + right_border_frac

    tb_rows = max(1, h // 8)
    tb_patch = np.concatenate([arr_u8[:tb_rows, :], arr_u8[h - tb_rows :, :]], axis=0)
    top_bottom_edge_black_frac = float((tb_patch <= thresholds.near_black_u8).mean())

    edge_w = max(1, w // 8)
    center_start = w // 4
    center_end = max(center_start + 1, (3 * w) // 4)
    center_mean = float(col_means[center_start:center_end].mean())
    outer_cols = np.concatenate([col_means[:edge_w], col_means[w - edge_w :]])
    center_edge_mean_diff = center_mean - float(outer_cols.mean())

    v_band = max(1, h // 4)
    vertical_grad_mean_diff = float(row_means[h - v_band :].mean() - row_means[:v_band].mean())

    gx = cv2.Sobel(arr_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(arr_u8, cv2.CV_32F, 0, 1, ksize=3)
    abs_gx = np.abs(gx)
    abs_gy = np.abs(gy)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    sobel_x_mean = float(abs_gx.mean())
    sobel_y_mean = float(abs_gy.mean())
    sobel_mag_mean = float(grad_mag.mean())
    sobel_mag_std = float(grad_mag.std())
    sobel_mag_p95 = float(np.percentile(grad_mag, 95))
    sobel_anisotropy = sobel_y_mean / (sobel_x_mean + sobel_y_mean + 1e-6)
    laplacian_var = float(cv2.Laplacian(arr_u8, cv2.CV_32F).var())

    fft_arr = arr_f32
    if arr_u8.shape != fft_analyzer.shape:
        fft_h, fft_w = fft_analyzer.shape
        fft_arr = np.asarray(
            cv2.resize(arr_f32, (fft_w, fft_h), interpolation=cv2.INTER_LINEAR),
            dtype=np.float32,
        )
    fft_stats = fft_analyzer.analyze(fft_arr)

    feats: dict[str, float] = {
        "file_bytes": float(file_bytes),
        "bytes_per_pixel": float(file_bytes / n_pix),
        "rgb_channel_spread_max": float(rgb_channel_spread_max),
        "mean": mean,
        "std": std,
        "min": min_val,
        "max": max_val,
        **q_map,
        "iqr": q_map["p75"] - q_map["p25"],
        "dynamic_range": q_map["p99"] - q_map["p01"],
        "skewness": skewness,
        "kurtosis": kurtosis,
        "entropy": entropy,
        "zero_frac": zero_frac,
        "near_black_frac": near_black_frac,
        "near_white_frac": near_white_frac,
        "saturated_255_frac": saturated_255_frac,
        "interior_mean": interior_mean,
        "interior_std": interior_std,
        "left_border_black_frac": left_border_frac,
        "right_border_black_frac": right_border_frac,
        "border_black_total_frac": border_total_frac,
        "top_bottom_edge_black_frac": top_bottom_edge_black_frac,
        "center_edge_mean_diff": center_edge_mean_diff,
        "vertical_grad_mean_diff": vertical_grad_mean_diff,
        "sobel_x_mean": sobel_x_mean,
        "sobel_y_mean": sobel_y_mean,
        "sobel_mag_mean": sobel_mag_mean,
        "sobel_mag_std": sobel_mag_std,
        "sobel_mag_p95": sobel_mag_p95,
        "sobel_anisotropy": sobel_anisotropy,
        "laplacian_var": laplacian_var,
        "row_std_mean": row_std_mean,
        "col_std_mean": col_std_mean,
        **fft_stats,
    }
    horiz_prof = _resample_1d(col_means, HORIZ_PROFILE_BINS)
    vert_prof = _resample_1d(row_means, VERT_PROFILE_BINS)
    return feats, hist, interior_hist, horiz_prof, vert_prof, near_black_strip, all_black, is_constant


def extract_split_forensics(
    img_dir: str | Path,
    split_name: str,
    image_ids: Sequence[str] | None = None,
    reference_shape: tuple[int, int] = IMAGE_SHAPE,
    thumb_size: tuple[int, int] = (100, 16),
    thresholds: ShiftThresholds = DEFAULT_SHIFT_THRESHOLDS,
    max_images: int | None = None,
) -> SplitForensics:
    """Stream one pass over a split directory and collect label-free forensics and thumbnails."""
    base_dir = Path(img_dir)
    if not base_dir.exists():
        raise FileNotFoundError(f"{split_name} image directory not found: {base_dir}")

    entries, missing_ids, extra_files, dup_input_ids = _resolve_split_entries(base_dir, image_ids)
    requested_count = len(entries) + len(missing_ids)
    if max_images is not None:
        entries = entries[:max_images]

    fft_analyzer = _FftAnalyzer(reference_shape)
    valid_ids: list[str] = []
    rows: list[dict[str, float]] = []
    thumbs: list[np.ndarray] = []
    pixel_hist = np.zeros(256, dtype=np.uint64)
    interior_hist = np.zeros(256, dtype=np.uint64)
    horiz_sum = np.zeros(HORIZ_PROFILE_BINS, dtype=np.float64)
    vert_sum = np.zeros(VERT_PROFILE_BINS, dtype=np.float64)
    file_hashes: dict[str, str] = {}
    pixel_hashes: dict[str, str] = {}
    shape_counter: Counter[str] = Counter()
    aspect_counter: Counter[str] = Counter()
    mode_counter: Counter[str] = Counter()
    format_counter: Counter[str] = Counter()
    corrupt_images: list[dict[str, str]] = []

    near_black_strips = 0
    all_black_strips = 0
    constant_strips = 0
    non_grayscale_strips = 0
    zero_var_thumbs = 0
    max_spread_overall = 0.0

    for img_id, img_path in entries:
        try:
            file_bytes = int(img_path.stat().st_size)
            file_hash = _sha256_file(img_path)
            with Image.open(img_path) as im:
                fmt = str(im.format or "UNKNOWN").upper()
                mode = str(im.mode)
                width, height = im.size
                spread = 0.0
                if mode != "L":
                    non_grayscale_strips += 1
                    rgb_arr = np.asarray(im.convert("RGB"), dtype=np.int16)
                    spread = float(
                        max(
                            np.max(np.abs(rgb_arr[:, :, 0] - rgb_arr[:, :, 1])),
                            np.max(np.abs(rgb_arr[:, :, 0] - rgb_arr[:, :, 2])),
                            np.max(np.abs(rgb_arr[:, :, 1] - rgb_arr[:, :, 2])),
                        )
                    )
                gray = im.convert("L")
                arr_u8 = np.asarray(gray, dtype=np.uint8)
                thumb_u8 = np.asarray(
                    gray.resize(thumb_size, Image.Resampling.BILINEAR),
                    dtype=np.uint8,
                )
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            corrupt_images.append(
                {"image_id": img_id, "error_type": type(exc).__name__, "message": str(exc)}
            )
            continue

        feats, img_hist, img_int_hist, h_prof, v_prof, is_nb, is_all_b, is_const = (
            _compute_image_features(
                arr_u8=arr_u8,
                file_bytes=file_bytes,
                rgb_channel_spread_max=spread,
                fft_analyzer=fft_analyzer,
                thresholds=thresholds,
            )
        )
        valid_ids.append(img_id)
        rows.append(feats)
        thumbs.append(thumb_u8)
        pixel_hist += img_hist
        interior_hist += img_int_hist
        horiz_sum += h_prof
        vert_sum += v_prof
        file_hashes[img_id] = file_hash
        pixel_hashes[img_id] = _pixel_blake2b(arr_u8)
        shape_counter[f"{height}x{width}"] += 1
        aspect_counter[f"{width / max(height, 1):.4f}"] += 1
        mode_counter[mode] += 1
        format_counter[fmt] += 1
        near_black_strips += int(is_nb)
        all_black_strips += int(is_all_b)
        constant_strips += int(is_const)
        max_spread_overall = max(max_spread_overall, spread)
        if float(np.std(thumb_u8.astype(np.float32))) < 1e-6:
            zero_var_thumbs += 1

    n_valid = len(valid_ids)
    thumb_h, thumb_w = thumb_size[1], thumb_size[0]
    thumbs_arr = (
        np.stack(thumbs, axis=0)
        if thumbs
        else np.empty((0, thumb_h, thumb_w), dtype=np.uint8)
    )
    all_cols = list(IMAGE_ONLY_FEATURES + FEATURE_DOMAINS["encoding"] + FEATURE_DOMAINS["geometry"])
    features_df = (
        pd.DataFrame(rows, index=valid_ids)[all_cols]
        if rows
        else pd.DataFrame(columns=all_cols, dtype=np.float64)
    )
    return SplitForensics(
        split_name=split_name,
        requested_count=requested_count,
        valid_ids=valid_ids,
        features_df=features_df,
        thumbs_u8=thumbs_arr,
        thumb_size=thumb_size,
        pixel_hist_u8=pixel_hist,
        interior_hist_u8=interior_hist,
        horiz_profile_mean=horiz_sum / max(n_valid, 1),
        vert_profile_mean=vert_sum / max(n_valid, 1),
        file_hashes=file_hashes,
        pixel_hashes=pixel_hashes,
        shape_counts=dict(sorted(shape_counter.items())),
        aspect_ratio_counts=dict(sorted(aspect_counter.items())),
        mode_counts=dict(sorted(mode_counter.items())),
        format_counts=dict(sorted(format_counter.items())),
        missing_ids=missing_ids,
        extra_files=extra_files,
        duplicate_input_ids=dup_input_ids,
        corrupt_images=corrupt_images,
        near_black_strips=near_black_strips,
        all_black_strips=all_black_strips,
        constant_strips=constant_strips,
        non_grayscale_strips=non_grayscale_strips,
        zero_variance_thumbnails=zero_var_thumbs,
        rgb_channel_spread_max_overall=max_spread_overall,
    )


def normalize_zero_mean_embeddings(
    thumbs_u8: np.ndarray,
    hflip: bool = False,
    vflip: bool = False,
) -> np.ndarray:
    """Convert grayscale thumbnails (N, H, W) to zero-mean L2-normalized float32 vectors."""
    if thumbs_u8.size == 0:
        feat_dim = int(np.prod(thumbs_u8.shape[1:])) if thumbs_u8.ndim >= 2 else 0
        return np.empty((0, feat_dim), dtype=np.float32)
    arr = thumbs_u8
    if hflip and arr.ndim == 3:
        arr = arr[:, :, ::-1]
    if vflip and arr.ndim == 3:
        arr = arr[:, ::-1, :]
    flat = arr.reshape(arr.shape[0], -1).astype(np.float32)
    centered = flat - flat.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.asarray(centered / (norms + 1e-8), dtype=np.float32)


def _compute_chunked_cosine_nn_arrays(
    query_embeddings: np.ndarray,
    ref_embeddings: np.ndarray,
    thresholds: Sequence[float] = (0.90, 0.95, 0.97, 0.99),
    chunk_size: int = 512,
    exclude_self: bool = False,
    query_ids: Sequence[str] | None = None,
    ref_ids: Sequence[str] | None = None,
    top_k_pairs: int = 25,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Compute chunked cosine nearest neighbors and return (json_report, best_ref_idx, best_sim)."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    n_q = int(query_embeddings.shape[0])
    n_r = int(ref_embeddings.shape[0])
    sorted_thresholds = sorted(float(t) for t in thresholds)

    if n_q == 0 or n_r == 0 or (exclude_self and n_q < 2):
        empty_report: dict[str, Any] = {
            "num_queries": n_q,
            "num_refs": n_r,
            "chunk_size": chunk_size,
            "exclude_self": exclude_self,
            "nn_similarity_stats": {},
            "thresholds": {
                f"{t:.2f}": {
                    "queries_with_match": 0,
                    "query_fraction": 0.0,
                    "query_pct": 0.0,
                    "total_pairs": 0,
                }
                for t in sorted_thresholds
            },
            "top_matches": [],
        }
        return empty_report, np.full(n_q, -1, dtype=np.int64), np.full(n_q, -np.inf, dtype=np.float32)
    if exclude_self and n_q != n_r:
        raise ValueError("exclude_self=True requires query_embeddings and ref_embeddings to align")

    q_norms = np.linalg.norm(query_embeddings, axis=1, keepdims=True)
    r_norms = np.linalg.norm(ref_embeddings, axis=1, keepdims=True)
    q_unit = (query_embeddings / np.maximum(q_norms, 1e-8)).astype(np.float32, copy=False)
    r_unit = (ref_embeddings / np.maximum(r_norms, 1e-8)).astype(np.float32, copy=False)

    best_sim = np.full(n_q, -np.inf, dtype=np.float32)
    best_ref = np.full(n_q, -1, dtype=np.int64)
    pair_counts = {t: 0 for t in sorted_thresholds}

    for q_start in range(0, n_q, chunk_size):
        q_end = min(q_start + chunk_size, n_q)
        q_block = q_unit[q_start:q_end]
        block_best = np.full(q_end - q_start, -np.inf, dtype=np.float32)
        block_arg = np.full(q_end - q_start, -1, dtype=np.int64)

        for r_start in range(0, n_r, chunk_size):
            r_end = min(r_start + chunk_size, n_r)
            sim_block = q_block @ r_unit[r_start:r_end].T
            if exclude_self and q_start < r_end and r_start < q_end:
                lo = max(q_start, r_start)
                hi = min(q_end, r_end)
                diag_idx = np.arange(hi - lo)
                sim_block[lo - q_start + diag_idx, lo - r_start + diag_idx] = -np.inf

            for t in sorted_thresholds:
                pair_counts[t] += int((sim_block >= t).sum())

            local_arg = np.argmax(sim_block, axis=1)
            local_max = sim_block[np.arange(sim_block.shape[0]), local_arg]
            improved = local_max > block_best
            block_best[improved] = local_max[improved]
            block_arg[improved] = r_start + local_arg[improved]

        best_sim[q_start:q_end] = block_best
        best_ref[q_start:q_end] = block_arg

    valid_mask = np.isfinite(best_sim)
    sims = best_sim[valid_mask].astype(np.float64)
    stats = {
        "min": _round_float(float(np.min(sims)), 5),
        "p25": _round_float(float(np.percentile(sims, 25)), 5),
        "p50": _round_float(float(np.percentile(sims, 50)), 5),
        "p75": _round_float(float(np.percentile(sims, 75)), 5),
        "p90": _round_float(float(np.percentile(sims, 90)), 5),
        "p95": _round_float(float(np.percentile(sims, 95)), 5),
        "p99": _round_float(float(np.percentile(sims, 99)), 5),
        "max": _round_float(float(np.max(sims)), 5),
        "mean": _round_float(float(np.mean(sims)), 5),
        "std": _round_float(float(np.std(sims)), 5),
    }

    threshold_report: dict[str, dict[str, float | int]] = {}
    for t in sorted_thresholds:
        matched_queries = int((best_sim >= t).sum())
        total_pairs = pair_counts[t] // 2 if exclude_self else pair_counts[t]
        frac = float(matched_queries / max(n_q, 1))
        threshold_report[f"{t:.2f}"] = {
            "queries_with_match": matched_queries,
            "query_fraction": _round_float(frac, 6),
            "query_pct": _round_float(100.0 * frac, 2),
            "total_pairs": int(total_pairs),
        }

    top_matches: list[dict[str, Any]] = []
    if top_k_pairs > 0:
        order = np.argsort(-best_sim)
        for q_idx in order.tolist():
            sim_val = float(best_sim[q_idx])
            r_idx = int(best_ref[q_idx])
            if not math.isfinite(sim_val) or r_idx < 0:
                continue
            q_label = str(query_ids[q_idx]) if query_ids is not None else str(q_idx)
            r_label = str(ref_ids[r_idx]) if ref_ids is not None else str(r_idx)
            top_matches.append(
                {
                    "query_id": q_label,
                    "ref_id": r_label,
                    "cosine_similarity": _round_float(sim_val, 6),
                }
            )
            if len(top_matches) >= top_k_pairs:
                break

    report: dict[str, Any] = {
        "num_queries": n_q,
        "num_refs": n_r,
        "chunk_size": chunk_size,
        "exclude_self": exclude_self,
        "nn_similarity_stats": stats,
        "thresholds": threshold_report,
        "top_matches": top_matches,
    }
    return report, best_ref, best_sim


def compute_chunked_cosine_nn(
    query_embeddings: np.ndarray,
    ref_embeddings: np.ndarray,
    thresholds: Sequence[float] = (0.90, 0.95, 0.97, 0.99),
    chunk_size: int = 512,
    exclude_self: bool = False,
    query_ids: Sequence[str] | None = None,
    ref_ids: Sequence[str] | None = None,
    top_k_pairs: int = 25,
) -> dict[str, Any]:
    """Compute memory-safe chunked cosine nearest neighbors and multi-threshold overlap counts."""
    report, _, _ = _compute_chunked_cosine_nn_arrays(
        query_embeddings=query_embeddings,
        ref_embeddings=ref_embeddings,
        thresholds=thresholds,
        chunk_size=chunk_size,
        exclude_self=exclude_self,
        query_ids=query_ids,
        ref_ids=ref_ids,
        top_k_pairs=top_k_pairs,
    )
    return report


def _group_embeddings_chunked(
    embeddings: np.ndarray,
    sim_thresh: float,
    chunk_size: int = 512,
) -> np.ndarray:
    """Cluster near-duplicate embeddings into connected components without full N x N allocation."""
    n_items = int(embeddings.shape[0])
    if n_items == 0:
        return np.empty((0,), dtype=np.int64)
    if n_items == 1:
        return np.array([0], dtype=np.int64)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit = (embeddings / np.maximum(norms, 1e-8)).astype(np.float32, copy=False)
    parent = list(range(n_items))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    for i_start in range(0, n_items, chunk_size):
        i_end = min(i_start + chunk_size, n_items)
        block_i = unit[i_start:i_end]
        for j_start in range(i_start, n_items, chunk_size):
            j_end = min(j_start + chunk_size, n_items)
            sim = block_i @ unit[j_start:j_end].T
            rows, cols = np.nonzero(sim >= sim_thresh)
            for r_off, c_off in zip(rows.tolist(), cols.tolist(), strict=True):
                gi = i_start + r_off
                gj = j_start + c_off
                if gi < gj:
                    _union(gi, gj)

    # Relabel compactly via scipy connected_components-style contiguous IDs
    remap: dict[int, int] = {}
    groups = np.empty(n_items, dtype=np.int64)
    for idx in range(n_items):
        root = _find(idx)
        if root not in remap:
            remap[root] = len(remap)
        groups[idx] = remap[root]
    return groups


def _compute_psi_1d(train_vals: np.ndarray, test_vals: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index using quantile bins fit strictly on train."""
    if train_vals.size == 0 or test_vals.size == 0:
        return 0.0
    # Cap bins on small splits to limit finite-sample bias (B - 1) * (1/n1 + 1/n2).
    eff_bins = min(n_bins, max(2, min(int(train_vals.size), int(test_vals.size)) // 25))
    quantiles = np.linspace(0.0, 1.0, eff_bins + 1)
    edges = np.unique(np.quantile(train_vals, quantiles))
    if edges.size < 2:
        # Constant on train: measure fraction of test that leaves the constant value.
        ref_val = float(train_vals[0])
        test_shift = float(np.mean(np.abs(test_vals - ref_val) > 1e-12))
        if test_shift == 0.0:
            return 0.0
        eps = 1e-6
        p_same = 1.0 - eps
        q_same = max(min(1.0 - test_shift, 1.0 - eps), eps)
        q_diff = max(min(test_shift, 1.0 - eps), eps)
        return float((p_same - q_same) * math.log(p_same / q_same) + (eps - q_diff) * math.log(eps / q_diff))

    edges[0] = -np.inf
    edges[-1] = np.inf
    tr_counts = np.histogram(train_vals, bins=edges)[0].astype(np.float64)
    te_counts = np.histogram(test_vals, bins=edges)[0].astype(np.float64)
    eps = 1e-6
    tr_pct = tr_counts / max(float(tr_counts.sum()), 1.0)
    te_pct = te_counts / max(float(te_counts.sum()), 1.0)
    tr_pct = np.clip(tr_pct, eps, 1.0)
    te_pct = np.clip(te_pct, eps, 1.0)
    tr_pct /= tr_pct.sum()
    te_pct /= te_pct.sum()
    return float(np.sum((te_pct - tr_pct) * np.log(te_pct / tr_pct)))


def _compute_psi_from_hist(tr_counts: np.ndarray, te_counts: np.ndarray) -> float:
    tr_total = float(tr_counts.sum())
    te_total = float(te_counts.sum())
    if tr_total <= 0.0 or te_total <= 0.0:
        return 0.0
    eps = 1e-6
    p = np.clip(tr_counts.astype(np.float64) / tr_total, eps, 1.0)
    q = np.clip(te_counts.astype(np.float64) / te_total, eps, 1.0)
    p /= p.sum()
    q /= q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def _feature_severity(
    ks: float,
    smd: float,
    psi: float,
    thresholds: ShiftThresholds,
    ks_crit: float = 0.0,
) -> str:
    abs_smd = abs(smd)
    ks_sig = ks > ks_crit
    if (
        (ks_sig and ks >= thresholds.ks_high)
        or abs_smd >= thresholds.smd_high
        or psi >= thresholds.psi_high
    ):
        return "high"
    if (
        (ks_sig and ks >= thresholds.ks_moderate)
        or abs_smd >= thresholds.smd_moderate
        or psi >= thresholds.psi_moderate
    ):
        return "moderate"
    if (
        (ks_sig and ks >= thresholds.ks_low)
        or abs_smd >= thresholds.smd_low
        or psi >= thresholds.psi_low
    ):
        return "low"
    return "none"


def _pixel_severity(w1: float, jsd: float, psi: float, thresholds: ShiftThresholds) -> str:
    if w1 >= thresholds.pixel_w1_high or jsd >= thresholds.pixel_jsd_high or psi >= thresholds.psi_high:
        return "high"
    if (
        w1 >= thresholds.pixel_w1_moderate
        or jsd >= thresholds.pixel_jsd_moderate
        or psi >= thresholds.psi_moderate
    ):
        return "moderate"
    if w1 >= thresholds.pixel_w1_low or jsd >= thresholds.pixel_jsd_low or psi >= thresholds.psi_low:
        return "low"
    return "none"


def _av_severity(auc: float, thresholds: ShiftThresholds) -> str:
    if auc >= thresholds.av_auc_high:
        return "high"
    if auc >= thresholds.av_auc_moderate:
        return "moderate"
    if auc >= thresholds.av_auc_low:
        return "low"
    return "none"


def _profile_severity(
    corr: float,
    centered_max_abs_diff: float,
    thresholds: ShiftThresholds,
) -> str:
    if centered_max_abs_diff < thresholds.profile_centered_diff_low:
        return "none"
    if centered_max_abs_diff >= thresholds.profile_centered_diff_high or (
        corr < thresholds.profile_corr_high
        and centered_max_abs_diff >= thresholds.profile_centered_diff_moderate
    ):
        return "high"
    if centered_max_abs_diff >= thresholds.profile_centered_diff_moderate or (
        corr < thresholds.profile_corr_moderate
        and centered_max_abs_diff >= thresholds.profile_centered_diff_low
    ):
        return "moderate"
    if centered_max_abs_diff >= thresholds.profile_centered_diff_low or corr < thresholds.profile_corr_low:
        return "low"
    return "none"


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2 or float(np.std(a)) < 1e-8 or float(np.std(b)) < 1e-8:
        return 1.0 if float(np.max(np.abs(a - b))) < 1e-6 else 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _categorical_drift(
    train_counts: dict[str, int],
    test_counts: dict[str, int],
) -> dict[str, Any]:
    tr_total = max(sum(train_counts.values()), 1)
    te_total = max(sum(test_counts.values()), 1)
    all_keys = sorted(set(train_counts) | set(test_counts))
    tvd = 0.5 * sum(
        abs(train_counts.get(k, 0) / tr_total - test_counts.get(k, 0) / te_total) for k in all_keys
    )
    unseen_in_train = sorted(k for k in test_counts if k not in train_counts)
    return {
        "train_counts": train_counts,
        "test_counts": test_counts,
        "total_variation_distance": _round_float(float(tvd), 6),
        "unseen_in_train": unseen_in_train,
    }


def _duplicate_groups_summary(hashes: dict[str, str], max_examples: int = 10) -> dict[str, Any]:
    buckets: dict[str, list[str]] = {}
    for img_id, digest in hashes.items():
        buckets.setdefault(digest, []).append(img_id)
    dup_groups = [sorted(ids) for ids in buckets.values() if len(ids) > 1]
    dup_groups.sort(key=len, reverse=True)
    redundant_images = sum(len(g) - 1 for g in dup_groups)
    return {
        "unique_hashes": len(buckets),
        "duplicate_groups": len(dup_groups),
        "redundant_images": int(redundant_images),
        "examples": dup_groups[:max_examples],
    }


def _cross_split_duplicates(
    train_hashes: dict[str, str],
    test_hashes: dict[str, str],
    max_examples: int = 25,
) -> dict[str, Any]:
    tr_index: dict[str, list[str]] = {}
    for img_id, digest in train_hashes.items():
        tr_index.setdefault(digest, []).append(img_id)
    matched_test_ids: list[str] = []
    examples: list[dict[str, Any]] = []
    for test_id, digest in sorted(test_hashes.items()):
        tr_matches = tr_index.get(digest)
        if not tr_matches:
            continue
        matched_test_ids.append(test_id)
        if len(examples) < max_examples:
            examples.append({"test_id": test_id, "train_ids": sorted(tr_matches)[:5]})
    n_test = max(len(test_hashes), 1)
    return {
        "matched_test_images": len(matched_test_ids),
        "matched_test_pct": _round_float(100.0 * len(matched_test_ids) / n_test, 2),
        "examples": examples,
    }


def compute_integrity_and_duplicate_audit(
    train: SplitForensics,
    test: SplitForensics,
) -> dict[str, Any]:
    """Compare geometry, file metadata, corruption counts, and exact byte/pixel duplicates."""
    shape_drift = _categorical_drift(train.shape_counts, test.shape_counts)
    aspect_drift = _categorical_drift(train.aspect_ratio_counts, test.aspect_ratio_counts)
    mode_drift = _categorical_drift(train.mode_counts, test.mode_counts)
    format_drift = _categorical_drift(train.format_counts, test.format_counts)

    has_integrity_issue = bool(
        train.missing_ids
        or test.missing_ids
        or train.corrupt_images
        or test.corrupt_images
        or train.duplicate_input_ids
        or test.duplicate_input_ids
    )
    has_geometry_shift = bool(
        shape_drift["unseen_in_train"]
        or aspect_drift["unseen_in_train"]
        or mode_drift["unseen_in_train"]
        or shape_drift["total_variation_distance"] > 0.0
        or mode_drift["total_variation_distance"] > 0.0
    )

    def _split_health(sp: SplitForensics) -> dict[str, Any]:
        n_valid = max(len(sp.valid_ids), 1)
        return {
            "requested_count": sp.requested_count,
            "valid_count": len(sp.valid_ids),
            "missing_count": len(sp.missing_ids),
            "missing_sample": sp.missing_ids[:20],
            "extra_files_count": len(sp.extra_files),
            "extra_files_sample": sp.extra_files[:20],
            "duplicate_input_ids": sp.duplicate_input_ids,
            "corrupt_count": len(sp.corrupt_images),
            "corrupt_sample": sp.corrupt_images[:20],
            "near_black_strips": sp.near_black_strips,
            "near_black_strips_pct": _round_float(100.0 * sp.near_black_strips / n_valid, 2),
            "all_black_strips": sp.all_black_strips,
            "constant_strips": sp.constant_strips,
            "non_grayscale_strips": sp.non_grayscale_strips,
            "zero_variance_thumbnails": sp.zero_variance_thumbnails,
            "rgb_channel_spread_max": _round_float(sp.rgb_channel_spread_max_overall, 2),
        }

    return {
        "train": _split_health(train),
        "test": _split_health(test),
        "shapes": shape_drift,
        "aspect_ratios": aspect_drift,
        "modes": mode_drift,
        "formats": format_drift,
        "exact_file_sha256": {
            "within_train": _duplicate_groups_summary(train.file_hashes),
            "within_test": _duplicate_groups_summary(test.file_hashes),
            "train_test_overlap": _cross_split_duplicates(train.file_hashes, test.file_hashes),
        },
        "exact_pixel_blake2b": {
            "within_train": _duplicate_groups_summary(train.pixel_hashes),
            "within_test": _duplicate_groups_summary(test.pixel_hashes),
            "train_test_overlap": _cross_split_duplicates(train.pixel_hashes, test.pixel_hashes),
        },
        "has_integrity_issue": has_integrity_issue,
        "has_geometry_or_mode_shift": has_geometry_shift,
    }


def _histogram_drift(
    tr_hist: np.ndarray,
    te_hist: np.ndarray,
    thresholds: ShiftThresholds,
) -> dict[str, Any]:
    tr_total = float(tr_hist.sum())
    te_total = float(te_hist.sum())
    if tr_total <= 0.0 or te_total <= 0.0:
        return {
            "train_pixel_mean_u8": 0.0,
            "train_pixel_std_u8": 0.0,
            "test_pixel_mean_u8": 0.0,
            "test_pixel_std_u8": 0.0,
            "wasserstein_u8": 0.0,
            "wasserstein_unit": 0.0,
            "jensen_shannon_divergence_bits": 0.0,
            "psi_16bin": 0.0,
            "hist_16bin_edges": [float(e) for e in np.linspace(0, 256, 17)],
            "train_hist_16bin": [0.0] * 16,
            "test_hist_16bin": [0.0] * 16,
            "train_quantiles_u8": {name: 0.0 for name in QUANTILE_NAMES},
            "test_quantiles_u8": {name: 0.0 for name in QUANTILE_NAMES},
            "severity": "none",
        }
    bins = np.arange(256, dtype=np.float64)
    p = tr_hist.astype(np.float64) / tr_total
    q = te_hist.astype(np.float64) / te_total
    tr_mean = float((p * bins).sum())
    te_mean = float((q * bins).sum())
    tr_std = float(np.sqrt(max(float((p * (bins - tr_mean) ** 2).sum()), 0.0)))
    te_std = float(np.sqrt(max(float((q * (bins - te_mean) ** 2).sum()), 0.0)))
    w1_u8 = float(np.sum(np.abs(np.cumsum(p) - np.cumsum(q))))
    jsd_dist = float(jensenshannon(p, q, base=2.0))
    jsd_bits = jsd_dist * jsd_dist if math.isfinite(jsd_dist) else 0.0

    tr_16 = tr_hist.reshape(16, 16).sum(axis=1)
    te_16 = te_hist.reshape(16, 16).sum(axis=1)
    psi_16 = _compute_psi_from_hist(tr_16, te_16)
    tr_q = _quantiles_from_hist(tr_hist, QUANTILE_PROBS)
    te_q = _quantiles_from_hist(te_hist, QUANTILE_PROBS)
    return {
        "train_pixel_mean_u8": _round_float(tr_mean, 3),
        "train_pixel_std_u8": _round_float(tr_std, 3),
        "test_pixel_mean_u8": _round_float(te_mean, 3),
        "test_pixel_std_u8": _round_float(te_std, 3),
        "wasserstein_u8": _round_float(w1_u8, 4),
        "wasserstein_unit": _round_float(w1_u8 / 255.0, 6),
        "jensen_shannon_divergence_bits": _round_float(jsd_bits, 6),
        "psi_16bin": _round_float(psi_16, 6),
        "hist_16bin_edges": [float(e) for e in np.linspace(0, 256, 17)],
        "train_hist_16bin": [_round_float(float(v / tr_total), 6) for v in tr_16],
        "test_hist_16bin": [_round_float(float(v / te_total), 6) for v in te_16],
        "train_quantiles_u8": dict(zip(QUANTILE_NAMES, tr_q, strict=True)),
        "test_quantiles_u8": dict(zip(QUANTILE_NAMES, te_q, strict=True)),
        "severity": _pixel_severity(w1_u8, jsd_bits, psi_16, thresholds),
    }


def compute_pooled_pixel_drift(
    train: SplitForensics,
    test: SplitForensics,
    thresholds: ShiftThresholds = DEFAULT_SHIFT_THRESHOLDS,
) -> dict[str, Any]:
    """Compare pooled pixel intensity distributions (all and interior) and spatial luminance profiles."""
    h_corr = _safe_corr(train.horiz_profile_mean, test.horiz_profile_mean)
    v_corr = _safe_corr(train.vert_profile_mean, test.vert_profile_mean)
    h_max_diff = float(np.max(np.abs(train.horiz_profile_mean - test.horiz_profile_mean)))
    v_max_diff = float(np.max(np.abs(train.vert_profile_mean - test.vert_profile_mean)))
    h_centered_diff = float(
        np.max(
            np.abs(
                (train.horiz_profile_mean - float(train.horiz_profile_mean.mean()))
                - (test.horiz_profile_mean - float(test.horiz_profile_mean.mean()))
            )
        )
    )
    v_centered_diff = float(
        np.max(
            np.abs(
                (train.vert_profile_mean - float(train.vert_profile_mean.mean()))
                - (test.vert_profile_mean - float(test.vert_profile_mean.mean()))
            )
        )
    )
    return {
        "all_pixels": _histogram_drift(train.pixel_hist_u8, test.pixel_hist_u8, thresholds),
        "interior_pixels_gt_near_black": _histogram_drift(
            train.interior_hist_u8, test.interior_hist_u8, thresholds
        ),
        "horizontal_luminance_profile": {
            "num_bins": HORIZ_PROFILE_BINS,
            "train_mean_u8": [_round_float(float(v), 3) for v in train.horiz_profile_mean],
            "test_mean_u8": [_round_float(float(v), 3) for v in test.horiz_profile_mean],
            "pearson_corr": _round_float(h_corr, 6),
            "max_abs_diff_u8": _round_float(h_max_diff, 3),
            "centered_max_abs_diff_u8": _round_float(h_centered_diff, 3),
            "severity": _profile_severity(h_corr, h_centered_diff, thresholds),
        },
        "vertical_luminance_profile": {
            "num_bins": VERT_PROFILE_BINS,
            "train_mean_u8": [_round_float(float(v), 3) for v in train.vert_profile_mean],
            "test_mean_u8": [_round_float(float(v), 3) for v in test.vert_profile_mean],
            "pearson_corr": _round_float(v_corr, 6),
            "max_abs_diff_u8": _round_float(v_max_diff, 3),
            "centered_max_abs_diff_u8": _round_float(v_centered_diff, 3),
            "severity": _profile_severity(v_corr, v_centered_diff, thresholds),
        },
    }


def compute_feature_drift(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    thresholds: ShiftThresholds = DEFAULT_SHIFT_THRESHOLDS,
) -> dict[str, Any]:
    """Compute per-feature drift effect sizes (KS, SMD, PSI, Wasserstein) and domain summaries."""
    n_tr = len(train_df)
    n_te = len(test_df)
    ks_crit = (
        float(1.36 * math.sqrt((n_tr + n_te) / (n_tr * n_te))) if n_tr > 0 and n_te > 0 else 1.0
    )

    per_feature: dict[str, dict[str, Any]] = {}
    for col in train_df.columns:
        if col not in test_df.columns:
            continue
        tr = train_df[col].to_numpy(dtype=np.float64)
        te = test_df[col].to_numpy(dtype=np.float64)
        tr = tr[np.isfinite(tr)]
        te = te[np.isfinite(te)]
        if tr.size == 0 or te.size == 0:
            continue

        tr_mean = float(np.mean(tr))
        te_mean = float(np.mean(te))
        tr_std = float(np.std(tr))
        te_std = float(np.std(te))
        tr_p05, tr_p25, tr_med, tr_p75, tr_p95 = (
            float(v) for v in np.percentile(tr, [5, 25, 50, 75, 95])
        )
        te_p05, te_p25, te_med, te_p75, te_p95 = (
            float(v) for v in np.percentile(te, [5, 25, 50, 75, 95])
        )
        tr_iqr = tr_p75 - tr_p25
        te_iqr = te_p75 - te_p25
        pooled_std = float(np.sqrt(0.5 * (tr_std * tr_std + te_std * te_std)))
        mean_diff = te_mean - tr_mean
        smd = 0.0 if pooled_std < 1e-12 else mean_diff / pooled_std
        ks_res = ks_2samp(tr, te)
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)
        psi = _compute_psi_1d(tr, te, n_bins=10)
        w1 = float(wasserstein_distance(tr, te))
        scale = tr_iqr if tr_iqr > 1e-12 else tr_std
        w1_norm = 0.0 if scale < 1e-12 else w1 / scale
        var_ratio = 1.0 if tr_std < 1e-12 and te_std < 1e-12 else te_std / max(tr_std, 1e-12)
        sev = _feature_severity(ks_stat, smd, psi, thresholds, ks_crit=ks_crit)

        per_feature[col] = {
            "train_mean": _round_float(tr_mean),
            "train_std": _round_float(tr_std),
            "train_median": _round_float(tr_med),
            "train_iqr": _round_float(tr_iqr),
            "train_p05": _round_float(tr_p05),
            "train_p95": _round_float(tr_p95),
            "test_mean": _round_float(te_mean),
            "test_std": _round_float(te_std),
            "test_median": _round_float(te_med),
            "test_iqr": _round_float(te_iqr),
            "test_p05": _round_float(te_p05),
            "test_p95": _round_float(te_p95),
            "mean_diff": _round_float(mean_diff),
            "smd": _round_float(smd, 4),
            "ks_stat": _round_float(ks_stat, 4),
            "ks_pvalue": _round_float(ks_pval, 8),
            "psi": _round_float(psi, 4),
            "wasserstein": _round_float(w1),
            "wasserstein_norm": _round_float(w1_norm, 4),
            "std_ratio": _round_float(var_ratio, 4),
            "severity": sev,
        }

    domain_summary: dict[str, dict[str, Any]] = {}
    for domain, cols in FEATURE_DOMAINS.items():
        present = [c for c in cols if c in per_feature]
        if not present:
            domain_summary[domain] = {
                "severity": "none",
                "max_ks": 0.0,
                "max_abs_smd": 0.0,
                "max_psi": 0.0,
                "high_count": 0,
                "moderate_count": 0,
                "top_features": [],
            }
            continue
        ordered = sorted(
            present,
            key=lambda c: (
                SEVERITY_ORDER[per_feature[c]["severity"]],
                per_feature[c]["ks_stat"],
                abs(per_feature[c]["smd"]),
                per_feature[c]["psi"],
            ),
            reverse=True,
        )
        domain_summary[domain] = {
            "severity": _max_severity([per_feature[c]["severity"] for c in present]),
            "max_ks": _round_float(max(float(per_feature[c]["ks_stat"]) for c in present), 4),
            "max_abs_smd": _round_float(max(abs(float(per_feature[c]["smd"])) for c in present), 4),
            "max_psi": _round_float(max(float(per_feature[c]["psi"]) for c in present), 4),
            "high_count": sum(1 for c in present if per_feature[c]["severity"] == "high"),
            "moderate_count": sum(1 for c in present if per_feature[c]["severity"] == "moderate"),
            "top_features": [
                {
                    "feature": c,
                    "severity": per_feature[c]["severity"],
                    "ks_stat": per_feature[c]["ks_stat"],
                    "smd": per_feature[c]["smd"],
                    "psi": per_feature[c]["psi"],
                }
                for c in ordered[:5]
            ],
        }

    ranked_all = sorted(
        per_feature.items(),
        key=lambda kv: (
            SEVERITY_ORDER[kv[1]["severity"]],
            kv[1]["ks_stat"],
            abs(kv[1]["smd"]),
            kv[1]["psi"],
        ),
        reverse=True,
    )
    return {
        "n_train": n_tr,
        "n_test": n_te,
        "ks_critical_alpha05": _round_float(ks_crit, 4),
        "note": "Severity flags rely on effect sizes (KS, SMD, PSI), not large-sample p-values.",
        "domain_summary": domain_summary,
        "top_drifting_features": [
            {
                "feature": name,
                "severity": vals["severity"],
                "ks_stat": vals["ks_stat"],
                "smd": vals["smd"],
                "psi": vals["psi"],
            }
            for name, vals in ranked_all[:10]
        ],
        "per_feature": per_feature,
    }


def _build_av_splits(
    y: np.ndarray,
    n_splits: int,
    seed: int,
    train_groups: np.ndarray | None,
    test_groups: np.ndarray | None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], bool]:
    n_train = int((y == 0).sum())
    n_test = int((y == 1).sum())
    eff_splits = min(n_splits, n_train, n_test)
    if eff_splits < 2:
        raise ValueError(f"Need at least 2 images per split for adversarial validation, got {n_train}, {n_test}")

    if train_groups is not None:
        tr_g = np.asarray(train_groups, dtype=np.int64)
        offset = int(tr_g.max()) + 1 if tr_g.size else 0
        if test_groups is not None:
            te_g = np.asarray(test_groups, dtype=np.int64) + offset
        else:
            te_g = np.arange(n_test, dtype=np.int64) + offset
        groups = np.concatenate([tr_g, te_g])
        n_unique_tr = int(np.unique(tr_g).size)
        n_unique_te = int(np.unique(te_g).size)
        group_splits = min(eff_splits, n_unique_tr, n_unique_te)
        if group_splits >= 2:
            sgkf = StratifiedGroupKFold(n_splits=group_splits, shuffle=True, random_state=seed)
            return list(sgkf.split(np.zeros_like(y), y, groups=groups)), True

    skf = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros_like(y), y)), False


def _eval_tabular_av(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    feature_names: Sequence[str],
    seed: int,
    thresholds: ShiftThresholds,
    compute_importance: bool = True,
) -> tuple[dict[str, Any], np.ndarray]:
    """Run zero-leakage OOF LogReg + HistGradientBoosting adversarial validation on tabular stats."""
    oof_lr = np.zeros(len(y), dtype=np.float64)
    oof_hgb = np.zeros(len(y), dtype=np.float64)
    lr_fold_aucs: list[float] = []
    hgb_fold_aucs: list[float] = []
    lr_coef_acc = np.zeros(len(feature_names), dtype=np.float64)
    hgb_imp_acc = np.zeros(len(feature_names), dtype=np.float64)
    imp_folds = 0

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]

        lr_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed + fold_idx,
                    ),
                ),
            ]
        )
        lr_pipe.fit(X_tr, y_tr)
        p_lr = lr_pipe.predict_proba(X_va)[:, 1]
        oof_lr[va_idx] = p_lr
        if len(np.unique(y_va)) == 2:
            lr_fold_aucs.append(float(roc_auc_score(y_va, p_lr)))
        lr_coef_acc += np.abs(lr_pipe.named_steps["clf"].coef_.ravel())

        hgb = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=200,
            learning_rate=0.05,
            min_samples_leaf=min(30, max(5, len(tr_idx) // 20)),
            class_weight="balanced",
            random_state=seed + fold_idx,
        )
        hgb.fit(X_tr, y_tr)
        p_hgb = hgb.predict_proba(X_va)[:, 1]
        oof_hgb[va_idx] = p_hgb
        if len(np.unique(y_va)) == 2:
            hgb_fold_aucs.append(float(roc_auc_score(y_va, p_hgb)))

        if compute_importance and len(np.unique(y_va)) == 2:
            perm = permutation_importance(
                hgb,
                X_va,
                y_va,
                scoring="roc_auc",
                n_repeats=3,
                random_state=seed + fold_idx,
            )
            hgb_imp_acc += perm.importances_mean
            imp_folds += 1

    n_folds = max(len(splits), 1)
    lr_oof_auc = float(roc_auc_score(y, oof_lr))
    lr_oof_ap = float(average_precision_score(y, oof_lr))
    hgb_oof_auc = float(roc_auc_score(y, oof_hgb))
    hgb_oof_ap = float(average_precision_score(y, oof_hgb))
    mean_lr_coef = lr_coef_acc / n_folds
    mean_hgb_imp = hgb_imp_acc / max(imp_folds, 1)

    lr_top = [
        {"feature": feature_names[int(i)], "mean_abs_coef": _round_float(float(mean_lr_coef[int(i)]), 5)}
        for i in np.argsort(-mean_lr_coef)[:10]
    ]
    hgb_top = [
        {"feature": feature_names[int(i)], "val_perm_auc_drop": _round_float(float(mean_hgb_imp[int(i)]), 5)}
        for i in np.argsort(-mean_hgb_imp)[:10]
    ]
    best_auc = max(lr_oof_auc, hgb_oof_auc)
    result = {
        "n_features": len(feature_names),
        "logreg": {
            "oof_roc_auc": _round_float(lr_oof_auc, 5),
            "oof_pr_auc": _round_float(lr_oof_ap, 5),
            "fold_aucs": [_round_float(a, 5) for a in lr_fold_aucs],
            "fold_auc_std": _round_float(float(np.std(lr_fold_aucs)), 5),
            "severity": _av_severity(lr_oof_auc, thresholds),
            "top_features": lr_top,
        },
        "hist_gbdt": {
            "oof_roc_auc": _round_float(hgb_oof_auc, 5),
            "oof_pr_auc": _round_float(hgb_oof_ap, 5),
            "fold_aucs": [_round_float(a, 5) for a in hgb_fold_aucs],
            "fold_auc_std": _round_float(float(np.std(hgb_fold_aucs)), 5),
            "severity": _av_severity(hgb_oof_auc, thresholds),
            "top_features": hgb_top,
        },
        "max_oof_roc_auc": _round_float(best_auc, 5),
        "severity": _av_severity(best_auc, thresholds),
    }
    return result, oof_hgb


def _eval_thumbnail_av(
    X_thumb: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    n_components: int,
    seed: int,
    thresholds: ShiftThresholds,
) -> dict[str, Any]:
    """Run zero-leakage OOF PCA+LogReg and PCA+HistGBDT adversarial validation on thumbnails."""
    oof_lr = np.zeros(len(y), dtype=np.float64)
    oof_hgb = np.zeros(len(y), dtype=np.float64)
    lr_fold_aucs: list[float] = []
    hgb_fold_aucs: list[float] = []
    used_components: list[int] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        X_tr, y_tr = X_thumb[tr_idx], y[tr_idx]
        X_va, y_va = X_thumb[va_idx], y[va_idx]
        k = min(n_components, max(1, len(tr_idx) - 1), X_thumb.shape[1])
        used_components.append(k)

        pca_pipe = Pipeline(
            [
                ("center", StandardScaler(with_std=False)),
                ("pca", PCA(n_components=k, svd_solver="auto", random_state=seed + fold_idx)),
            ]
        )
        Z_tr = pca_pipe.fit_transform(X_tr)
        Z_va = pca_pipe.transform(X_va)

        lr = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=seed + fold_idx,
        )
        lr.fit(Z_tr, y_tr)
        p_lr = lr.predict_proba(Z_va)[:, 1]
        oof_lr[va_idx] = p_lr
        if len(np.unique(y_va)) == 2:
            lr_fold_aucs.append(float(roc_auc_score(y_va, p_lr)))

        hgb = HistGradientBoostingClassifier(
            max_depth=4,
            max_iter=150,
            learning_rate=0.05,
            min_samples_leaf=min(30, max(5, len(tr_idx) // 20)),
            class_weight="balanced",
            random_state=seed + fold_idx,
        )
        hgb.fit(Z_tr, y_tr)
        p_hgb = hgb.predict_proba(Z_va)[:, 1]
        oof_hgb[va_idx] = p_hgb
        if len(np.unique(y_va)) == 2:
            hgb_fold_aucs.append(float(roc_auc_score(y_va, p_hgb)))

    lr_oof_auc = float(roc_auc_score(y, oof_lr))
    lr_oof_ap = float(average_precision_score(y, oof_lr))
    hgb_oof_auc = float(roc_auc_score(y, oof_hgb))
    hgb_oof_ap = float(average_precision_score(y, oof_hgb))
    best_auc = max(lr_oof_auc, hgb_oof_auc)
    return {
        "input_dim": int(X_thumb.shape[1]),
        "pca_components": int(min(used_components)) if used_components else 0,
        "logreg": {
            "oof_roc_auc": _round_float(lr_oof_auc, 5),
            "oof_pr_auc": _round_float(lr_oof_ap, 5),
            "fold_aucs": [_round_float(a, 5) for a in lr_fold_aucs],
            "fold_auc_std": _round_float(float(np.std(lr_fold_aucs)), 5),
            "severity": _av_severity(lr_oof_auc, thresholds),
        },
        "hist_gbdt": {
            "oof_roc_auc": _round_float(hgb_oof_auc, 5),
            "oof_pr_auc": _round_float(hgb_oof_ap, 5),
            "fold_aucs": [_round_float(a, 5) for a in hgb_fold_aucs],
            "fold_auc_std": _round_float(float(np.std(hgb_fold_aucs)), 5),
            "severity": _av_severity(hgb_oof_auc, thresholds),
        },
        "max_oof_roc_auc": _round_float(best_auc, 5),
        "severity": _av_severity(best_auc, thresholds),
    }


def run_adversarial_validation(
    train: SplitForensics,
    test: SplitForensics,
    n_splits: int = 5,
    pca_components: int = 64,
    seed: int = 42,
    train_groups: np.ndarray | None = None,
    test_groups: np.ndarray | None = None,
    thresholds: ShiftThresholds = DEFAULT_SHIFT_THRESHOLDS,
    top_suspicious_k: int = 20,
) -> dict[str, Any]:
    """Run zero-leakage adversarial validation across summary features and thumbnail representations."""
    n_tr = len(train.valid_ids)
    n_te = len(test.valid_ids)
    if n_tr < 2 or n_te < 2:
        return {
            "status": "skipped",
            "reason": f"Need at least 2 valid images per split, got train={n_tr}, test={n_te}",
            "group_aware_cv": False,
            "severity": "none",
        }

    y = np.concatenate([np.zeros(n_tr, dtype=np.int64), np.ones(n_te, dtype=np.int64)])
    splits, group_aware = _build_av_splits(
        y=y,
        n_splits=n_splits,
        seed=seed,
        train_groups=train_groups,
        test_groups=test_groups,
    )

    img_cols = list(IMAGE_ONLY_FEATURES)
    enc_cols = list(ENCODING_INCLUDED_FEATURES)
    X_img = np.vstack(
        [
            train.features_df[img_cols].to_numpy(dtype=np.float64),
            test.features_df[img_cols].to_numpy(dtype=np.float64),
        ]
    )
    X_enc = np.vstack(
        [
            train.features_df[enc_cols].to_numpy(dtype=np.float64),
            test.features_df[enc_cols].to_numpy(dtype=np.float64),
        ]
    )
    summary_img, oof_img_hgb = _eval_tabular_av(
        X=X_img,
        y=y,
        splits=splits,
        feature_names=img_cols,
        seed=seed,
        thresholds=thresholds,
        compute_importance=True,
    )
    summary_enc, _ = _eval_tabular_av(
        X=X_enc,
        y=y,
        splits=splits,
        feature_names=enc_cols,
        seed=seed,
        thresholds=thresholds,
        compute_importance=True,
    )

    raw_thumb_tr = train.thumbs_u8.reshape(n_tr, -1).astype(np.float32) / 255.0
    raw_thumb_te = test.thumbs_u8.reshape(n_te, -1).astype(np.float32) / 255.0
    X_thumb_raw = np.vstack([raw_thumb_tr, raw_thumb_te])
    thumb_raw_res = _eval_thumbnail_av(
        X_thumb=X_thumb_raw,
        y=y,
        splits=splits,
        n_components=pca_components,
        seed=seed,
        thresholds=thresholds,
    )

    zm_tr = normalize_zero_mean_embeddings(train.thumbs_u8)
    zm_te = normalize_zero_mean_embeddings(test.thumbs_u8)
    X_thumb_zm = np.vstack([zm_tr, zm_te])
    thumb_zm_res = _eval_thumbnail_av(
        X_thumb=X_thumb_zm,
        y=y,
        splits=splits,
        n_components=pca_components,
        seed=seed,
        thresholds=thresholds,
    )

    test_probs = oof_img_hgb[n_tr:]
    top_order = np.argsort(-test_probs)[: min(top_suspicious_k, n_te)]
    suspicious_test: list[dict[str, Any]] = []
    for idx in top_order.tolist():
        img_id = test.valid_ids[idx]
        row = test.features_df.loc[img_id]
        suspicious_test.append(
            {
                "image_id": img_id,
                "p_test_oof": _round_float(float(test_probs[idx]), 5),
                "mean": _round_float(float(row["mean"]), 2),
                "std": _round_float(float(row["std"]), 2),
                "interior_mean": _round_float(float(row["interior_mean"]), 2),
                "near_black_frac": _round_float(float(row["near_black_frac"]), 4),
                "sobel_mag_mean": _round_float(float(row["sobel_mag_mean"]), 2),
                "laplacian_var": _round_float(float(row["laplacian_var"]), 2),
            }
        )

    visual_av_sev = _max_severity(
        [summary_img["severity"], thumb_raw_res["severity"], thumb_zm_res["severity"]]
    )
    overall_av_sev = _max_severity([visual_av_sev, summary_enc["severity"]])
    return {
        "status": "ok",
        "cv_scheme": "StratifiedGroupKFold" if group_aware else "StratifiedKFold",
        "group_aware_cv": group_aware,
        "n_splits": len(splits),
        "n_train": n_tr,
        "n_test": n_te,
        "summary_stats_image_only": summary_img,
        "summary_stats_with_encoding": summary_enc,
        "thumbnail_raw": thumb_raw_res,
        "thumbnail_zero_mean_unit": thumb_zm_res,
        "visual_severity": visual_av_sev,
        "severity": overall_av_sev,
        "top_suspicious_test_images": suspicious_test,
    }


def _compute_fold_overlap_distribution(
    test_best_ref: np.ndarray,
    test_best_sim: np.ndarray,
    train_ids: Sequence[str],
    folds_df: pd.DataFrame | None,
    sim_thresh: float,
) -> dict[str, int] | None:
    if folds_df is None or test_best_ref.size == 0:
        return None
    fold_col = "fold_balanced" if "fold_balanced" in folds_df.columns else "fold"
    if fold_col not in folds_df.columns or "image_id" not in folds_df.columns:
        return None
    id_to_fold = dict(
        zip(folds_df["image_id"].astype(str), folds_df[fold_col].astype(int), strict=True)
    )
    counts: Counter[str] = Counter()
    matched_idx = np.flatnonzero(test_best_sim >= sim_thresh)
    for qi in matched_idx.tolist():
        ri = int(test_best_ref[qi])
        if ri < 0 or ri >= len(train_ids):
            continue
        f_val = id_to_fold.get(str(train_ids[ri]))
        if f_val is not None:
            counts[str(f_val)] += 1
    return dict(sorted(counts.items()))


def _build_flags(
    integrity: dict[str, Any],
    pooled: dict[str, Any],
    feature_drift: dict[str, Any],
    coil_overlap: dict[str, Any],
    adversarial: dict[str, Any],
    thresholds: ShiftThresholds,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    dom = feature_drift["domain_summary"]
    geom_sev = "none"
    flags: list[dict[str, Any]] = []

    if integrity["has_integrity_issue"]:
        geom_sev = "high"
        flags.append(
            {
                "code": "CORRUPT_OR_MISSING_IMAGES",
                "severity": "high",
                "message": "Detected missing, duplicate-ID, or corrupt images in train or test.",
                "evidence": {
                    "train_missing": integrity["train"]["missing_count"],
                    "test_missing": integrity["test"]["missing_count"],
                    "train_corrupt": integrity["train"]["corrupt_count"],
                    "test_corrupt": integrity["test"]["corrupt_count"],
                    "train_duplicate_ids": integrity["train"]["duplicate_input_ids"],
                    "test_duplicate_ids": integrity["test"]["duplicate_input_ids"],
                },
            }
        )
    if integrity["has_geometry_or_mode_shift"]:
        geom_sev = _max_severity([geom_sev, "high"])
        flags.append(
            {
                "code": "IMAGE_GEOMETRY_OR_MODE_SHIFT",
                "severity": "high",
                "message": "Observed image shape, aspect ratio, or color-mode mismatch between train and test.",
                "evidence": {
                    "shapes_tvd": integrity["shapes"]["total_variation_distance"],
                    "unseen_test_shapes": integrity["shapes"]["unseen_in_train"],
                    "modes_tvd": integrity["modes"]["total_variation_distance"],
                    "unseen_test_modes": integrity["modes"]["unseen_in_train"],
                },
            }
        )

    enc_domain_sev = str(dom["encoding"]["severity"])
    enc_av_sev = "none"
    if adversarial.get("status") == "ok":
        img_auc = float(adversarial["summary_stats_image_only"]["max_oof_roc_auc"])
        enc_auc = float(adversarial["summary_stats_with_encoding"]["max_oof_roc_auc"])
        if enc_auc - img_auc >= 0.05 and enc_auc >= thresholds.av_auc_low:
            enc_av_sev = _av_severity(enc_auc, thresholds)
    enc_fmt_sev = "none"
    if integrity["formats"]["unseen_in_train"] or (
        float(integrity["formats"]["total_variation_distance"]) > 0.05
    ):
        enc_fmt_sev = "moderate"
    encoding_sev = _max_severity([enc_domain_sev, enc_av_sev, enc_fmt_sev])
    if encoding_sev in {"moderate", "high"}:
        flags.append(
            {
                "code": "ENCODING_COMPRESSION_SHIFT",
                "severity": encoding_sev,
                "message": "File size / compression density differs between train and test.",
                "evidence": {
                    "encoding_domain": dom["encoding"],
                    "format_tvd": integrity["formats"]["total_variation_distance"],
                },
            }
        )

    exposure_sev = _max_severity(
        [
            dom["exposure_and_intensity"]["severity"],
            pooled["all_pixels"]["severity"],
            pooled["interior_pixels_gt_near_black"]["severity"],
        ]
    )
    if exposure_sev in {"moderate", "high"}:
        flags.append(
            {
                "code": "ILLUMINATION_EXPOSURE_SHIFT",
                "severity": exposure_sev,
                "message": "Intensity distribution shifted between train and test.",
                "evidence": {
                    "all_pixel_w1_u8": pooled["all_pixels"]["wasserstein_u8"],
                    "all_pixel_jsd_bits": pooled["all_pixels"]["jensen_shannon_divergence_bits"],
                    "interior_pixel_w1_u8": pooled["interior_pixels_gt_near_black"]["wasserstein_u8"],
                    "top_features": dom["exposure_and_intensity"]["top_features"][:3],
                },
            }
        )

    border_sev = _max_severity(
        [
            dom["borders_and_vignette"]["severity"],
            pooled["horizontal_luminance_profile"]["severity"],
            pooled["vertical_luminance_profile"]["severity"],
        ]
    )
    if border_sev in {"moderate", "high"}:
        flags.append(
            {
                "code": "BLACK_BORDER_OR_VIGNETTE_SHIFT",
                "severity": border_sev,
                "message": "Dark coil borders or spatial luminance profiles differ between train and test.",
                "evidence": {
                    "train_near_black_strips_pct": integrity["train"]["near_black_strips_pct"],
                    "test_near_black_strips_pct": integrity["test"]["near_black_strips_pct"],
                    "horiz_profile_corr": pooled["horizontal_luminance_profile"]["pearson_corr"],
                    "vert_profile_corr": pooled["vertical_luminance_profile"]["pearson_corr"],
                    "top_features": dom["borders_and_vignette"]["top_features"][:3],
                },
            }
        )

    tex_sev = str(dom["texture_and_frequency"]["severity"])
    if tex_sev in {"moderate", "high"}:
        flags.append(
            {
                "code": "TEXTURE_OR_FREQUENCY_SHIFT",
                "severity": tex_sev,
                "message": "Edge sharpness, rolling texture, or FFT frequency spectrum differs between train and test.",
                "evidence": {"top_features": dom["texture_and_frequency"]["top_features"][:4]},
            }
        )

    exact_byte_ov = int(integrity["exact_file_sha256"]["train_test_overlap"]["matched_test_images"])
    exact_pix_ov = int(integrity["exact_pixel_blake2b"]["train_test_overlap"]["matched_test_images"])
    if exact_byte_ov > 0 or exact_pix_ov > 0:
        flags.append(
            {
                "code": "EXACT_TRAIN_TEST_DUPLICATES",
                "severity": "moderate",
                "message": "Found exact duplicate images shared between train and test.",
                "evidence": {
                    "exact_file_matches": exact_byte_ov,
                    "exact_pixel_matches": exact_pix_ov,
                },
            }
        )

    group_key = f"{thresholds.coil_group_threshold:.2f}"
    t2t_pct = float(coil_overlap["test_to_train"]["thresholds"].get(group_key, {}).get("query_pct", 0.0))
    within_tr_pct = float(
        coil_overlap["within_train"]["thresholds"].get(group_key, {}).get("query_pct", 0.0)
    )
    if t2t_pct >= 1.0:
        ov_sev = "moderate" if t2t_pct >= 5.0 else "low"
        flags.append(
            {
                "code": "COIL_OVERLAP_TEST_TO_TRAIN",
                "severity": ov_sev,
                "message": "Near-duplicate coil overlap detected between test and train; group-split CV may be conservative relative to test.",
                "evidence": {
                    "similarity_threshold": thresholds.coil_group_threshold,
                    "test_matching_train_pct": t2t_pct,
                    "within_train_baseline_pct": within_tr_pct,
                },
            }
        )

    av_vis_sev = str(adversarial.get("visual_severity", "none"))
    if av_vis_sev in {"moderate", "high"}:
        flags.append(
            {
                "code": "ADVERSARIAL_VISUAL_SHIFT_DETECTED",
                "severity": av_vis_sev,
                "message": "Adversarial classifiers reliably separate train from test using visual features or thumbnails.",
                "evidence": {
                    "summary_image_only_auc": adversarial["summary_stats_image_only"][
                        "max_oof_roc_auc"
                    ],
                    "thumbnail_raw_auc": adversarial["thumbnail_raw"]["max_oof_roc_auc"],
                    "thumbnail_zero_mean_auc": adversarial["thumbnail_zero_mean_unit"][
                        "max_oof_roc_auc"
                    ],
                },
            }
        )

    visual_sev = _max_severity([exposure_sev, border_sev, tex_sev, av_vis_sev])
    overall_sev = _max_severity([geom_sev, encoding_sev, visual_sev])
    if not flags:
        flags.append(
            {
                "code": "NO_MATERIAL_SHIFT_DETECTED",
                "severity": "none",
                "message": "No material geometry, covariate, spectral, or adversarial shift detected.",
                "evidence": {},
            }
        )

    severities = {
        "geometry_and_integrity": geom_sev,
        "encoding": encoding_sev,
        "exposure_and_intensity": exposure_sev,
        "borders_and_vignette": border_sev,
        "texture_and_frequency": tex_sev,
        "adversarial_visual": av_vis_sev,
        "visual_shift_overall": visual_sev,
        "overall": overall_sev,
    }
    return severities, flags


def run_train_test_shift_audit(
    train_img_dir: str | Path,
    test_img_dir: str | Path,
    train_csv: str | Path | None = None,
    sample_sub_csv: str | Path | None = None,
    folds_csv: str | Path | None = None,
    reference_shape: tuple[int, int] = IMAGE_SHAPE,
    thumb_size: tuple[int, int] = (100, 16),
    chunk_size: int = 512,
    n_splits: int = 5,
    pca_components: int = 64,
    seed: int = 42,
    compute_flip_overlap: bool = True,
    thresholds: ShiftThresholds = DEFAULT_SHIFT_THRESHOLDS,
    out_json: str | Path | None = None,
    max_train_images: int | None = None,
    max_test_images: int | None = None,
) -> dict[str, Any]:
    """Run a full label-free Train-vs-Test covariate shift and data-forensics audit."""
    train_ids: list[str] | None = None
    if train_csv is not None and Path(train_csv).exists():
        tr_df = pd.read_csv(train_csv, usecols=["image_id"], keep_default_na=False)
        train_ids = tr_df["image_id"].astype(str).unique().tolist()

    test_ids: list[str] | None = None
    if sample_sub_csv is not None and Path(sample_sub_csv).exists():
        te_df = pd.read_csv(sample_sub_csv, usecols=["image_id"], keep_default_na=False)
        test_ids = te_df["image_id"].astype(str).unique().tolist()

    folds_df: pd.DataFrame | None = None
    if folds_csv is not None and Path(folds_csv).exists():
        folds_df = pd.read_csv(folds_csv)

    train_sp = extract_split_forensics(
        img_dir=train_img_dir,
        split_name="train",
        image_ids=train_ids,
        reference_shape=reference_shape,
        thumb_size=thumb_size,
        thresholds=thresholds,
        max_images=max_train_images,
    )
    test_sp = extract_split_forensics(
        img_dir=test_img_dir,
        split_name="test",
        image_ids=test_ids,
        reference_shape=reference_shape,
        thumb_size=thumb_size,
        thresholds=thresholds,
        max_images=max_test_images,
    )

    integrity = compute_integrity_and_duplicate_audit(train_sp, test_sp)
    pooled_pixel = compute_pooled_pixel_drift(train_sp, test_sp, thresholds=thresholds)
    feature_drift = compute_feature_drift(
        train_sp.features_df, test_sp.features_df, thresholds=thresholds
    )

    tr_emb = normalize_zero_mean_embeddings(train_sp.thumbs_u8)
    te_emb = normalize_zero_mean_embeddings(test_sp.thumbs_u8)

    t2t_report, t2t_best_ref, t2t_best_sim = _compute_chunked_cosine_nn_arrays(
        query_embeddings=te_emb,
        ref_embeddings=tr_emb,
        thresholds=thresholds.coil_sim_thresholds,
        chunk_size=chunk_size,
        exclude_self=False,
        query_ids=test_sp.valid_ids,
        ref_ids=train_sp.valid_ids,
    )
    fold_overlap = _compute_fold_overlap_distribution(
        test_best_ref=t2t_best_ref,
        test_best_sim=t2t_best_sim,
        train_ids=train_sp.valid_ids,
        folds_df=folds_df,
        sim_thresh=thresholds.coil_group_threshold,
    )
    within_tr_report = compute_chunked_cosine_nn(
        query_embeddings=tr_emb,
        ref_embeddings=tr_emb,
        thresholds=thresholds.coil_sim_thresholds,
        chunk_size=chunk_size,
        exclude_self=True,
        query_ids=train_sp.valid_ids,
        ref_ids=train_sp.valid_ids,
    )
    within_te_report = compute_chunked_cosine_nn(
        query_embeddings=te_emb,
        ref_embeddings=te_emb,
        thresholds=thresholds.coil_sim_thresholds,
        chunk_size=chunk_size,
        exclude_self=True,
        query_ids=test_sp.valid_ids,
        ref_ids=test_sp.valid_ids,
    )

    coil_overlap: dict[str, Any] = {
        "embedding": f"zero_mean_l2_grayscale_{thumb_size[0]}x{thumb_size[1]}",
        "chunk_size": chunk_size,
        "test_to_train": t2t_report,
        "within_train": within_tr_report,
        "within_test": within_te_report,
    }
    if fold_overlap is not None:
        coil_overlap["matched_test_nearest_train_fold_counts"] = fold_overlap

    if compute_flip_overlap:
        te_hflip = normalize_zero_mean_embeddings(test_sp.thumbs_u8, hflip=True)
        te_vflip = normalize_zero_mean_embeddings(test_sp.thumbs_u8, vflip=True)
        coil_overlap["test_to_train_hflip"] = compute_chunked_cosine_nn(
            query_embeddings=te_hflip,
            ref_embeddings=tr_emb,
            thresholds=thresholds.coil_sim_thresholds,
            chunk_size=chunk_size,
            exclude_self=False,
            query_ids=test_sp.valid_ids,
            ref_ids=train_sp.valid_ids,
            top_k_pairs=10,
        )
        coil_overlap["test_to_train_vflip"] = compute_chunked_cosine_nn(
            query_embeddings=te_vflip,
            ref_embeddings=tr_emb,
            thresholds=thresholds.coil_sim_thresholds,
            chunk_size=chunk_size,
            exclude_self=False,
            query_ids=test_sp.valid_ids,
            ref_ids=train_sp.valid_ids,
            top_k_pairs=10,
        )

    # Resolve train coil groups (from folds_csv if aligned, else chunked clustering on tr_emb)
    train_groups: np.ndarray | None = None
    group_source = "none"
    if folds_df is not None and "image_id" in folds_df.columns:
        grp_col = "group" if "group" in folds_df.columns else "group_id"
        if grp_col in folds_df.columns:
            id_to_grp = dict(
                zip(folds_df["image_id"].astype(str), folds_df[grp_col].astype(int), strict=True)
            )
            if all(img_id in id_to_grp for img_id in train_sp.valid_ids):
                train_groups = np.asarray([id_to_grp[i] for i in train_sp.valid_ids], dtype=np.int64)
                group_source = grp_col
    if train_groups is None and tr_emb.shape[0] >= 2:
        train_groups = _group_embeddings_chunked(
            tr_emb, sim_thresh=thresholds.coil_group_threshold, chunk_size=chunk_size
        )
        group_source = f"chunked_cosine_{thresholds.coil_group_threshold:.2f}"

    test_groups = (
        _group_embeddings_chunked(
            te_emb, sim_thresh=thresholds.coil_group_threshold, chunk_size=chunk_size
        )
        if te_emb.shape[0] >= 2
        else None
    )

    adversarial = run_adversarial_validation(
        train=train_sp,
        test=test_sp,
        n_splits=n_splits,
        pca_components=pca_components,
        seed=seed,
        train_groups=train_groups,
        test_groups=test_groups,
        thresholds=thresholds,
    )
    adversarial["train_group_source"] = group_source

    severities, flags = _build_flags(
        integrity=integrity,
        pooled=pooled_pixel,
        feature_drift=feature_drift,
        coil_overlap=coil_overlap,
        adversarial=adversarial,
        thresholds=thresholds,
    )

    report: dict[str, Any] = {
        "schema_version": "2.0",
        "config": {
            "reference_shape_hw": [reference_shape[0], reference_shape[1]],
            "thumbnail_size_wh": [thumb_size[0], thumb_size[1]],
            "chunk_size": chunk_size,
            "av_n_splits": n_splits,
            "av_pca_components": pca_components,
            "seed": seed,
            "compute_flip_overlap": compute_flip_overlap,
            "thresholds": {
                k: list(v) if isinstance(v, tuple) else v for k, v in asdict(thresholds).items()
            },
        },
        "leakage_checks": {
            "labels_used": False,
            "av_group_aware": bool(adversarial.get("group_aware_cv", False)),
            "av_preprocessing_in_fold": True,
            "av_importance_on_val_fold": True,
            "train_test_similarity_chunked": True,
        },
        "verdict": {
            "severities": severities,
            "flags": flags,
        },
        "integrity_and_duplicates": integrity,
        "pooled_pixel_drift": pooled_pixel,
        "feature_drift": feature_drift,
        "coil_overlap": coil_overlap,
        "adversarial_validation": adversarial,
    }

    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report
