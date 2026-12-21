"""Config-driven 4-boundary continuous ramp, halo-trim, and faint-iceberg boundary operators."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel

from surfaceguard.constants import CLASSES, DEFAULT_MIN_AREA
from surfaceguard.postprocess.morphology import (
    fill_interior_holes,
    filter_small_components,
    get_rect_kernel,
    morph_close,
)


class ClassRampConfig(BaseModel):
    """Per-class Zone 1 (iceberg grow), Zone 2 (neutral), and Zone 3 (halo trim) thresholds."""

    name: str
    z1_piv1: float
    tl1: float
    gr1: float
    z1_piv2: float
    tl2_lo: float
    tl2_hi: float
    gr2_lo: float
    gr2_hi: float
    dh: int
    dw: int
    sm: tuple[int, int] | None = None
    cl: tuple[int, int] | None = None
    z1_fl: bool = False
    z2_piv: float
    z2_tl: float | None = None
    z2_gr: float = 2.0
    z2_tm: float | None = None
    z2_ret: float = 1.0
    z2_cl: tuple[int, int] | None = None
    z2_fl: bool = False
    z3_piv: float
    z3_tm1: float
    z3_ret1: float
    z3_tm2: float
    z3_ret2: float
    mrg: float
    min_px: int
    sec: float | None = None
    z3_cl: tuple[int, int] | None = None
    z3_fl: bool = False


class RampScheduleParams(BaseModel):
    """Half-width and step configuration controlling 4-boundary piecewise-linear ramps."""

    z1_hw: float = 0.15
    p2_taper_hw: float = 0.08
    z2_entry_hw: float = 0.0
    z2_hw_lo: float = 0.25
    z2_hw_hi: float = 0.25
    z3_hw: float = 0.30
    p2_taper_tl_end: float = -1.65
    p2_taper_gr_end: float = 1.25
    n_steps: int = 64
    strategy: Literal["grid", "exact"] = "grid"


class CCModeConfig(BaseModel):
    """Per-class connected-component evaluation mode (hybrid vs whole-image)."""

    mode: Literal["hybrid", "image"] = "image"
    min_cc_px: int = 0
    max_gap_from_main: float = 9.99


def expand_faint_iceberg(
    mk0: np.ndarray,
    lg_k: np.ndarray,
    t_low: float = -2.45,
    dil_h: int = 27,
    dil_w: int = 65,
    max_grow_ratio: float = 6.5,
    smooth_hw: tuple[int, int] | None = None,
    close_hw: tuple[int, int] | None = None,
    fill_h: bool = False,
    n_steps: int = 64,
    strategy: Literal["grid", "bisect"] = "grid",
) -> np.ndarray:
    """Grow faint masks along an anisotropic neighborhood down to t_low capped by max_grow_ratio."""
    a0 = int(mk0.sum())
    if a0 == 0 or max_grow_ratio <= 1.02 or (strategy == "bisect" and t_low >= -1.50):
        return mk0

    lg_use = cv2.blur(lg_k, (smooth_hw[1], smooth_hw[0])) if smooth_hw is not None else lg_k
    dil = cv2.dilate(mk0.astype(np.uint8), get_rect_kernel(dil_h, dil_w), iterations=1).astype(
        bool
    )

    def _grow_at(thresh: float) -> np.ndarray:
        cand = (mk0 | (dil & (lg_use >= float(thresh)))).astype(np.uint8)
        num_l, lbl, _, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
        if num_l <= 1:
            return mk0
        ov_ids = np.unique(lbl[mk0])
        ov_ids = ov_ids[ov_ids > 0]
        return np.isin(lbl, ov_ids)

    max_allowed = (
        int(round(max_grow_ratio * a0)) if strategy == "bisect" else int(max_grow_ratio * a0)
    )
    grown = _grow_at(t_low)
    if int(grown.sum()) > max_allowed:
        if strategy == "bisect":
            lo_t, hi_t = float(t_low), -1.50
            best_g = _grow_at(hi_t)
            if int(best_g.sum()) > max_allowed:
                grown = mk0
            else:
                for _ in range(10):
                    mid_t = 0.5 * (lo_t + hi_t)
                    g_mid = _grow_at(mid_t)
                    if int(g_mid.sum()) <= max_allowed:
                        best_g = g_mid
                        hi_t = mid_t
                    else:
                        lo_t = mid_t
                grown = best_g
        else:
            grown = mk0
            for step_t in np.linspace(t_low, -1.50, n_steps):
                gr_s = _grow_at(float(step_t))
                if int(gr_s.sum()) <= max_allowed:
                    grown = gr_s
                    break

    grown = morph_close(grown, close_hw)
    if fill_h and grown.any():
        grown = fill_interior_holes(grown)
    return grown


def progressive_halo_trim(
    mk0: np.ndarray,
    lg_k: np.ndarray,
    t_max: float = -0.65,
    margin: float = 0.65,
    min_retain_frac: float = 0.78,
    min_px: int = 80,
    sec_gap: float | None = None,
    z3_close: tuple[int, int] | None = None,
    z3_fill: bool = False,
    n_steps: int = 64,
    strategy: Literal["grid", "exact"] = "grid",
) -> np.ndarray:
    """Trim pos_weight halo bloat on high-confidence detections while preserving core pixels."""
    if not mk0.any():
        return mk0
    vals = lg_k[mk0]
    a0 = len(vals)
    if a0 <= min_px:
        return mk0

    p90_v = float(np.percentile(vals, 90))
    t_target = min(float(t_max), p90_v - float(margin))
    cutoff_floor = -1.48 if strategy == "exact" else -1.50
    if t_target <= cutoff_floor:
        return mk0

    if strategy == "exact":
        req_px = max(int(min_px), int(round(min_retain_frac * a0)))
        if req_px >= a0:
            best_mk = mk0
        else:
            vals_desc = np.sort(vals)[::-1]
            t_quantile = float(vals_desc[req_px - 1])
            if t_quantile < -1.45:
                best_mk = mk0
            else:
                t_star = min(t_target, max(-1.45, t_quantile))
                best_mk = mk0 & (lg_k >= t_star)
    else:
        best_mk = mk0
        for step in np.linspace(-1.45, t_target, n_steps):
            cand = mk0 & (lg_k >= float(step))
            if int(cand.sum()) >= max(min_px, int(min_retain_frac * a0)):
                best_mk = cand
            else:
                break

    if sec_gap is not None and int(best_mk.sum()) > min_px:
        num_l, lbl, stats, _ = cv2.connectedComponentsWithStats(
            best_mk.astype(np.uint8), connectivity=8
        )
        if num_l > 2:
            comp_p90 = [float(np.percentile(lg_k[lbl == cid], 90)) for cid in range(1, num_l)]
            max_c_p90 = max(comp_p90)
            keep = np.zeros_like(best_mk)
            total_area = int(best_mk.sum())
            for cid in range(1, num_l):
                if (
                    comp_p90[cid - 1] >= max_c_p90 - sec_gap
                    or int(stats[cid, cv2.CC_STAT_AREA]) >= 0.35 * total_area
                ):
                    keep |= lbl == cid
            if int(keep.sum()) >= max(min_px, int(0.55 * a0)):
                best_mk = keep

    if z3_close is not None and best_mk.any():
        best_mk = (best_mk | morph_close(best_mk, z3_close)) & mk0
    if z3_fill and best_mk.any():
        best_mk = fill_interior_holes(best_mk) & mk0
    return best_mk


def apply_four_boundary_ramp(
    mk0: np.ndarray,
    lg_ice: np.ndarray,
    lg_trim: np.ndarray,
    cfg: ClassRampConfig,
    ramp: RampScheduleParams | None = None,
) -> np.ndarray:
    """Apply smooth 4-boundary continuous ramp across iceberg growth and halo trim regimes."""
    if not mk0.any():
        return mk0
    sched = ramp if ramp is not None else RampScheduleParams()
    p90_v = float(np.percentile(lg_trim[mk0], 90))

    p1, p2, pz2, pz3 = cfg.z1_piv1, cfg.z1_piv2, cfg.z2_piv, cfg.z3_piv
    taper_span = 0.5 * sched.p2_taper_hw if sched.strategy == "exact" else sched.p2_taper_hw
    p2_end = min(p2 + taper_span, pz2 - 0.05) if sched.p2_taper_hw > 0 else p2

    ice_strategy: Literal["grid", "bisect"] = "bisect" if sched.strategy == "exact" else "grid"
    trim_strategy: Literal["grid", "exact"] = sched.strategy

    if p90_v < p2_end:
        p1_lo = p1 - sched.z1_hw
        p1_hi = min(p1 + sched.z1_hw, p2 - 0.05)
        p2_lo = max(p1_hi, p2 - sched.p2_taper_hw)
        if p90_v <= p1_lo:
            tl_use, gr_use = cfg.tl1, cfg.gr1
        elif p90_v <= p1_hi:
            a1 = (p90_v - p1_lo) / max(p1_hi - p1_lo, 1e-4)
            tl_use = cfg.tl1 + a1 * (cfg.tl2_lo - cfg.tl1)
            gr_use = cfg.gr1 + a1 * (cfg.gr2_hi - cfg.gr1)
        elif p90_v <= p2_lo:
            frac = (p2 - p90_v) / max(p2 - p1_hi, 1e-4)
            tl_use = cfg.tl2_hi - (cfg.tl2_hi - cfg.tl2_lo) * frac
            gr_use = cfg.gr2_lo + (cfg.gr2_hi - cfg.gr2_lo) * frac
        else:
            at = (p90_v - p2_lo) / max(p2_end - p2_lo, 1e-4)
            tl_use = cfg.tl2_hi + at * (sched.p2_taper_tl_end - cfg.tl2_hi)
            gr_use = cfg.gr2_lo + at * (sched.p2_taper_gr_end - cfg.gr2_lo)
        return expand_faint_iceberg(
            mk0,
            lg_ice,
            t_low=tl_use,
            dil_h=cfg.dh,
            dil_w=cfg.dw,
            max_grow_ratio=gr_use,
            smooth_hw=cfg.sm,
            close_hw=cfg.cl,
            fill_h=cfg.z1_fl,
            n_steps=sched.n_steps,
            strategy=ice_strategy,
        )

    z2_lo = max(p2_end + sched.z2_entry_hw, pz2 - sched.z2_hw_lo)
    z2_hi = min(pz2 + sched.z2_hw_hi, pz3 - sched.z3_hw)
    z3_lo = max(z2_hi, pz3 - sched.z3_hw)
    z3_hi = pz3 + sched.z3_hw

    tm_z2 = cfg.z2_tm if cfg.z2_tm is not None else -1.50
    ret_z2 = cfg.z2_ret if cfg.z2_tm is not None else 1.00

    if p90_v <= z2_lo:
        if cfg.z2_tm is None:
            out = morph_close(mk0, cfg.z2_cl)
            if cfg.z2_fl and out.any():
                out = fill_interior_holes(out)
            return out
        if sched.z2_entry_hw > 0 and p90_v < p2_end + sched.z2_entry_hw:
            ae = (p90_v - p2_end) / max(sched.z2_entry_hw, 1e-4)
            tm_use = -1.48 + ae * (tm_z2 - (-1.48))
            ret_use = 0.98 + ae * (ret_z2 - 0.98)
        else:
            tm_use, ret_use = tm_z2, ret_z2
        cl_use, fl_use = cfg.z2_cl, cfg.z2_fl
    elif p90_v <= z2_hi:
        a2 = (p90_v - z2_lo) / max(z2_hi - z2_lo, 1e-4)
        tm_use = tm_z2 + a2 * (cfg.z3_tm1 - tm_z2)
        ret_use = ret_z2 + a2 * (cfg.z3_ret1 - ret_z2)
        cl_use = cfg.z3_cl if a2 >= 0.5 else cfg.z2_cl
        fl_use = cfg.z3_fl if a2 >= 0.5 else cfg.z2_fl
    elif p90_v <= z3_lo:
        tm_use, ret_use, cl_use, fl_use = cfg.z3_tm1, cfg.z3_ret1, cfg.z3_cl, cfg.z3_fl
    elif p90_v <= z3_hi:
        a3 = (p90_v - z3_lo) / max(z3_hi - z3_lo, 1e-4)
        tm_use = cfg.z3_tm1 + a3 * (cfg.z3_tm2 - cfg.z3_tm1)
        ret_use = cfg.z3_ret1 + a3 * (cfg.z3_ret2 - cfg.z3_ret1)
        cl_use, fl_use = cfg.z3_cl, cfg.z3_fl
    else:
        tm_use, ret_use, cl_use, fl_use = cfg.z3_tm2, cfg.z3_ret2, cfg.z3_cl, cfg.z3_fl

    return progressive_halo_trim(
        mk0,
        lg_trim,
        t_max=tm_use,
        margin=cfg.mrg,
        min_retain_frac=ret_use,
        min_px=cfg.min_px,
        sec_gap=cfg.sec,
        z3_close=cl_use,
        z3_fill=fl_use,
        n_steps=sched.n_steps,
        strategy=trim_strategy,
    )


def apply_per_cc_ramp(
    mk0: np.ndarray,
    lg_ice: np.ndarray,
    lg_trim: np.ndarray,
    cfg: ClassRampConfig,
    ramp: RampScheduleParams | None = None,
    cc_cfg: CCModeConfig | None = None,
) -> np.ndarray:
    """Apply 4-boundary ramp either per-image or per-connected-component (hybrid mode)."""
    cc = cc_cfg if cc_cfg is not None else CCModeConfig()
    if not mk0.any() or cc.mode == "image":
        return apply_four_boundary_ramp(mk0, lg_ice, lg_trim, cfg, ramp)

    num_l, lbl, stats, _ = cv2.connectedComponentsWithStats(
        mk0.astype(np.uint8), connectivity=8
    )
    if num_l <= 2:
        return apply_four_boundary_ramp(mk0, lg_ice, lg_trim, cfg, ramp)

    comp_p90 = [float(np.percentile(lg_trim[lbl == cid], 90)) for cid in range(1, num_l)]
    max_p90 = max(comp_p90)
    if cc.mode == "hybrid" and float(np.percentile(lg_trim[mk0], 90)) < cfg.z2_piv:
        return apply_four_boundary_ramp(mk0, lg_ice, lg_trim, cfg, ramp)

    total_area = int(mk0.sum())
    out_mk = np.zeros_like(mk0, dtype=bool)
    for cid in range(1, num_l):
        c_area = int(stats[cid, cv2.CC_STAT_AREA])
        c_p90 = comp_p90[cid - 1]
        if c_area < cc.min_cc_px and c_p90 < max_p90 - cc.max_gap_from_main:
            continue
        if c_p90 < max_p90 - cc.max_gap_from_main and c_area < 0.25 * total_area:
            continue
        out_mk |= apply_four_boundary_ramp(lbl == cid, lg_ice, lg_trim, cfg, ramp)

    return (
        out_mk
        if out_mk.any()
        else apply_four_boundary_ramp(mk0, lg_ice, lg_trim, cfg, ramp)
    )


def apply_single_model_postprocess(
    logits_4chw: np.ndarray,
    logit_thresh: float = -1.5,
    min_area: dict[str, int] | None = None,
    ramp_configs: list[ClassRampConfig] | None = None,
    cc_modes: list[CCModeConfig] | None = None,
    ramp_params: RampScheduleParams | Sequence[RampScheduleParams] | None = None,
) -> np.ndarray:
    """Convert (4, H, W) logits into binary masks with min-area filtering and optional ramp."""
    area_cfg = min_area if min_area is not None else DEFAULT_MIN_AREA
    masks = np.zeros(logits_4chw.shape, dtype=bool)
    for cls_idx, cls_name in enumerate(CLASSES):
        raw = logits_4chw[cls_idx] >= logit_thresh
        clean = filter_small_components(raw, int(area_cfg.get(cls_name, 0)))
        if ramp_configs is not None and clean.any():
            cc_cfg = cc_modes[cls_idx] if cc_modes is not None else CCModeConfig()
            sched = (
                ramp_params[cls_idx]
                if isinstance(ramp_params, Sequence)
                else ramp_params
            )
            clean = apply_per_cc_ramp(
                clean,
                logits_4chw[cls_idx],
                logits_4chw[cls_idx],
                ramp_configs[cls_idx],
                ramp=sched,
                cc_cfg=cc_cfg,
            )
        masks[cls_idx] = clean
    return masks
