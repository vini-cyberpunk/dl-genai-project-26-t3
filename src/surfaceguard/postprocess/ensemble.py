"""Config-driven 5-pack calibration, role-weighted fields, rescue, and 3-voter consensus."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel

from surfaceguard.postprocess.morphology import filter_small_components
from surfaceguard.postprocess.ramp import (
    CCModeConfig,
    ClassRampConfig,
    RampScheduleParams,
    apply_per_cc_ramp,
)


class RampConfigGroup(BaseModel):
    """Top-level ramp schedule configuration parsed from postprocess YAML."""

    z1_hw: float = 0.15
    p2_taper_hw: float = 0.08
    z2_entry_hw: float = 0.0
    z2_hw_lo: float = 0.25
    z2_hw_hi_by_class: tuple[float, float, float, float] = (0.10, 0.25, 0.25, 0.25)
    z3_hw: float = 0.30
    p2_taper_tl_end: float = -1.65
    p2_taper_gr_end: float = 1.25
    n_steps: int = 64
    strategy: Literal["grid", "exact"] = "grid"

    def for_class(self, cls_idx: int) -> RampScheduleParams:
        """Return class-specific RampScheduleParams."""
        return RampScheduleParams(
            z1_hw=self.z1_hw,
            p2_taper_hw=self.p2_taper_hw,
            z2_entry_hw=self.z2_entry_hw,
            z2_hw_lo=self.z2_hw_lo,
            z2_hw_hi=float(self.z2_hw_hi_by_class[cls_idx]),
            z3_hw=self.z3_hw,
            p2_taper_tl_end=self.p2_taper_tl_end,
            p2_taper_gr_end=self.p2_taper_gr_end,
            n_steps=self.n_steps,
            strategy=self.strategy,
        )


class VoterConfig(BaseModel):
    """Role-weighted logit field weights, disagreement penalty, and per-class ramp configs."""

    w_ice: list[tuple[float, float, float, float, float]]
    w_trim: list[tuple[float, float, float, float, float]]
    beta: tuple[float, float, float, float]
    classes: list[ClassRampConfig]


class PostProcess50aConfig(BaseModel):
    """Full YAML schema for 5-pack 4-boundary ramp and 3-voter consensus post-processing."""

    target_mode: Literal["50a", "52b"] = "50a"
    logit_scale: float = 32.0
    ramp_params: RampConfigGroup
    rescue_min_area: tuple[int, int, int, int] = (85, 110, 85, 150)
    pack_shifts: dict[str, tuple[float, float, float, float]]
    base_pack_weights: tuple[float, float, float, float, float] = (0.22, 0.26, 0.20, 0.20, 0.12)
    cc_mode_by_class: list[CCModeConfig]
    voters: dict[str, VoterConfig]


def load_postprocess_config(path: str | Path) -> PostProcess50aConfig:
    """Load and validate post-processing configuration from a YAML file."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    return PostProcess50aConfig.model_validate(raw)


def calibrate_five_pack_logits(
    packs_5hw: np.ndarray,
    cls_idx: int,
    cfg: PostProcess50aConfig,
    is_quantized_int8: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dequantize/shift-calibrate 5 pack maps and compute base blend + inter-pack std."""
    if packs_5hw.shape[0] != 5:
        raise ValueError(f"Expected 5 logit packs, got shape {packs_5hw.shape}")
    pack_names = ("e36", "e37", "e38", "e39", "spec")
    calibrated = np.empty_like(packs_5hw, dtype=np.float32)
    scale = cfg.logit_scale if is_quantized_int8 else 1.0
    for pack_i, name in enumerate(pack_names):
        shift = float(cfg.pack_shifts[name][cls_idx])
        calibrated[pack_i] = packs_5hw[pack_i].astype(np.float32) / scale + shift

    weights = np.asarray(cfg.base_pack_weights, dtype=np.float32).reshape(5, 1, 1)
    l60 = np.sum(weights * calibrated, axis=0)
    std5 = np.std(calibrated, axis=0)
    return l60, calibrated, std5


def compute_voter_fields(
    calibrated_packs_5hw: np.ndarray,
    std5_hw: np.ndarray,
    cls_idx: int,
    voter: VoterConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute role-weighted iceberg-growth and halo-trim logit fields for one voter."""
    w_ice = np.asarray(voter.w_ice[cls_idx], dtype=np.float32).reshape(5, 1, 1)
    w_trim = np.asarray(voter.w_trim[cls_idx], dtype=np.float32).reshape(5, 1, 1)
    beta = float(voter.beta[cls_idx])
    lg_ice = np.sum(w_ice * calibrated_packs_5hw, axis=0) - beta * std5_hw
    lg_trim = np.sum(w_trim * calibrated_packs_5hw, axis=0)
    return lg_ice, lg_trim


def rescue_empty_seed(
    l60_hw: np.ndarray,
    calibrated_packs_5hw: np.ndarray,
    cls_idx: int,
    rescue_min_area: int,
    seed_37b: np.ndarray | None = None,
) -> np.ndarray | None:
    """Rescue missed detections when multiple packs show strong agreement."""
    if seed_37b is not None and seed_37b.any():
        m_s = filter_small_components(l60_hw >= -1.80, rescue_min_area)
        return m_s if m_s.any() else seed_37b

    if seed_37b is None and cls_idx in (0, 2):
        raw_180 = l60_hw >= -1.80
        min_p90_req = -0.90 if cls_idx == 0 else -1.10
        if int(raw_180.sum()) >= 90 and float(np.percentile(l60_hw[raw_180], 90)) >= min_p90_req:
            p_votes = sum(
                int(float(np.percentile(calibrated_packs_5hw[p][raw_180], 90)) >= min_p90_req - 0.10)
                for p in range(5)
            )
            if p_votes >= 4:
                m_s = filter_small_components(raw_180, rescue_min_area)
                if int(m_s.sum()) >= 120:
                    return m_s
    elif cls_idx == 3:
        raw_s = l60_hw >= -1.65
        if int(raw_s.sum()) >= 70:
            m_s = filter_small_components(raw_s, 70)
            if m_s.any() and float(np.percentile(l60_hw[m_s], 99)) >= -1.10:
                n_ag = sum(
                    1
                    for p in range(5)
                    if int(((calibrated_packs_5hw[p] >= -1.65) & m_s).sum()) >= 35
                )
                if n_ag >= 5:
                    return m_s
    return None


def fuse_five_pack_sample(
    seed_mask: np.ndarray | None,
    packs_5hw: np.ndarray,
    cls_idx: int,
    cfg: PostProcess50aConfig,
    is_quantized_int8: bool = False,
    seed_37b: np.ndarray | None = None,
) -> np.ndarray:
    """Apply 5-pack calibration, optional rescue, and 3-voter 4-boundary ramp consensus."""
    l60, calibrated, std5 = calibrate_five_pack_logits(
        packs_5hw, cls_idx=cls_idx, cfg=cfg, is_quantized_int8=is_quantized_int8
    )

    m_seed = seed_mask if (seed_mask is not None and seed_mask.any()) else None
    if m_seed is None:
        m_seed = rescue_empty_seed(
            l60,
            calibrated,
            cls_idx=cls_idx,
            rescue_min_area=int(cfg.rescue_min_area[cls_idx]),
            seed_37b=seed_37b,
        )
    if m_seed is None or not m_seed.any():
        return np.zeros_like(l60, dtype=bool)

    ramp_sched = cfg.ramp_params.for_class(cls_idx)
    cc_cfg = cfg.cc_mode_by_class[cls_idx]

    def _vote_once(sched: RampScheduleParams) -> np.ndarray:
        votes = np.zeros_like(m_seed, dtype=np.uint8)
        for voter in cfg.voters.values():
            lg_ice, lg_trim = compute_voter_fields(calibrated, std5, cls_idx, voter)
            mask_v = apply_per_cc_ramp(
                m_seed,
                lg_ice,
                lg_trim,
                voter.classes[cls_idx],
                ramp=sched,
                cc_cfg=cc_cfg,
            )
            votes += mask_v.astype(np.uint8)
        consensus = votes >= 2
        return consensus if consensus.any() else m_seed

    mk_50a = _vote_once(ramp_sched)
    if cfg.target_mode == "50a":
        return mk_50a

    sched_v7 = ramp_sched.model_copy(
        update={
            "z1_hw": 0.18,
            "p2_taper_hw": 0.20,
            "z2_entry_hw": 0.12,
            "p2_taper_tl_end": -1.53,
            "p2_taper_gr_end": 1.03,
            "strategy": "exact",
        }
    )
    sched_52a = ramp_sched.model_copy(
        update={
            "p2_taper_tl_end": -1.60,
            "p2_taper_gr_end": 1.15,
        }
    )
    mk_51a = _vote_once(sched_v7)
    mk_52a = _vote_once(sched_52a)
    super_cons = (
        mk_50a.astype(np.uint8) + mk_51a.astype(np.uint8) + mk_52a.astype(np.uint8)
    ) >= 2
    return super_cons if super_cons.any() else mk_50a
