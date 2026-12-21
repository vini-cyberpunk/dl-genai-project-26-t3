"""Tests for morphology, 4-boundary continuous ramp, and 5-pack 3-voter consensus."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from surfaceguard.constants import H, W
from surfaceguard.postprocess import (
    ClassRampConfig,
    RampScheduleParams,
    add_disconnected_secondary_components,
    apply_four_boundary_ramp,
    apply_per_cc_ramp,
    apply_single_model_postprocess,
    expand_faint_iceberg,
    fill_interior_holes,
    filter_small_components,
    fuse_five_pack_sample,
    load_postprocess_config,
    progressive_halo_trim,
)


def test_morphology_operators() -> None:
    mask = np.zeros((H, W), dtype=bool)
    mask[10:13, 10:13] = True  # 9 px speckle
    mask[40:60, 100:130] = True  # 600 px main defect with a 3x3 interior hole
    mask[48:51, 112:115] = False

    filtered = filter_small_components(mask, min_area=50)
    assert not filtered[10:13, 10:13].any()
    assert filtered[40:60, 100:130].any()

    filled = fill_interior_holes(filtered, max_hole_area=100)
    assert filled[48:51, 112:115].all()

    cand = np.zeros((H, W), dtype=bool)
    cand[42:58, 105:125] = True  # overlaps base -> ignored
    cand[80:90, 400:415] = True  # 150 px disconnected -> added
    cand[10:12, 20:22] = True  # 4 px too small -> ignored
    merged, added = add_disconnected_secondary_components(filled, cand, min_sec_area=50)
    assert added == 150
    assert merged[80:90, 400:415].all()
    assert not merged[10:12, 20:22].any()


def test_halo_trim_and_faint_iceberg_grow() -> None:
    # High-confidence halo bloat regime: core at +2.5, outer ring at -1.2
    mk_halo = np.zeros((H, W), dtype=bool)
    mk_halo[30:70, 200:300] = True  # 4000 px outer mask
    lg_halo = np.full((H, W), -3.0, dtype=np.float32)
    lg_halo[30:70, 200:300] = -1.2
    lg_halo[38:62, 215:285] = 2.5

    trimmed = progressive_halo_trim(
        mk_halo, lg_halo, t_max=-0.2, margin=0.4, min_retain_frac=0.4, min_px=50, strategy="grid"
    )
    assert trimmed[38:62, 215:285].all()
    assert int(trimmed.sum()) < int(mk_halo.sum())

    trimmed_exact = progressive_halo_trim(
        mk_halo, lg_halo, t_max=-0.2, margin=0.4, min_retain_frac=0.4, min_px=50, strategy="exact"
    )
    assert int(trimmed_exact.sum()) < int(mk_halo.sum())

    # Low-confidence faint iceberg regime: small bright seed + graded faint tail (-1.75..-2.25)
    mk_seed = np.zeros((H, W), dtype=bool)
    mk_seed[50:56, 400:412] = True  # 72 px core
    lg_faint = np.full((H, W), -4.0, dtype=np.float32)
    lg_faint[48:58, 395:455] = -2.25  # outer faint tail (600 px)
    lg_faint[49:57, 398:428] = -1.80  # mid faint body (240 px)
    lg_faint[50:56, 400:412] = -0.80  # detected tip (72 px)

    grown = expand_faint_iceberg(
        mk_seed, lg_faint, t_low=-2.4, dil_h=15, dil_w=61, max_grow_ratio=6.0, strategy="grid"
    )
    assert int(grown.sum()) > int(mk_seed.sum())
    assert grown[49:57, 398:428].all()

    grown_bisect = expand_faint_iceberg(
        mk_seed, lg_faint, t_low=-2.4, dil_h=15, dil_w=61, max_grow_ratio=4.0, strategy="bisect"
    )
    assert int(mk_seed.sum()) < int(grown_bisect.sum()) <= int(round(4.0 * int(mk_seed.sum())))


def test_postprocess_yaml_and_five_pack_consensus() -> None:
    cfg_path = Path("archive/v1/configs/postprocess_50a.yaml")
    pp_cfg = load_postprocess_config(cfg_path)
    assert pp_cfg.target_mode == "50a"
    assert set(pp_cfg.voters.keys()) == {"v42a", "v43a", "v46a"}

    seed = np.zeros((H, W), dtype=bool)
    seed[40:55, 200:240] = True
    packs = np.full((5, H, W), -3.5, dtype=np.float32)
    packs[:, 38:57, 195:255] = -2.1
    packs[:, 40:55, 200:240] = -0.8

    out_mask = fuse_five_pack_sample(seed, packs, cls_idx=0, cfg=pp_cfg)
    assert out_mask.dtype == bool
    assert out_mask.shape == (H, W)
    assert out_mask.any()

    # Single-model ramp wrapper smoke test
    logits_4 = np.full((4, H, W), -3.0, dtype=np.float32)
    logits_4[0, 40:55, 200:240] = 1.5
    single_out = apply_single_model_postprocess(
        logits_4,
        logit_thresh=-1.5,
        ramp_configs=pp_cfg.voters["v46a"].classes,
        cc_modes=pp_cfg.cc_mode_by_class,
        ramp_params=[pp_cfg.ramp_params.for_class(k) for k in range(4)],
    )
    assert single_out.shape == (4, H, W)
    assert single_out[0].any()

    # Direct per-CC hybrid ramp test
    cfg_a: ClassRampConfig = pp_cfg.voters["v46a"].classes[0]
    cc_a = pp_cfg.cc_mode_by_class[0]
    out_cc = apply_per_cc_ramp(seed, packs[0], packs[0], cfg_a, RampScheduleParams(), cc_a)
    assert out_cc.shape == (H, W)
    out_ramp = apply_four_boundary_ramp(seed, packs[0], packs[0], cfg_a)
    assert out_ramp.shape == (H, W)
