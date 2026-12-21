"""Error-driven boundary post-processing and 5-pack consensus modules."""

from surfaceguard.postprocess.ensemble import (
    CCModeConfig,
    PostProcess50aConfig,
    VoterConfig,
    calibrate_five_pack_logits,
    compute_voter_fields,
    fuse_five_pack_sample,
    load_postprocess_config,
    rescue_empty_seed,
)
from surfaceguard.postprocess.morphology import (
    add_disconnected_secondary_components,
    fill_interior_holes,
    filter_small_components,
    get_rect_kernel,
    morph_close,
)
from surfaceguard.postprocess.ramp import (
    ClassRampConfig,
    RampScheduleParams,
    apply_four_boundary_ramp,
    apply_per_cc_ramp,
    apply_single_model_postprocess,
    expand_faint_iceberg,
    progressive_halo_trim,
)

__all__ = [
    "CCModeConfig",
    "ClassRampConfig",
    "PostProcess50aConfig",
    "RampScheduleParams",
    "VoterConfig",
    "add_disconnected_secondary_components",
    "apply_four_boundary_ramp",
    "apply_per_cc_ramp",
    "apply_single_model_postprocess",
    "calibrate_five_pack_logits",
    "compute_voter_fields",
    "expand_faint_iceberg",
    "fill_interior_holes",
    "filter_small_components",
    "fuse_five_pack_sample",
    "get_rect_kernel",
    "load_postprocess_config",
    "morph_close",
    "progressive_halo_trim",
    "rescue_empty_seed",
]
