"""Modular EDA and leak-free fold audit utilities for SurfaceGuard AI."""

from surfaceguard.analysis.eda import (
    audit_fold_split,
    compute_intensity_and_edge_stats,
    compute_mask_geometry_stats,
    run_eda_and_split_audit,
    summarize_annotations,
)

__all__ = [
    "audit_fold_split",
    "compute_intensity_and_edge_stats",
    "compute_mask_geometry_stats",
    "run_eda_and_split_audit",
    "summarize_annotations",
]
