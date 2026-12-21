"""Modular EDA, leak-free fold audit, and Train-vs-Test covariate shift utilities."""

from surfaceguard.analysis.eda import (
    audit_fold_split,
    compute_intensity_and_edge_stats,
    compute_mask_geometry_stats,
    run_eda_and_split_audit,
    summarize_annotations,
)
from surfaceguard.analysis.shift_audit import (
    DEFAULT_SHIFT_THRESHOLDS,
    ShiftThresholds,
    SplitForensics,
    compute_chunked_cosine_nn,
    compute_feature_drift,
    compute_integrity_and_duplicate_audit,
    compute_pooled_pixel_drift,
    extract_split_forensics,
    normalize_zero_mean_embeddings,
    run_adversarial_validation,
    run_train_test_shift_audit,
)

__all__ = [
    "DEFAULT_SHIFT_THRESHOLDS",
    "ShiftThresholds",
    "SplitForensics",
    "audit_fold_split",
    "compute_chunked_cosine_nn",
    "compute_feature_drift",
    "compute_integrity_and_duplicate_audit",
    "compute_intensity_and_edge_stats",
    "compute_mask_geometry_stats",
    "compute_pooled_pixel_drift",
    "extract_split_forensics",
    "normalize_zero_mean_embeddings",
    "run_adversarial_validation",
    "run_eda_and_split_audit",
    "run_train_test_shift_audit",
    "summarize_annotations",
]
