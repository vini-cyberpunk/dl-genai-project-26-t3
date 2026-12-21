"""Data loading, RLE codecs, and group-aware coil deduplication utilities."""

from surfaceguard.data.dataset import (
    SurfaceDataset,
    build_rle_lookup,
    create_dataloader,
    find_image_path,
)
from surfaceguard.data.folds import (
    assign_stratified_group_folds,
    build_group_aware_folds,
    compute_strip_embeddings,
    group_similar_embeddings,
)
from surfaceguard.data.rle import (
    rle_decode,
    rle_encode,
    validate_rle_string,
    verify_submission_dataframe,
)

__all__ = [
    "SurfaceDataset",
    "assign_stratified_group_folds",
    "build_group_aware_folds",
    "build_rle_lookup",
    "compute_strip_embeddings",
    "create_dataloader",
    "find_image_path",
    "group_similar_embeddings",
    "rle_decode",
    "rle_encode",
    "validate_rle_string",
    "verify_submission_dataframe",
]
