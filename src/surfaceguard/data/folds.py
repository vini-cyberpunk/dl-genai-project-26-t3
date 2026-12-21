"""Group-aware coil deduplication (cosine >= 0.99) and StratifiedGroupKFold splitting."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from surfaceguard.constants import CLASSES
from surfaceguard.data.dataset import find_image_path


def compute_strip_embeddings(
    image_ids: Sequence[str],
    img_dir: str | Path,
    thumb_size: tuple[int, int] = (100, 16),
) -> np.ndarray:
    """Downsample grayscale strips to L2-normalized thumbnail vectors for coil matching."""
    base_dir = Path(img_dir)
    vecs: list[np.ndarray] = []
    for img_id in image_ids:
        img_path = find_image_path(base_dir, img_id)
        with Image.open(img_path) as im:
            thumb = im.convert("L").resize(thumb_size, Image.Resampling.BILINEAR)
            vec = np.asarray(thumb, dtype=np.float32).ravel()
        vec = vec - float(vec.mean())
        norm = float(np.linalg.norm(vec))
        vecs.append(vec / (norm + 1e-8))
    if not vecs:
        return np.empty((0, thumb_size[0] * thumb_size[1]), dtype=np.float32)
    return np.stack(vecs, axis=0)


def group_similar_embeddings(
    embeddings: np.ndarray,
    sim_thresh: float = 0.99,
) -> tuple[int, np.ndarray]:
    """Group near-duplicate embeddings with cosine similarity >= threshold into components."""
    n_items = embeddings.shape[0]
    if n_items == 0:
        return 0, np.empty((0,), dtype=np.int64)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit = embeddings / np.maximum(norms, 1e-8)
    sim = unit @ unit.T
    adj = sim >= sim_thresh
    np.fill_diagonal(adj, False)
    n_groups, group_ids = connected_components(adj, directed=False)
    return int(n_groups), group_ids.astype(np.int64)


def assign_stratified_group_folds(
    image_ids: Sequence[str],
    strat_keys: Sequence[str],
    group_ids: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Assign StratifiedGroupKFold indices keeping every similarity cluster in one fold."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(image_ids), dtype=np.int64)
    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(list(image_ids), list(strat_keys), groups=group_ids)
    ):
        folds[val_idx] = fold_idx
    return folds


def build_group_aware_folds(
    train_df: pd.DataFrame,
    img_dir: str | Path,
    n_splits: int = 5,
    sim_thresh: float = 0.99,
    seed: int = 42,
    thumb_size: tuple[int, int] = (100, 16),
) -> pd.DataFrame:
    """Deduplicate near-identical coil crops (cosine >= 0.99) and build stratified folds."""
    df = train_df.copy()
    if "has_defect" not in df.columns:
        df["has_defect"] = df["mask_rle"].fillna("").astype(str).str.strip() != ""

    img_ids = sorted(df["image_id"].astype(str).unique())
    embeddings = compute_strip_embeddings(img_ids, img_dir=img_dir, thumb_size=thumb_size)
    _, group_ids = group_similar_embeddings(embeddings, sim_thresh=sim_thresh)

    pivot = (
        df.assign(image_id=df["image_id"].astype(str))
        .pivot(index="image_id", columns="defect_type", values="has_defect")
        .reindex(index=img_ids, columns=list(CLASSES), fill_value=False)
    )
    strat_keys = pivot.astype(int).astype(str).agg("".join, axis=1).tolist()

    folds = assign_stratified_group_folds(
        image_ids=img_ids,
        strat_keys=strat_keys,
        group_ids=group_ids,
        n_splits=n_splits,
        seed=seed,
    )
    return pd.DataFrame(
        {
            "image_id": img_ids,
            "group": group_ids,
            "fold_balanced": folds,
        }
    )
