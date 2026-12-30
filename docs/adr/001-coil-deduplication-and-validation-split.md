# ADR 001: Group-Aware Coil Deduplication and Validation Split

- **Status:** Accepted
- **Date:** 2026-12-21

## Context

The training set contains `11,393` grayscale steel-strip crops (`128x800`, `45,572` image-class rows). Because strips are cropped along rolled steel coils, adjacent crops often share near-identical background grain and defect texture. Under a random `KFold` split, near-duplicate crops appear in both training and validation folds, inflating local validation scores and masking overfitting.

In addition, defect prevalence is strongly imbalanced across the four classes (`defect_a`: `1,081` / `9.49%`, `defect_b`: `313` / `2.75%`, `defect_c`: `4,100` / `35.99%`, `defect_d`: `1,707` / `14.98%`), with `5,516` clean strips (`48.42%`) and `1,198` multi-defect strips.

## Decision

1. Downsample every training strip to `16x100` grayscale and L2-normalize into a `1,600`-d vector (`src/surfaceguard/data/folds.py`).
2. Compute pairwise cosine similarity and connect pairs with `cosine >= 0.99` into undirected connected components.
3. Assign folds with `StratifiedGroupKFold(n_splits=5)` grouped by component ID and stratified on the 4-bit multi-label defect signature (`0000`..`1111`), saving the split to `archive/v1/configs/folds_group099.csv`.
4. Hold out a strictly unseen Fold-0 calibration subset (`462` strips, `1,848` pairs: `291` present, `1,557` empty) untouched by all 60 ensemble checkpoints for post-processing tuning.

## Evidence

- `1,023` near-duplicate pairs (`cosine >= 0.99`) collapsed into `10,801` connected-component groups across the `11,393` training images.
- Balanced fold counts in `archive/v1/configs/folds_group099.csv`: fold 0 = `2,279`, fold 1 = `2,275`, fold 2 = `2,280`, fold 3 = `2,285`, fold 4 = `2,274`.
- Validation scores on the `462` unseen Fold-0 strips tracked Public LB across the 15-point `25a -> 50a` post-processing trajectory with Pearson `r = 0.965`.

## Consequences

- Prevents coil-crop texture leakage between train and validation splits while preserving rare `defect_b` prevalence across folds.
- Provides a reliable offline proxy (`462` unseen Fold-0 strips) for boundary post-processing calibration without overfitting the Public LB.
- Slightly reduces effective training diversity inside each fold compared to random splitting because duplicated coil strips are kept together.

## Rejected Alternatives

- **Random `KFold` / `StratifiedKFold`:** Leaks adjacent coil crops across folds and overestimates generalization.
- **Unstratified `GroupKFold`:** Allows imbalanced fold counts for rare `defect_b` (`2.75%`) and multi-defect combinations.
