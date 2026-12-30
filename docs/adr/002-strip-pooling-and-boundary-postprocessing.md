# ADR 002: Strip Pooling, Independent Sigmoid Heads, and 4-Boundary Post-Processing

- **Status:** Accepted
- **Date:** 2026-12-21

## Context

SurfaceGuard evaluates submissions with:

```text
Score = 0.70 * Dice_present + 0.30 * Specificity_empty
```

Three dataset and metric constraints drive architecture and post-processing design:
1. Strips have a `6.25:1` aspect ratio (`128x800`), so `32x` downsampling leaves a 4-pixel-tall feature map at native resolution and isotropic `3x3` kernels under-represent elongated scratches.
2. Defect intensities (`mean 109.1`) overlap clean steel (`mean 114.6`), `574` strips have `>= 30%` near-black edges, and rare `defect_b` is empty in `97.25%` of strips.
3. On the `462` unseen Fold-0 strips, error decomposition of the 60-model `25a` ensemble (`0.69677` Public LB) showed that `~71.7%` of total error came from boundary inaccuracy on already-detected defects (`256/291` TP, mean Dice `0.707`, score impact `-0.1804`), versus `-0.0595` from missed defects (`35/291` FN) and `-0.0118` from empty-pair false positives (`61/1,557` FP).

## Decision

1. **Output encoding:** Keep 4 independent sigmoid channels (one per defect class) rather than a 5-channel mutually exclusive softmax head.
2. **Decoder & context design:** Upsample inputs to `192x1152` or `224x1344`, replace transposed convolutions with bilinear `scSE` decoders and hypercolumn fusion, add anisotropic horizontal/vertical strip pooling at the bottleneck, and attach zero-initialized multi-dilation residual refiners (`StripSCSEHyperPlusUNet`, `StripSCSEPlusUNet`, `EdgeContrastPlusUNet`).
3. **Training loss:** Replace uncalibrated batch Soft-Dice (`E0`) with anchored positive class weighting (`pos_weight=[3.0, 10.0, 1.0, 1.0]`) and decoupled `CompoundLoss` (`0.50*wBCE + 0.35*PresentDice + 0.15*EmptyHinge`).
4. **Error-driven post-processing (`archive/v1/configs/postprocess_50a.yaml`):** Apply regime-specific 4-boundary continuous ramps driven by interior `p90` logit—progressive halo trimming for high-confidence masks (`p90 >= +0.80`) and anisotropic faint-iceberg growth for under-segmented masks (`p90 < -0.30`)—aggregated by 2-of-3 pixelwise voting across 3 voters (`v42a`, `v43a`, `v46a`).
5. **Independent per-class masks:** Do not carve overlapping pixels across classes during post-processing.

## Evidence

- Scratch `UNet` with batch Soft-Dice (`E0`) collapsed `defect_a` and `defect_b` to `0.000` Dice (`0.5433` val / `0.49688` LB); plain BCE (`E1`) restored rare-class gradients (`0.5698` val, empty specificity `0.7504 -> 0.8231`).
- Bilinear `scSE` + hypercolumn (`E11`) lifted `defect_b` val Dice to `0.283` (`0.67316` LB); anisotropic strip pooling + `192x1152` (`17y`) reached `0.69096` LB; zero-init refiner at `224x1344` (`19d`) reached `0.69559` LB; the 60-model 5-pack (`25a`) reached `0.69677` LB.
- Error-driven post-processing (`25a -> 50a`) lifted Public LB from `0.69677` to `0.71742` (`+0.02065`) and unseen val from `0.7446` to `0.7649` (pixel deltas vs `25a`: `defect_a +23.0%`, `defect_b -15.8%`, `defect_c -4.5%`, `defect_d -9.8%`).

## Consequences

- Directly addresses the dominant error mode (boundary bloat on `pos_weight`-trained high-confidence masks and truncated tails on faint masks) without retraining.
- Keeps serving decoupled from the offline 60-model ensemble: production API/UI serves a single `StripSCSEHyperPlusUNet` (`35.77M` params) with optional ramp post-processing.
- Adds per-class calibration parameters (`archive/v1/configs/postprocess_50a.yaml`) that should be re-tuned if base model logit calibration changes.

## Rejected Alternatives

- **5-channel mutually exclusive softmax (`E33a`):** Although ground-truth masks have `0` cross-class pixel overlap, `98.8%` background pixels dominated the shared softmax denominator, dropping val score from `0.7332` to `0.5944` (`defect_a` Dice `0.381 -> 0.157`).
- **Cross-class mutual exclusion carving (`53a`):** Carving overlapping border pixels dropped Public LB from `0.71742` to `0.70789` (`-0.00953`) because each `(image_id, defect_type)` row is scored independently and hard carving hurts secondary-class recall.
