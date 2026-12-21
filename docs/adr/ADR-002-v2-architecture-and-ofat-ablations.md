# ADR-002: v2.2 UnifiedStripBoundaryNet Architecture and OFAT Ablations

- **Status:** Accepted
- **Date:** 2026-12-22

## Context

Prior to scaling `224x1344` multi-backbone ensembles on `configs/v2/folds.csv` (11,393 train images, 10,676 coil-deduplicated groups), we ran two raw-data audits (`artifacts/v2/deep_data_audit.json`, `artifacts/v2/test_shift_audit.json`) and a controlled one-factor-at-a-time (OFAT) ablation sequence on 25% stratified Fold-0 (3 epochs, `seed=42`).

### Verified Data Audit Findings

| Signal | Source | Value | Engineering Implication |
| --- | --- | --- | --- |
| Pixel prevalence (`defect_a` / `defect_b` / `defect_c` / `defect_d`) | `deep_data_audit.json` | `0.069%` / `0.0185%` / `1.953%` / `1.046%` | Severe pixel imbalance (`inv_sqrt_pixel_weight`: `37.97`, `73.54`, `7.16`, `9.78`); justifies class-weighted CE/Dice and rare-class oversampling. |
| `defect_b` geometry | `deep_data_audit.json` | `10.0 x 84.0` px median (`w/h` median `0.13`) | Thin vertical streaks; benefits from spaced mid-level features and rare oversampling (`x4`). |
| Cross-class pixel overlap | `eda_summary.json` | `0` overlapping pixels across `11,393` images | Mutually exclusive 5-way `softmax5` segmentation head matches ground-truth label structure. |
| Edge-band masks (`>50%` in outer 6%) | `deep_data_audit.json` | `340` masks (`50` a, `16` b, `219` c, `55` d) | Image-only dark-border jitter must skip edges containing defect pixels. |
| Train-vs-test shift | `test_shift_audit.json` | Adversarial AUC `0.79784` (`summary_image_only`); `file_bytes` SMD `+0.5717`; `sobel_x_mean` SMD `+0.4813`; `laplacian_var` SMD `+0.4058`; near-black strips `16.59%` train vs `12.87%` test | Justifies JPEG re-compression (`q=70-98`), sharpen-tilted unsharp/blur (`65%`/`35%`), and mask-safe border jitter (`0-6%`). |

## OFAT Ablation Evidence (25% Stratified Fold-0, 3 Epochs)

| Run | Configuration | Raw Score | Presence-Gated Score | Notes |
| --- | --- | --- | --- | --- |
| OFAT-0 | `DINOv3 ViT-L/16`, `last4`, `sigmoid4` | `0.69192` | `0.69384` | Baseline v2.0 |
| OFAT-1 | `+ vit_layer_mode="spaced"` (`[5, 11, 17, 23]`) | `0.70764` | `0.70936` | `+0.0157` raw from multi-depth ViT-FPN pyramid |
| OFAT-2 | `+ head_mode="softmax5"` | `0.71529` | `0.71678` | `+0.0077` raw exploiting zero pixel overlap |
| OFAT-4 | `+ rare weights + use_multiscale_presence` | `0.72860` | `0.75411` | `+0.0373` gated; large gain from `f4` max-pool presence fusion |
| OFAT-5 | `ConvNeXtV2-Large`, `softmax5 + rare weights` | `0.73891` | `0.75693` | `defect_a pres_auc = 0.804` |
| Rejected | `HighResDetailStem + InputNorm` | `0.66726` | — | `-0.0240` vs `0.69130` baseline; raw stride-1/2 stem overfit un-semantic rolling-mill grain |

## Decision

Lock the v2.2 configuration across all four active model families under `configs/v2/`:

1. **Architecture:**
   - `head_mode: "softmax5"` (channel 0 = background, channels 1–4 = defect classes).
   - `use_multiscale_presence: true` (concatenates `adaptive_max_pool2d(f4, 1)` with bottleneck avg/max pools).
   - `use_highres_stem: false` and `use_input_norm: false` (rejected after `-0.024` regression).
   - `vit_layer_mode: "spaced"` for ViT backbones (`dinov3_vitl16_f0.yaml`, `eva02_large_f0.yaml`).
2. **Loss & Rare-Class Handling:**
   - `pos_weight: [5.0, 10.0, 1.0, 1.5]`
   - `dice_class_weights: [2.5, 4.0, 1.0, 1.3]`
   - `bce_weight: 0.40`, `dice_weight: 0.45`, `boundary_weight: 0.20`, `presence_weight: 0.15`
   - Train-only deterministic rare oversampling: `rare_oversample_a: 2`, `rare_oversample_b: 4` (applied strictly to `train_ids`, never `val_ids`).
3. **Augmentation Fix:**
   - `apply_dark_border_jitter` checks each candidate edge band against the defect mask and skips any edge containing foreground pixels (returning `img` unchanged when all four edges contain defects).
4. **DDP Stability & Compute Budgets (2xT4, effective batch 16, `max_runtime_minutes: 650.0`, `save_last_ckpt_every: 3`, NCCL timeout 30m):**
   - `convnextv2_large_f0.yaml`: `epochs: 12`, `freeze_backbone_epochs: 2`, `batch_size: 4`, `grad_accum_steps: 2`
   - `dinov3_vitl16_f0.yaml`: `epochs: 11`, `freeze_backbone_epochs: 2`, `batch_size: 2`, `grad_accum_steps: 4`
   - `dinov3_convnext_large_f0.yaml`: `epochs: 15`, `freeze_backbone_epochs: 2`, `batch_size: 4`, `grad_accum_steps: 2`
   - `eva02_large_f0.yaml`: `epochs: 9`, `freeze_backbone_epochs: 2`, `batch_size: 2`, `grad_accum_steps: 4`

## Consequences

- Eliminates label corruption from dark-border augmentation on the `340` edge-band masks.
- Reduces disk I/O overhead by saving `last_ckpt.pt` every 3 epochs (and on final epoch / early stop) while still saving `best_ckpt.pt` on every validation improvement.
- Gives all four diverse model families (ConvNeXtV2-Large, DINOv3 ViT-L/16, DINOv3 ConvNeXt-Large, EVA-02 Large) uniform loss/presence/oversampling calibration within a single Kaggle commit budget.
- Note: `docs/adr/002-strip-pooling-and-boundary-postprocessing.md` remains intact as the historical v1 record.
