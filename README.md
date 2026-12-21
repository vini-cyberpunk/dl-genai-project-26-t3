# SurfaceGuard AI

[![CI](https://github.com/vini-cyberpunk/dl-genai-project-26-t3/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/vini-cyberpunk/dl-genai-project-26-t3/actions/workflows/ci.yml)

Pixel-level defect segmentation pipeline for the IIT Madras BS **BSDA2001P: Introduction to Deep Learning and GenAI** Kaggle InClass competition (Term 3 2026, roll number `23f3002456`).

The task segments four surface defect classes (`defect_a`, `defect_b`, `defect_c`, `defect_d`) on `128x800` grayscale steel strips (`6.25:1` aspect ratio). Submissions are scored by:

$$\text{Score} = 0.70 \times \text{Dice}_{\text{present}} + 0.30 \times \text{Specificity}_{\text{empty}}$$

Boundary probes confirmed on the leaderboard: predicting all empty scores `0.3`, and predicting a single false-positive pixel everywhere scores `0.0`.

## Offline Scoring vs. Real-Time Serving

The repository separates offline competition scoring from single-model serving:

- **Offline ensemble scoring (`0.69677` base / `0.71742` post-processed Public LB):** A 60-model, 5-fold ensemble across 5 precomputed `int8` logit packs (`e36`, `e37`, `e38`, `e39`, `spec`), followed by 4-boundary continuous ramp post-processing with 3-voter (`v42a`, `v43a`, `v46a`) 2-of-3 pixelwise consensus (`configs/postprocess_50a.yaml`).
- **Single-model serving (Streamlit + FastAPI):** Loads one `StripSCSEHyperPlusUNet` (`seresnext50_32x4d`, `35.77M` params / `35,768,916` parameters) from Hugging Face (`vini-cyberpunk/surfaceguard-model`) using URL-hashed caching, `torch.load(..., weights_only=True)`, and `load_state_dict(..., strict=True)` (`0` missing, `0` unexpected keys). Thresholding plus per-class connected-component `min_area` filtering runs by default; 4-boundary ramp post-processing is optional.

```mermaid
flowchart LR
    subgraph Offline["Offline Competition Scoring (Kaggle)"]
        D["train.csv / test strips (128x800)"] --> F["Group-Aware 5-Fold Split (cosine >= 0.99)"]
        F --> E["60 Models / 5 int8 Logit Packs (192x1152 + 224x1344)"]
        E --> B["25a Base Ensemble (0.69677 LB)"]
        B --> P["4-Boundary Ramp + 3-Voter Consensus (postprocess_50a.yaml)"]
        P --> S["submission.csv (0.71742 LB)"]
    end

    subgraph Serving["Single-Model Serving (Local / Cloud)"]
        HF["HF Weights: StripSCSEHyperPlusUNet (35.77M)"] --> L["Safe Loader (URL hash, weights_only=True, strict=True)"]
        L --> API["FastAPI (app/api.py: /health, /model-info, /predict)"]
        L --> UI["Streamlit Cloud (app.py, MODEL_URL secret)"]
    end
```

## Dataset Summary (`artifacts/eda_summary.json`)

| Property | Value |
| :--- | :--- |
| Image geometry | `128 x 800`, 1-channel grayscale (`6.25:1`) |
| `train.csv` / `sample_submission.csv` rows | `45,572` / `12,000` |
| Unique train / test images | `11,393` / `3,000` |
| Clean train images | `5,516` (`48.42%`) |
| Defect train images | `5,877` (`1,198` multi-defect) |
| Total positive masks | `7,201` |
| Positive masks (`defect_a` / `defect_b` / `defect_c` / `defect_d`) | `1,081` (`9.49%`) / `313` (`2.75%`) / `4,100` (`35.99%`) / `1,707` (`14.98%`) |
| Cross-class pixel overlap | `0` |
| 5th-percentile GT component area (px) | `a: 55`, `b: 98`, `c: 84`, `d: 266` |
| Mean intensity (defect vs. clean, u8) | `109.1` vs. `114.6` (`574` strips with `>= 30%` near-black edges) |
| Coil deduplication (`configs/folds_group099.csv`) | `16x100` thumbnails, `1,023` pairs at `cosine >= 0.99` -> `10,801` groups |
| Balanced 5-fold counts | `0: 2,279`, `1: 2,275`, `2: 2,280`, `3: 2,285`, `4: 2,274` |
| Unseen Fold-0 calibration subset | `462` strips (`1,848` pairs: `291` present, `1,557` empty) |

Note: the verified `train.csv` counts (`5,516` clean / `48.42%`, `1,198` multi-defect) supersede stale `38.2%` clean / `161` multi-defect numbers cited in earlier report prose.

## Experiment Progression (`artifacts/experiments_ledger.json`)

| Stage | Model / Change | Input Size | Val Score | FG Dice | Macro F1 | Empty Spec | Public LB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E0` | Scratch `UNet` (`base=32`, BCE + SoftDice) | `128x800` | 0.5433 | 0.4534 | 0.2415 | 0.7504 | 0.49688 |
| `E1` | Scratch `UNet` (BCE only; fixes rare-class collapse) | `128x800` | 0.5698 | 0.4612 | 0.2480 | 0.8231 | — |
| `E2` | `ResNetUNet` (`resnet34`, pretrained 1-ch) | `128x800` | 0.6472 | 0.5567 | 0.3295 | 0.8601 | 0.58006 |
| `E4` | `ResNet34` + GPU aug + CosineLR + 4-view TTA | `128x800` | 0.6869 | 0.5892 | 0.3910 | 0.9380 | 0.63395 |
| `E5` | `ResNet34` + `pos_weight=[3,10,1,1]` | `128x800` | 0.6930 | 0.5960 | 0.4285 | 0.9462 | 0.64155 |
| `E6` | `ResNet50` + `pos_weight` (clears 0.65 cutoff) | `128x800` | 0.7008 | 0.6025 | 0.4410 | 0.9639 | 0.65002 |
| `E7/E9` | `SEResNeXt50` (2-fold) | `128x800` | 0.7186 | 0.6195 | 0.4690 | 0.9630 | 0.66534 |
| `E11` | `SCSEHyperUNet` (bilinear `scSE` + hypercolumn) | `128x800` | 0.7243 | 0.6280 | 0.5180 | 0.9595 | 0.67316 |
| `17o` | `StripSCSEHyperUNet` (anisotropic strip pooling) | `128x800` | 0.7252 | 0.6305 | 0.5310 | 0.9586 | 0.67593 |
| `17y` | 5-Fold 4-Arch `StripSCSE` | `192x1152` | 0.7328 | 0.6312 | 0.5496 | 0.9698 | 0.69096 |
| `E33a` | 5-Ch Softmax (negative control) | `224x1344` | 0.5944 | 0.4610 | 0.3788 | 0.9056 | dropped |
| `19d` | `StripSCSEPlusUNet` (zero-init residual refiner) | `224x1344` | 0.7382 | 0.6335 | 0.5604 | 0.9672 | 0.69559 |
| `25a` | 60-Model 5-Pack + `E39` (`EdgeContrast` + `CompoundLoss`) | `192+224` | 0.7446 | 0.6511 | 0.5638 | 0.9627 | 0.69677 |
| `37b` | Per-Island 3-Zone + Rescue (+10 rescues) | `192+224` | 0.7575 | 0.6691 | 0.5842 | 0.9638 | 0.71630 |
| `42a` | Role-Weighted 5-Pack (dual fields + 18 `d` rescues) | `192+224` | 0.7606 | 0.6738 | 0.5910 | 0.9631 | 0.71698 |
| `50a / 52b` | 4-Boundary Ramp Master (64-step 3-voter consensus) | `192+224` | 0.7649 | 0.6798 | 0.5975 | 0.9634 | 0.71742 |

### Error Decomposition (`25a` on 462 Unseen Fold-0 Strips, `r = 0.996` vs. Public LB)

- **Boundary error on TP pairs (`256/291`, mean Dice `0.707`):** `-0.1804` score impact (~`65%` of total error).
  - High-confidence halo bloat (`p90 >= +0.80` from `pos_weight=[3,10,1,1]`): Pred/GT area ratios `1.49x` (`a`), `2.82x` (`b`), `1.24x` (`c`). Progressive halo trim lifted Public LB to `0.70448`.
  - Low-confidence under-segmentation (`p90 < -0.30`): Pred/GT area ratios `0.19x–0.28x`. Anisotropic faint-iceberg growth lifted Public LB to `0.71284`.
- **Missed present pairs (`35/291` FN, `12.0%`):** `-0.0595` score impact.
- **False-positive empty pairs (`61/1,557` FP, `3.92%`):** `-0.0118` score impact.
- **Final `50a` submission:** `12,000` rows, `2,962` non-empty masks (`544` `a`, `279` `b`, `1,191` `c`, `948` `d`); pixel deltas vs. `25a`: `defect_a +23.0%`, `defect_b -15.8%`, `defect_c -4.5%`, `defect_d -9.8%`.

### Negative Controls

- **`E33a` — 5-Channel Mutually Exclusive Softmax (`224x1344`):** Val score dropped from `0.7332` to `0.5944` (`defect_a` Dice `0.381 -> 0.157`; dropped from LB). Despite zero ground-truth pixel overlap, `98.8%` background pixels dominated the shared softmax denominator.
- **`53a` — Cross-Class Mutual Exclusion Carving:** Public LB dropped from `0.71742` to `0.70789` (`-0.00953`). Each `(image_id, defect_type)` row is scored independently, so carving overlapping boundary pixels reduces secondary-class recall.

## Single-Model Serving Benchmark (`artifacts/serving_benchmark.json`)

| Field | Measured Value |
| :--- | :--- |
| Model / backbone | `StripSCSEHyperPlusUNet` / `seresnext50_32x4d` |
| Parameters | `35,768,916` (`35.77M`) |
| State-dict load (`strict=True`) | `0` missing, `0` unexpected keys |
| Device / CPU count | `cpu` / `4` CPUs (`torch 2.16.0+cu132`) |
| Input size / TTA / ramp | `224x1344` / `false` / `false` |
| Warmup / timed runs | `5` / `25` |
| Latency (median / mean / p95) | `2.65s` (`2647.86 ms`) / `2.65s` (`2651.50 ms`) / `2.86s` (`2857.61 ms`) |
| Latency (min / max) | `2447.84 ms` / `2890.07 ms` |
| Throughput | `0.377 img/s` |
| Peak process RSS | `2098.35 MB` |

## Artifact Locations

| Artifact | Location |
| :--- | :--- |
| Source code & CI | [vini-cyberpunk/dl-genai-project-26-t3](https://github.com/vini-cyberpunk/dl-genai-project-26-t3) |
| Trained PyTorch weights | [vini-cyberpunk/surfaceguard-model (Hugging Face)](https://huggingface.co/vini-cyberpunk/surfaceguard-model) |
| Kaggle final notebook | [dl-23f3002456-notebook-t32026](https://www.kaggle.com/code/vinitagr1/dl-23f3002456-notebook-t32026) |
| Kaggle datasets (models & 5-pack logits) | `surfaceguard-ai-models` & `surfaceguard-ai-5pack-logits` (attached in notebook) |
| Experiment tracking (W&B) | [23f3002456-t32026](https://forge.coreweave.com/wandb/23f3002456-dl-genai-project/23f3002456-t32026?nw=nwuservinitagrawal) |
| Live Streamlit demo | [dl-genai-project-26-t3 Streamlit App](https://dl-genai-project-26-t3-5xmbtjh5ccck56czd2yypb.streamlit.app/) |
| Design records | [ADR 001](docs/adr/001-coil-deduplication-and-validation-split.md), [ADR 002](docs/adr/002-strip-pooling-and-boundary-postprocessing.md) |

## Repository Layout

```text
.github/workflows/          # CI (ruff, mypy, pytest) and 8-hour Streamlit keep-alive
app/api.py                  # FastAPI service (/health, /model-info, /predict)
app.py                      # Thin Streamlit Community Cloud entrypoint (MODEL_URL secret)
model.py                    # Backwards-compatibility shim re-exporting from surfaceguard
artifacts/                  # Verified EDA summary, experiment ledger, serving benchmark JSON
configs/                    # Group-aware fold split and YAML train/post-processing configs
data/README.md              # Local and Kaggle dataset layout guide (raw data gitignored)
docs/adr/                   # Architecture decision records
notebooks/                  # Graded final notebook + archive/ for milestone notebooks
report/                     # Graded project report PDF (preserved)
src/surfaceguard/           # Modular PyTorch package (data, models, training, postprocess, inference, cli)
tests/                      # Fast offline CPU pytest suite
Dockerfile                  # Container image for FastAPI serving
pyproject.toml              # uv-compatible packaging, CLI scripts, ruff/mypy/pytest config
requirements.txt            # Lean runtime dependencies for Streamlit Community Cloud
```

## Local Setup & Commands

### Using `uv`

```bash
# Install environment and run static QA + offline test suite
uv sync --all-extras
uv run ruff check src app tests app.py model.py
uv run mypy src/
uv run pytest -q

# Train a single fold (data directory layout documented in data/README.md)
uv run surfaceguard-train --config configs/train_resnet50.yaml --data-dir ./data --output-dir ./outputs

# Verify a submission CSV or evaluate a checkpoint
uv run surfaceguard-eval --submission path/to/submission.csv --expected-rows 12000

# Benchmark a Hugging Face checkpoint and write artifacts/serving_benchmark.json
uv run surfaceguard-benchmark --model-url "<HF_DIRECT_PT_URL>" --output artifacts/serving_benchmark.json

# Run FastAPI server locally
SURFACEGUARD_CHECKPOINT_PATH=weights/best_model.pt uv run uvicorn app.api:app --host 0.0.0.0 --port 8000

# Run Streamlit UI locally
MODEL_URL="<HF_DIRECT_PT_URL>" uv run streamlit run app.py
```

### Using Docker (FastAPI)

```bash
docker build -t surfaceguard-api .
docker run --rm -p 8000:8000 \
  -e SURFACEGUARD_MODEL_URL="<HF_DIRECT_PT_URL>" \
  surfaceguard-api
```

## License

Released under the [MIT License](LICENSE).
