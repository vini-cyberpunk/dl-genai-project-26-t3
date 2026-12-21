# SurfaceGuard AI — Industrial Surface Defect Segmentation

**Course:** BSDA2001P: Introduction to Deep Learning and GenAI Project (IIT Madras BS, Term 3 2026)  
**Student:** Vinit Agrawal (`23f3002456`)

## Project Links
- **Live Streamlit App:** [SurfaceGuard AI Web App](https://dl-genai-project-26-t3-5xmbtjh5ccck56czd2yypb.streamlit.app/)
- **Kaggle Notebook:** [dl-23f3002456-notebook-t32026](https://www.kaggle.com/code/vinitagr1/dl-23f3002456-notebook-t32026)
- **Weights & Biases Logs:** [23f3002456-t32026](https://forge.coreweave.com/wandb/23f3002456-dl-genai-project/23f3002456-t32026?nw=nwuservinitagrawal)
- **Trained Model Weights (Hugging Face):** [vini-cyberpunk/surfaceguard-model](https://huggingface.co/vini-cyberpunk/surfaceguard-model)

## Overview
SurfaceGuard AI is a modular PyTorch computer vision pipeline for 4-class steel-strip defect segmentation (`defect_a`, `defect_b`, `defect_c`, `defect_d`) on `128x800` grayscale strips (`11,393` train images / `45,572` rows, `3,000` test images / `12,000` rows).

The competition evaluates submissions using:
$$\text{Score} = 0.70 \times \text{Dice}_{\text{present}} + 0.30 \times \text{Specificity}_{\text{empty}}$$

### Verified Dataset Ground Truth (`artifacts/eda_summary.json`)
- **Unique Train Images:** `11,393` (`48.42%` clean = `5,516` strips; `1,198` multi-defect strips)
- **Positive Masks (`7,201` total):** `defect_a`: `1,081` (`9.49%`), `defect_b`: `313` (`2.75%`), `defect_c`: `4,100` (`35.99%`), `defect_d`: `1,707` (`14.98%`)
- **Leak-Free Validation (`configs/folds_group099.csv`):** Downsampled strips to `16x100` and clustered `1,023` near-duplicate coil pairs ($\text{cosine} \ge 0.99$) into `10,801` connected components via `StratifiedGroupKFold`, keeping `462` strictly unseen Fold-0 images for boundary calibration ($r = 0.996$ vs Public LB).

### Engineering Progression (`artifacts/experiments_ledger.json`)
| Model / Stage | Main Change & Input Size | Val Score | Macro F1 | Public LB |
| :--- | :--- | :---: | :---: | :---: |
| Scratch `UNet` (`E0`) | 4-level scratch (7.76M), BCE + SoftDice (`128x800`) | 0.5433 | 0.2415 | 0.49688 |
| Scratch `UNet` (`E1`) | Calibrated BCE, fixes rare-class collapse (`128x800`) | 0.5698 | 0.2480 | — |
| `ResNetUNet` (`E2`) | Pretrained 1-ch `resnet34` encoder (`128x800`) | 0.6472 | 0.3295 | 0.58006 |
| `ResNet50` + `pos_weight` (`E6`) | Deeper backbone, `pos_weight=[3,10,1,1]` (`128x800`) | 0.7008 | 0.4410 | 0.65002 |
| `SEResNeXt50` (`E7/E9`) | Grouped conv + SE blocks (`128x800`) | 0.7186 | 0.4690 | 0.66534 |
| `StripSCSEPlusUNet` (`19d`) | Strip pooling, scSE hypercolumn, zero-init refiner (`224x1344`) | 0.7382 | 0.5604 | 0.69559 |
| 60-Model 5-Pack (`25a`) | + `EdgeContrastPlusUNet` & `CompoundLoss` (`192+224`) | 0.7446 | 0.5638 | 0.69677 |
| **4-Boundary Ramp (`50a`)** | **64-step 3-voter consensus (`192+224`)** | **0.7649** | **0.5975** | **0.71742** |

## Repository Structure
```text
dl-genai-project-26-t3/
├── pyproject.toml                  # uv-compatible package metadata, CLIs, ruff & mypy config
├── requirements.txt                # Streamlit Community Cloud runtime dependencies
├── app.py                          # Thin Streamlit UI entrypoint (MODEL_URL secret + latency ms)
├── model.py                        # Thin compatibility shim re-exporting from surfaceguard
├── Dockerfile                      # Containerized FastAPI serving image
├── app/
│   └── api.py                      # FastAPI service (/health, /model-info, /predict)
├── artifacts/
│   ├── eda_summary.json            # Verified EDA ground truth from train.csv
│   └── experiments_ledger.json     # E0 -> 50a progression, Fold-0 decomposition & negative controls
├── configs/
│   ├── folds_group099.csv          # Group-aware 5-fold stratified split
│   ├── default.yaml                # Base data, model, loss, training & inference config
│   ├── train_resnet50.yaml         # Single-model ResNet50 training config
│   └── postprocess_50a.yaml        # 4-boundary continuous ramp & 3-voter consensus config
├── src/surfaceguard/
│   ├── constants.py & config.py    # Geometry, class constants, Pydantic YAML/env config
│   ├── data/                       # Vectorized RLE codecs, coil dedup folds, PyTorch Dataset
│   ├── models/                     # UNet, ResNetUNet, StripSCSEPlusUNet, EdgeContrastPlusUNet, registry
│   ├── training/                   # Exact metric, BCE / pos_weight / CompoundLoss, training engine
│   ├── postprocess/                # Morphology, 4-boundary continuous ramps, 5-pack consensus
│   ├── inference/                  # URL-hashed checkpoint cache, strict weights_only=True loader, predictor, benchmark
│   └── cli/                        # surfaceguard-train, surfaceguard-eval, surfaceguard-benchmark
├── tests/                          # Fast offline CPU pytest suite
├── notebooks/                      # Course milestone & final Kaggle notebooks (preserved)
└── report/                         # Course project report PDF (preserved)
```

## Quickstart (`uv`)

### 1. Install Environment & Run QA Checks
```bash
uv sync --all-extras
uv run ruff check src app tests app.py model.py
uv run mypy src/
uv run pytest -q
```

### 2. Run Training / Evaluation / Benchmarking CLIs
```bash
# Train a single fold from YAML config (zero hardcoded Kaggle paths)
uv run surfaceguard-train --config configs/train_resnet50.yaml --data-dir ./data --output-dir ./outputs

# Evaluate a checkpoint or verify a submission CSV
uv run surfaceguard-eval --submission path/to/submission.csv --expected-rows 12000

# Benchmark a real Hugging Face checkpoint locally and emit artifacts/serving_benchmark.json
uv run surfaceguard-benchmark --model-url "<HF_DIRECT_PT_URL>" --output artifacts/serving_benchmark.json
```

### 3. Serving (FastAPI & Streamlit)
```bash
# FastAPI REST service
SURFACEGUARD_CHECKPOINT_PATH=weights/best_model.pt uv run uvicorn app.api:app --host 0.0.0.0 --port 8000

# Streamlit Cloud entrypoint
uv run streamlit run app.py
```
