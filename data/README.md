# Dataset Directory Setup

This directory is excluded from version control (`.gitignore`) and is where local competition data should be placed before running `surfaceguard-train` or `surfaceguard-eval`.

## Expected Local Layout

```text
data/
├── raw/                     # Optional staging area for downloaded archive files
├── train.csv                # 45,572 rows (11,393 unique train images x 4 classes)
├── sample_submission.csv    # 12,000 rows (3,000 unique test images x 4 classes)
├── train/                   # 128x800 grayscale training strips (.jpg/.png)
└── test/                    # 128x800 grayscale test strips (.jpg/.png)
```

The precomputed leak-free 5-fold split is versioned outside `data/` at `archive/v1/configs/folds_group099.csv`.

## Configuring Paths

All paths are configurable via YAML (`configs/default.yaml`), CLI flags, or environment variables—no hardcoded `/kaggle/input` paths are used in `src/surfaceguard/`:

```bash
export SURFACEGUARD_DATA_DIR="./data"
export SURFACEGUARD_TRAIN_CSV="./data/train.csv"
export SURFACEGUARD_TRAIN_IMAGES_DIR="./data/train"
export SURFACEGUARD_SAMPLE_SUB_CSV="./data/sample_submission.csv"
export SURFACEGUARD_FOLDS_CSV="./archive/v1/configs/folds_group099.csv"
```

## Kaggle Environment

On Kaggle, mount the competition dataset alongside the precomputed model/logit datasets (`surfaceguard-ai-models` and `surfaceguard-ai-5pack-logits`) and run the graded submission notebook `archive/v1/notebooks/DL-23f3002456-notebook-t32026.ipynb`, or pass the mounted paths explicitly via `--data-dir`, `--train-csv`, and `--train-images-dir` when using the `surfaceguard` CLI.
