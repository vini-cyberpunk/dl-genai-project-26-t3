# SurfaceGuard AI — Industrial Surface Defect Segmentation

**Course:** BSDA2001P: Introduction to Deep Learning and GenAI Project (IIT Madras BS, Term 3 2026)  
**Student:** Vinit Agrawal (`23f3002456`)

## Project Links
- **Live Streamlit App:** [SurfaceGuard AI Web App](https://dl-genai-project-26-t3-5xmbtjh5ccck56czd2yypb.streamlit.app/)
- **Kaggle Notebook:** [dl-23f3002456-notebook-t32026](https://www.kaggle.com/code/vinitagr1/dl-23f3002456-notebook-t32026)
- **Weights & Biases Logs:** [23f3002456-t32026](https://forge.coreweave.com/wandb/23f3002456-dl-genai-project/23f3002456-t32026?nw=nwuservinitagrawal)
- **Trained Model Weights (Hugging Face):** [vini-cyberpunk/surfaceguard-model](https://huggingface.co/vini-cyberpunk/surfaceguard-model)

## Overview
This project builds a pixel-level defect segmentation pipeline for the **SurfaceGuard AI** Kaggle competition: detecting four surface defect types (`defect_a`, `defect_b`, `defect_c`, `defect_d`) on `128x800` grayscale steel strips (`11,393` train, `3,000` test images).

The competition evaluates submissions using:
$$\text{Score} = 0.70 \times \text{Dice}_{\text{present}} + 0.30 \times \text{Specificity}_{\text{empty}}$$

Key engineering steps:
1. **Leak-Free Validation:** Grouped near-duplicate steel coil crops (pairwise cosine similarity >= 0.99) into a stratified 5-fold split (`folds_group099.csv`) and kept 462 strictly unseen Fold-0 strips for post-processing calibration (`r = 0.996` with Public LB).
2. **Model Progression:** Iterated from a 4-level scratch U-Net (`0.49688` LB) to ImageNet-pretrained `ResNet34`/`ResNet50`/`SEResNeXt50_32x4d` encoders (`0.66534` LB), and finally custom high-resolution (`192x1152` & `224x1344`) `StripSCSEPlusUNet` and `EdgeContrastPlusUNet` architectures combining bilinear `scSE` decoders, anisotropic `(1,9)/(9,1)` strip pooling, zero-init multi-dilation refiners, and Sobel/local-contrast edge heads (`0.69677` LB across a 60-model 5-pack `int8`-quantized ensemble).
3. **Error-Driven Post-Processing:** Decomposing errors showed ~65% of remaining loss came from boundary inaccuracy (halo bloat on high-confidence masks and under-segmentation on faint masks). Applying 4-boundary continuous ramps with 3-voter consensus reached **0.7649 Val / 0.71742 Public LB**.

## Key Results

| Model / Stage | Main Change & Input Size | Val Score | Macro F1 | Public LB |
| :--- | :--- | :---: | :---: | :---: |
| Scratch UNet (`E0`) | 4-level scratch (7.76M), BCE + SoftDice (`128x800`) | 0.5433 | 0.2415 | 0.49688 |
| Scratch UNet (BCE) | Calibrated BCE, fixes rare-class collapse (`128x800`) | 0.5698 | 0.2480 | — |
| ResNet34 UNet | Pretrained 1-ch encoder (`128x800`) | 0.6472 | 0.3295 | 0.58006 |
| ResNet50 + `pos_weight` (`E6`) | Deeper backbone, `pos_weight=[3,10,1,1]` (`128x800`) | 0.7008 | 0.4410 | 0.65002 |
| SEResNeXt50 (2-Fold) | Grouped conv + SE blocks (`128x800`) | 0.7186 | 0.4690 | 0.66534 |
| StripSCSE (5-Fold) | Anisotropic strip pooling, 4 backbones (`192x1152`) | 0.7328 | 0.5496 | 0.69096 |
| StripSCSEPlus (`224x1344`) | Zero-init multi-dilation refiner (`224x1344`) | 0.7382 | 0.5604 | 0.69559 |
| 60-Model 5-Pack (`25a`) | + EdgeContrast head & CompLoss (`192+224`) | 0.7446 | 0.5638 | 0.69677 |
| **4-Boundary Ramp (`50a`)** | **64-step 3-voter consensus (`192+224`)** | **0.7649** | **0.5975** | **0.71742** |

## Repository Structure
```text
dl-genai-project-26-t3/
├── app.py                  # Streamlit web app for live inference & RLE export
├── model.py                # StripSCSEPlusUNet & EdgeContrastPlusUNet PyTorch definitions
├── requirements.txt        # Python dependencies
├── notebooks/              # Kaggle training & final inference notebooks
└── report/                 # Final project report PDF (23f3002456_DG_T32026.pdf)
