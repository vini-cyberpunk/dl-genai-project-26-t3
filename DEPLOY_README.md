# SurfaceGuard AI — Streamlit Deployment Guide

## Files Included
- `app.py` — Streamlit web app for 4-class steel-strip defect segmentation, overlay visualization, and RLE export.
- `model.py` — Exact `StripSCSEPlusUNet` and `EdgeContrastPlusUNet` PyTorch architectures + auto-detect checkpoint loader.
- `requirements.txt` — Python dependencies for Streamlit Community Cloud.
- `.streamlit/config.toml` — Light theme + 250 MB upload limit.

## 3-Step Free Deployment on Streamlit Community Cloud
1. **Host your best `.pt` checkpoint (since GitHub rejects files >100 MB):**
   - Upload your best trained `.pt` file (e.g., `EdgeContrastPlusUNet` or `StripSCSEPlusUNet` Fold-0 checkpoint from Kaggle `surfaceguard-ai-models`) to a free public Hugging Face Model repo (`https://huggingface.co/new`).
   - Copy its direct download link: `https://huggingface.co/<your-hf-user>/<repo>/resolve/main/<checkpoint>.pt`.
2. **Push these files to your GitHub repo (`vini-cyberpunk/dl-genai-project-26-t3`):**
   - Put `app.py`, `model.py`, `requirements.txt`, and `.streamlit/config.toml` in the repo root (or in a `deploy/` folder).
3. **Deploy on Streamlit Cloud (`https://share.streamlit.io`):**
   - Click **New app** -> select `vini-cyberpunk/dl-genai-project-26-t3` -> Main file path: `app.py`.
   - Open **Advanced settings -> Secrets** and add:
     ```toml
     MODEL_URL = "https://huggingface.co/<your-hf-user>/<repo>/resolve/main/<checkpoint>.pt"
     ```
   - Click **Deploy!** Your live permanent URL (`https://surfaceguard-ai-....streamlit.app`) will be ready in ~2 minutes.
