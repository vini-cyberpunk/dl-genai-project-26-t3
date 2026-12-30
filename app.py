"""Thin Streamlit Community Cloud UI entrypoint backed by surfaceguard."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from surfaceguard.constants import CLASSES, DEFAULT_MIN_AREA, H, W  # noqa: E402
from surfaceguard.inference.checkpoint import download_checkpoint, load_best_model  # noqa: E402
from surfaceguard.inference.predictor import SurfaceGuardPredictor, render_overlay  # noqa: E402
from surfaceguard.postprocess.ensemble import load_postprocess_config  # noqa: E402

st.set_page_config(
    page_title="SurfaceGuard AI — Steel Defect Segmentation",
    layout="wide",
)

st.title("SurfaceGuard AI — Industrial Surface Defect Segmentation")
st.caption(
    "IITM BS DL & GenAI Project (Roll No: 23f3002456) | "
    "Best Single-Model Backbone: StripSCSEHyperPlusUNet (Offline 60-Model Ensemble Public LB: 0.71742)"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_secret_or_env(key: str, default: str = "") -> str:
    """Resolve configuration value from Streamlit secrets first, then environment variables."""
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


@st.cache_resource(show_spinner="Loading trained PyTorch checkpoint...")
def cached_load_model(ckpt_path: str, backbone_override: str) -> tuple[torch.nn.Module, dict]:
    return load_best_model(
        ckpt_path,
        backbone_override=backbone_override or None,
        device=DEVICE,
        strict=True,
    )


def make_demo_strip() -> np.ndarray:
    """Generate a synthetic 128x800 steel strip with a scratch and pit cluster for live demo."""
    rng = np.random.default_rng(42)
    base = np.full((H, W), 115, dtype=np.float32)
    grain = rng.normal(0, 6.0, size=(H, W)).astype(np.float32)
    strip = np.clip(base + grain, 0, 255).astype(np.uint8)
    cv2.line(strip, (140, 48), (380, 52), 70, 2)
    cv2.ellipse(strip, (580, 72), (38, 14), 8, 0, 360, 82, -1)
    return strip


# --- Sidebar: Model & Inference Configuration ---
st.sidebar.header("Model Configuration")

default_local_candidates = [
    Path("weights/best_model.pt"),
    Path("weights/best_model.pth"),
    Path("best_model.pt"),
    Path("best_model.pth"),
]
local_ckpt = next((str(p) for p in default_local_candidates if p.exists()), "")
model_url = get_secret_or_env("MODEL_URL", "")

ckpt_url_input = st.sidebar.text_input(
    "Checkpoint URL (HF Hub / Direct .pt link)",
    value=model_url,
    help="Set MODEL_URL in Streamlit Cloud Secrets to auto-load your best .pt checkpoint on startup.",
)
uploaded_ckpt = st.sidebar.file_uploader(
    "Or upload .pt / .pth checkpoint",
    type=["pt", "pth"],
)

backbone_choice = st.sidebar.selectbox(
    "Backbone (Auto-detect recommended)",
    options=["Auto-detect", "seresnext50_32x4d", "efficientnet_b4", "resnet50", "resnet34", "densenet201"],
    index=0,
)
backbone_override = "" if backbone_choice == "Auto-detect" else backbone_choice

res_choice = st.sidebar.selectbox(
    "Inference Resolution",
    options=["224 x 1344 (Best SR)", "192 x 1152 (Fast)", "128 x 800 (Native)"],
    index=0,
)
infer_size = {
    "224 x 1344 (Best SR)": (224, 1344),
    "192 x 1152 (Fast)": (192, 1152),
    "128 x 800 (Native)": (128, 800),
}[res_choice]
use_tta = st.sidebar.checkbox("4-View Flip TTA", value=False, help="Enable for higher accuracy (4x slower on CPU).")
use_ramp = st.sidebar.checkbox(
    "4-Boundary Ramp Post-Processing",
    value=False,
    help="Apply error-driven halo trim and faint-iceberg boundary ramps from postprocess_50a.yaml.",
)

st.sidebar.subheader("Post-Processing Thresholds")
logit_thresh = st.sidebar.slider("Logit Threshold", min_value=-3.5, max_value=2.0, value=-1.5, step=0.1)
overlay_alpha = st.sidebar.slider("Overlay Opacity", min_value=0.15, max_value=0.85, value=0.45, step=0.05)

min_areas: dict[str, int] = {}
with st.sidebar.expander("Per-Class min_area (px)", expanded=False):
    for cls in CLASSES:
        min_areas[cls] = int(
            st.number_input(cls, min_value=0, max_value=1000, value=DEFAULT_MIN_AREA[cls], step=10)
        )

# Resolve active checkpoint path
active_ckpt_path = ""
if uploaded_ckpt is not None:
    safe_name = Path(uploaded_ckpt.name).name
    if Path(safe_name).suffix.lower() not in {".pt", ".pth"}:
        st.sidebar.error("Only .pt or .pth checkpoint files are allowed.")
        st.stop()
    tmp_path = Path(tempfile.gettempdir()) / f"uploaded_{safe_name}"
    tmp_path.write_bytes(uploaded_ckpt.getvalue())
    active_ckpt_path = str(tmp_path)
elif ckpt_url_input:
    try:
        with st.spinner("Downloading trained checkpoint..."):
            active_ckpt_path = download_checkpoint(ckpt_url_input)
    except Exception as e:
        st.sidebar.error(f"Download failed: {e}")
elif local_ckpt:
    active_ckpt_path = local_ckpt

model = None
model_info = None
if active_ckpt_path:
    try:
        model, model_info = cached_load_model(active_ckpt_path, backbone_override)
        st.sidebar.success(
            f"Loaded {model_info['arch']} ({model_info['backbone']}, {model_info['params_m']}M params) on {DEVICE.upper()}"
        )
        if model_info["missing_keys"] > 0 or model_info["unexpected_keys"] > 0:
            st.sidebar.warning(
                f"State dict note: {model_info['missing_keys']} missing, {model_info['unexpected_keys']} unexpected keys."
            )
    except Exception as e:
        st.sidebar.error(f"Failed to load checkpoint: {e}")
else:
    st.warning(
        "No trained checkpoint loaded yet. Add `MODEL_URL` in Streamlit Secrets (e.g., your Hugging Face `.pt` link), "
        "place `weights/best_model.pt` in the repo, or upload a `.pt` file in the sidebar."
    )

# --- Main Input Section ---
col_in1, col_in2 = st.columns([3, 1])
with col_in1:
    uploaded_img = st.file_uploader(
        "Upload a steel-strip image (128x800 grayscale or any strip image)",
        type=["jpg", "jpeg", "png", "bmp"],
    )
with col_in2:
    st.write("")
    st.write("")
    use_demo = st.button("Load Sample Steel Strip", use_container_width=True)

if use_demo:
    st.session_state["demo_img"] = make_demo_strip()

img_gray = None
img_name = "sample_strip.jpg"
if uploaded_img is not None:
    pil_img = Image.open(uploaded_img).convert("L")
    img_gray = np.array(pil_img)
    img_name = uploaded_img.name
elif "demo_img" in st.session_state:
    img_gray = st.session_state["demo_img"]

if img_gray is not None:
    st.subheader(f"Input Strip: `{img_name}`")
    if model is not None and model_info is not None:
        ramp_configs = None
        cc_modes = None
        ramp_params = None
        pp_cfg_path = Path("archive/v1/configs/postprocess_50a.yaml")
        if use_ramp and pp_cfg_path.exists():
            pp_cfg = load_postprocess_config(pp_cfg_path)
            ramp_configs = pp_cfg.voters["v46a"].classes
            cc_modes = pp_cfg.cc_mode_by_class
            ramp_params = [pp_cfg.ramp_params.for_class(k) for k in range(len(CLASSES))]

        predictor = SurfaceGuardPredictor(
            model=model,
            model_info=model_info,
            device=DEVICE,
            ramp_configs=ramp_configs,
            cc_modes=cc_modes,
            ramp_params=ramp_params,
        )
        with st.spinner("Running SurfaceGuard AI segmentation..."):
            result = predictor.predict(
                img_gray,
                image_name=img_name,
                infer_size=infer_size,
                use_tta=use_tta,
                logit_thresh=logit_thresh,
                min_area=min_areas,
                apply_ramp=use_ramp and ramp_configs is not None,
            )

        overlay_rgb = render_overlay(result.image_std, result.masks, alpha=overlay_alpha)

        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Inference Latency", f"{result.latency_ms:.1f} ms")
        m_col2.metric("Detected Defect Classes", sum(1 for r in result.summary_rows if r["Area (px)"] > 0))
        m_col3.metric("Total Defect Pixels", sum(int(r["Area (px)"]) for r in result.summary_rows))

        st.markdown("**Original Grayscale Strip (128x800)**")
        st.image(result.image_std, use_container_width=True, clamp=True)

        st.markdown(
            "**Predicted Defect Overlay** — `defect_a`: Red | `defect_b`: Yellow | `defect_c`: Cyan | `defect_d`: Green"
        )
        st.image(overlay_rgb, use_container_width=True)

        df_res = pd.DataFrame(result.summary_rows)
        st.subheader("Per-Class Segmentation Summary")
        st.dataframe(
            df_res[["Defect Class", "Status", "Area (px)", "Peak Prob", "Max Logit"]],
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("Kaggle RLE Output (1-based Column-Major)", expanded=False):
            rle_df = pd.DataFrame(result.rle_rows)
            st.dataframe(rle_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download RLE CSV",
                data=rle_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{Path(img_name).stem}_rle.csv",
                mime="text/csv",
            )
    else:
        st.image(
            cv2.resize(img_gray, (W, H)),
            caption="Preview (load a checkpoint in the sidebar to run inference)",
            use_container_width=True,
        )
