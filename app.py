"""
app.py
======
Production Streamlit application for Brain Tumor Detection.

Features
--------
* Upload + preview MRI image.
* Model selector (CNN / ResNet50 / EfficientNetB0).
* Predicted class, confidence score, probability distribution chart.
* Grad-CAM heatmap overlay highlighting tumor regions.
* Downloadable prediction report (txt) and Grad-CAM image (png).

Run:
    streamlit run app.py
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

# --------------------------------------------------------------------------- #
# Page config
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Brain Tumor Detection AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_OPTIONS = {
    "EfficientNetB0 (recommended)": "efficientnet",
    "ResNet50": "resnet",
    "Custom CNN": "cnn",
}

CLINICAL_NOTES = {
    "Glioma Tumor": "Gliomas arise from glial cells and are often found in the brain "
    "and spinal cord. Early grading is critical for treatment planning.",
    "Meningioma Tumor": "Meningiomas form on membranes covering the brain and spinal "
    "cord. Most are benign and slow-growing.",
    "Pituitary Tumor": "Pituitary tumors develop in the pituitary gland and may affect "
    "hormone regulation.",
    "No Tumor": "No tumor detected in the provided MRI scan by the model.",
}


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
        .main-title {font-size:2.4rem;font-weight:800;color:#1f3b73;margin-bottom:0;}
        .subtitle {color:#5d6d7e;font-size:1.05rem;margin-top:0;}
        .metric-card {background:#f4f8fc;border-radius:12px;padding:1rem 1.2rem;
                      border:1px solid #dbe6f0;}
        .pred-banner {border-radius:12px;padding:1.1rem 1.4rem;font-size:1.3rem;
                      font-weight:700;color:#fff;}
        .disclaimer {background:#fff8e1;border-left:5px solid #f0ad4e;padding:0.8rem 1rem;
                     border-radius:6px;font-size:0.86rem;color:#6b5800;}
        .stProgress > div > div > div {background-image:linear-gradient(90deg,#1f3b73,#2e86c1);}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Model loading (cached)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading model ...")
def load_predictor(model_type: str):
    from src.predict import BrainTumorPredictor

    return BrainTumorPredictor(model_type=model_type)


def banner_color(label: str) -> str:
    return "#27ae60" if label == "No Tumor" else "#c0392b"


def build_report(result: dict, model_name: str) -> str:
    lines = [
        "=" * 56,
        "       BRAIN TUMOR DETECTION - PREDICTION REPORT",
        "=" * 56,
        f"Generated : {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Model     : {model_name}",
        "-" * 56,
        f"PREDICTED CLASS : {result['predicted_label']}",
        f"CONFIDENCE      : {result['confidence']:.2%}",
        "-" * 56,
        "PROBABILITY DISTRIBUTION:",
    ]
    for label, p in sorted(result["probabilities"].items(), key=lambda kv: -kv[1]):
        bar = "█" * int(p * 30)
        lines.append(f"  {label:18s} {p:6.2%}  {bar}")
    lines += [
        "-" * 56,
        "CLINICAL NOTE:",
        f"  {CLINICAL_NOTES.get(result['predicted_label'], '')}",
        "-" * 56,
        "DISCLAIMER: Research/educational tool. Not a substitute for",
        "professional medical diagnosis.",
        "=" * 56,
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 🧠 Brain Tumor AI")
    st.markdown("Deep learning MRI classifier with Grad-CAM explainability.")
    st.divider()
    model_label = st.selectbox("Select model", list(MODEL_OPTIONS.keys()))
    model_type = MODEL_OPTIONS[model_label]
    show_gradcam = st.toggle("Generate Grad-CAM", value=True)
    st.divider()
    st.markdown("### Classes")
    st.markdown("- 🔴 Glioma Tumor\n- 🔵 Meningioma Tumor\n- 🟣 Pituitary Tumor\n- 🟢 No Tumor")
    st.divider()
    st.caption("Portfolio project · Healthcare AI")


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.markdown('<p class="main-title">Brain Tumor Detection using Deep Learning</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">CNN · ResNet50 · EfficientNetB0 — Transfer Learning + Explainable AI</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="disclaimer">⚠️ <b>Medical Disclaimer:</b> This application is for '
    "research and educational purposes only and must not be used for clinical "
    "diagnosis.</div>",
    unsafe_allow_html=True,
)
st.write("")

uploaded = st.file_uploader(
    "Upload a brain MRI scan", type=["jpg", "jpeg", "png", "bmp"]
)

col_left, col_right = st.columns([1, 1.2], gap="large")

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    with col_left:
        st.markdown("#### 🖼️ Uploaded MRI")
        st.image(image, use_container_width=True)

    # Load model + predict
    try:
        predictor = load_predictor(model_type)
    except FileNotFoundError:
        st.error(
            f"No trained '{model_type}' model found in `models/`. "
            "Train a model first (see README) or pick another model."
        )
        st.stop()

    with st.spinner("Analyzing MRI ..."):
        if show_gradcam:
            result, overlay = predictor.predict_with_gradcam(image)
        else:
            result = predictor.predict(image)
            overlay = None

    with col_right:
        label = result["predicted_label"]
        st.markdown(
            f'<div class="pred-banner" style="background:{banner_color(label)}">'
            f"🩺 {label} — {result['confidence']:.1%} confidence</div>",
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown("#### 📊 Probability Distribution")
        for lbl, p in sorted(result["probabilities"].items(), key=lambda kv: -kv[1]):
            st.markdown(f"**{lbl}** — {p:.2%}")
            st.progress(min(max(p, 0.0), 1.0))
        st.info(f"🧾 {CLINICAL_NOTES.get(label, '')}")

    if overlay is not None:
        st.divider()
        st.markdown("#### 🔥 Grad-CAM Explainability")
        gc1, gc2 = st.columns(2)
        with gc1:
            st.image(image, caption="Original MRI", use_container_width=True)
        with gc2:
            st.image(overlay, caption="Grad-CAM Heatmap (model attention)", use_container_width=True)
        st.caption(
            "Warmer regions indicate areas most influential to the model's decision."
        )

    # Downloads
    st.divider()
    st.markdown("#### ⬇️ Reports & Downloads")
    d1, d2 = st.columns(2)
    report_txt = build_report(result, model_label)
    with d1:
        st.download_button(
            "📄 Download Prediction Report",
            data=report_txt,
            file_name=f"prediction_report_{datetime.now():%Y%m%d_%H%M%S}.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with d2:
        if overlay is not None:
            buf = io.BytesIO()
            Image.fromarray(overlay).save(buf, format="PNG")
            st.download_button(
                "🖼️ Download Grad-CAM Image",
                data=buf.getvalue(),
                file_name=f"gradcam_{datetime.now():%Y%m%d_%H%M%S}.png",
                mime="image/png",
                use_container_width=True,
            )
else:
    with col_left:
        st.info("👆 Upload an MRI image to begin analysis.")
    with col_right:
        st.markdown("#### How it works")
        st.markdown(
            "1. **Upload** a brain MRI scan.\n"
            "2. The selected **deep learning model** classifies it into one of "
            "four categories.\n"
            "3. **Grad-CAM** highlights the regions driving the prediction.\n"
            "4. **Download** a full report and the heatmap image."
        )
