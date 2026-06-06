"""
gradcam.py
==========
Grad-CAM explainability for CNN / ResNet50 / EfficientNetB0.

Produces class-discriminative heatmaps highlighting tumor regions and can
overlay them onto the original MRI. Used both for batch report generation
and live inference in the Streamlit app.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .utils import ensure_dir, get_logger, load_config, resolve_path

LOG = get_logger("gradcam")


def find_last_conv_layer(model) -> str:
    """Return the name of the last 4D (conv) layer in the model."""
    from tensorflow.keras.layers import Conv2D

    for layer in reversed(model.layers):
        # Conv2D directly, or any layer that outputs a 4D feature map
        if isinstance(layer, Conv2D):
            return layer.name
        try:
            if len(layer.output.shape) == 4:
                return layer.name
        except Exception:
            continue
    raise ValueError("No convolutional/4D layer found for Grad-CAM.")


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model,
    last_conv_layer_name: Optional[str] = None,
    pred_index: Optional[int] = None,
) -> Tuple[np.ndarray, int, float]:
    """
    Compute a Grad-CAM heatmap for a single preprocessed image batch.

    Parameters
    ----------
    img_array : (1, H, W, 3) preprocessed array.
    Returns (heatmap[0..1], predicted_index, confidence).
    """
    import tensorflow as tf

    if last_conv_layer_name is None:
        last_conv_layer_name = find_last_conv_layer(model)

    grad_model = tf.keras.models.Model(
        model.input,
        [model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        confidence = float(preds[0][pred_index])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_out[0]
    heatmap = conv_out @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(pred_index), confidence


def overlay_heatmap(
    img_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """Resize heatmap to image size and overlay using a jet colormap."""
    import matplotlib

    from PIL import Image

    h, w = img_rgb.shape[:2]
    heatmap_img = Image.fromarray(np.uint8(255 * heatmap)).resize((w, h), Image.BILINEAR)
    heatmap_resized = np.asarray(heatmap_img) / 255.0

    jet = matplotlib.colormaps["jet"]
    jet_colors = jet(np.arange(256))[:, :3]
    colored = jet_colors[np.uint8(255 * heatmap_resized)]
    colored = np.uint8(255 * colored)

    base = img_rgb.astype(np.float32)
    if base.max() <= 1.0:
        base = base * 255.0
    overlay = np.uint8(base * (1 - alpha) + colored * alpha)
    return overlay


def _preprocess_for_model(img_rgb: np.ndarray, model_type: str, size: int) -> np.ndarray:
    """Replicate preprocessing used at training time for a single image."""
    from PIL import Image

    img = Image.fromarray(img_rgb).resize((size, size))
    arr = np.asarray(img).astype("float32")
    if model_type == "resnet":
        from tensorflow.keras.applications.resnet50 import preprocess_input

        arr = preprocess_input(arr)
    elif model_type == "efficientnet":
        from tensorflow.keras.applications.efficientnet import preprocess_input

        arr = preprocess_input(arr)
    else:
        arr = arr / 255.0
    return np.expand_dims(arr, 0)


def gradcam_for_image(
    img_rgb: np.ndarray,
    model,
    model_type: str,
    size: int = 224,
):
    """End-to-end Grad-CAM: returns (overlay, heatmap, pred_index, confidence)."""
    batch = _preprocess_for_model(img_rgb, model_type, size)
    heatmap, idx, conf = make_gradcam_heatmap(batch, model)
    overlay = overlay_heatmap(img_rgb, heatmap)
    return overlay, heatmap, idx, conf


def generate_gradcam_examples(
    model_type: str = "efficientnet",
    config_path: Optional[str] = None,
    n_per_class: int = 2,
) -> Path:
    """Generate a grid of Grad-CAM overlays for the test set and save them."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from tensorflow.keras.models import load_model

    cfg = load_config(config_path)
    classes = cfg["data"]["classes"]
    size = cfg["data"]["image_size"]
    processed = resolve_path(cfg["paths"]["processed_data"])
    out_dir = ensure_dir(resolve_path(cfg["paths"]["gradcam"]))
    checkpoint = resolve_path(cfg["models"][model_type]["checkpoint"])

    model = load_model(checkpoint, compile=False)

    fig, axes = plt.subplots(len(classes), n_per_class * 2, figsize=(n_per_class * 4, len(classes) * 2.2))
    for r, cls in enumerate(classes):
        files = sorted((processed / "test" / cls).glob("*"))[:n_per_class]
        for i, f in enumerate(files):
            img_rgb = np.asarray(Image.open(f).convert("RGB").resize((size, size)))
            overlay, _, idx, conf = gradcam_for_image(img_rgb, model, model_type, size)
            ax_o = axes[r, i * 2]
            ax_h = axes[r, i * 2 + 1]
            ax_o.imshow(img_rgb)
            ax_o.set_title(f"{cls}", fontsize=9)
            ax_o.axis("off")
            ax_h.imshow(overlay)
            ax_h.set_title(f"pred:{classes[idx]} {conf:.0%}", fontsize=9)
            ax_h.axis("off")
    fig.suptitle(f"Grad-CAM Explanations - {model_type}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out = out_dir / f"gradcam_grid_{model_type}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    LOG.info("Grad-CAM grid saved to %s", out)
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Generate Grad-CAM examples")
    ap.add_argument("--model", default="efficientnet", choices=["cnn", "resnet", "efficientnet"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    generate_gradcam_examples(args.model, args.config)
