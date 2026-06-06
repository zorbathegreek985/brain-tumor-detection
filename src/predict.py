"""
predict.py
==========
Inference utilities used by the CLI and the Streamlit app.

* ``BrainTumorPredictor`` - loads a saved model once and predicts on
  PIL / numpy / file-path inputs, returning class probabilities plus an
  optional Grad-CAM overlay.

    python -m src.predict --model efficientnet --image path/to/scan.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .gradcam import gradcam_for_image
from .utils import get_logger, load_config, resolve_path

LOG = get_logger("predict")

CLASS_LABELS = {
    "glioma": "Glioma Tumor",
    "meningioma": "Meningioma Tumor",
    "pituitary": "Pituitary Tumor",
    "notumor": "No Tumor",
}


class BrainTumorPredictor:
    """Lightweight wrapper around a trained Keras model for inference."""

    def __init__(self, model_type: str = "efficientnet", config_path: Optional[str] = None):
        from tensorflow.keras.models import load_model

        self.cfg = load_config(config_path)
        self.model_type = model_type
        self.classes = self.cfg["data"]["classes"]
        self.size = self.cfg["data"]["image_size"]
        checkpoint = resolve_path(self.cfg["models"][model_type]["checkpoint"])
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {checkpoint}. Train the model first."
            )
        LOG.info("Loading %s from %s", model_type, checkpoint)
        self.model = load_model(checkpoint, compile=False)

    # -- helpers -----------------------------------------------------------
    def _load_rgb(self, image) -> np.ndarray:
        from PIL import Image

        if isinstance(image, (str, Path)):
            img = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image).convert("RGB")
        else:  # PIL Image
            img = image.convert("RGB")
        return np.asarray(img.resize((self.size, self.size)))

    def _preprocess(self, img_rgb: np.ndarray) -> np.ndarray:
        arr = img_rgb.astype("float32")
        if self.model_type == "resnet":
            from tensorflow.keras.applications.resnet50 import preprocess_input

            arr = preprocess_input(arr)
        elif self.model_type == "efficientnet":
            from tensorflow.keras.applications.efficientnet import preprocess_input

            arr = preprocess_input(arr)
        else:
            arr = arr / 255.0
        return np.expand_dims(arr, 0)

    # -- public API --------------------------------------------------------
    def predict(self, image) -> Dict:
        """Return predicted class, confidence, and full probability dict."""
        img_rgb = self._load_rgb(image)
        batch = self._preprocess(img_rgb)
        probs = self.model.predict(batch, verbose=0)[0]
        idx = int(np.argmax(probs))
        return {
            "predicted_class": self.classes[idx],
            "predicted_label": CLASS_LABELS.get(self.classes[idx], self.classes[idx]),
            "confidence": float(probs[idx]),
            "probabilities": {
                CLASS_LABELS.get(c, c): float(p) for c, p in zip(self.classes, probs)
            },
        }

    def predict_with_gradcam(self, image) -> Tuple[Dict, np.ndarray]:
        """Predict and also return a Grad-CAM overlay image (RGB uint8)."""
        img_rgb = self._load_rgb(image)
        result = self.predict(img_rgb)
        overlay, _, _, _ = gradcam_for_image(img_rgb, self.model, self.model_type, self.size)
        return result, overlay


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict brain tumor class for an image")
    ap.add_argument("--model", default="efficientnet", choices=["cnn", "resnet", "efficientnet"])
    ap.add_argument("--image", required=True)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    predictor = BrainTumorPredictor(args.model, args.config)
    result = predictor.predict(args.image)
    print(f"\nPrediction: {result['predicted_label']} ({result['confidence']:.2%})\n")
    for label, p in sorted(result["probabilities"].items(), key=lambda kv: -kv[1]):
        print(f"  {label:20s} {p:6.2%}")


if __name__ == "__main__":
    main()
