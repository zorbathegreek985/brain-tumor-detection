"""
test_pipeline.py
================
Smoke tests covering config, model construction, data utilities, Grad-CAM,
and the metrics computation. These run fast (tiny tensors / small models)
and do NOT require the real dataset.

    pytest -q
"""

from __future__ import annotations

import numpy as np
import pytest

from src import models
from src.evaluate import compute_metrics
from src.utils import load_config


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def test_config_loads_and_has_four_classes():
    cfg = load_config()
    assert cfg["data"]["image_size"] == 224
    assert len(cfg["data"]["classes"]) == 4
    # splits sum to 1.0
    s = cfg["data"]["train_split"] + cfg["data"]["val_split"] + cfg["data"]["test_split"]
    assert abs(s - 1.0) < 1e-6


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mtype", ["cnn", "resnet", "efficientnet"])
def test_model_builds_with_correct_output(mtype):
    # small input to keep memory low; transfer models still need 32+ spatial dims
    size = 64
    model = models.build_model(
        mtype, input_shape=(size, size, 3), num_classes=4, dropout=0.3
    )
    assert model.output_shape[-1] == 4
    # forward pass works
    out = model.predict(np.zeros((1, size, size, 3), dtype="float32"), verbose=0)
    assert out.shape == (1, 4)
    # softmax sums to 1
    assert abs(out.sum() - 1.0) < 1e-4


def test_unfreeze_top_layers_marks_layers_trainable():
    model = models.build_resnet50(input_shape=(64, 64, 3), num_classes=4)
    n = models.unfreeze_top_layers(model, unfreeze_from=150)
    assert n > 0


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_compute_metrics_perfect_predictions():
    classes = ["glioma", "meningioma", "pituitary", "notumor"]
    y_true = np.array([0, 1, 2, 3])
    y_prob = np.eye(4)  # perfect, confident predictions
    m = compute_metrics(y_true, y_prob, classes)
    assert m["accuracy"] == 1.0
    assert m["f1"] == 1.0
    assert m["roc_auc"] == 1.0
    assert np.array(m["confusion_matrix"]).trace() == 4


# --------------------------------------------------------------------------- #
# Grad-CAM
# --------------------------------------------------------------------------- #
def test_gradcam_heatmap_shape_and_range():
    from src.gradcam import find_last_conv_layer, make_gradcam_heatmap

    model = models.build_custom_cnn(input_shape=(64, 64, 3), num_classes=4)
    last = find_last_conv_layer(model)
    assert isinstance(last, str)
    img = np.random.rand(1, 64, 64, 3).astype("float32")
    heatmap, idx, conf = make_gradcam_heatmap(img, model, last)
    assert heatmap.ndim == 2
    assert 0.0 <= heatmap.max() <= 1.0 + 1e-6
    assert 0 <= idx < 4
    assert 0.0 <= conf <= 1.0
