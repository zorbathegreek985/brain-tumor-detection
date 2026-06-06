"""
models.py
=========
Model factory for the three architectures:

* ``build_custom_cnn``    - CNN trained from scratch
* ``build_resnet50``      - ResNet50 transfer learning
* ``build_efficientnetb0``- EfficientNetB0 transfer learning

Each builder returns an uncompiled ``tf.keras.Model``; compilation /
fine-tuning toggles live in ``train_engine.py``.
"""

from __future__ import annotations

from typing import Tuple


def _classification_head(x, num_classes: int, dropout: float):
    from tensorflow.keras import layers

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization(name="head_bn")(x)
    x = layers.Dense(256, activation="relu", name="head_dense_1")(x)
    x = layers.Dropout(dropout, name="head_drop_1")(x)
    x = layers.Dense(128, activation="relu", name="head_dense_2")(x)
    x = layers.Dropout(dropout / 2, name="head_drop_2")(x)
    return layers.Dense(num_classes, activation="softmax", name="predictions")(x)


# --------------------------------------------------------------------------- #
# Model 1: Custom CNN
# --------------------------------------------------------------------------- #
def build_custom_cnn(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 4,
    dropout: float = 0.4,
):
    """A from-scratch CNN: 4 conv blocks -> dense head -> softmax."""
    from tensorflow.keras import Input, Model, layers

    inp = Input(shape=input_shape, name="input")
    x = inp

    filters = [32, 64, 128, 256]
    for i, f in enumerate(filters, start=1):
        x = layers.Conv2D(f, 3, padding="same", activation="relu", name=f"conv{i}a")(x)
        x = layers.BatchNormalization(name=f"bn{i}a")(x)
        x = layers.Conv2D(f, 3, padding="same", activation="relu", name=f"conv{i}b")(x)
        x = layers.BatchNormalization(name=f"bn{i}b")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
        x = layers.Dropout(0.2, name=f"drop{i}")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(512, activation="relu", name="dense_1")(x)
    x = layers.BatchNormalization(name="dense_bn")(x)
    x = layers.Dropout(dropout, name="dense_drop")(x)
    out = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return Model(inp, out, name="custom_cnn")


# --------------------------------------------------------------------------- #
# Model 2: ResNet50 transfer learning
# --------------------------------------------------------------------------- #
def build_resnet50(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 4,
    dropout: float = 0.4,
):
    from tensorflow.keras import Model
    from tensorflow.keras.applications import ResNet50

    base = ResNet50(include_top=False, weights="imagenet", input_shape=input_shape)
    base.trainable = False  # Phase 1: freeze
    out = _classification_head(base.output, num_classes, dropout)
    model = Model(base.input, out, name="resnet50_transfer")
    model.base_model_name = "resnet50"  # type: ignore[attr-defined]
    return model


# --------------------------------------------------------------------------- #
# Model 3: EfficientNetB0 transfer learning
# --------------------------------------------------------------------------- #
def build_efficientnetb0(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 4,
    dropout: float = 0.4,
):
    from tensorflow.keras import Model
    from tensorflow.keras.applications import EfficientNetB0

    base = EfficientNetB0(include_top=False, weights="imagenet", input_shape=input_shape)
    base.trainable = False  # Phase 1: freeze
    out = _classification_head(base.output, num_classes, dropout)
    model = Model(base.input, out, name="efficientnetb0_transfer")
    model.base_model_name = "efficientnetb0"  # type: ignore[attr-defined]
    return model


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
BUILDERS = {
    "cnn": build_custom_cnn,
    "resnet": build_resnet50,
    "efficientnet": build_efficientnetb0,
}


def build_model(model_type: str, **kwargs):
    if model_type not in BUILDERS:
        raise ValueError(f"Unknown model_type '{model_type}'. Choose from {list(BUILDERS)}")
    return BUILDERS[model_type](**kwargs)


def unfreeze_top_layers(model, unfreeze_from: int) -> int:
    """
    Unfreeze layers from index ``unfreeze_from`` onward for fine-tuning,
    keeping BatchNorm layers frozen for stability. Returns # trainable layers.
    """
    from tensorflow.keras.layers import BatchNormalization

    n_trainable = 0
    for i, layer in enumerate(model.layers):
        if i >= unfreeze_from and not isinstance(layer, BatchNormalization):
            layer.trainable = True
            n_trainable += 1
        else:
            layer.trainable = False
    return n_trainable
