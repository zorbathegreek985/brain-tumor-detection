"""
preprocessing.py
================
Data generators, augmentation pipeline, class-weight computation, and
EDA/visualization helpers (sample grids, augmentation grids, class
distribution charts, dataset statistics report).

Functions return Keras ``DirectoryIterator`` objects so they plug directly
into ``model.fit``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from .utils import (
    count_images,
    ensure_dir,
    get_logger,
    load_config,
    resolve_path,
    set_seed,
)

LOG = get_logger("preprocessing")


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #
def build_generators(cfg: dict, model_type: str = "cnn"):
    """
    Build train / val / test data generators.

    For transfer-learning models (resnet/efficientnet) the appropriate Keras
    ``preprocess_input`` is applied; for the custom CNN simple 1/255 rescaling
    is used.
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    img_size = cfg["data"]["image_size"]
    batch = cfg["training"]["batch_size"]
    aug = cfg["preprocessing"]["augmentation"]
    processed = resolve_path(cfg["paths"]["processed_data"])
    classes = cfg["data"]["classes"]

    # Pick the correct normalization for each backbone
    preprocess_kwargs = {}
    if model_type == "resnet":
        from tensorflow.keras.applications.resnet50 import preprocess_input

        preprocess_kwargs = {"preprocessing_function": preprocess_input}
    elif model_type == "efficientnet":
        # EfficientNet's preprocess_input expects raw 0-255 pixels.
        from tensorflow.keras.applications.efficientnet import preprocess_input

        preprocess_kwargs = {"preprocessing_function": preprocess_input}
    else:
        preprocess_kwargs = {"rescale": cfg["preprocessing"]["rescale"]}

    train_gen = ImageDataGenerator(
        rotation_range=aug["rotation_range"],
        width_shift_range=aug["width_shift_range"],
        height_shift_range=aug["height_shift_range"],
        zoom_range=aug["zoom_range"],
        horizontal_flip=aug["horizontal_flip"],
        brightness_range=tuple(aug["brightness_range"]),
        fill_mode=aug["fill_mode"],
        **preprocess_kwargs,
    )
    eval_gen = ImageDataGenerator(**preprocess_kwargs)

    common = dict(
        target_size=(img_size, img_size),
        batch_size=batch,
        class_mode="categorical",
        classes=classes,
        color_mode="rgb",
    )

    train = train_gen.flow_from_directory(
        processed / "train", shuffle=True, seed=cfg["project"]["seed"], **common
    )
    val = eval_gen.flow_from_directory(processed / "val", shuffle=False, **common)
    test = eval_gen.flow_from_directory(processed / "test", shuffle=False, **common)
    return train, val, test


# --------------------------------------------------------------------------- #
# Class weights (imbalance handling)
# --------------------------------------------------------------------------- #
def compute_class_weights(cfg: dict) -> Dict[int, float]:
    """Inverse-frequency class weights keyed by class index."""
    from sklearn.utils.class_weight import compute_class_weight

    processed = resolve_path(cfg["paths"]["processed_data"])
    classes = cfg["data"]["classes"]
    counts = count_images(processed / "train")
    y = []
    for idx, cls in enumerate(classes):
        y.extend([idx] * counts.get(cls, 0))
    y = np.array(y)
    if len(y) == 0:
        return {i: 1.0 for i in range(len(classes))}
    weights = compute_class_weight(
        class_weight="balanced", classes=np.arange(len(classes)), y=y
    )
    cw = {i: float(w) for i, w in enumerate(weights)}
    LOG.info("Class weights: %s", cw)
    return cw


# --------------------------------------------------------------------------- #
# EDA / visualization
# --------------------------------------------------------------------------- #
def dataset_statistics(cfg: dict) -> dict:
    """Compute and persist dataset statistics to reports/dataset_stats.json."""
    processed = resolve_path(cfg["paths"]["processed_data"])
    reports = ensure_dir(resolve_path(cfg["paths"]["reports"]))
    stats = {}
    grand_total = 0
    for split in ("train", "val", "test"):
        counts = count_images(processed / split)
        stats[split] = counts
        grand_total += sum(counts.values())
    stats["total"] = grand_total
    out = reports / "dataset_stats.json"
    out.write_text(json.dumps(stats, indent=2))
    LOG.info("Dataset statistics written to %s", out)
    return stats


def plot_class_distribution(cfg: dict) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    processed = resolve_path(cfg["paths"]["processed_data"])
    reports = ensure_dir(resolve_path(cfg["paths"]["reports"]))
    classes = cfg["data"]["classes"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, split in zip(axes, ("train", "val", "test")):
        counts = count_images(processed / split)
        vals = [counts.get(c, 0) for c in classes]
        bars = ax.bar(classes, vals, color=["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"])
        ax.set_title(f"{split.capitalize()} distribution")
        ax.set_ylabel("images")
        ax.tick_params(axis="x", rotation=30)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom")
    fig.suptitle("Class Distribution Across Splits", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out = reports / "class_distribution.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    LOG.info("Class distribution chart saved to %s", out)
    return out


def plot_sample_images(cfg: dict, n_per_class: int = 4) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tensorflow.keras.preprocessing.image import load_img

    processed = resolve_path(cfg["paths"]["processed_data"])
    reports = ensure_dir(resolve_path(cfg["paths"]["reports"]))
    classes = cfg["data"]["classes"]
    size = cfg["data"]["image_size"]

    fig, axes = plt.subplots(len(classes), n_per_class, figsize=(n_per_class * 2.5, len(classes) * 2.5))
    for r, cls in enumerate(classes):
        cls_dir = processed / "train" / cls
        files = sorted(cls_dir.glob("*"))[:n_per_class] if cls_dir.exists() else []
        for c in range(n_per_class):
            ax = axes[r, c] if len(classes) > 1 else axes[c]
            if c < len(files):
                ax.imshow(load_img(files[c], target_size=(size, size)), cmap="gray")
            if c == 0:
                ax.set_ylabel(cls, fontsize=11, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Sample MRI Images per Class", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out = reports / "sample_images.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    LOG.info("Sample images saved to %s", out)
    return out


def plot_augmented_images(cfg: dict, n: int = 8) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img

    processed = resolve_path(cfg["paths"]["processed_data"])
    reports = ensure_dir(resolve_path(cfg["paths"]["reports"]))
    classes = cfg["data"]["classes"]
    size = cfg["data"]["image_size"]
    aug = cfg["preprocessing"]["augmentation"]

    # find one sample image
    sample = None
    for cls in classes:
        files = sorted((processed / "train" / cls).glob("*"))
        if files:
            sample = files[0]
            break
    if sample is None:
        raise RuntimeError("No images found to augment.")

    img = img_to_array(load_img(sample, target_size=(size, size)))
    img = np.expand_dims(img, 0)
    gen = ImageDataGenerator(
        rotation_range=aug["rotation_range"],
        width_shift_range=aug["width_shift_range"],
        height_shift_range=aug["height_shift_range"],
        zoom_range=aug["zoom_range"],
        horizontal_flip=aug["horizontal_flip"],
        brightness_range=tuple(aug["brightness_range"]),
        fill_mode=aug["fill_mode"],
    )
    it = gen.flow(img, batch_size=1, seed=cfg["project"]["seed"])
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    for i, ax in enumerate(axes.flat):
        if i < n:
            batch = next(it)[0].astype("uint8")
            ax.imshow(batch)
        ax.axis("off")
    fig.suptitle("Augmentation Examples (single MRI)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out = reports / "augmented_images.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    LOG.info("Augmented images saved to %s", out)
    return out


def run_eda(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])
    dataset_statistics(cfg)
    plot_class_distribution(cfg)
    plot_sample_images(cfg)
    plot_augmented_images(cfg)
    LOG.info("EDA artifacts generated under reports/.")


def main() -> None:
    ap = argparse.ArgumentParser(description="EDA & preprocessing visualizations")
    ap.add_argument("--config", default=None)
    ap.add_argument("--eda", action="store_true", help="Generate EDA artifacts")
    args = ap.parse_args()
    if args.eda:
        run_eda(args.config)
    else:
        run_eda(args.config)


if __name__ == "__main__":
    main()
