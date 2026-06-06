"""
train_engine.py
===============
Shared two-phase training engine used by the per-model training scripts.

Phase 1: frozen backbone, train classification head.
Phase 2: unfreeze top layers, fine-tune at a low learning rate.

Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger.
Also produces the four training curves (loss/acc, train/val) and persists
the merged training history as JSON.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

from .models import build_model, unfreeze_top_layers
from .preprocessing import build_generators, compute_class_weights
from .utils import (
    configure_gpu,
    ensure_dir,
    get_logger,
    load_config,
    resolve_path,
    set_seed,
)

LOG = get_logger("train_engine")


def _optimizer(name: str, lr: float):
    from tensorflow.keras import optimizers

    name = name.lower()
    if name == "adam":
        return optimizers.Adam(learning_rate=lr)
    if name == "sgd":
        return optimizers.SGD(learning_rate=lr, momentum=0.9, nesterov=True)
    if name == "rmsprop":
        return optimizers.RMSprop(learning_rate=lr)
    if name == "adamw":
        return optimizers.AdamW(learning_rate=lr)
    return optimizers.Adam(learning_rate=lr)


def _callbacks(cfg: dict, checkpoint: Path, log_name: str):
    from tensorflow.keras.callbacks import (
        CSVLogger,
        EarlyStopping,
        ModelCheckpoint,
        ReduceLROnPlateau,
    )

    t = cfg["training"]
    logs = ensure_dir(resolve_path(cfg["paths"]["logs"]))
    return [
        EarlyStopping(
            monitor="val_loss",
            patience=t["early_stopping_patience"],
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=t["reduce_lr_factor"],
            patience=t["reduce_lr_patience"],
            min_lr=t["min_lr"],
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(checkpoint),
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
        CSVLogger(str(logs / f"{log_name}.csv"), append=True),
    ]


def _compile(model, cfg: dict, lr: float):
    from tensorflow.keras.losses import CategoricalCrossentropy
    from tensorflow.keras.metrics import AUC, Precision, Recall

    loss = CategoricalCrossentropy(label_smoothing=cfg["training"]["label_smoothing"])
    model.compile(
        optimizer=_optimizer(cfg["training"]["optimizer"], lr),
        loss=loss,
        metrics=["accuracy", AUC(name="auc", multi_label=True), Precision(name="precision"), Recall(name="recall")],
    )


def _merge_history(h1, h2) -> Dict[str, list]:
    merged: Dict[str, list] = {}
    for h in (h1, h2):
        if h is None:
            continue
        for k, v in h.history.items():
            merged.setdefault(k, []).extend(v)
    return merged


def plot_curves(history: Dict[str, list], model_name: str, reports_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Loss
    axes[0].plot(history.get("loss", []), label="train loss", lw=2)
    axes[0].plot(history.get("val_loss", []), label="val loss", lw=2)
    axes[0].set_title(f"{model_name} - Loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    # Accuracy
    axes[1].plot(history.get("accuracy", []), label="train acc", lw=2)
    axes[1].plot(history.get("val_accuracy", []), label="val acc", lw=2)
    axes[1].set_title(f"{model_name} - Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.suptitle(f"Training Curves - {model_name}", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out = reports_dir / f"training_curves_{model_name}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    LOG.info("Training curves saved to %s", out)
    return out


def train_model(
    model_type: str,
    config_path: Optional[str] = None,
    finetune: bool = True,
) -> Dict[str, list]:
    """
    Full two-phase training for the requested model.

    Returns the merged training history dict.
    """
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])
    configure_gpu(LOG)

    mcfg = cfg["models"][model_type]
    img = cfg["data"]["image_size"]
    ch = cfg["data"]["channels"]
    n_classes = len(cfg["data"]["classes"])
    dropout = cfg["training"]["dropout_rate"]
    reports = ensure_dir(resolve_path(cfg["paths"]["reports"]))
    ensure_dir(resolve_path(cfg["paths"]["models"]))
    checkpoint = resolve_path(mcfg["checkpoint"])

    LOG.info("=== Building %s ===", mcfg["name"])
    model = build_model(
        model_type,
        input_shape=(img, img, ch),
        num_classes=n_classes,
        dropout=dropout,
    )
    model.summary(print_fn=LOG.info)

    train_gen, val_gen, _ = build_generators(cfg, model_type)
    class_weight = compute_class_weights(cfg) if cfg["training"]["class_weight"] else None

    # ---- Phase 1: train head (frozen backbone) ----------------------------
    LOG.info("=== Phase 1: training head (lr=%s) ===", cfg["training"]["learning_rate_head"])
    _compile(model, cfg, cfg["training"]["learning_rate_head"])
    h1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=cfg["training"]["epochs_head"],
        class_weight=class_weight,
        callbacks=_callbacks(cfg, checkpoint, f"{mcfg['name']}_phase1"),
        verbose=2,
    )

    # ---- Phase 2: fine-tune (transfer-learning models only) ---------------
    h2 = None
    if finetune and model_type in ("resnet", "efficientnet"):
        unfreeze_from = mcfg.get("unfreeze_from", 100)
        n_tr = unfreeze_top_layers(model, unfreeze_from)
        LOG.info(
            "=== Phase 2: fine-tuning from layer %d (%d trainable) lr=%s ===",
            unfreeze_from, n_tr, cfg["training"]["learning_rate_finetune"],
        )
        _compile(model, cfg, cfg["training"]["learning_rate_finetune"])
        h2 = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=cfg["training"]["epochs_finetune"],
            class_weight=class_weight,
            callbacks=_callbacks(cfg, checkpoint, f"{mcfg['name']}_phase2"),
            verbose=2,
        )

    # Persist final model (ModelCheckpoint already saved best by val_accuracy)
    model.save(checkpoint)
    LOG.info("Saved model to %s", checkpoint)

    history = _merge_history(h1, h2)
    (reports / f"history_{mcfg['name']}.json").write_text(json.dumps(history, indent=2))
    plot_curves(history, mcfg["name"], reports)
    return history
