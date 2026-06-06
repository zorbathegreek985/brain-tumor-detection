"""
hyperparameter_search.py
========================
Lightweight grid-search over key hyperparameters and produces a comparison
table (reports/hyperparameter_results.csv) + heat-style bar chart.

Search space (configurable via CLI):
  * learning_rate
  * batch_size
  * dropout_rate
  * optimizer
  * number of frozen layers (unfreeze_from)

Each trial runs a short training budget (few epochs) for speed; the goal is
to demonstrate methodology and surface relative rankings, not full convergence.

    python -m src.hyperparameter_search --model efficientnet --epochs 4
"""

from __future__ import annotations

import argparse
import csv
import itertools
from pathlib import Path
from typing import Dict, List, Optional

from .models import build_model, unfreeze_top_layers
from .preprocessing import build_generators
from .utils import ensure_dir, get_logger, load_config, resolve_path, set_seed

LOG = get_logger("hpo")


DEFAULT_SPACE = {
    "learning_rate": [1e-3, 1e-4],
    "batch_size": [16, 32],
    "dropout_rate": [0.3, 0.5],
    "optimizer": ["adam", "rmsprop"],
    "unfreeze_from": [200, 230],
}


def _build_optimizer(name: str, lr: float):
    from tensorflow.keras import optimizers

    return {
        "adam": optimizers.Adam,
        "rmsprop": optimizers.RMSprop,
        "sgd": optimizers.SGD,
    }.get(name, optimizers.Adam)(learning_rate=lr)


def run_search(
    model_type: str,
    epochs: int = 4,
    max_trials: int = 8,
    config_path: Optional[str] = None,
    space: Optional[Dict[str, List]] = None,
) -> List[Dict]:
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])
    space = space or DEFAULT_SPACE
    img = cfg["data"]["image_size"]
    ch = cfg["data"]["channels"]
    n_classes = len(cfg["data"]["classes"])
    reports = ensure_dir(resolve_path(cfg["paths"]["reports"]))

    keys = list(space.keys())
    combos = list(itertools.product(*[space[k] for k in keys]))
    # Sample a manageable subset for speed
    if len(combos) > max_trials:
        step = max(1, len(combos) // max_trials)
        combos = combos[::step][:max_trials]

    results: List[Dict] = []
    for trial, values in enumerate(combos, start=1):
        params = dict(zip(keys, values))
        LOG.info("Trial %d/%d: %s", trial, len(combos), params)

        # batch size needs a generator rebuild
        cfg["training"]["batch_size"] = params["batch_size"]
        train_gen, val_gen, _ = build_generators(cfg, model_type)

        model = build_model(
            model_type,
            input_shape=(img, img, ch),
            num_classes=n_classes,
            dropout=params["dropout_rate"],
        )
        if model_type in ("resnet", "efficientnet"):
            unfreeze_top_layers(model, params["unfreeze_from"])

        model.compile(
            optimizer=_build_optimizer(params["optimizer"], params["learning_rate"]),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        hist = model.fit(
            train_gen, validation_data=val_gen, epochs=epochs, verbose=2
        )
        val_acc = max(hist.history.get("val_accuracy", [0.0]))
        val_loss = min(hist.history.get("val_loss", [9.99]))
        row = {**params, "val_accuracy": round(float(val_acc), 4),
               "val_loss": round(float(val_loss), 4)}
        results.append(row)
        del model

    results.sort(key=lambda r: r["val_accuracy"], reverse=True)

    out = reports / "hyperparameter_results.csv"
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    LOG.info("HPO results written to %s", out)
    LOG.info("Best config: %s", results[0])
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Hyperparameter search")
    ap.add_argument("--model", default="efficientnet", choices=["cnn", "resnet", "efficientnet"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--max-trials", type=int, default=8)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    run_search(args.model, args.epochs, args.max_trials, args.config)


if __name__ == "__main__":
    main()
