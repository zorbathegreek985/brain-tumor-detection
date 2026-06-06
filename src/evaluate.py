"""
evaluate.py
===========
Evaluate trained models on the held-out test set and produce:

* Per-model metrics: accuracy, precision, recall, F1, ROC-AUC.
* Confusion matrices.
* One-vs-rest ROC curves.
* Multi-model comparison table (reports/metrics.csv) + bar chart.
* Per-model classification reports (txt).
* Best-model selection against config targets.

    python -m src.evaluate --models cnn resnet efficientnet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .preprocessing import build_generators
from .utils import ensure_dir, get_logger, load_config, resolve_path, set_seed

LOG = get_logger("evaluate")


def _predict(model, gen):
    """Return (y_true, y_prob) over the full generator."""
    gen.reset()
    y_prob = model.predict(gen, verbose=0)
    y_true = gen.classes[: len(y_prob)]
    return y_true, y_prob


def compute_metrics(y_true, y_prob, classes: List[str]) -> Dict:
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.preprocessing import label_binarize

    y_pred = np.argmax(y_prob, axis=1)
    n = len(classes)
    y_true_bin = label_binarize(y_true, classes=list(range(n)))

    try:
        roc_auc = roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr")
    except Exception:
        roc_auc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "report": classification_report(
            y_true, y_pred, target_names=classes, zero_division=0
        ),
    }


def plot_confusion_matrix(cm, classes, model_name, reports_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
        title=f"Confusion Matrix - {model_name}",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    thresh = cm.max() / 2.0 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    out = reports_dir / f"confusion_matrix_{model_name}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_roc_curves(y_true, y_prob, classes, model_name, reports_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, roc_curve
    from sklearn.preprocessing import label_binarize

    n = len(classes)
    y_true_bin = label_binarize(y_true, classes=list(range(n)))
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        ax.plot(fpr, tpr, lw=2, label=f"{cls} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title=f"ROC Curves (OvR) - {model_name}")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = reports_dir / f"roc_curve_{model_name}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_comparison(rows: List[Dict], reports_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    models = [r["model"] for r in rows]
    x = np.arange(len(metrics))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(11, 6))
    for i, r in enumerate(rows):
        vals = [r[m] for m in metrics]
        bars = ax.bar(x + i * width, vals, width, label=r["model"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels([m.upper() for m in metrics])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("score")
    ax.set_title("Model Comparison", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = reports_dir / "model_comparison.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out


def evaluate_models(
    model_types: List[str],
    config_path: Optional[str] = None,
) -> List[Dict]:
    from tensorflow.keras.models import load_model

    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])
    classes = cfg["data"]["classes"]
    reports = ensure_dir(resolve_path(cfg["paths"]["reports"]))

    rows: List[Dict] = []
    for mt in model_types:
        checkpoint = resolve_path(cfg["models"][mt]["checkpoint"])
        if not checkpoint.exists():
            LOG.warning("Checkpoint missing for %s (%s) - skipping.", mt, checkpoint)
            continue
        LOG.info("Evaluating %s ...", mt)
        model = load_model(checkpoint, compile=False)
        _, _, test_gen = build_generators(cfg, mt)
        y_true, y_prob = _predict(model, test_gen)
        m = compute_metrics(y_true, y_prob, classes)

        name = cfg["models"][mt]["name"]
        plot_confusion_matrix(m["confusion_matrix"], classes, name, reports)
        plot_roc_curves(y_true, y_prob, classes, name, reports)
        (reports / f"classification_report_{name}.txt").write_text(m["report"])

        rows.append({
            "model": name,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "roc_auc": m["roc_auc"],
        })
        LOG.info(
            "%s -> acc=%.4f prec=%.4f rec=%.4f f1=%.4f auc=%.4f",
            name, m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"],
        )

    if not rows:
        LOG.error("No models evaluated. Train models first.")
        return rows

    # Write comparison CSV
    import csv

    csv_path = reports / "metrics.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["model", "accuracy", "precision", "recall", "f1", "roc_auc"])
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    LOG.info("Comparison table written to %s", csv_path)

    plot_model_comparison(rows, reports)

    # Best model + target check
    best = max(rows, key=lambda r: r["f1"])
    targets = cfg["evaluation"]["targets"]
    best["meets_targets"] = (
        best["accuracy"] >= targets["accuracy"]
        and best["f1"] >= targets["f1"]
        and best["roc_auc"] >= targets["roc_auc"]
    )
    (reports / "best_model.json").write_text(json.dumps(best, indent=2))
    LOG.info("BEST MODEL: %s (F1=%.4f, meets_targets=%s)",
             best["model"], best["f1"], best["meets_targets"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate & compare models")
    ap.add_argument("--models", nargs="+", default=["cnn", "resnet", "efficientnet"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    evaluate_models(args.models, args.config)


if __name__ == "__main__":
    main()
