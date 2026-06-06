"""
run_pipeline.py
===============
One-command end-to-end pipeline:

    python run_pipeline.py --download --eda --train all --evaluate --gradcam

Steps (each toggleable):
  1. Download dataset from Kaggle.
  2. Build stratified train/val/test splits.
  3. Generate EDA artifacts.
  4. Train selected models (cnn / resnet / efficientnet / all).
  5. Evaluate + build comparison table.
  6. Generate Grad-CAM examples for the best model.
"""

from __future__ import annotations

import argparse

from src.utils import get_logger, load_config

LOG = get_logger("pipeline")


def main() -> None:
    ap = argparse.ArgumentParser(description="Brain Tumor Detection - full pipeline")
    ap.add_argument("--config", default=None)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--splits", action="store_true", help="Build stratified splits")
    ap.add_argument("--eda", action="store_true")
    ap.add_argument("--train", default=None, choices=["cnn", "resnet", "efficientnet", "all"])
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--gradcam", action="store_true")
    args = ap.parse_args()

    if args.download:
        from src.data_loader import download_dataset
        from src.utils import resolve_path

        cfg = load_config(args.config)
        download_dataset(resolve_path(cfg["paths"]["raw_data"]))

    if args.download or args.splits:
        from src.data_loader import build_splits

        build_splits(args.config)

    if args.eda:
        from src.preprocessing import run_eda

        run_eda(args.config)

    if args.train:
        from src.train_engine import train_model

        models = ["cnn", "resnet", "efficientnet"] if args.train == "all" else [args.train]
        for mt in models:
            LOG.info("===== Training %s =====", mt)
            train_model(mt, config_path=args.config, finetune=(mt != "cnn"))

    if args.evaluate:
        from src.evaluate import evaluate_models

        evaluate_models(["cnn", "resnet", "efficientnet"], args.config)

    if args.gradcam:
        import json

        from src.gradcam import generate_gradcam_examples
        from src.utils import resolve_path

        cfg = load_config(args.config)
        best_file = resolve_path(cfg["paths"]["reports"]) / "best_model.json"
        best_type = "efficientnet"
        if best_file.exists():
            best_name = json.loads(best_file.read_text())["model"]
            name_to_type = {
                cfg["models"][k]["name"]: k for k in ("cnn", "resnet", "efficientnet")
            }
            best_type = name_to_type.get(best_name, "efficientnet")
        generate_gradcam_examples(best_type, args.config)

    LOG.info("Pipeline finished.")


if __name__ == "__main__":
    main()
