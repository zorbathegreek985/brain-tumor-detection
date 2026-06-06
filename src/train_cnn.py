"""
train_cnn.py
============
Train the from-scratch Custom CNN.

    python -m src.train_cnn --config configs/config.yaml
"""

from __future__ import annotations

import argparse

from .train_engine import train_model
from .utils import get_logger

LOG = get_logger("train_cnn")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Custom CNN from scratch")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    LOG.info("Training Custom CNN ...")
    train_model("cnn", config_path=args.config, finetune=False)
    LOG.info("Custom CNN training complete.")


if __name__ == "__main__":
    main()
