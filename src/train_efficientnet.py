"""
train_efficientnet.py
=====================
Two-phase EfficientNetB0 transfer learning:
  Phase 1 - freeze backbone, train classifier.
  Phase 2 - fine-tune selected top layers.

    python -m src.train_efficientnet --config configs/config.yaml
"""

from __future__ import annotations

import argparse

from .train_engine import train_model
from .utils import get_logger

LOG = get_logger("train_efficientnet")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train EfficientNetB0 (transfer learning)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    LOG.info("Training EfficientNetB0 (2-phase) ...")
    train_model("efficientnet", config_path=args.config, finetune=True)
    LOG.info("EfficientNetB0 training complete.")


if __name__ == "__main__":
    main()
