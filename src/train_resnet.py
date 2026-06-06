"""
train_resnet.py
===============
Two-phase ResNet50 transfer learning:
  Phase 1 - freeze backbone, train head.
  Phase 2 - unfreeze top conv block, fine-tune.

    python -m src.train_resnet --config configs/config.yaml
"""

from __future__ import annotations

import argparse

from .train_engine import train_model
from .utils import get_logger

LOG = get_logger("train_resnet")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train ResNet50 (transfer learning)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    LOG.info("Training ResNet50 (2-phase) ...")
    train_model("resnet", config_path=args.config, finetune=True)
    LOG.info("ResNet50 training complete.")


if __name__ == "__main__":
    main()
