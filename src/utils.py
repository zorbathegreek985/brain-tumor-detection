"""
utils.py
========
Shared utilities: config loading, reproducibility, logging, plotting helpers,
and small filesystem conveniences used across the project.
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(path: str | os.PathLike | None = None) -> Dict[str, Any]:
    """Load the central YAML configuration as a nested dict."""
    if yaml is None:
        raise ImportError("PyYAML is required. Install with `pip install pyyaml`.")
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def resolve_path(relative: str) -> Path:
    """Resolve a config-relative path against the project root."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and TensorFlow for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def get_logger(name: str = "brain-tumor", level: int = logging.INFO) -> logging.Logger:
    """Return a configured, idempotent logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


# --------------------------------------------------------------------------- #
# Filesystem
# --------------------------------------------------------------------------- #
def ensure_dir(path: str | os.PathLike) -> Path:
    """Create a directory (and parents) if missing; return it as Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def count_images(directory: str | os.PathLike) -> Dict[str, int]:
    """Count images per class subfolder."""
    directory = Path(directory)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    counts: Dict[str, int] = {}
    if not directory.exists():
        return counts
    for cls_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
        counts[cls_dir.name] = sum(
            1 for f in cls_dir.iterdir() if f.suffix.lower() in exts
        )
    return counts


# --------------------------------------------------------------------------- #
# GPU helper
# --------------------------------------------------------------------------- #
def configure_gpu(logger: logging.Logger | None = None) -> None:
    """Enable GPU memory growth to avoid grabbing all VRAM at once."""
    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        if logger:
            logger.info("Detected %d GPU(s).", len(gpus))
    except Exception as exc:  # pragma: no cover
        if logger:
            logger.warning("GPU config skipped: %s", exc)
