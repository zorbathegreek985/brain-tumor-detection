"""
data_loader.py
==============
Automatic dataset acquisition + stratified train/val/test splitting.

Supported dataset layouts (auto-detected under ``data/raw``):

1. Kaggle "Brain Tumor MRI Dataset" (masoudnickparvar):
       Training/{glioma,meningioma,pituitary,notumor}
       Testing/{glioma,meningioma,pituitary,notumor}
2. Flat layout:
       <root>/{glioma,meningioma,pituitary,notumor}

The module copies images into a clean, stratified structure:
       data/processed/{train,val,test}/{class}/...

Usage
-----
    python -m src.data_loader --download         # try kaggle/kagglehub
    python -m src.data_loader --build-splits     # stratified split only
"""

from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .utils import (
    count_images,
    ensure_dir,
    get_logger,
    load_config,
    resolve_path,
    set_seed,
)

LOG = get_logger("data_loader")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Map common alternate folder names -> canonical class names
CLASS_ALIASES = {
    "glioma": "glioma",
    "glioma_tumor": "glioma",
    "meningioma": "meningioma",
    "meningioma_tumor": "meningioma",
    "pituitary": "pituitary",
    "pituitary_tumor": "pituitary",
    "notumor": "notumor",
    "no_tumor": "notumor",
    "no tumor": "notumor",
}


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def download_dataset(raw_dir: Path) -> bool:
    """
    Attempt to download the Kaggle Brain Tumor MRI dataset.

    Tries ``kagglehub`` first (no manual credentials path needed when the
    Kaggle token is configured), then falls back to the Kaggle CLI/API.
    Returns True on success.
    """
    ensure_dir(raw_dir)

    # --- Attempt 1: kagglehub ------------------------------------------------
    try:
        import kagglehub

        LOG.info("Downloading via kagglehub ...")
        path = kagglehub.dataset_download(
            "masoudnickparvar/brain-tumor-mri-dataset"
        )
        LOG.info("kagglehub cached dataset at: %s", path)
        # Copy the resolved cache into our raw_dir for a stable location
        for item in Path(path).iterdir():
            dest = raw_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)
        return True
    except Exception as exc:  # pragma: no cover
        LOG.warning("kagglehub failed: %s", exc)

    # --- Attempt 2: Kaggle API ----------------------------------------------
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi

        LOG.info("Downloading via Kaggle API ...")
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(
            "masoudnickparvar/brain-tumor-mri-dataset",
            path=str(raw_dir),
            unzip=True,
        )
        return True
    except Exception as exc:  # pragma: no cover
        LOG.warning("Kaggle API failed: %s", exc)

    LOG.error(
        "Automatic download failed. Manually place the dataset under '%s'. "
        "See README 'Dataset' section for instructions.",
        raw_dir,
    )
    return False


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def _canonical(name: str) -> str | None:
    return CLASS_ALIASES.get(name.strip().lower().replace("-", "_"))


def discover_images(raw_dir: Path, classes: List[str]) -> Dict[str, List[Path]]:
    """
    Walk the raw directory and gather all image paths per canonical class,
    merging Training/ and Testing/ subsets if present.
    """
    per_class: Dict[str, List[Path]] = defaultdict(list)
    if not raw_dir.exists():
        LOG.error("Raw directory does not exist: %s", raw_dir)
        return per_class

    for path in raw_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMG_EXTS:
            # The class is the immediate parent folder name
            canon = _canonical(path.parent.name)
            if canon in classes:
                per_class[canon].append(path)

    for cls in classes:
        LOG.info("Found %d images for class '%s'", len(per_class.get(cls, [])), cls)
    return per_class


# --------------------------------------------------------------------------- #
# Stratified split
# --------------------------------------------------------------------------- #
def stratified_split(
    per_class: Dict[str, List[Path]],
    ratios: Tuple[float, float, float],
    seed: int,
) -> Dict[str, Dict[str, List[Path]]]:
    """Split each class independently to preserve class proportions."""
    train_r, val_r, _ = ratios
    rng = np.random.default_rng(seed)
    splits: Dict[str, Dict[str, List[Path]]] = {
        "train": defaultdict(list),
        "val": defaultdict(list),
        "test": defaultdict(list),
    }
    for cls, files in per_class.items():
        files = list(files)
        rng.shuffle(files)
        n = len(files)
        n_train = int(n * train_r)
        n_val = int(n * val_r)
        splits["train"][cls] = files[:n_train]
        splits["val"][cls] = files[n_train : n_train + n_val]
        splits["test"][cls] = files[n_train + n_val :]
    return splits


def materialize_splits(
    splits: Dict[str, Dict[str, List[Path]]],
    processed_dir: Path,
    copy: bool = True,
) -> None:
    """Copy (or symlink) files into processed/{split}/{class}/ structure."""
    if processed_dir.exists():
        LOG.info("Clearing existing processed dir: %s", processed_dir)
        shutil.rmtree(processed_dir)

    for split, classes in splits.items():
        for cls, files in classes.items():
            out_dir = ensure_dir(processed_dir / split / cls)
            for i, src in enumerate(files):
                dest = out_dir / f"{cls}_{split}_{i:05d}{src.suffix.lower()}"
                if copy:
                    shutil.copy2(src, dest)
                else:  # pragma: no cover
                    dest.symlink_to(src.resolve())
    LOG.info("Materialized stratified splits at: %s", processed_dir)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def build_splits(config_path: str | None = None) -> Path:
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])
    raw_dir = resolve_path(cfg["paths"]["raw_data"])
    processed_dir = resolve_path(cfg["paths"]["processed_data"])
    classes = cfg["data"]["classes"]
    ratios = (
        cfg["data"]["train_split"],
        cfg["data"]["val_split"],
        cfg["data"]["test_split"],
    )

    per_class = discover_images(raw_dir, classes)
    total = sum(len(v) for v in per_class.values())
    if total == 0:
        raise RuntimeError(
            f"No images discovered under {raw_dir}. Run with --download or "
            "place the dataset manually (see README)."
        )

    splits = stratified_split(per_class, ratios, cfg["project"]["seed"])
    materialize_splits(splits, processed_dir)

    for split in ("train", "val", "test"):
        counts = count_images(processed_dir / split)
        LOG.info("%s split: %s (total=%d)", split, counts, sum(counts.values()))
    return processed_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Dataset download & stratified split")
    ap.add_argument("--config", default=None)
    ap.add_argument("--download", action="store_true", help="Download from Kaggle")
    ap.add_argument("--build-splits", action="store_true", help="Build stratified splits")
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw_dir = resolve_path(cfg["paths"]["raw_data"])

    if args.download:
        download_dataset(raw_dir)
    if args.build_splits or not args.download:
        build_splits(args.config)


if __name__ == "__main__":
    main()
