"""Module 1 — Modular, leakage-free data pipeline.

Implements automated preprocessing and splitting using a fixed random seed.
Partitions data into Train / Validation / Test sets using a stratified split
(for classification). Fits scalers strictly on the training split and saves
them to saved_models/preprocessors/ along with exact split indices so Lab 4
uses the identical test set.

Usage:
    python src/data_pipeline.py --data-dir ../data/ --output-dir ../saved_models/
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    from torchvision import datasets, transforms
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def build_data_pipeline(
    *,
    data_dir: Path,
    output_dir: Path,
    random_seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    image_size: tuple[int, int] = (224, 224),
) -> dict[str, Any]:
    """Build a leakage-free train/val/test pipeline.

    Returns a dict with split indices, preprocessor paths, and dataset stats.
    All artifacts are saved under output_dir/preprocessors/.
    """
    ratios = train_ratio + val_ratio + test_ratio
    if not math.isclose(ratios, 1.0, rel_tol=1e-9):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    data_dir = Path(data_dir).resolve()
    output_dir = Path(output_dir).resolve()
    preprocessors_dir = output_dir / "preprocessors"
    preprocessors_dir.mkdir(parents=True, exist_ok=True)

    if not TORCH_AVAILABLE:
        raise RuntimeError("torch and torchvision are required for the data pipeline")

    # Load dataset (ImageFolder expects data_dir/class_name/image.jpg)
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(root=str(data_dir), transform=transform)
    class_names = dataset.classes
    num_classes = len(class_names)
    targets = np.array([s[1] for s in dataset.samples])
    total = len(dataset)

    if total < 10:
        raise ValueError(f"Dataset too small: {total} images")

    # Stratified split: train / (val + test), then val / test
    idx = np.arange(total)
    train_idx, remaining_idx = train_test_split(
        idx, test_size=(val_ratio + test_ratio),
        random_state=random_seed, stratify=targets
    )
    remaining_targets = targets[remaining_idx]
    val_rel_ratio = val_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        remaining_idx, test_size=(1.0 - val_rel_ratio),
        random_state=random_seed, stratify=remaining_targets
    )

    # Fit scaler on training split only (leakage-free)
    # We fit on image pixel statistics collected from training images only
    train_images = []
    for i in train_idx:
        img, _ = dataset[i]
        train_images.append(img.numpy().flatten())
    train_pixels = np.concatenate(train_images)
    scaler = StandardScaler()
    scaler.fit(train_pixels.reshape(-1, 1))

    # Save scaler and class map
    scaler_path = preprocessors_dir / "scaler.pkl"
    joblib.dump(scaler, scaler_path)

    class_map = {name: idx for idx, name in enumerate(class_names)}
    class_map_path = preprocessors_dir / "class_map.json"
    _atomic_write_json(class_map_path, class_map)

    # Save split indices
    split_indices = {
        "random_seed": random_seed,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "total_images": int(total),
        "train_indices": [int(i) for i in sorted(train_idx)],
        "val_indices": [int(i) for i in sorted(val_idx)],
        "test_indices": [int(i) for i in sorted(test_idx)],
        "class_names": class_names,
        "num_classes": int(num_classes),
        "image_size": list(image_size),
        "created_at": _now().isoformat(),
    }
    split_indices_path = preprocessors_dir / "split_indices.json"
    _atomic_write_json(split_indices_path, split_indices)

    # Save preprocessor config for Lab 4
    preprocessor_config = {
        "scaler_path": str(scaler_path),
        "class_map_path": str(class_map_path),
        "split_indices_path": str(split_indices_path),
        "image_size": list(image_size),
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
    }
    preprocessor_config_path = preprocessors_dir / "preprocessor_config.json"
    _atomic_write_json(preprocessor_config_path, preprocessor_config)

    return {
        "status": "success",
        "total_images": int(total),
        "train_count": int(len(train_idx)),
        "val_count": int(len(val_idx)),
        "test_count": int(len(test_idx)),
        "num_classes": int(num_classes),
        "class_names": class_names,
        "scaler_path": str(scaler_path),
        "split_indices_path": str(split_indices_path),
        "preprocessor_config_path": str(preprocessor_config_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Lab 3 data pipeline")
    parser.add_argument("--data-dir", required=True, help="Path to image dataset (ImageFolder format)")
    parser.add_argument("--output-dir", required=True, help="Path to save preprocessors and split indices")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    args = parser.parse_args()

    result = build_data_pipeline(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        random_seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
