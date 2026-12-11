"""Module 2 — Train all 4 baseline DL models.

Trains all baselines under consistent conditions (same splits, early stopping,
best-checkpoint callback). Stores best weights in saved_models/baselines/ and
records metadata in saved_models/weights_manifest.json.

Usage:
    python src/baselines/train_baselines.py \
        --data-dir ../data/ \
        --preprocessors-dir ../saved_models/preprocessors/ \
        --output-dir ../saved_models/baselines/ \
        --manifest ../saved_models/weights_manifest.json \
        --config ../configs/config.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False

# Allow running as standalone script or as module
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.baselines.models import build_model, AVAILABLE_BASELINES
else:
    from .models import build_model, AVAILABLE_BASELINES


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


def _load_config(path: Path) -> dict[str, Any]:
    if YAML_AVAILABLE:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    # Fallback: minimal hardcoded config
    return {
        "random_seed": 42,
        "batch_size": 32,
        "num_epochs": 50,
        "learning_rate": 1e-4,
        "early_stopping_patience": 10,
        "image_size": [224, 224],
    }


def load_split_indices(preprocessors_dir: Path) -> dict[str, Any]:
    """Load the locked split indices from Lab 3 data pipeline."""
    split_path = preprocessors_dir / "split_indices.json"
    with open(split_path, "r", encoding="utf-8") as f:
        return json.load(f)


def create_dataloaders(
    *,
    data_dir: Path,
    split_indices: dict[str, Any],
    batch_size: int,
    image_size: tuple[int, int],
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/val/test DataLoaders using locked split indices."""
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    full_dataset = datasets.ImageFolder(root=str(data_dir), transform=transform)

    train_subset = Subset(full_dataset, split_indices["train_indices"])
    val_subset = Subset(full_dataset, split_indices["val_indices"])
    test_subset = Subset(full_dataset, split_indices["test_indices"])

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_samples = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        total_samples += images.size(0)
    return total_loss / total_samples


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            outputs = model(images)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == targets).sum().item()
            total += targets.size(0)
    return total_loss / total, correct / total


def train_baseline(
    *,
    model_name: str,
    num_classes: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    config: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """Train a single baseline model with early stopping and best-checkpoint saving."""
    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 1e-4)))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    num_epochs = config.get("num_epochs", 50)
    patience = config.get("early_stopping_patience", 10)

    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history: list[dict[str, float]] = []

    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / f"{model_name}_best.pt"

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "model_config": {"feature_dim": 512, "num_classes": num_classes},
                "epoch": epoch,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }, best_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    param_count = sum(p.numel() for p in model.parameters()) / 1e6

    return {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "param_count_m": param_count,
        "checkpoint_path": str(best_path),
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Lab 3 baseline training")
    parser.add_argument("--data-dir", required=True, help="Path to image dataset")
    parser.add_argument("--preprocessors-dir", required=True, help="Path to preprocessors dir")
    parser.add_argument("--output-dir", required=True, help="Directory to save best checkpoints")
    parser.add_argument("--manifest", required=True, help="Path to weights_manifest.json")
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    args = parser.parse_args()

    config = _load_config(Path(args.config))
    split_indices = load_split_indices(Path(args.preprocessors_dir))
    num_classes = len(split_indices["class_names"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Number of classes: {num_classes}")

    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=Path(args.data_dir),
        split_indices=split_indices,
        batch_size=config.get("batch_size", 32),
        image_size=tuple(config.get("image_size", [224, 224])),
    )

    manifest = {
        "schema_version": "1.0",
        "created_at": _now().isoformat(),
        "num_classes": num_classes,
        "class_names": split_indices["class_names"],
        "baselines": [],
    }

    for model_name in AVAILABLE_BASELINES:
        print(f"\nTraining {model_name}...")
        result = train_baseline(
            model_name=model_name,
            num_classes=num_classes,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            config=config,
            output_dir=Path(args.output_dir),
        )
        manifest["baselines"].append({
            "model_name": model_name,
            "checkpoint_file": Path(result["checkpoint_path"]).name,
            "param_count_m": result["param_count_m"],
            "best_val_loss": result["best_val_loss"],
            "best_epoch": result["best_epoch"],
            "framework": "torch",
            "device": str(device),
        })
        print(f"{model_name}: best_epoch={result['best_epoch']}, "
              f"best_val_loss={result['best_val_loss']:.4f}, params={result['param_count_m']:.2f}M")

    _atomic_write_json(Path(args.manifest), manifest)
    print(f"\nManifest written to {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
