"""Module 4 — Train the proposed custom architecture.

Trains DBACNN under consistent conditions with label smoothing, early stopping,
and best-checkpoint callback. Saves best weights to saved_models/proposed/.

Usage:
    python src/train_proposed.py \
        --data-dir ../data/ \
        --preprocessors-dir ../saved_models/preprocessors/ \
        --output-dir ../saved_models/proposed/ \
        --manifest ../saved_models/weights_manifest.json \
        --config ../configs/config.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proposed_model import DBACNN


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
    return {
        "random_seed": 42,
        "batch_size": 32,
        "num_epochs": 50,
        "learning_rate": 1e-4,
        "early_stopping_patience": 10,
        "image_size": [224, 224],
        "label_smoothing": 0.1,
    }


def load_split_indices(preprocessors_dir: Path) -> dict[str, Any]:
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Lab 4 proposed model training")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--preprocessors-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = _load_config(Path(args.config))
    split_indices = load_split_indices(Path(args.preprocessors_dir))
    num_classes = len(split_indices["class_names"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Number of classes: {num_classes}")

    transform = transforms.Compose([
        transforms.Resize(tuple(config.get("image_size", [224, 224]))),
        transforms.CenterCrop(tuple(config.get("image_size", [224, 224]))),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    full_dataset = datasets.ImageFolder(root=args.data_dir, transform=transform)

    train_loader = DataLoader(
        Subset(full_dataset, split_indices["train_indices"]),
        batch_size=config.get("batch_size", 32), shuffle=True, num_workers=0,
    )
    val_loader = DataLoader(
        Subset(full_dataset, split_indices["val_indices"]),
        batch_size=config.get("batch_size", 32), shuffle=False, num_workers=0,
    )

    model = DBACNN(num_classes=num_classes).to(device)
    label_smoothing = config.get("label_smoothing", 0.1)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = optim.Adam(model.parameters(), lr=float(config.get("learning_rate", 1e-4)))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    num_epochs = config.get("num_epochs", 50)
    patience = config.get("early_stopping_patience", 10)
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / "best_model.pt"

    history: list[dict[str, float]] = []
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
                "model_config": {"num_classes": num_classes},
                "epoch": epoch,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }, best_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    param_count = sum(p.numel() for p in model.parameters()) / 1e6

    # Update manifest
    manifest_path = Path(args.manifest)
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = {
            "schema_version": "1.0",
            "created_at": _now().isoformat(),
            "num_classes": num_classes,
            "class_names": split_indices["class_names"],
            "baselines": [],
        }

    manifest["proposed_model"] = {
        "architecture": "DBACNN",
        "checkpoint_file": "best_model.pt",
        "param_count_m": param_count,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "framework": "torch",
        "device": str(device),
        "innovations": [
            "Dual-branch fusion (shallow + deep)",
            "CBAM attention (channel + spatial)",
            "Residual skip paths between branches",
            "Label smoothing regularization",
        ],
    }
    _atomic_write_json(manifest_path, manifest)

    print(f"\nProposed model: best_epoch={best_epoch}, best_val_loss={best_val_loss:.4f}, params={param_count:.2f}M")
    print(f"Best weights saved to {best_path}")
    print(f"Manifest updated at {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
