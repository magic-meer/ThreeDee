"""Module 3 — Shared multi-metric evaluation module.

Evaluates saved baseline checkpoints on the held-out Test set using multiple
domain-relevant metrics. Never reports Accuracy alone.

Metrics computed:
  Classification: Accuracy, Macro/Weighted Precision, Recall, Macro-F1,
                  ROC-AUC / PR-AUC, Confusion Matrix
  Plus: Parameter Count (M), Inference Latency (ms/sample)

Usage:
    python src/metrics.py --checkpoints-dir ../saved_models/baselines/ \
        --test-data ../data/ --class-map ../saved_models/preprocessors/class_map.json \
        --output-dir ../experiments/
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from baselines.models import build_model

try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False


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


def load_class_map(path: Path) -> dict[str, int]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_parameters(model: nn.Module) -> float:
    """Return parameter count in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def measure_inference_latency(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_batches: int = 10,
) -> float:
    """Measure average inference latency in ms per sample."""
    model.eval()
    latencies: list[float] = []
    with torch.no_grad():
        for i, (images, _) in enumerate(dataloader):
            if i >= num_batches:
                break
            images = images.to(device)
            start = time.perf_counter()
            _ = model(images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            end = time.perf_counter()
            latencies.append((end - start) / images.size(0) * 1000.0)
    return float(np.mean(latencies)) if latencies else 0.0


def evaluate_checkpoint(
    *,
    checkpoint_path: Path,
    test_dataloader: DataLoader,
    class_map: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a single checkpoint on the test set with multi-metric suite."""
    checkpoint = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    model_state = checkpoint.get("model_state_dict", checkpoint)
    model_config = checkpoint.get("model_config", {})

    num_classes = len(class_map)
    model_name = model_config.get("model_name", "simple_cnn")
    model = build_model(model_name=model_name, num_classes=num_classes, pretrained=False).to(device)

    # Load compatible weights
    state_dict = model.state_dict()
    compatible = {k: v for k, v in model_state.items() if k in state_dict and v.shape == state_dict[k].shape}
    state_dict.update(compatible)
    model.load_state_dict(state_dict)
    model.eval()

    all_preds: list[int] = []
    all_targets: list[int] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for images, targets in test_dataloader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(targets.cpu().numpy().tolist())
            all_probs.append(probs.cpu().numpy())

    all_preds_arr = np.array(all_preds)
    all_targets_arr = np.array(all_targets)
    all_probs_arr = np.vstack(all_probs)

    # Core metrics
    accuracy = float(accuracy_score(all_targets_arr, all_preds_arr))
    precision_macro = float(precision_score(all_targets_arr, all_preds_arr, average="macro", zero_division=0))
    precision_weighted = float(precision_score(all_targets_arr, all_preds_arr, average="weighted", zero_division=0))
    recall = float(recall_score(all_targets_arr, all_preds_arr, average="macro", zero_division=0))
    f1_macro = float(f1_score(all_targets_arr, all_preds_arr, average="macro", zero_division=0))
    cm = confusion_matrix(all_targets_arr, all_preds_arr).tolist()

    # ROC-AUC / PR-AUC (one-vs-rest for multiclass)
    roc_auc = None
    pr_auc = None
    try:
        if num_classes == 2:
            roc_auc = float(roc_auc_score(all_targets_arr, all_probs_arr[:, 1]))
            pr_auc = float(average_precision_score(all_targets_arr, all_probs_arr[:, 1]))
        else:
            roc_auc = float(roc_auc_score(all_targets_arr, all_probs_arr, multi_class="ovr", average="macro"))
            pr_auc = float(average_precision_score(all_targets_arr, all_probs_arr, average="macro"))
    except ValueError:
        pass

    param_count = count_parameters(model)
    latency_ms = measure_inference_latency(model, test_dataloader, device)

    return {
        "checkpoint": str(checkpoint_path.name),
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "precision_weighted": precision_weighted,
        "recall": recall,
        "f1_macro": f1_macro,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
        "param_count_m": param_count,
        "inference_latency_ms": latency_ms,
        "num_classes": num_classes,
        "num_test_samples": int(len(all_targets_arr)),
    }


def evaluate_all_checkpoints(
    *,
    checkpoints_dir: Path,
    test_data_dir: Path,
    class_map_path: Path,
    output_dir: Path,
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
) -> list[dict[str, Any]]:
    """Evaluate all checkpoints and write results CSV + JSON."""
    checkpoints_dir = Path(checkpoints_dir).resolve()
    test_data_dir = Path(test_data_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    class_map = load_class_map(class_map_path)
    num_classes = len(class_map)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    test_dataset = datasets.ImageFolder(root=str(test_data_dir), transform=transform)
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    checkpoint_files = sorted(
        [f for f in checkpoints_dir.iterdir() if f.suffix in {".pt", ".pth", ".keras", ".safetensors"}]
    )

    if not checkpoint_files:
        raise RuntimeError(f"No checkpoint files found in {checkpoints_dir}")

    results: list[dict[str, Any]] = []
    for ckpt in checkpoint_files:
        print(f"Evaluating {ckpt.name}...")
        result = evaluate_checkpoint(
            checkpoint_path=ckpt,
            test_dataloader=test_dataloader,
            class_map=class_map,
            device=device,
        )
        results.append(result)

    # Write CSV
    csv_path = output_dir / "lab3_baselines_table.csv"
    columns = [
        "checkpoint", "accuracy", "precision_macro", "precision_weighted",
        "recall", "f1_macro", "roc_auc", "pr_auc",
        "param_count_m", "inference_latency_ms", "num_test_samples",
    ]
    tmp_csv: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output_dir,
            prefix=".lab3_baselines_table.", suffix=".tmp", delete=False,
        ) as handle:
            tmp_csv = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in results:
                writer.writerow({c: row.get(c, "") for c in columns})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_csv, csv_path)
    except BaseException:
        if tmp_csv is not None and tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)
        raise

    # Write JSON
    json_path = output_dir / "lab3_baselines_results.json"
    results_payload = {
        "device": str(device),
        "num_classes": num_classes,
        "class_map": class_map,
        "evaluated_at": _now().isoformat(),
        "results": results,
    }
    _atomic_write_json(json_path, results_payload)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Lab 3 multi-metric benchmarking")
    parser.add_argument("--checkpoints-dir", required=True, help="Directory with saved baseline checkpoints")
    parser.add_argument("--test-data", required=True, help="Path to test dataset (ImageFolder format)")
    parser.add_argument("--class-map", required=True, help="Path to class_map.json")
    parser.add_argument("--output-dir", required=True, help="Directory for results CSV and JSON")
    parser.add_argument("--image-size", type=int, nargs=2, default=[224, 224])
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    results = evaluate_all_checkpoints(
        checkpoints_dir=Path(args.checkpoints_dir),
        test_data_dir=Path(args.test_data),
        class_map_path=Path(args.class_map),
        output_dir=Path(args.output_dir),
        image_size=tuple(args.image_size),
        batch_size=args.batch_size,
    )
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
