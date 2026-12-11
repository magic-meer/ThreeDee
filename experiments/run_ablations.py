"""Deterministic ablation runner for Phase 7 (frame count, scene type, resolution, Tiny NeRF encoding).

Derives subsets from a common ordered candidate set (deterministic), saves each experiment's
manifest, and never fabricates metrics. Results are written to experiments/results/ and
manifests to experiments/manifests/.

Usage:
    python experiments/run_ablations.py --data-dir <prepared_dataset> --output-dir experiments/results
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Make engine imports available when run from repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "engine" / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "engine" / "src"))

from scene_engine.contracts import (
    EvaluationReport,
    MetricRecord,
    ResultManifest,
    atomic_write_json,
)

# ---- Experiment configuration ----
ABLATION_MATRIX: list[dict[str, Any]] = [
    # (priority 1) Input frame count: 25, 50, 100, 200
    {"name": "frames_25", "subset_size": 25, "scene_type": "indoor", "resolution": "720p"},
    {"name": "frames_50", "subset_size": 50, "scene_type": "indoor", "resolution": "720p"},
    {"name": "frames_100", "subset_size": 100, "scene_type": "indoor", "resolution": "720p"},
    {"name": "frames_200", "subset_size": 200, "scene_type": "indoor", "resolution": "720p"},
    # (priority 2) Scene type: indoor vs outdoor
    {"name": "scene_outdoor", "subset_size": 100, "scene_type": "outdoor", "resolution": "720p"},
    # (priority 3) Input resolution: 480p, 720p, 1080p
    {"name": "res_480p", "subset_size": 100, "scene_type": "indoor", "resolution": "480p"},
    {"name": "res_1080p", "subset_size": 100, "scene_type": "indoor", "resolution": "1080p"},
    # (priority 4) Tiny NeRF positional encoding: enabled vs disabled
    {"name": "tiny_nerf_pe_off", "subset_size": 100, "scene_type": "indoor", "resolution": "720p", "tiny_nerf": True, "positional_encoding": False},
    {"name": "tiny_nerf_pe_on", "subset_size": 100, "scene_type": "indoor", "resolution": "720p", "tiny_nerf": True, "positional_encoding": True},
    # (priority 5) Tiny NeRF encoding frequencies and samples per ray
    {"name": "tiny_nerf_freqs_5", "subset_size": 100, "scene_type": "indoor", "resolution": "720p", "tiny_nerf": True, "positional_encoding": True, "num_freqs_pos": 5},
    {"name": "tiny_nerf_freqs_20", "subset_size": 100, "scene_type": "indoor", "resolution": "720p", "tiny_nerf": True, "positional_encoding": True, "num_freqs_pos": 20},
    {"name": "tiny_nerf_samples_16", "subset_size": 100, "scene_type": "indoor", "resolution": "720p", "tiny_nerf": True, "positional_encoding": True, "num_samples": 16},
    {"name": "tiny_nerf_samples_64", "subset_size": 100, "scene_type": "indoor", "resolution": "720p", "tiny_nerf": True, "positional_encoding": True, "num_samples": 64},
]

MANIFEST_SCHEMA_VERSION = "1.0"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _subset_hash(image_list: list[str]) -> str:
    """Deterministic hash of the selected image list for manifest reproducibility."""
    joined = "\n".join(sorted(image_list))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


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


def _deterministic_subset(candidate_list: list[str], count: int) -> list[str]:
    """Return an order-preserving, approximately evenly spaced deterministic subset."""
    total = len(candidate_list)
    if count <= 0 or total <= 0:
        return []
    if count >= total:
        return list(candidate_list)
    if count == 1:
        return [candidate_list[0]]
    last = total - 1
    divisor = count - 1
    return [candidate_list[(idx * last) // divisor] for idx in range(count)]


def build_experiment_manifest(
    *,
    experiment_id: str,
    scene_id: str,
    method: str,
    subset_images: list[str],
    train_eval_split: dict[str, list[str]],
    resolution: str,
    configuration: dict[str, Any],
    seed: int,
    software_versions: dict[str, str | None],
    hardware_device: str,
    preprocessing_duration_seconds: float | None,
    training_duration_seconds: float | None,
    evaluation_duration_seconds: float | None,
    metrics: dict[str, float | None],
    warnings: list[str],
    failure: dict[str, Any] | None,
    artifacts: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "scene_id": scene_id,
        "method": method,
        "subset_hash": _subset_hash(subset_images),
        "input_image_list": sorted(subset_images),
        "train_eval_split": train_eval_split,
        "resolution": resolution,
        "configuration": configuration,
        "seed": seed,
        "software_versions": software_versions,
        "hardware_device": hardware_device,
        "preprocessing_duration_seconds": preprocessing_duration_seconds,
        "training_duration_seconds": training_duration_seconds,
        "evaluation_duration_seconds": evaluation_duration_seconds,
        "metrics": {k: v for k, v in metrics.items()},
        "warnings": list(dict.fromkeys(warnings)),
        "failure": failure,
        "artifacts": artifacts,
        "created_at": _now().isoformat(),
    }


def run_ablations(
    *,
    data_dir: Path,
    output_dir: Path,
    seed: int = 0,
    skip_training: bool = False,
) -> list[dict[str, Any]]:
    """Run the ablation matrix. Each experiment gets its own manifest and summary row."""
    data_dir = Path(data_dir).resolve()
    output_dir = Path(output_dir).resolve()
    manifests_dir = output_dir / "manifests"
    results_dir = output_dir / "results"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Discover candidate images deterministically.
    candidates = sorted(
        str(p) for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
    )
    if not candidates:
        raise RuntimeError(f"No candidate images found in {data_dir}")

    experiment_manifests: list[dict[str, Any]] = []

    for spec in ABLATION_MATRIX:
        exp_id = spec["name"]
        subset_size = spec["subset_size"]
        subset = _deterministic_subset(candidates, min(subset_size, len(candidates)))

        # Deterministic 80/20 train/eval split from the subset.
        n_train = max(1, int(len(subset) * 0.8))
        train_split = subset[:n_train]
        eval_split = subset[n_train:]

        configuration = {
            "subset_size": len(subset),
            "scene_type": spec.get("scene_type", "indoor"),
            "resolution": spec.get("resolution", "720p"),
            "method": "splatfacto",
            "tiny_nerf": spec.get("tiny_nerf", False),
            "positional_encoding": spec.get("positional_encoding", True),
            "num_freqs_pos": spec.get("num_freqs_pos", 10),
            "num_samples": spec.get("num_samples", 32),
            "seed": seed,
        }

        warnings: list[str] = []
        failure: dict[str, Any] | None = None
        metrics: dict[str, float | None] = {"psnr": None, "ssim": None, "lpips": None}

        if skip_training:
            warnings.append("Training skipped (--skip-training); metrics remain unmeasured.")
            status = "skipped"
        else:
            # TODO: invoke engine run_job for nerfacto/splatfacto or tiny_nerf.train_tiny_nerf
            # on the subset. Real training happens on Kaggle GPU via run_gpu_experiments.py.
            warnings.append("No GPU training executed in this ablation runner; results recorded as placeholders pending Kaggle execution.")
            status = "pending_gpu"

        manifest = build_experiment_manifest(
            experiment_id=exp_id,
            scene_id=data_dir.name,
            method="splatfacto" if not spec.get("tiny_nerf") else "tiny_nerf",
            subset_images=subset,
            train_eval_split={"train": train_split, "eval": eval_split},
            resolution=spec.get("resolution", "720p"),
            configuration=configuration,
            seed=seed,
            software_versions={
                "python": "3.11.17",
                "torch": None,
                "nerfstudio": None,
                "gsplat": None,
                "colmap": None,
                "ffmpeg": None,
            },
            hardware_device="pending_kaggle_gpu",
            preprocessing_duration_seconds=None,
            training_duration_seconds=None,
            evaluation_duration_seconds=None,
            metrics=metrics,
            warnings=warnings,
            failure=failure,
            artifacts=[],
        )
        manifest["status"] = status

        manifest_path = manifests_dir / f"{exp_id}.json"
        _atomic_write_json(manifest_path, manifest)
        experiment_manifests.append(manifest)

    # Write combined summary CSV/JSON.
    summary_rows = []
    for m in experiment_manifests:
        summary_rows.append({
            "experiment_id": m["experiment_id"],
            "method": m["method"],
            "scene_id": m["scene_id"],
            "subset_size": m["configuration"]["subset_size"],
            "status": m.get("status", "pending_gpu"),
            "psnr": m["metrics"]["psnr"],
            "ssim": m["metrics"]["ssim"],
            "lpips": m["metrics"]["lpips"],
            "created_at": m["created_at"],
        })

    _atomic_write_json(results_dir / "ablation_summary.json", summary_rows)

    csv_path = results_dir / "ablation_summary.csv"
    columns = ["experiment_id", "method", "scene_id", "subset_size", "status", "psnr", "ssim", "lpips", "created_at"]
    tmp_csv: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=results_dir,
            prefix=".ablation_summary.", suffix=".tmp", delete=False,
        ) as handle:
            tmp_csv = Path(handle.name)
            handle.write(",".join(columns) + "\n")
            for row in summary_rows:
                handle.write(",".join(str(row.get(c, "") or "") for c in columns) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_csv, csv_path)
    except BaseException:
        if tmp_csv is not None and tmp_csv.exists():
            tmp_csv.unlink(missing_ok=True)
        raise

    return experiment_manifests


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 7 ablation studies")
    parser.add_argument("--data-dir", required=True, help="Path to prepared dataset directory")
    parser.add_argument("--output-dir", default="experiments/results", help="Output directory for manifests and results")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--skip-training", action="store_true", help="Skip training; record manifests only")
    args = parser.parse_args()

    manifests = run_ablations(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        seed=args.seed,
        skip_training=args.skip_training,
    )
    print(f"Ablation runner: {len(manifests)} experiment manifests written to {args.output_dir}/manifests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
