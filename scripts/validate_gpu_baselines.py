#!/usr/bin/env python3
"""Run real Nerfacto + Splatfacto smoke validation on GPU, or report PENDING_GPU_VALIDATION."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "engine" / "src"))

from scene_engine.contracts import JobSpec, ResultManifest, atomic_write_json  # noqa: E402
from scene_engine.hardware import inspect_environment  # noqa: E402
from scene_engine.methods.base import PENDING_GPU_VALIDATION, run_job  # noqa: E402
from scene_engine.methods.nerfacto import has_local_cuda_gpu  # noqa: E402
from scene_engine.runtime.external import external_engine_config_from_env  # noqa: E402

METHODS = ("nerfacto", "splatfacto")


def _identity() -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _write_smoke_scene(root: Path) -> Path:
    from PIL import Image

    scene = root / "synthetic_smoke_scene"
    train_dir = scene / "train"
    test_dir = scene / "test"
    train_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)
    train_frames = []
    for idx in range(4):
        name = f"r_{idx}"
        Image.new("RGBA", (16, 16), (80 + idx * 20, 120, 160, 255)).save(train_dir / f"{name}.png")
        train_frames.append({"file_path": f"train/{name}", "transform_matrix": _identity()})
    Image.new("RGBA", (16, 16), (120, 140, 180, 255)).save(test_dir / "r_0.png")
    test_frames = [{"file_path": "test/r_0", "transform_matrix": _identity()}]
    metadata = {"camera_angle_x": 0.6911112}
    (scene / "transforms_train.json").write_text(json.dumps({**metadata, "frames": train_frames}), encoding="utf-8")
    (scene / "transforms_test.json").write_text(json.dumps({**metadata, "frames": test_frames}), encoding="utf-8")
    return scene


def _metric_values(result: ResultManifest) -> dict[str, float | None]:
    return {name: record.value for name, record in result.metrics.items()}


def _result_report(result: ResultManifest) -> dict[str, Any]:
    return {
        "status": result.status,
        "is_mock": result.is_mock,
        "metrics": _metric_values(result),
        "artifacts": [{"kind": artifact.kind, "relative_path": artifact.relative_path} for artifact in result.artifacts],
        "failure": result.failure.model_dump(mode="json") if result.failure is not None else None,
    }


def _report_path() -> Path:
    configured = os.environ.get("SCENE_ENGINE_GPU_VALIDATION_REPORT")
    return Path(configured).expanduser().resolve() if configured else REPO_ROOT / "storage" / "gpu_validation" / "gpu_baselines_report.json"


def _emit(report: dict[str, Any]) -> None:
    target = _report_path()
    atomic_write_json(target, report)
    print(json.dumps(report, indent=2, allow_nan=False))
    print(f"Report written to: {target}", file=sys.stderr)


def main() -> int:
    checked_at = datetime.now(timezone.utc).isoformat()
    env = inspect_environment()
    external_config = external_engine_config_from_env()
    local_gpu = has_local_cuda_gpu(env)
    external_engine = external_config is not None
    device_policy = "local_gpu" if local_gpu else "external_engine" if external_engine else "cpu_development"

    hardware = {
        "recommended_profile": env.recommended_profile,
        "gpu_validation_status": env.gpu_validation_status,
        "nvidia_gpus": [gpu.name for gpu in env.gpus],
        "cuda_available": bool(env.torch_cuda.get("cuda_available")),
        "torch_installed": bool(env.torch_cuda.get("installed")),
        "required_tools": {name: bool(env.tools.get(name) and env.tools[name].available) for name in ("ns-train", "ns-eval", "ns-export")},
        "external_engine_configured": external_engine,
    }

    if not (local_gpu or external_engine):
        _emit(
            {
                "status": PENDING_GPU_VALIDATION,
                "checked_at": checked_at,
                "reason": "No local NVIDIA CUDA GPU or configured external_engine; full Nerfacto/Splatfacto validation was not run. No results are fabricated.",
                "methods": {method: PENDING_GPU_VALIDATION for method in METHODS},
                "hardware": hardware,
            }
        )
        return 0

    results: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="scene-engine-gpu-validation-") as tmp_dir:
        scene = _write_smoke_scene(Path(tmp_dir))
        for method in METHODS:
            output_dir = Path(tmp_dir) / f"run_{method}"
            job = JobSpec(
                job_id=f"gpu-validation-{method}",
                project_id="gpu-validation",
                dataset_id="synthetic-smoke",
                method=method,  # type: ignore[arg-type]
                dataset_path=str(scene),
                output_dir=str(output_dir),
                device_policy=device_policy,  # type: ignore[arg-type]
                config={"num_iters": 1, "max_num_iterations": 1, "num_samples": 4, "batch_rays": 16},
            )
            result = run_job(job)
            results[method] = _result_report(result)

    statuses = {report["status"] for report in results.values()}
    if statuses == {"completed"}:
        status = "COMPLETED"
    elif PENDING_GPU_VALIDATION in statuses:
        status = PENDING_GPU_VALIDATION
    else:
        status = "FAILED"
    _emit(
        {
            "status": status,
            "checked_at": checked_at,
            "reason": "Real paired Nerfacto + Splatfacto smoke validation executed; inspect per-method status and measured outputs.",
            "methods": results,
            "hardware": hardware,
        }
    )
    return 0 if status in {"COMPLETED", PENDING_GPU_VALIDATION} else 1


if __name__ == "__main__":
    raise SystemExit(main())
