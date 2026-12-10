from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from scene_engine.contracts import JobSpec
from scene_engine.hardware import inspect_environment
from scene_engine.methods.nerfacto import NerfactoMethod
from scene_engine.methods.splatfacto import SplatfactoMethod

pytestmark = pytest.mark.gpu


def _identity() -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _tiny_prepared_scene(root: Path) -> Path:
    scene = root / "prepared"
    scene.mkdir()
    Image.new("RGB", (32, 32), (120, 140, 160)).save(scene / "a.png")
    Image.new("RGB", (32, 32), (80, 100, 120)).save(scene / "b.png")
    frames = [
        {"file_path": "a", "transform_matrix": _identity()},
        {"file_path": "b", "transform_matrix": _identity()},
    ]
    (scene / "transforms.json").write_text(json.dumps({"camera_angle_x": 0.6911112, "frames": frames}), encoding="utf-8")
    return scene


def _job(name: str, scene: Path, output_dir: Path) -> JobSpec:
    return JobSpec(
        job_id=f"gpu-{name}",
        project_id="gpu-tests",
        dataset_id="tiny-prepared",
        method=name,  # type: ignore[arg-type]
        dataset_path=str(scene),
        output_dir=str(output_dir),
        device_policy="local_gpu",
        config={},
    )


def test_nerfacto_and_splatfacto_validate_on_real_gpu_env(tmp_path: Path):
    scene = _tiny_prepared_scene(tmp_path)
    env = inspect_environment()
    for method, name in [(NerfactoMethod(), "nerfacto"), (SplatfactoMethod(), "splatfacto")]:
        job = _job(name, scene, tmp_path / f"out_{name}")
        result = method.validate(job, env)
        assert result.valid is True, {"errors": result.errors, "warnings": result.warnings, "details": result.details}


def test_adapter_train_commands_are_argument_lists(tmp_path: Path):
    scene = _tiny_prepared_scene(tmp_path)
    for method, name in [(NerfactoMethod(), "nerfacto"), (SplatfactoMethod(), "splatfacto")]:
        job = _job(name, scene, tmp_path / f"out_{name}")
        command = method.build_train_command(job)
        assert isinstance(command, list)
        assert all(isinstance(arg, str) for arg in command)
        assert command[0] == "ns-train"
        assert name in command


def test_peak_vram_is_measured_or_none_on_cuda(cuda):
    """Peak VRAM on CUDA must be measured positive or explicitly None; never assert `0`."""
    import torch

    cuda.reset_peak_memory_stats()
    try:
        from scene_engine.evaluation.performance import GpuMemorySampler  # type: ignore[attr-defined]
    except (ImportError, AttributeError):
        GpuMemorySampler = None  # type: ignore[assignment]

    sampler = GpuMemorySampler() if GpuMemorySampler is not None else None
    if sampler is not None:
        sampler.start()

    tensor = torch.ones(1024 * 1024, dtype=torch.float32, device="cuda:0")
    tensor.add_(1.0)
    _ = (tensor * tensor).sum().cpu()
    cuda.synchronize()

    peak_memory_bytes: int | None
    if sampler is not None:
        peaks = sampler.stop()
        peak_memory_bytes = max(peaks.values()) if peaks else None
        if peak_memory_bytes is None:
            peak_memory_bytes = sampler.peak_bytes(0)
    else:
        peak_memory_bytes = int(cuda.max_memory_allocated())

    assert peak_memory_bytes is None or peak_memory_bytes > 0
    assert peak_memory_bytes is not None, "Peak VRAM was not measured on a CUDA host."
    assert peak_memory_bytes > 0, "Peak VRAM must be measured positive; it must never be asserted as 0."
