from __future__ import annotations

import json
import os

import pytest

from scene_engine.hardware import inspect_environment

pytestmark = pytest.mark.gpu


def test_cuda_enumerates_at_least_one_device(cuda):
    device_count = int(cuda.device_count())
    assert device_count >= 1
    for device_idx in range(device_count):
        name = cuda.get_device_name(device_idx)
        assert isinstance(name, str) and name.strip(), f"Empty device name for visible CUDA device {device_idx}"


def test_real_cuda_tensor_operation(cuda):
    """Use `cuda:0`, the process-VISIBLE CUDA index; it is not necessarily physical GPU 0."""
    import torch

    a_cpu = torch.arange(16, dtype=torch.float32).reshape(4, 4) / 10.0
    b_cpu = torch.arange(16, dtype=torch.float32).reshape(4, 4) / 20.0
    expected = a_cpu @ b_cpu
    actual = (a_cpu.to("cuda:0") @ b_cpu.to("cuda:0")).cpu()
    assert torch.allclose(actual, expected, rtol=1e-4, atol=1e-5), (actual - expected).abs().max().item()


def test_doctor_reports_gpu_readiness():
    report = inspect_environment()
    required_tools = ("ns-train", "ns-eval")
    missing_tools = [name for name in required_tools if not (report.tools.get(name) and report.tools[name].available)]
    details = {
        "gpu_readiness": report.gpu_readiness,
        "recommended_profile": report.recommended_profile,
        "gpu_validation_status": report.gpu_validation_status,
        "gpus": [gpu.model_dump() for gpu in report.gpus],
        "torch_cuda": report.torch_cuda,
        "missing_tools": missing_tools,
        "versions": {
            "torch_version": report.torch_version,
            "cuda_runtime_version": report.cuda_runtime_version,
            "nerfstudio_version": report.nerfstudio_version,
            "gsplat_version": report.gsplat_version,
        },
    }
    rendered = json.dumps(details, indent=2, default=str)
    assert report.gpu_readiness == "gpu_ready", rendered
    assert report.recommended_profile == "local_gpu", rendered
    assert report.gpus, rendered
    assert report.gpu_validation_status == "ready", rendered


def test_physical_and_visible_gpu_indices_are_distinct_concepts(cuda):
    """`cuda:0` is process-visible, not necessarily physical GPU 0; `CUDA_VISIBLE_DEVICES=1` exposes physical 1 as visible 0."""
    import torch

    raw_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    single_physical_index_selected = raw_visible_devices is not None and raw_visible_devices.strip().isdigit()
    if single_physical_index_selected:
        assert torch.cuda.device_count() == 1, raw_visible_devices
    else:
        assert torch.cuda.device_count() >= 1

    physical_gpus = inspect_environment().gpus
    print(
        json.dumps(
            {
                "CUDA_VISIBLE_DEVICES": raw_visible_devices,
                "process_visible_device_count": torch.cuda.device_count(),
                "process_visible_index": 0,
                "physical_gpu_indexes_from_nvidia_smi": [gpu.index for gpu in physical_gpus],
                "physical_gpu_names_from_nvidia_smi": [gpu.name for gpu in physical_gpus],
            },
            indent=2,
        )
    )
    assert torch.cuda.device_count() >= 1
