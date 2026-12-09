"""Hardware, Python runtime, and external tool probing for scene_engine."""

from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal

import psutil
from pydantic import BaseModel

_EXTERNAL_TOOLS: tuple[str, ...] = (
    "ffmpeg",
    "colmap",
    "ns-train",
    "ns-process-data",
    "ns-eval",
    "ns-export",
)

_TOOL_VERSION_ARGS: dict[str, list[str]] = {
    "ffmpeg": ["-version"],
    "colmap": ["-h"],
    "ns-train": ["--version"],
    "ns-process-data": ["--version"],
    "ns-eval": ["--version"],
    "ns-export": ["--version"],
}


class ToolStatus(BaseModel):
    """Availability and version metadata for an external CLI dependency."""

    available: bool
    path: str | None = None
    version: str | None = None


class GpuInfo(BaseModel):
    """Detected NVIDIA GPU attributes reported by nvidia-smi."""

    name: str
    memory_total: str | None = None
    driver_version: str | None = None


class DoctorReport(BaseModel):
    """Environment capability snapshot used for preflight and runtime profiling."""

    os: str
    arch: str
    python_version: str
    cpu_cores: int
    ram_bytes: int
    disk_free_bytes: int
    gpus: list[GpuInfo]
    torch_cuda: dict[str, Any]
    tools: dict[str, ToolStatus]
    recommended_profile: Literal["local_gpu", "cpu_development"]
    gpu_validation_status: Literal["ready", "PENDING_GPU_VALIDATION"]


def which_tool(name: str) -> str | None:
    """Resolve an executable on PATH without invoking a shell."""
    return shutil.which(name)


def _run_probe(args: list[str], timeout: float = 5.0, allow_nonzero: bool = False) -> str | None:
    """Execute a non-shell probe command and return combined text output on success."""
    try:
        completed = subprocess.run(
            args,
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if completed.returncode != 0 and not allow_nonzero:
        return None
    output = (completed.stdout or "").strip() or (completed.stderr or "").strip()
    return output or None


def _probe_tool_version(name: str, path: str) -> str | None:
    """Probe the first meaningful line of version output for a discovered tool."""
    args = _TOOL_VERSION_ARGS.get(name, ["--version"])
    output = _run_probe([path, *args], allow_nonzero=(name == "colmap"))
    if not output:
        return None
    for line in output.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def detect_nvidia_gpus() -> list[GpuInfo]:
    """Query local NVIDIA GPUs using nvidia-smi with shell=False."""
    nvidia_smi = which_tool("nvidia-smi")
    if not nvidia_smi:
        return []

    output = _run_probe(
        [
            nvidia_smi,
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ]
    )
    if not output:
        return []

    gpus: list[GpuInfo] = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if not parts or not parts[0]:
            continue
        gpus.append(
            GpuInfo(
                name=parts[0],
                memory_total=parts[1] if len(parts) > 1 and parts[1] else None,
                driver_version=parts[2] if len(parts) > 2 and parts[2] else None,
            )
        )
    return gpus


def detect_torch_cuda() -> dict[str, Any]:
    """Check whether PyTorch is installed in this environment and CUDA is usable."""
    try:
        torch_mod = importlib.import_module("torch")
    except ImportError:
        return {"installed": False, "cuda_available": False, "version": None, "cuda_version": None}

    cuda_mod = getattr(torch_mod, "cuda", None)
    cuda_available = bool(cuda_mod.is_available()) if cuda_mod is not None else False
    version_mod = getattr(torch_mod, "version", None)
    return {
        "installed": True,
        "cuda_available": cuda_available,
        "version": getattr(torch_mod, "__version__", None),
        "cuda_version": getattr(version_mod, "cuda", None),
    }


def _probe_tools() -> dict[str, ToolStatus]:
    """Inspect availability and versions of required external CLI tools."""
    statuses: dict[str, ToolStatus] = {}
    for name in _EXTERNAL_TOOLS:
        resolved = which_tool(name)
        if not resolved:
            statuses[name] = ToolStatus(available=False)
        else:
            statuses[name] = ToolStatus(
                available=True,
                path=resolved,
                version=_probe_tool_version(name, resolved),
            )
    return statuses


def inspect_environment(storage_path: str | Path = ".") -> DoctorReport:
    """Collect OS, hardware, PyTorch CUDA, and external CLI availability."""
    resolved_path = Path(storage_path).resolve()
    while not resolved_path.exists() and resolved_path.parent != resolved_path:
        resolved_path = resolved_path.parent
    gpus = detect_nvidia_gpus()
    torch_cuda = detect_torch_cuda()
    tools = _probe_tools()

    gpu_ready = bool(gpus) and bool(torch_cuda.get("cuda_available"))
    recommended_profile: Literal["local_gpu", "cpu_development"] = (
        "local_gpu" if gpu_ready else "cpu_development"
    )
    gpu_validation_status: Literal["ready", "PENDING_GPU_VALIDATION"] = (
        "ready" if gpu_ready else "PENDING_GPU_VALIDATION"
    )

    return DoctorReport(
        os=platform.system(),
        arch=platform.machine(),
        python_version=platform.python_version(),
        cpu_cores=os.cpu_count() or 1,
        ram_bytes=int(psutil.virtual_memory().total),
        disk_free_bytes=int(shutil.disk_usage(resolved_path).free),
        gpus=gpus,
        torch_cuda=torch_cuda,
        tools=tools,
        recommended_profile=recommended_profile,
        gpu_validation_status=gpu_validation_status,
    )
