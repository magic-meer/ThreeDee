"""Hardware, Python runtime, and external tool probing for scene_engine."""

from __future__ import annotations

import importlib
import importlib.metadata
import re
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
    index: int | None = None

    @property
    def memory_total_bytes(self) -> int | None:
        """Total physical memory in bytes when a known unit can be parsed exactly."""
        return _parse_memory_total_bytes(self.memory_total)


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
    torch_version: str | None = None
    cuda_runtime_version: str | None = None
    nerfstudio_version: str | None = None
    gsplat_version: str | None = None

    @property
    def gpu_readiness(self) -> Literal["cpu_only", "cuda_available_deps_missing", "gpu_ready"]:
        if not self.gpus or not bool(self.torch_cuda.get("cuda_available")):
            return "cpu_only"
        if self.recommended_profile == "local_gpu" and self.gpu_validation_status == "ready":
            return "gpu_ready"
        return "cuda_available_deps_missing"


_MEMORY_UNIT_MULTIPLIERS: dict[str, int] = {
    "": 1,
    "b": 1,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
}
_MEMORY_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*$")


def _parse_memory_total_bytes(value: str | None) -> int | None:
    if value is None or not isinstance(value, str):
        return None
    match = _MEMORY_RE.fullmatch(value)
    if not match:
        return None
    number_text, unit = match.groups()
    multiplier = _MEMORY_UNIT_MULTIPLIERS.get(unit.lower())
    if multiplier is None:
        return None
    try:
        number = float(number_text)
    except ValueError:
        return None
    result = number * multiplier
    if result < 0 or result != int(result):
        return None
    return int(result)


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


def _none_if_blank(value: str | None) -> str | None:
    return value if value else None


def detect_nvidia_gpus() -> list[GpuInfo]:
    """Query local NVIDIA GPUs using nvidia-smi with shell=False."""
    nvidia_smi = which_tool("nvidia-smi")
    if not nvidia_smi:
        return []

    output = _run_probe(
        [
            nvidia_smi,
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv,noheader",
        ]
    )
    if not output:
        return []

    gpus: list[GpuInfo] = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if not parts or not any(parts):
            continue
        if len(parts) >= 4:
            index_value = parts[0]
            name_idx, memory_idx, driver_idx = 1, 2, 3
            index = int(index_value) if index_value.isdigit() else None
        elif len(parts) == 3:
            name_idx, memory_idx, driver_idx = 0, 1, 2
            index = None
        elif len(parts) == 2:
            name_idx, memory_idx, driver_idx = 0, 1, 2
            index = None
        else:
            name_idx, memory_idx, driver_idx = 0, 1, 2
            index = None
        name = parts[name_idx] if name_idx < len(parts) else ""
        memory_total = _none_if_blank(parts[memory_idx]) if memory_idx < len(parts) else None
        driver_version = _none_if_blank(parts[driver_idx]) if driver_idx < len(parts) else None
        gpus.append(GpuInfo(index=index, name=name, memory_total=memory_total, driver_version=driver_version))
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


def detect_package_version(name: str) -> str | None:
    """Return installed distribution version metadata without importing the package."""
    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
    return version if version else None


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

    ns_train_available = bool(tools.get("ns-train") and tools["ns-train"].available)
    ns_eval_available = bool(tools.get("ns-eval") and tools["ns-eval"].available)
    gpu_ready = bool(gpus) and bool(torch_cuda.get("cuda_available")) and ns_train_available and ns_eval_available
    recommended_profile: Literal["local_gpu", "cpu_development"] = (
        "local_gpu" if gpu_ready else "cpu_development"
    )
    gpu_validation_status: Literal["ready", "PENDING_GPU_VALIDATION"] = (
        "ready" if gpu_ready else "PENDING_GPU_VALIDATION"
    )

    torch_version = torch_cuda.get("version") if isinstance(torch_cuda.get("version"), str) and torch_cuda.get("version") else None
    cuda_runtime_version = (
        torch_cuda.get("cuda_version") if isinstance(torch_cuda.get("cuda_version"), str) and torch_cuda.get("cuda_version") else None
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
        torch_version=torch_version,
        cuda_runtime_version=cuda_runtime_version,
        nerfstudio_version=detect_package_version("nerfstudio"),
        gsplat_version=detect_package_version("gsplat"),
    )
