"""Wall-clock, memory, GPU, and artifact-size telemetry."""

from __future__ import annotations

import importlib
import os
import time
from pathlib import Path
import psutil


def _cuda_available() -> bool:
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return False
    cuda = getattr(torch, "cuda", None)
    return bool(cuda is not None and cuda.is_available())


def _gpu_memory_bytes() -> int | None:
    if not _cuda_available():
        return None
    torch = importlib.import_module("torch")
    value = int(torch.cuda.max_memory_allocated())
    return max(0, value)


def _rss_bytes() -> int:
    process = psutil.Process(os.getpid())
    total = int(process.memory_info().rss)
    try:
        children = process.children(recursive=True)
    except psutil.Error:
        return total
    for child in children:
        try:
            total += int(child.memory_info().rss)
        except psutil.Error:
            continue
    return total


def _file_size(path: Path) -> int:
    if path.is_symlink():
        return path.lstat().st_size
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    if path.is_dir():
        total = 0
        for child in path.rglob("*"):
            if child.is_file() and not child.is_symlink():
                total += int(child.stat().st_size)
        return total
    return 0


def _artifact_disk_bytes(paths: list[Path]) -> int:
    return sum(_file_size(Path(path)) for path in paths)


class ProcessMonitor:
    """Context manager recording elapsed wall time, peak RSS, peak GPU memory, and artifact bytes."""

    def __init__(self, artifact_paths: list[Path] | None = None):
        self.artifact_paths: list[Path] = [Path(path) for path in (artifact_paths or [])]
        self.duration_seconds: float | None = None
        self.peak_rss_bytes: int = 0
        self.peak_ram_bytes: int = 0
        self.peak_gpu_memory_bytes: int | None = None
        self.artifact_disk_bytes: int = 0
        self._started_perf: float | None = None

    @property
    def peak_memory_bytes(self) -> int:
        return self.peak_rss_bytes

    def add_artifact(self, path: Path) -> None:
        self.artifact_paths.append(Path(path))

    def start(self) -> None:
        self._started_perf = time.perf_counter()
        self.duration_seconds = None
        self.peak_rss_bytes = 0
        self.peak_ram_bytes = 0
        self.peak_gpu_memory_bytes = None
        self.artifact_disk_bytes = 0
        if _cuda_available():
            torch = importlib.import_module("torch")
            torch.cuda.reset_peak_memory_stats()
        self.sample()

    def sample(self) -> None:
        current_rss = _rss_bytes()
        self.peak_rss_bytes = max(self.peak_rss_bytes, current_rss)
        self.peak_ram_bytes = self.peak_rss_bytes
        gpu_memory = _gpu_memory_bytes()
        if gpu_memory is None:
            self.peak_gpu_memory_bytes = None if not _cuda_available() else self.peak_gpu_memory_bytes
        else:
            self.peak_gpu_memory_bytes = max(self.peak_gpu_memory_bytes or 0, gpu_memory)

    def stop(self) -> dict[str, float | int | None]:
        if self._started_perf is None:
            raise RuntimeError("ProcessMonitor was not started")
        self.sample()
        self.duration_seconds = max(0.0, time.perf_counter() - self._started_perf)
        self.artifact_disk_bytes = _artifact_disk_bytes(self.artifact_paths)
        return self.snapshot()

    def snapshot(self) -> dict[str, float | int | None]:
        return {
            "duration_seconds": self.duration_seconds,
            "peak_rss_bytes": self.peak_rss_bytes,
            "peak_ram_bytes": self.peak_ram_bytes,
            "peak_gpu_memory_bytes": self.peak_gpu_memory_bytes,
            "artifact_disk_bytes": self.artifact_disk_bytes,
        }

    @property
    def metrics(self) -> dict[str, float | int | None]:
        return self.snapshot()

    def __enter__(self) -> ProcessMonitor:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        self.stop()
        return False
