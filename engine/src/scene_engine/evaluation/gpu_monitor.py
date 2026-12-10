"""Per-GPU VRAM sampling for subprocesses; unavailable measurements remain None."""

from __future__ import annotations

import shutil
import subprocess
import threading

MIB_TO_BYTES = 1024**2


def _parse_index(value: str) -> int | None:
    try:
        parsed = int(value.strip(), 10)
    except (ValueError, TypeError):
        return None
    return parsed if parsed >= 0 else None


def _parse_mib(value: str) -> int | None:
    try:
        parsed = int(value.strip(), 10)
    except (ValueError, TypeError):
        return None
    return parsed if parsed >= 0 else None


def parse_nvidia_smi_memory(output: str) -> dict[int, int]:
    """Parse `nvidia-smi ... memory.used,nounits` MiB output into physical-index -> peak-ready bytes."""
    samples: dict[int, int] = {}
    if not isinstance(output, str):
        return samples
    for raw_line in output.splitlines():
        if not raw_line.strip():
            continue
        parts = [part.strip() for part in raw_line.split(",")]
        if len(parts) != 2:
            continue
        physical_index = _parse_index(parts[0])
        memory_used_mib = _parse_mib(parts[1])
        if physical_index is None or memory_used_mib is None:
            continue
        samples[physical_index] = memory_used_mib * MIB_TO_BYTES
    return samples


class GpuMemorySampler:
    """Background `nvidia-smi` sampler returning per-physical-GPU peak used bytes."""

    def __init__(self, interval_seconds: float = 1.0):
        if interval_seconds <= 0.0:
            raise ValueError("interval_seconds must be positive")
        self.interval_seconds = float(interval_seconds)
        self._peaks: dict[int, int] = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._started = False

    def _sample_once(self) -> dict[int, int]:
        nvidia_smi = shutil.which("nvidia-smi")
        if not nvidia_smi:
            return {}
        try:
            result = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=index,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                shell=False,
                check=False,
                capture_output=True,
                text=True,
                timeout=5.0,
            )
        except (OSError, subprocess.SubprocessError):
            return {}
        if result.returncode != 0:
            return {}
        try:
            return parse_nvidia_smi_memory(result.stdout or "")
        except Exception:
            return {}

    def _record(self, current: dict[int, int]) -> None:
        if not isinstance(current, dict):
            return
        with self._lock:
            for raw_index, raw_value in current.items():
                try:
                    physical_index = int(raw_index)
                    value = int(raw_value)
                except (TypeError, ValueError, OverflowError):
                    continue
                if isinstance(raw_index, bool) or isinstance(raw_value, bool) or physical_index < 0 or value < 0:
                    continue
                if physical_index != raw_index or value != raw_value:
                    continue
                previous = self._peaks.get(physical_index)
                if previous is None or value > previous:
                    self._peaks[physical_index] = value

    def _sample_safely(self) -> None:
        try:
            self._record(self._sample_once())
        except Exception:
            return

    def _sample_loop(self) -> None:
        while not self._stop_event.is_set():
            self._sample_safely()
            self._stop_event.wait(self.interval_seconds)

    def start(self) -> None:
        if self._started:
            return
        self._stop_event.clear()
        with self._lock:
            self._peaks = {}
        self._sample_safely()
        self._thread = threading.Thread(target=self._sample_loop, name="scene-engine-gpu-memory-sampler", daemon=True)
        self._thread.start()
        self._started = True

    def stop(self) -> dict[int, int]:
        if not self._started:
            return {}
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            try:
                thread.join()
            except Exception:
                pass
        self._thread = None
        self._sample_safely()
        self._started = False
        with self._lock:
            return dict(self._peaks)

    def peak_bytes(self, physical_index: int) -> int | None:
        if isinstance(physical_index, bool):
            return None
        try:
            key = int(physical_index)
        except (TypeError, ValueError, OverflowError):
            return None
        if key < 0 or key != physical_index:
            return None
        with self._lock:
            return self._peaks.get(key)
