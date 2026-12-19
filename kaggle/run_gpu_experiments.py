#!/usr/bin/env python3
"""Phase 1.5 Kaggle GPU experiment runner for ANNaDL 3D scene reconstruction.

Runs nerfacto and splatfacto on Mip-NeRF 360 Room on Kaggle (2x Tesla T4).

This is a standalone script in ``kaggle/``. It imports the reconstruction
engine's contracts/helpers when the repository is on PYTHONPATH (the engine
``src`` tree is added relative to this file) and falls back to minimal local
shapes otherwise. It never imports backend/worker/apps/FastAPI/SQLAlchemy.

Preflight verifies the required GPU environment and exits nonzero on any
missing item; there is no silent CPU fallback and no fabricated results.
All subprocesses use argument lists (``shell=False``). Manifests are written
atomically (temp file + ``os.replace``).

Usage (Kaggle, GPU T4 x2, internet enabled):
    python kaggle/run_gpu_experiments.py
    python kaggle/run_gpu_experiments.py --skip-download --data-dir /kaggle/working/data
    python kaggle/run_gpu_experiments.py --data-url <public mipnerf360 room archive> --smoke-only
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = REPO_ROOT / "engine" / "src"
if ENGINE_SRC.is_dir() and str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))

# ---------------------------------------------------------------------------
# Engine contracts / helpers (preferred). Fall back to local shapes if the
# engine is not importable on this PYTHONPATH.
# ---------------------------------------------------------------------------
HAS_SCENE_ENGINE = False
try:
    from scene_engine.contracts.io import atomic_write_json  # type: ignore[assignment]
    from scene_engine.camera.colmap import (  # type: ignore[assignment]
        export_colmap_transforms,
        run_colmap_sfm,
    )
    from scene_engine.evaluation.gpu_monitor import GpuMemorySampler  # type: ignore[assignment]
    from scene_engine.hardware import inspect_environment  # type: ignore[assignment]
    HAS_SCENE_ENGINE = True
except Exception:  # pragma: no cover - engine absent on this PYTHONPATH
    HAS_SCENE_ENGINE = False


def _local_atomic_write_json(path: Path, payload: Any) -> None:
    """Atomic JSON write: temp file in same dir, fsync, os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(payload, "model_dump_json"):
        serialized = payload.model_dump_json(indent=2)  # type: ignore[attr-defined]
    else:
        serialized = json.dumps(payload, indent=2, allow_nan=False)
    if not serialized.endswith("\n"):
        serialized += "\n"
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp = Path(handle.name)
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        if tmp is not None and tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


if not HAS_SCENE_ENGINE:
    atomic_write_json = _local_atomic_write_json  # type: ignore[assignment]


class _LocalGpuMemorySampler:
    """Minimal per-physical-GPU VRAM peak sampler (fallback mirror of engine)."""

    MIB_TO_BYTES = 1024 ** 2

    def __init__(self, interval_seconds: float = 1.0):
        if interval_seconds <= 0.0:
            raise ValueError("interval_seconds must be positive")
        self.interval_seconds = float(interval_seconds)
        self._peaks: dict[int, int] = {}
        self._stop = False
        self._thread = None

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
        samples: dict[int, int] = {}
        for line in (result.stdout or "").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 2:
                continue
            try:
                idx = int(parts[0])
                mib = int(parts[1])
            except ValueError:
                continue
            if idx < 0 or mib < 0:
                continue
            samples[idx] = mib * self.MIB_TO_BYTES
        return samples

    def _record(self, current: dict[int, int]) -> None:
        for idx, value in current.items():
            prev = self._peaks.get(idx)
            if prev is None or value > prev:
                self._peaks[idx] = value

    def _loop(self) -> None:
        while not self._stop:
            try:
                self._record(self._sample_once())
            except Exception:
                pass
            time.sleep(self.interval_seconds)

    def start(self) -> None:
        import threading

        self._stop = False
        self._peaks = {}
        self._record(self._sample_once())
        self._thread = threading.Thread(target=self._loop, daemon=True, name="gpu-memory-sampler")
        self._thread.start()

    def stop(self) -> dict[int, int]:
        self._stop = True
        if self._thread is not None:
            try:
                self._thread.join()
            except Exception:
                pass
        self._thread = None
        try:
            self._record(self._sample_once())
        except Exception:
            pass
        return dict(self._peaks)

    def peak_bytes(self, physical_index: int) -> int | None:
        return self._peaks.get(int(physical_index))


if not HAS_SCENE_ENGINE:
    GpuMemorySampler = _LocalGpuMemorySampler  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SCENE_NAME = "mipnerf360_room"
DEFAULT_DATA_URL = None  # operator-provided via --data-url (no fabricated download URL)
SMOKE_ITERS = 100
REAL_ITERS = 500
SMOKE_STRIDE = 8
LEDGER_NAME = "phase1_5_ledger.json"
TRAIN_TIMEOUT_SECONDS = 3600


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tool_version(path: str | None, args: list[str]) -> str | None:
    """First non-empty line of a tool's version output; None when unavailable."""
    if not path:
        return None
    try:
        result = subprocess.run(
            [path, *args],
            shell=False,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = (result.stdout or result.stderr or "").strip()
    if not output:
        return None
    for line in output.splitlines():
        if line.strip():
            return line.strip()
    return None


def _nvcc_version(nvcc_path: str | None) -> str | None:
    if not nvcc_path:
        return None
    try:
        result = subprocess.run(
            [nvcc_path, "--version"],
            shell=False,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    import re

    match = re.search(r"release\s+(\d+)\.(\d+)", (result.stdout or "") + "\n" + (result.stderr or ""))
    return f"{match.group(1)}.{match.group(2)}" if match else None


def _parse_physical_gpus() -> list[dict[str, Any]]:
    """Physical GPU inventory from nvidia-smi (independent of CUDA_VISIBLE_DEVICES)."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []
    try:
        result = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=index,name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            shell=False,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    gpus: list[dict[str, Any]] = []
    for line in (result.stdout or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or not any(parts):
            continue
        try:
            index = int(parts[0])
        except ValueError:
            continue
        gpus.append(
            {
                "physical_index": index,
                "name": parts[1],
                "memory_total": parts[2],
                "driver_version": parts[3],
            }
        )
    gpus.sort(key=lambda g: g["physical_index"])
    return gpus


def _extract_metrics(payload: Any) -> dict[str, float]:
    """Recursively collect real, finite PSNR/SSIM/LPIPS values from a JSON payload."""
    wanted = {"psnr", "ssim", "lpips"}
    found: dict[str, float] = {}

    def visit(value: Any, key: str | None) -> None:
        if isinstance(value, dict):
            for child_key, child_value in value.items():
                visit(child_value, str(child_key))
        elif isinstance(value, list):
            for child in value:
                visit(child, key)
        elif (
            key
            and key.lower() in wanted
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            found[key.lower().removeprefix("average_")] = float(value)

    visit(payload, None)
    return found


def _parse_vram_mib(memory_total: str | None) -> int | None:
    """Parse nvidia-smi 'memory.total' string (e.g. '15360 MiB') to MiB int."""
    if not memory_total:
        return None
    try:
        return int(str(memory_total).split()[0])
    except (ValueError, IndexError):
        return None


def _find_file(output_dir: Path, names: list[str]) -> Path | None:
    for name in names:
        match = output_dir / name
        if match.is_file():
            return match
    for match in sorted(output_dir.rglob("*")):
        if match.is_file() and match.name in names:
            return match
    return None


def _find_latest_checkpoint(output_dir: Path) -> Path | None:
    checkpoints = sorted(output_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime)
    if not checkpoints:
        return None
    # Prefer the checkpoint with the highest training step in its name.
    import re

    best: Path | None = None
    best_step = -1
    for path in checkpoints:
        m = re.search(r"step-(\d+)", path.name)
        step = int(m.group(1)) if m else -1
        if step > best_step:
            best_step = step
            best = path
    return best or checkpoints[-1]


def _relative_to_repo(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# Preflight environment verification
# ---------------------------------------------------------------------------
def verify_environment() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Confirm every required Kaggle GPU item; record versions; exit nonzero if missing."""
    errors: list[str] = []
    versions: dict[str, Any] = {}

    # Python.
    py_info = sys.version_info
    versions["python"] = sys.version
    if py_info[:3] != (3, 11, 17):
        errors.append(f"python: expected 3.11.17, found {py_info[0]}.{py_info[1]}.{py_info[2]}")

    # Torch + CUDA.
    torch_version: str | None = None
    cuda_runtime: str | None = None
    cuda_available = False
    try:
        import torch  # type: ignore[import]

        torch_version = getattr(torch, "__version__", None)
        version_mod = getattr(torch, "version", None)
        cuda_runtime = getattr(version_mod, "cuda", None)
        cuda_mod = getattr(torch, "cuda", None)
        cuda_available = bool(cuda_mod is not None and cuda_mod.is_available())
    except ImportError as exc:
        errors.append(f"torch: not importable: {exc}")
    versions["torch"] = torch_version
    versions["cuda_runtime"] = cuda_runtime
    if cuda_runtime != "13.0":
        errors.append(f"torch cuda runtime: expected '13.0', found {cuda_runtime!r}")
    if not cuda_available:
        errors.append("torch.cuda.is_available() is False")

    # Nerfstudio / gsplat importable.
    nerfstudio_version: str | None = None
    try:
        import nerfstudio  # type: ignore[import]

        nerfstudio_version = getattr(nerfstudio, "__version__", None) or importlib.metadata.version(
            "nerfstudio"
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        errors.append(f"nerfstudio: not importable: {exc}")
    versions["nerfstudio"] = nerfstudio_version

    gsplat_version: str | None = None
    try:
        import gsplat  # type: ignore[import]

        gsplat_version = getattr(gsplat, "__version__", None) or importlib.metadata.version("gsplat")
    except Exception as exc:  # pragma: no cover - environment dependent
        errors.append(f"gsplat: not importable: {exc}")
    versions["gsplat"] = gsplat_version

    # External tools on PATH.
    colmap_path = shutil.which("colmap")
    ffmpeg_path = shutil.which("ffmpeg")
    nvcc_path = shutil.which("nvcc")
    nvidia_smi_path = shutil.which("nvidia-smi")
    versions["colmap"] = _tool_version(colmap_path, ["-h"]) if colmap_path else None
    versions["ffmpeg"] = _tool_version(ffmpeg_path, ["-version"]) if ffmpeg_path else None
    versions["nvcc"] = _nvcc_version(nvcc_path)
    if not colmap_path:
        errors.append("colmap: not found on PATH")
    if not ffmpeg_path:
        errors.append("ffmpeg: not found on PATH")
    if not nvidia_smi_path:
        errors.append("nvidia-smi: not found on PATH")
    versions["driver"] = None

    # Physical GPUs (independent of CUDA_VISIBLE_DEVICES).
    gpus = _parse_physical_gpus()
    if gpus:
        versions["driver"] = gpus[0]["driver_version"]
        versions["nvidia_smi"] = "present"
    else:
        versions["nvidia_smi"] = "absent"

    if not nvidia_smi_path:
        gpus = []
    t4_count = sum(1 for g in gpus if "T4" in g["name"])
    if len(gpus) != 2:
        errors.append(f"nvidia-smi: expected 2 physical GPUs, found {len(gpus)}")
    if t4_count != 2:
        errors.append(f"nvidia-smi: expected 2 Tesla T4 GPUs, found {t4_count} T4(s)")

    # Nerfstudio CLI tools required for training/eval/export.
    for tool in ("ns-train", "ns-eval", "ns-export"):
        tool_path = shutil.which(tool)
        versions[tool] = _tool_version(tool_path, ["--version"]) if tool_path else None
        if not tool_path:
            errors.append(f"{tool}: not found on PATH")

    # tiny-cuda-nn status (blocked on Kaggle; recorded, not treated as required).
    tinycudann_available = False
    tinycudann_version: str | None = None
    for dist in ("tinycudann", "tiny-cuda-nn"):
        try:
            tinycudann_version = importlib.metadata.version(dist)
            if tinycudann_version:
                tinycudann_available = True
                break
        except importlib.metadata.PackageNotFoundError:
            continue
    versions["tinycudann"] = tinycudann_version

    if errors:
        for err in errors:
            print(f"PREFLIGHT FAILED: {err}", file=sys.stderr)
        report = {
            "software_versions": versions,
            "physical_gpus": gpus,
            "tinycudann_available": tinycudann_available,
            "errors": errors,
        }
        print(json.dumps(report, indent=2))
        raise SystemExit(1)

    return versions, gpus


def build_hardware_info(versions: dict[str, Any], gpus: list[dict[str, Any]]) -> dict[str, Any]:
    """Hardware snapshot recorded alongside each run (no psutil dependency)."""
    import platform

    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "python_version": versions.get("python"),
        "cpu_cores": os.cpu_count() or 1,
        "gpus": [
            {
                "physical_index": g["physical_index"],
                "name": g["name"],
                "memory_total": g["memory_total"],
                "driver_version": g["driver_version"],
            }
            for g in gpus
        ],
        "device": "cuda",
        "torch_version": versions.get("torch"),
        "cuda_runtime": versions.get("cuda_runtime"),
        "recommended_profile": "local_gpu",
        "gpu_validation_status": "ready",
    }


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------
def _has_images(data_dir: Path) -> bool:
    images_dir = data_dir / "images"
    if not images_dir.is_dir():
        return False
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return any(p.is_file() and p.suffix.lower() in exts for p in images_dir.iterdir())


def _download_dataset(url: str, dest_dir: Path) -> None:
    """Stream-download an archive to a temp file, atomically rename, then extract."""
    import urllib.request

    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / "dataset_archive.bin"
    tmp_archive = dest_dir / ".dataset_archive.tmp"
    try:
        with urllib.request.urlopen(url, timeout=30) as response, open(tmp_archive, "wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp_archive, archive)
    except Exception:
        if tmp_archive.exists():
            tmp_archive.unlink(missing_ok=True)
        raise
    if not archive.is_file() or archive.stat().st_size == 0:
        raise RuntimeError(f"downloaded archive is empty or missing: {archive}")
    _extract_archive(archive, dest_dir)


def _extract_archive(archive: Path, dest_dir: Path) -> None:
    name = archive.name.lower()
    if name.endswith((".tar.gz", ".tgz")):
        import tarfile

        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(dest_dir)
    elif name.endswith(".tar"):
        import tarfile

        with tarfile.open(archive, "r:") as tar:
            tar.extractall(dest_dir)
    elif name.endswith(".zip"):
        import zipfile

        with zipfile.ZipFile(archive) as zip_ref:
            zip_ref.extractall(dest_dir)
    # Unknown extension: leave the archive in place; caller validates images.


def _prepare_dataset(
    args: argparse.Namespace,
) -> tuple[Path, Path, Path, dict[str, Any], int, int]:
    """Return (data_dir, full_dataset_dir, smoke_subset_dir, colmap_summary, total, registered)."""
    data_dir = Path(args.data_dir).expanduser()
    images_dir = data_dir / "images"

    if not args.skip_download:
        if not _has_images(data_dir):
            if not args.data_url:
                raise SystemExit(
                    "No images found in --data-dir and --data-url was not provided. "
                    "Pass --data-url <public mipnerf360 room archive> or --skip-download "
                    "if data is already present."
                )
            print(f"Downloading dataset from {args.data_url} ...")
            _download_dataset(args.data_url, data_dir)
            print("Download complete.")
        else:
            print(f"Using existing dataset in {data_dir} (--skip-download or data present).")
    else:
        print(f"--skip-download: using existing dataset in {data_dir}.")

    if not _has_images(data_dir):
        raise SystemExit(f"No images found in {images_dir}; cannot prepare dataset.")

    colmap_output_dir = data_dir / "colmap"
    colmap_summary: dict[str, Any] = {
        "executed": False,
        "succeeded": False,
        "registered_images": 0,
        "total_images": 0,
        "sparse_points": None,
        "log_path": None,
        "error_message": None,
    }
    total_images = 0
    registered_images = 0

    if not args.skip_colmap:
        print("Running COLMAP SfM (feature_extractor, exhaustive_matcher, mapper) ...")
        try:
            if HAS_SCENE_ENGINE:
                summary = run_colmap_sfm(images_dir, colmap_output_dir, min_registered_ratio=0.5)
                colmap_summary = {
                    "executed": True,
                    "succeeded": bool(summary.succeeded),
                    "registered_images": int(summary.registered_images),
                    "total_images": int(summary.total_images),
                    "sparse_points": int(summary.sparse_points) if summary.sparse_points is not None else None,
                    "log_path": summary.log_path,
                    "error_message": summary.error_message,
                }
                total_images = int(summary.total_images)
                registered_images = int(summary.registered_images)
            else:
                total_images, registered_images = _run_colmap_fallback(images_dir, colmap_output_dir)
                colmap_summary = {
                    "executed": True,
                    "succeeded": registered_images > 0,
                    "registered_images": registered_images,
                    "total_images": total_images,
                    "log_path": "colmap.log",
                }
            print(
                f"COLMAP: registered {registered_images}/{total_images} images."
            )
        except Exception as exc:  # pragma: no cover - environment dependent
            colmap_summary["error_message"] = str(exc)
            print(f"COLMAP failed: {exc}", file=sys.stderr)
            raise
    else:
        print("--skip-colmap: skipping COLMAP SfM.")

    # Convert COLMAP -> Nerfstudio transforms.json (images/ + transforms.json dataset).
    transforms_path = data_dir / "transforms.json"
    if not transforms_path.is_file():
        print("Exporting COLMAP poses to transforms.json ...")
        if HAS_SCENE_ENGINE:
            export_colmap_transforms(colmap_output_dir, images_dir, data_dir)
        else:
            _export_transforms_fallback(colmap_output_dir, images_dir, data_dir)
    else:
        print("transforms.json already present; keeping it.")

    # Deterministic image subset for smoke test: every SMOKE_STRIDE-th frame.
    all_images = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    subset_dir = data_dir / "subsets" / f"every{SMOKE_STRIDE}"
    subset_images_dir = subset_dir / "images"
    subset_dir.mkdir(parents=True, exist_ok=True)
    subset_images_dir.mkdir(parents=True, exist_ok=True)

    selected = all_images[:: SMOKE_STRIDE] if SMOKE_STRIDE > 0 else list(all_images)
    for src in selected:
        dst = subset_images_dir / src.name
        if not dst.exists():
            try:
                os.symlink(src.resolve(), dst)
            except OSError:
                shutil.copy2(src, dst)

    # Subset transforms.json: keep only selected frames, reuse full-dataset intrinsics.
    full_transforms = json.loads((data_dir / "transforms.json").read_text(encoding="utf-8"))
    selected_names = {p.name for p in selected}
    subset_frames = [
        frame for frame in full_transforms.get("frames", []) if Path(frame["file_path"]).name in selected_names
    ]
    subset_transforms = {k: v for k, v in full_transforms.items() if k != "frames"}
    subset_transforms["frames"] = subset_frames
    # transforms.json paths are dataset-relative, so the subset needs its own copy of
    # the point cloud (or no reference at all) for splatfacto to load it.
    ply_name = subset_transforms.get("ply_file_path")
    if isinstance(ply_name, str) and ply_name:
        source_ply = data_dir / ply_name
        if source_ply.is_file():
            shutil.copy2(source_ply, subset_dir / ply_name)
        else:
            subset_transforms.pop("ply_file_path")
    (subset_dir / "transforms.json").write_text(json.dumps(subset_transforms, indent=2), encoding="utf-8")

    subset_manifest = {
        "scene": SCENE_NAME,
        "subset_tag": f"every{SMOKE_STRIDE}",
        "stride": SMOKE_STRIDE,
        "total_images": len(all_images),
        "retained_images": len(selected),
        "selection_policy": "every_nth_deterministic",
        "selected_filenames": [p.name for p in selected],
        "subset_hash": hashlib.sha256("".join(p.name for p in selected).encode("utf-8")).hexdigest(),
        "transforms_path": str((subset_dir / "transforms.json").relative_to(data_dir)),
        "images_dir": str((subset_images_dir).relative_to(data_dir)),
    }
    atomic_write_json(subset_dir / "subset_manifest.json", subset_manifest)
    print(
        f"Subset: {len(selected)}/{len(all_images)} images (every {SMOKE_STRIDE}-th) -> {subset_dir}"
    )
    return data_dir, data_dir, subset_dir, colmap_summary, len(all_images), registered_images


# ---------------------------------------------------------------------------
# COLMAP fallbacks (only when scene_engine is unavailable)
# ---------------------------------------------------------------------------
def _run_colmap_fallback(images_dir: Path, output_dir: Path) -> tuple[int, int]:
    colmap = shutil.which("colmap")
    if colmap is None:
        raise RuntimeError("colmap not found on PATH")
    output_dir.mkdir(parents=True, exist_ok=True)
    database_path = output_dir / "database.db"
    sparse_dir = output_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    logs: list[str] = []
    for stage, command in (
        (
            "feature_extractor",
            [
                colmap,
                "feature_extractor",
                "--database_path",
                str(database_path),
                "--image_path",
                str(images_dir),
                "--ImageReader.camera_model",
                "OPENCV",
                "--ImageReader.single_camera",
                "1",
            ],
        ),
        ("exhaustive_matcher", [colmap, "exhaustive_matcher", "--database_path", str(database_path)]),
        (
            "mapper",
            [
                colmap,
                "mapper",
                "--database_path",
                str(database_path),
                "--image_path",
                str(images_dir),
                "--output_path",
                str(sparse_dir),
            ],
        ),
    ):
        result = subprocess.run(command, shell=False, check=False, capture_output=True, text=True, timeout=3600)
        logs.append((result.stdout or "") + (result.stderr or ""))
        if result.returncode != 0:
            raise RuntimeError(f"COLMAP {stage} failed (exit {result.returncode}): {(result.stderr or result.stdout or '').strip()}")
    (output_dir / "colmap.log").write_text("\n".join(logs), encoding="utf-8")
    # Count registered images from images.bin / images.txt.
    model_dir = sparse_dir
    if not (model_dir / "images.bin").is_file() and not (model_dir / "images.txt").is_file():
        for candidate in sorted(sparse_dir.iterdir()):
            if candidate.is_dir() and ((candidate / "images.bin").is_file() or (candidate / "images.txt").is_file()):
                model_dir = candidate
                break
    registered = 0
    if (model_dir / "images.bin").is_file():
        import struct

        data = (model_dir / "images.bin").read_bytes()
        if len(data) >= 8:
            registered = struct.unpack_from("<Q", data, 0)[0]
    elif (model_dir / "images.txt").is_file():
        lines = [
            line
            for line in (model_dir / "images.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        registered = len(lines) // 2
    return len(list(images_dir.iterdir())), registered


def _export_transforms_fallback(colmap_output_dir: Path, images_dir: Path, dataset_dir: Path) -> None:
    """Minimal COLMAP->transforms.json fallback mirroring engine conventions."""
    import math
    import struct

    colmap_root = Path(colmap_output_dir).resolve()
    images_root = Path(images_dir).resolve()
    dataset_root = Path(dataset_dir).resolve()
    sparse_dir = colmap_root / "sparse"
    model_dir = sparse_dir
    if not (model_dir / "cameras.bin").is_file():
        for candidate in sorted(sparse_dir.iterdir()):
            if candidate.is_dir() and (candidate / "cameras.bin").is_file() and (candidate / "images.bin").is_file():
                model_dir = candidate
                break
    cameras_path = model_dir / "cameras.bin"
    images_path = model_dir / "images.bin"
    data = cameras_path.read_bytes()
    num_cameras = struct.unpack_from("<Q", data, 0)[0]
    pos = 8
    cameras: dict[int, dict[str, Any]] = {}
    CAMERA_MODEL_NUM_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
    for _ in range(num_cameras):
        camera_id = struct.unpack_from("<I", data, pos)[0]
        model_id = struct.unpack_from("<i", data, pos + 4)[0]
        width = struct.unpack_from("<Q", data, pos + 8)[0]
        height = struct.unpack_from("<Q", data, pos + 16)[0]
        pos += 24
        param_count = CAMERA_MODEL_NUM_PARAMS[model_id]
        params = list(struct.unpack_from(f"<{param_count}d", data, pos))
        pos += param_count * 8
        cameras[int(camera_id)] = {"model_id": model_id, "width": int(width), "height": int(height), "params": params}

    image_data = images_path.read_bytes()
    num_images = struct.unpack_from("<Q", image_data, 0)[0]
    pos = 8
    records: list[dict[str, Any]] = []
    for _ in range(num_images):
        image_id = struct.unpack_from("<I", image_data, pos)[0]
        qvec = list(struct.unpack_from("<4d", image_data, pos + 4))
        tvec = list(struct.unpack_from("<3d", image_data, pos + 36))
        camera_id = struct.unpack_from("<I", image_data, pos + 60)[0]
        pos += 64
        name_end = image_data.find(b"\x00", pos)
        name = image_data[pos:name_end].decode("utf-8")
        pos = name_end + 1
        num_points = struct.unpack_from("<Q", image_data, pos)[0]
        pos += 8 + num_points * 24
        records.append({"image_id": image_id, "qvec": qvec, "tvec": tvec, "camera_id": camera_id, "name": name})

    def quaternion_rotation(qvec):
        import numpy as np

        q = np.asarray(qvec, dtype=np.float64)
        q = q / float(np.linalg.norm(q))
        qw, qx, qy, qz = q
        return np.array(
            [
                [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
            ],
            dtype=np.float64,
        )

    def c2w_cv_to_opengl(c2w_cv):
        import numpy as np

        flip = np.diag([1.0, -1.0, -1.0, 1.0])
        return flip @ c2w_cv @ flip

    camera = cameras[records[0]["camera_id"]]
    model_id = camera["model_id"]
    params = camera["params"]
    if model_id == 0:
        fl_x = fl_y = params[0]
        cx, cy = params[1], params[2]
    elif model_id in {1, 4, 5, 6, 10}:
        fl_x, fl_y, cx, cy = params[:4]
    else:
        fl_x = fl_y = params[0]
        cx, cy = params[1], params[2]

    frames = []
    for record in sorted(records, key=lambda r: r["name"]):
        w2c = np.eye(4)
        w2c[:3, :3] = quaternion_rotation(record["qvec"])
        w2c[:3, 3] = record["tvec"]
        c2w_cv = np.linalg.inv(w2c)
        c2w_gl = c2w_cv_to_opengl(c2w_cv)
        frames.append({"file_path": f"images/{record['name']}", "transform_matrix": c2w_gl.tolist()})

    payload = {
        "w": camera["width"],
        "h": camera["height"],
        "fl_x": float(fl_x),
        "fl_y": float(fl_y),
        "cx": float(cx),
        "cy": float(cy),
        "camera_model": "OPENCV",
        "camera_angle_x": 2.0 * math.atan(camera["width"] / (2.0 * fl_x)),
        "camera_angle_y": 2.0 * math.atan(camera["height"] / (2.0 * fl_y)),
        "frames": frames,
    }
    atomic_write_json(dataset_root / "transforms.json", payload)


# ---------------------------------------------------------------------------
# Training / eval / export
# ---------------------------------------------------------------------------
_LOG_TAIL_LINES = 200


def _pump_stream(stream: Any, path: Path, tail: deque[str]) -> None:
    """Append a child pipe to ``path`` line by line (flushed) and keep a bounded tail."""
    with open(path, "w", encoding="utf-8", errors="replace") as handle:
        for line in stream:
            handle.write(line)
            handle.flush()
            tail.append(line)


def _subprocess_env(physical_gpu: int) -> dict[str, str]:
    """Child env for ns-train/ns-eval/ns-export: pin one GPU and cap the CUDA JIT build.

    gsplat compiles its CUDA kernels at first use (torch JIT + ninja + nvcc). With the
    default MAX_JOBS (= vCPU count) and multi-arch codegen that build exhausts Kaggle's
    30 GB RAM, so default to 2 jobs for one arch (Tesla T4 = sm_75). Values already set
    in this process's environment win.

    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD restores the trusted-checkpoint behavior of
    ``torch.load``: PyTorch >= 2.6 defaults to ``weights_only=True``, which rejects the
    numpy scalars stored in nerfstudio checkpoints (ns-eval/ns-export). Our checkpoints
    are produced by our own runs.
    """
    max_jobs = os.environ.get("MAX_JOBS") or "2"
    return {
        "CUDA_VISIBLE_DEVICES": str(physical_gpu),
        "MAX_JOBS": max_jobs,
        "TORCH_CUDA_ARCH_LIST": os.environ.get("TORCH_CUDA_ARCH_LIST") or "7.5",
        "CMAKE_BUILD_PARALLEL_LEVEL": os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or max_jobs,
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD") or "1",
    }


def _run_command(
    command: list[str],
    env: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
    timeout: int,
) -> subprocess.CompletedProcess:
    """Run a subprocess (shell=False), streaming stdout/stderr to files as it runs.

    On timeout the whole process group is killed and ``subprocess.TimeoutExpired``
    is raised with the captured output tails attached.
    """
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            shell=False,
            env={**os.environ, **env},
            start_new_session=True,
        )
    except OSError as exc:
        stdout_path.write_text("", encoding="utf-8")
        stderr_path.write_text(str(exc) or type(exc).__name__, encoding="utf-8")
        raise
    assert process.stdout is not None and process.stderr is not None
    stdout_tail: deque[str] = deque(maxlen=_LOG_TAIL_LINES)
    stderr_tail: deque[str] = deque(maxlen=_LOG_TAIL_LINES)
    readers = [
        threading.Thread(target=_pump_stream, args=(process.stdout, stdout_path, stdout_tail), daemon=True),
        threading.Thread(target=_pump_stream, args=(process.stderr, stderr_path, stderr_tail), daemon=True),
    ]
    for reader in readers:
        reader.start()
    try:
        returncode = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise subprocess.TimeoutExpired(
            command, timeout, output="".join(stdout_tail), stderr="".join(stderr_tail)
        ) from None
    finally:
        for reader in readers:
            reader.join(timeout=10)
    return subprocess.CompletedProcess(command, returncode, "".join(stdout_tail), "".join(stderr_tail))


def run_training(
    method: str,
    data_dir: Path,
    output_dir: Path,
    iterations: int,
    physical_gpu: int,
    extra_args: list[str],
    timeout: int,
) -> dict[str, Any]:
    """Run ns-train <method> pinned to one physical GPU; record wall time + per-GPU VRAM peak."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / "logs"
    stdout_path = logs_dir / f"{method}-train.stdout.log"
    stderr_path = logs_dir / f"{method}-train.stderr.log"

    command = [
        "ns-train",
        method,
        "--data",
        str(data_dir),
        "--output-dir",
        str(output_dir),
        "--max-num-iterations",
        str(iterations),
        "--vis",
        "tensorboard",
    ]
    command.extend(extra_args)
    env = _subprocess_env(physical_gpu)

    sampler = GpuMemorySampler(interval_seconds=1.0)
    sampler.start()
    started_at = _now_iso()
    started = datetime.now(timezone.utc)
    result: subprocess.CompletedProcess | None = None
    error: str | None = None
    try:
        result = _run_command(command, env, stdout_path, stderr_path, timeout)
    except subprocess.TimeoutExpired as exc:
        error = f"ns-train timed out after {timeout} seconds"
    except FileNotFoundError as exc:
        error = f"ns-train not found on PATH: {exc}"
    except OSError as exc:
        error = f"Failed to execute ns-train: {exc}"
    finally:
        peaks = sampler.stop()
    finished = datetime.now(timezone.utc)
    finished_at = _now_iso()
    duration_seconds = (finished - started).total_seconds()

    ok = result is not None and result.returncode == 0 and error is None
    if result is not None and result.returncode != 0:
        error = (result.stderr or result.stdout or f"ns-train exited with code {result.returncode}").strip()

    config_path = _find_file(output_dir, ["config.yml", "config.yaml"])
    ckpt_path = _find_latest_checkpoint(output_dir)

    return {
        "method": method,
        "ok": ok,
        "error": error,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_seconds": duration_seconds,
        "returncode": result.returncode if result is not None else None,
        "peak_gpu_memory_bytes": {str(k): int(v) for k, v in peaks.items()},
        "config_path": str(config_path) if config_path is not None else None,
        "checkpoint_path": str(ckpt_path) if ckpt_path is not None else None,
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "command": command,
        "cuda_visible_devices": str(physical_gpu),
    }


def run_eval(config_path: Path, physical_gpu: int, timeout: int) -> dict[str, Any]:
    """Run ns-eval and return measured metrics (real values or null; never fabricated)."""
    eval_dir = Path(config_path).parent / "eval"
    eval_output = eval_dir / "eval_metrics.json"
    eval_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "ns-eval",
        "--load-config",
        str(config_path),
        "--output-path",
        str(eval_output),
    ]
    env = _subprocess_env(physical_gpu)
    logs_dir = Path(config_path).parent / "logs"
    started = datetime.now(timezone.utc)
    error: str | None = None
    try:
        result = _run_command(command, env, logs_dir / "ns-eval.stdout.log", logs_dir / "ns-eval.stderr.log", timeout)
        if result.returncode != 0:
            error = (result.stderr or result.stdout or f"ns-eval exited with code {result.returncode}").strip()
    except Exception as exc:  # pragma: no cover - environment dependent
        error = f"ns-eval failed to execute: {exc}"
        result = None
    finished = datetime.now(timezone.utc)
    metrics: dict[str, float | None] = {"psnr": None, "ssim": None, "lpips": None}
    if error is None and eval_output.is_file():
        try:
            payload = json.loads(eval_output.read_text(encoding="utf-8"))
            measured = _extract_metrics(payload)
            for name in metrics:
                if name in measured:
                    metrics[name] = measured[name]
        except (OSError, json.JSONDecodeError) as exc:
            error = f"failed to parse eval_metrics.json: {exc}"
    if not any(v is not None for v in metrics.values()) and error is None:
        error = "ns-eval produced no measurable PSNR/SSIM/LPIPS"
    return {
        "metrics": metrics,
        "duration_seconds": (finished - started).total_seconds(),
        "error": error,
        "eval_output_path": str(eval_output) if eval_output.is_file() else None,
        "cuda_visible_devices": str(physical_gpu),
    }


def run_mesh_export(config_path: Path, output_dir: Path, physical_gpu: int, timeout: int) -> dict[str, Any]:
    """Run ns-export tsdf for a nerfacto run (colored mesh PLY).

    Mirrors run_render: non-fatal, returns the failure in ``error`` instead of raising.
    ``--texture-method tsdf`` skips the heavy NeRF texture pass (the PLY carries vertex colors).
    """
    export_dir = Path(output_dir) / "export" / "mesh"
    export_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "ns-export",
        "tsdf",
        "--load-config",
        str(config_path),
        "--output-dir",
        str(export_dir),
        "--downscale-factor",
        "2",
        "--batch-size",
        "4",
        "--use-bounding-box",
        "True",
        "--texture-method",
        "tsdf",
    ]
    env = _subprocess_env(physical_gpu)
    logs_dir = Path(output_dir) / "logs"
    print(f"[mesh] start output={export_dir} gpu={physical_gpu}", flush=True)
    started = datetime.now(timezone.utc)
    error: str | None = None
    try:
        result = _run_command(
            command,
            env,
            logs_dir / "ns-export-tsdf.stdout.log",
            logs_dir / "ns-export-tsdf.stderr.log",
            timeout,
        )
        if result.returncode != 0:
            error = (result.stderr or result.stdout or f"ns-export tsdf exited with code {result.returncode}").strip()
    except Exception as exc:  # pragma: no cover - environment dependent
        error = f"ns-export tsdf failed to execute: {exc}"
    finished = datetime.now(timezone.utc)
    duration_seconds = (finished - started).total_seconds()
    mesh_path = export_dir / "tsdf_mesh.ply"
    if error is None and not mesh_path.is_file():
        error = "ns-export tsdf exited successfully but produced no tsdf_mesh.ply"
    elif error is None and mesh_path.stat().st_size == 0:
        error = "ns-export tsdf produced an empty tsdf_mesh.ply"
    size_bytes = mesh_path.stat().st_size if mesh_path.is_file() else None
    print(
        f"[mesh] end output={mesh_path} ok={error is None} duration={duration_seconds:.1f}s "
        f"size_bytes={size_bytes} error={error}",
        flush=True,
    )
    return {
        "path": str(mesh_path),
        "size_bytes": size_bytes if error is None else None,
        "duration_seconds": duration_seconds,
        "error": error,
        "cuda_visible_devices": str(physical_gpu),
    }


def export_gaussian_ply(config_path: Path, output_dir: Path, physical_gpu: int, timeout: int) -> dict[str, Any]:
    """Run ns-export gaussian-splat (splatfacto only)."""
    export_dir = Path(output_dir) / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "ns-export",
        "gaussian-splat",
        "--load-config",
        str(config_path),
        "--output-dir",
        str(export_dir),
    ]
    env = _subprocess_env(physical_gpu)
    logs_dir = Path(output_dir) / "logs"
    started = datetime.now(timezone.utc)
    error: str | None = None
    try:
        result = _run_command(command, env, logs_dir / "ns-export.stdout.log", logs_dir / "ns-export.stderr.log", timeout)
        if result.returncode != 0:
            error = (result.stderr or result.stdout or f"ns-export exited with code {result.returncode}").strip()
    except Exception as exc:  # pragma: no cover - environment dependent
        error = f"ns-export failed to execute: {exc}"
        result = None
    finished = datetime.now(timezone.utc)
    ply_path: Path | None = None
    if error is None:
        plys = sorted(Path(output_dir).rglob("*.ply"), key=lambda p: p.stat().st_mtime)
        ply_path = plys[-1] if plys else None
        if ply_path is None:
            error = "ns-export exited successfully but produced no .ply output"
    return {
        "ply_path": str(ply_path) if ply_path is not None else None,
        "error": error,
        "duration_seconds": (finished - started).total_seconds(),
        "cuda_visible_devices": str(physical_gpu),
    }


# nerfstudio's NerfstudioDataParser defaults, which this runner never overrides:
# eval_mode="fraction" with train_split_fraction=0.9, so eval has
# len(frames) - ceil(0.9 * len(frames)) poses and the rest are train poses.
TRAIN_SPLIT_FRACTION = 0.9
MIN_INTERPOLATION_POSES = 2


def _pose_split_counts(dataset_dir: Path | None) -> tuple[int, int] | None:
    """(train, eval) pose counts from transforms.json under the dataparser's default split."""
    if dataset_dir is None:
        return None
    try:
        payload = json.loads((Path(dataset_dir) / "transforms.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    frames = payload.get("frames") if isinstance(payload, dict) else None
    if not isinstance(frames, list):
        return None
    train = math.ceil(len(frames) * TRAIN_SPLIT_FRACTION)
    return train, len(frames) - train


def run_render(
    config_path: Path,
    output_dir: Path,
    physical_gpu: int,
    timeout: int,
    dataset_dir: Path | None = None,
) -> dict[str, Any]:
    """Render an interpolated camera-trajectory video with ns-render.

    Skips (recording why, never fabricating an artifact) when the dataset cannot
    provide two poses to interpolate: ns-render interpolate default is the eval
    split, so fall back to the train split when eval has fewer than 2 poses.

    Callers treat this as non-fatal: failures are returned in ``error``, never raised.
    """
    renders_dir = Path(output_dir) / "renders"
    output_path = renders_dir / "trajectory.mp4"
    pose_source = "eval"
    counts = _pose_split_counts(dataset_dir)
    if counts is not None:
        train_poses, eval_poses = counts
        if eval_poses >= MIN_INTERPOLATION_POSES:
            pose_source = "eval"
        elif train_poses >= MIN_INTERPOLATION_POSES:
            pose_source = "train"
        else:
            error = (
                f"skipped: fewer than {MIN_INTERPOLATION_POSES} interpolation poses "
                f"(train={train_poses}, eval={eval_poses})"
            )
            print(
                f"[render] end output={output_path} ok=False duration=0.0s size_bytes=None error={error}",
                flush=True,
            )
            return {
                "path": None,
                "size_bytes": None,
                "duration_seconds": 0.0,
                "error": error,
                "cuda_visible_devices": str(physical_gpu),
            }
    command = [
        "ns-render",
        "interpolate",
        "--load-config",
        str(config_path),
        "--output-path",
        str(output_path),
        "--downscale-factor",
        "2",
        "--frame-rate",
        "30",
        "--pose-source",
        pose_source,
    ]
    env = _subprocess_env(physical_gpu)
    logs_dir = Path(output_dir) / "logs"
    print(f"[render] start output={output_path} gpu={physical_gpu}", flush=True)
    started = datetime.now(timezone.utc)
    error: str | None = None
    try:
        renders_dir.mkdir(parents=True, exist_ok=True)
        result = _run_command(
            command, env, logs_dir / "ns-render.stdout.log", logs_dir / "ns-render.stderr.log", timeout
        )
        if result.returncode != 0:
            error = (result.stderr or result.stdout or f"ns-render exited with code {result.returncode}").strip()
    except Exception as exc:  # pragma: no cover - environment dependent
        error = f"ns-render failed to execute: {exc}"
    finished = datetime.now(timezone.utc)
    duration_seconds = (finished - started).total_seconds()
    if error is None and not output_path.is_file():
        error = "ns-render exited successfully but produced no trajectory.mp4"
    size_bytes = output_path.stat().st_size if output_path.is_file() else None
    print(
        f"[render] end output={output_path} ok={error is None} duration={duration_seconds:.1f}s "
        f"size_bytes={size_bytes} error={error}",
        flush=True,
    )
    return {
        "path": str(output_path),
        "size_bytes": size_bytes if error is None else None,
        "duration_seconds": duration_seconds,
        "error": error,
        "cuda_visible_devices": str(physical_gpu),
    }


# ---------------------------------------------------------------------------
# Per-experiment orchestration
# ---------------------------------------------------------------------------
def _run_relative(path: Path, run_dir: Path) -> str:
    """Artifact path relative to the run dir: the backend resolves artifacts against it."""
    p = Path(path).resolve()
    root = Path(run_dir).resolve()
    return p.relative_to(root).as_posix() if p.is_relative_to(root) else Path(path).name


def run_experiment(
    *,
    method: str,
    scene: str,
    subset_tag: str,
    dataset_dir: Path,
    iterations: int,
    physical_gpu: int,
    extra_args: list[str],
    runs_dir: Path,
    ledger_path: Path,
    ledger: dict[str, Any],
    software_versions: dict[str, Any],
    hardware_info: dict[str, Any],
    tinycudann_available: bool,
    timeout: int,
) -> dict[str, Any]:
    run_id = f"phase1_5-{scene}-{method}-{subset_tag}-{uuid.uuid4().hex[:8]}"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[experiment] start method={method} subset={subset_tag} gpu={physical_gpu} "
        f"iterations={iterations} run_id={run_id}",
        flush=True,
    )

    started_at = _now_iso()
    status = "failed"
    failure: dict[str, Any] | None = None
    warning_msgs: list[str] = []
    render_report: dict[str, Any] | None = None
    mesh_export: dict[str, Any] | None = None

    try:
        training = run_training(
            method, dataset_dir, run_dir, iterations, physical_gpu, extra_args, timeout
        )
        duration_seconds = training["duration_seconds"]
        peaks = training["peak_gpu_memory_bytes"]

        if not training["ok"]:
            status = "failed"
            failure = {
                "code": "TRAINING_FAILED",
                "message": training["error"] or f"{method} training failed",
                "details": {
                    "returncode": training["returncode"],
                    "command": training["command"],
                    "stdout_path": training["stdout_path"],
                    "stderr_path": training["stderr_path"],
                },
            }
        else:
            status = "completed"
            if training["config_path"] is None:
                warning_msgs.append("No config.yml found after successful training exit.")
            if training["checkpoint_path"] is None:
                warning_msgs.append("No checkpoint found after successful training exit.")

        # Evaluation (ns-eval) on the completed run's config.
        evaluation_report: dict[str, Any] | None = None
        metrics: dict[str, float | None] = {"psnr": None, "ssim": None, "lpips": None}
        if training["ok"] and training["config_path"]:
            eval_result = run_eval(Path(training["config_path"]), physical_gpu, timeout)
            metrics = eval_result["metrics"]
            evaluation_report = {
                "job_id": run_id,
                "method": method,
                "split": "eval",
                "duration_seconds": eval_result["duration_seconds"],
                "metrics": {k: v for k, v in metrics.items()},
                "evaluated_at": _now_utc_iso(),
                "error": eval_result["error"],
                "eval_output_path": eval_result["eval_output_path"],
            }
            if eval_result["error"]:
                warning_msgs.append(eval_result["error"])

        # Camera-trajectory render for the demo (ns-render interpolate); non-fatal.
        if training["ok"] and training["config_path"]:
            render_report = run_render(
                Path(training["config_path"]), run_dir, physical_gpu, timeout, dataset_dir=dataset_dir
            )
            if render_report["error"]:
                warning_msgs.append(f"render failed: {render_report['error']}")

        # TSDF mesh export for nerfacto (ns-export tsdf); non-fatal.
        if method == "nerfacto" and training["ok"] and training["config_path"]:
            mesh_export = run_mesh_export(Path(training["config_path"]), run_dir, physical_gpu, timeout)
            if mesh_export["error"]:
                warning_msgs.append(f"mesh export failed: {mesh_export['error']}")

        # Gaussian PLY export for splatfacto.
        ply_export: dict[str, Any] | None = None
        if method == "splatfacto" and training["ok"] and training["config_path"]:
            ply_export = export_gaussian_ply(Path(training["config_path"]), run_dir, physical_gpu, timeout)
            if ply_export["error"]:
                warning_msgs.append(ply_export["error"])

        # Artifacts.
        artifacts: list[dict[str, Any]] = []
        for kind, rel in (("config", training["config_path"]), ("checkpoint", training["checkpoint_path"])):
            if rel:
                p = Path(rel)
                artifacts.append(
                    {
                        "kind": kind,
                        "relative_path": _run_relative(p, run_dir),
                        "size_bytes": p.stat().st_size if p.is_file() else None,
                    }
                )
        for log_kind, rel in (("log", training["stdout_path"]), ("log", training["stderr_path"])):
            if rel:
                p = Path(rel)
                artifacts.append(
                    {"kind": log_kind, "relative_path": _run_relative(p, run_dir), "size_bytes": p.stat().st_size if p.is_file() else None}
                )
        if evaluation_report and evaluation_report.get("eval_output_path"):
            p = Path(evaluation_report["eval_output_path"])
            artifacts.append({"kind": "report", "relative_path": _run_relative(p, run_dir), "size_bytes": p.stat().st_size if p.is_file() else None})
        if ply_export and ply_export["ply_path"]:
            p = Path(ply_export["ply_path"])
            artifacts.append({"kind": "gaussian_ply", "relative_path": _run_relative(p, run_dir), "size_bytes": p.stat().st_size if p.is_file() else None})
        if render_report and render_report["error"] is None:
            p = Path(render_report["path"])
            relative = p.relative_to(run_dir).as_posix()
            artifacts.append({"kind": "render", "relative_path": relative, "size_bytes": render_report["size_bytes"]})
        if mesh_export and mesh_export["error"] is None:
            p = Path(mesh_export["path"])
            relative = p.relative_to(run_dir).as_posix()
            artifacts.append({"kind": "mesh", "relative_path": relative, "size_bytes": mesh_export["size_bytes"]})

        training_summary: dict[str, Any] = {
            "started_at": training["started_at"],
            "finished_at": training["finished_at"],
            "duration_seconds": duration_seconds,
            "checkpoint_path": training["checkpoint_path"],
            "config_path": training["config_path"],
            "trainer": "nerfstudio",
            "method": method,
            "shell": False,
            "physical_gpu_index": physical_gpu,
            "visible_device_index": 0,
            "peak_gpu_memory_bytes": training["peak_gpu_memory_bytes"],
            "peak_gpu_memory_bytes_note": "Per-GPU peak used bytes sampled every 1s via nvidia-smi (physical indices; CUDA_VISIBLE_DEVICES does not rename them).",
        }

        result_manifest = {
            "schema_version": "1.0",
            "job_id": run_id,
            "method": method,
            "status": status,
            "is_mock": False,
            "started_at": training["started_at"],
            "finished_at": _now_iso(),
            "input_manifest": str(dataset_dir),
            "software_versions": software_versions,
            "hardware_info": hardware_info,
            "training_summary": training_summary,
            "evaluation_report": evaluation_report,
            "metrics": {
                k: {"name": k, "value": v, "unit": "dB" if k == "psnr" else "score", "split": "eval", "measured": v is not None}
                for k, v in metrics.items()
            },
            "artifacts": artifacts,
            "warnings": warning_msgs,
            "failure": failure,
        }
        atomic_write_json(run_dir / "result_manifest.json", result_manifest)

        job_spec = {
            "schema_version": "1.0",
            "job_id": run_id,
            "method": method,
            "dataset_path": str(dataset_dir),
            "output_dir": str(run_dir),
            "config": {"max_num_iterations": iterations, "cuda_device": physical_gpu, "extra_args": extra_args},
            "evaluation_config": {},
            "device_policy": "local_gpu",
        }
        atomic_write_json(run_dir / "job.json", job_spec)

    except Exception as exc:  # pragma: no cover - environment dependent
        status = "failed"
        duration_seconds = None
        peaks = {}
        failure = {
            "code": type(exc).__name__,
            "message": str(exc) or type(exc).__name__,
            "details": {"traceback": traceback.format_exc()},
        }
        metrics = {"psnr": None, "ssim": None, "lpips": None}
        training_summary = {"duration_seconds": None}
        artifacts = []

    checked_at = _now_iso()
    entry = {
        "run_id": run_id,
        "method": method,
        "scene": scene,
        "subset_tag": subset_tag,
        "subset_size": None,
        "iterations": iterations,
        "status": status,
        "duration_seconds": duration_seconds,
        "peak_gpu_memory_bytes": peaks,
        "metrics": metrics,
        "render": render_report,
        "mesh_export": mesh_export,
        "warnings": warning_msgs,
        "checkpoint_path": training.get("checkpoint_path") if "training" in locals() else None,
        "artifacts": artifacts if "artifacts" in locals() else [],
        "failure": failure,
        "checked_at": checked_at,
        "tinycudann_available": tinycudann_available,
        "mlp_fallback_used": bool(method == "nerfacto" and not tinycudann_available),
        "init": _point_cloud_init(dataset_dir) if method == "splatfacto" else None,
    }
    entry["subset_size"] = _subset_image_count(dataset_dir, subset_tag) if dataset_dir is not None else None

    print(
        f"[experiment] end method={method} subset={subset_tag} gpu={physical_gpu} "
        f"status={status} duration={duration_seconds}s",
        flush=True,
    )
    _append_ledger(ledger_path, ledger, entry)
    return entry


def _now_utc_iso() -> str:
    return _now_iso()


def _subset_image_count(dataset_dir: Path, subset_tag: str) -> int:
    manifest = dataset_dir / "subsets" / subset_tag / "subset_manifest.json"
    if manifest.is_file():
        try:
            return int(json.loads(manifest.read_text(encoding="utf-8")).get("retained_images", 0))
        except (OSError, json.JSONDecodeError):
            return 0
    return 0


def _point_cloud_init(dataset_dir: Path | None) -> str:
    """Ledger init label: COLMAP points when transforms.json names a PLY, else random."""
    if dataset_dir is not None:
        try:
            payload = json.loads((Path(dataset_dir) / "transforms.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
        if isinstance(payload, dict) and payload.get("ply_file_path"):
            return "colmap_sparse_points"
    return "random_point_cloud"


def _append_ledger(ledger_path: Path, ledger: dict[str, Any], entry: dict[str, Any]) -> None:
    experiments = ledger.setdefault("experiments", [])
    if not isinstance(experiments, list):
        experiments = []
        ledger["experiments"] = experiments
    experiments.append(entry)
    atomic_write_json(ledger_path, ledger)
    print(f"Ledger updated: {ledger_path} ({len(experiments)} experiment records)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 1.5 Kaggle GPU experiment runner (nerfacto + splatfacto on Mip-NeRF 360 Room)."
    )
    parser.add_argument("--data-dir", default="/kaggle/working/data", help="Prepared dataset directory (default /kaggle/working/data).")
    parser.add_argument("--data-url", default=DEFAULT_DATA_URL, help="Public Mip-NeRF 360 Room archive URL (required for download if data absent).")
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download; use existing --data-dir.")
    parser.add_argument("--skip-colmap", action="store_true", help="Skip COLMAP SfM; require existing transforms.json.")
    parser.add_argument("--smoke-iters", type=int, default=SMOKE_ITERS, help="Smoke-test iterations (default 100).")
    parser.add_argument("--real-iters", type=int, default=REAL_ITERS, help="Real validation iterations (default 500).")
    parser.add_argument("--smoke-stride", type=int, default=SMOKE_STRIDE, help="Every Nth frame for smoke subset (default 8).")
    parser.add_argument("--train-timeout", type=int, default=TRAIN_TIMEOUT_SECONDS, help="Per-run training timeout seconds (default 3600).")
    parser.add_argument("--smoke-only", action="store_true", help="Run only smoke-test experiments.")
    parser.add_argument("--real-only", action="store_true", help="Run only real validation experiments.")
    parser.add_argument("--runs-dir", default=str(REPO_ROOT / "kaggle" / "runs"), help="Directory for per-run outputs.")
    parser.add_argument("--ledger", default=str(REPO_ROOT / "kaggle" / LEDGER_NAME), help="Path to the experiment ledger JSON.")
    return parser


def main() -> int:
    # Running this script with the GPU venv's python does not put its bin/ on PATH,
    # so ns-train/ns-eval/ns-export would be reported missing. Prepend it.
    os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"

    parser = build_parser()
    args = parser.parse_args()

    global SMOKE_ITERS, REAL_ITERS, SMOKE_STRIDE, TRAIN_TIMEOUT_SECONDS
    SMOKE_ITERS = args.smoke_iters
    REAL_ITERS = args.real_iters
    SMOKE_STRIDE = args.smoke_stride
    TRAIN_TIMEOUT_SECONDS = args.train_timeout

    # ---- 1. Preflight environment verification (no silent fallback) ----
    software_versions, gpus = verify_environment()
    tinycudann_available = bool(software_versions.get("tinycudann"))
    hardware_info = build_hardware_info(software_versions, gpus)
    print("Preflight passed. GPU environment ready.")
    print(f"Physical GPUs: {[(g['physical_index'], g['name'], g['memory_total']) for g in gpus]}")
    print(f"tinycudann_available={tinycudann_available} (nerfacto will use native PyTorch MLP fallback)")

    # ---- 2. Dataset preparation (COLMAP + transforms + deterministic subset) ----
    data_dir, full_dataset_dir, subset_dir, colmap_summary, total_images, registered_images = _prepare_dataset(args)

    # ---- 3. Load / initialise ledger ----
    ledger_path = Path(args.ledger)
    if ledger_path.is_file():
        try:
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            ledger = {}
    else:
        ledger = {}
    ledger.setdefault("schema_version", "1.0")
    ledger.setdefault("project", "ANNaDL 3D Scene Reconstruction")
    ledger.setdefault("phase", "1.5 GPU Validation")
    ledger.setdefault("milestone", "First real Splatfacto + Nerfacto reconstructions")
    ledger.setdefault("environment", {
        "python": software_versions.get("python"),
        "torch": software_versions.get("torch"),
        "cuda_runtime": software_versions.get("cuda_runtime"),
        "nvcc": software_versions.get("nvcc"),
        "nerfstudio": software_versions.get("nerfstudio"),
        "gsplat": software_versions.get("gsplat"),
        "colmap": software_versions.get("colmap"),
        "ffmpeg": software_versions.get("ffmpeg"),
        "tinycudann_available": tinycudann_available,
        "tinycudann_block_reason": "upstream C++17/C++20 incompatibility with torch 2.x headers",
        "nerfacto_mlp_fallback": True,
        "splatfacto_gsplat_unaffected": True,
        "gpus": [
            {
                "physical_index": g["physical_index"],
                "name": g["name"],
                "vram_mib": _parse_vram_mib(g["memory_total"]),
            }
            for g in gpus
        ],
        "checked_at": _now_iso(),
    })

    runs_dir = Path(args.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    # ---- 4. Experiments ----
    specs: list[dict[str, Any]] = []
    if not args.real_only:
        # Smoke test: nerfacto + splatfacto on the deterministic subset.
        specs.append(
            {
                "method": "nerfacto",
                "subset_tag": f"every{SMOKE_STRIDE}",
                "dataset_dir": subset_dir,
                "iterations": SMOKE_ITERS,
                "physical_gpu": 0,
                "extra_args": [],
            }
        )
        specs.append(
            {
                "method": "splatfacto",
                "subset_tag": f"every{SMOKE_STRIDE}",
                "dataset_dir": subset_dir,
                "iterations": SMOKE_ITERS,
                "physical_gpu": 1,
                "extra_args": [],
            }
        )
    if not args.smoke_only:
        # Real validation: nerfacto + splatfacto on the SAME prepared data + SAME eval views.
        specs.append(
            {
                "method": "nerfacto",
                "subset_tag": "full",
                "dataset_dir": full_dataset_dir,
                "iterations": REAL_ITERS,
                "physical_gpu": 0,
                "extra_args": [],
            }
        )
        specs.append(
            {
                "method": "splatfacto",
                "subset_tag": "full",
                "dataset_dir": full_dataset_dir,
                "iterations": REAL_ITERS,
                "physical_gpu": 1,
                "extra_args": [],
            }
        )

    for spec in specs:
        print(f"\n=== Experiment: {spec['method']} on {spec['subset_tag']} (physical GPU {spec['physical_gpu']}) ===")
        entry = run_experiment(
            method=spec["method"],
            scene=SCENE_NAME,
            subset_tag=spec["subset_tag"],
            dataset_dir=spec["dataset_dir"],
            iterations=spec["iterations"],
            physical_gpu=spec["physical_gpu"],
            extra_args=spec["extra_args"],
            runs_dir=runs_dir,
            ledger_path=ledger_path,
            ledger=ledger,
            software_versions=software_versions,
            hardware_info=hardware_info,
            tinycudann_available=tinycudann_available,
            timeout=TRAIN_TIMEOUT_SECONDS,
        )
        print(
            f"  status={entry['status']} duration={entry['duration_seconds']}s "
            f"peak_vram_bytes={entry['peak_gpu_memory_bytes']} "
            f"metrics={entry['metrics']}"
        )
        if entry["failure"]:
            print(f"  failure: {entry['failure']['code']} - {entry['failure']['message']}")

    # Final atomic ledger flush (entries already appended per experiment).
    atomic_write_json(ledger_path, ledger)
    print(f"\nDone. Ledger: {ledger_path} ({len(ledger.get('experiments', []))} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
