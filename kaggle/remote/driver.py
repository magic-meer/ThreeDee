#!/usr/bin/env python3
"""Static Kaggle driver: reconstruct a captured scene inside a pushed kernel.

Input (mounted read-only): /kaggle/input/<dataset-slug>/ in either layout:
    bundle.zip   containing config.json and images/*.{jpg,png} or video/<file>
                 (preferred)
    or the plain tree:
    images/*.{jpg,png} or video/<file>
    config.json  {"method": "splatfacto"|"nerfacto", "iterations": int,
                  "stride": int, "max_side": int, "smoke_stride": int,
                  "source_type": "images"|"video" (optional, default images),
                  "video_fps": int, "video_max_frames": int
                  (optional, video only, video_fps 1..60, video_max_frames 1..1000,
                  defaults 8 and 300)}
Output: /kaggle/working/output/ (result_manifest.json, summary.json,
eval_metrics.json, splat.ply for splatfacto, logs/). Everything else in the
working directory is deleted before exit so the kernel's saved output stays
small; THREEDEE_KEEP_WORKING_DIR=1 skips that cleanup.

Progress lines start with "[remote]". Failures exit non-zero and are recorded
with their exact error in summary.json; metrics are null when unmeasured.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

REPO_URL = "https://github.com/magic-meer/ThreeDee.git"
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
REEXEC_ENV = "THREEDEE_REMOTE_REEXEC"
KEEP_WORKING_DIR_ENV = "THREEDEE_KEEP_WORKING_DIR"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
SOURCE_TYPES = {"images", "video"}
MAX_VIDEO_FRAMES = 300
# COLMAP needs several overlapping views; below the recommended count it can
# still run but registration may end up partial (2/5 images registered).
MIN_COLMAP_IMAGES = 4
RECOMMENDED_COLMAP_IMAGES = 8
# Dense sampling keeps consecutive frames overlapping for COLMAP; 2 fps left a
# 6s phone clip with 5 frames and zero matches. The 300-frame cap still bounds it.
VIDEO_FPS = 8
# Fast phone pans leave motion-blurred frames that COLMAP cannot match; drop the
# blurriest quarter after extraction, but never go below the recommended count.
BLUR_DROP_RATIO = 0.25
MIN_FRAMES_AFTER_BLUR = 8
BLUR_MARKER = ".blur_filter.json"
# Optional video knobs in config.json, validated as (minimum, maximum) when present.
# A 60 fps phone source can be sampled at its full rate or any fraction of it.
CONFIG_VIDEO_INT_RANGES = {"video_fps": (1, 60), "video_max_frames": (1, 1000)}
CONFIG_METHODS = {"nerfacto", "splatfacto"}
CONFIG_INT_FIELDS = ("iterations", "stride", "max_side", "smoke_stride")
BUNDLE_ARCHIVE = "bundle.zip"
MAX_BUNDLE_BYTES = 20 * 1024**3
MAX_BUNDLE_MEMBERS = 20_000
COPY_CHUNK = 1024 * 1024


class RemoteError(RuntimeError):
    """Driver failure with a message safe to record in summary.json."""


# Machine-readable failure codes recorded in summary.json (failure.code) and
# propagated by the worker to the run's error_json.
REMOTE_DRIVER_FAILED = "REMOTE_DRIVER_FAILED"
LOW_REGISTRATION = "LOW_REGISTRATION"
LOW_REGISTRATION_HINT = (
    "Increase video_fps (e.g. 15-30), use stride 1, capture slower/more overlap, "
    "or upload more sharp images."
)


def classify_failure(exc: BaseException) -> tuple[str, str | None]:
    """The failure code and hint for an exception raised by the reconstruction."""
    message = str(exc)
    if "COLMAP registration insufficient" in message or "COLMAP registration failed" in message:
        return LOW_REGISTRATION, LOW_REGISTRATION_HINT
    return REMOTE_DRIVER_FAILED, None


def log(message: str) -> None:
    print(f"[remote] {message}", flush=True)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, allow_nan=False)
    if not serialized.endswith("\n"):
        serialized += "\n"
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Input discovery / config
# ---------------------------------------------------------------------------
_MAX_MOUNT_DEPTH = 4


def _dataset_candidates(base: Path, depth: int = 0):
    """Yield mounted dataset dirs holding config.json or bundle.zip (bounded depth)."""
    if depth > _MAX_MOUNT_DEPTH or not base.is_dir():
        return
    for child in sorted(base.iterdir()):
        if not child.is_dir():
            continue
        if (child / "config.json").is_file() or (child / BUNDLE_ARCHIVE).is_file():
            yield child
        else:
            yield from _dataset_candidates(child, depth + 1)


def discover_dataset_dir(input_dir: Path) -> Path:
    """The single mounted dataset under input_dir holding config.json or bundle.zip.

    Kaggle mounts datasets at different depths depending on the environment
    (e.g. /kaggle/input/<slug> or /kaggle/input/datasets/<owner>/<slug>), so the
    search is bounded-depth recursive rather than a single-level listing.
    """
    root = Path(input_dir)
    if not root.is_dir():
        raise RemoteError(f"Kaggle input directory not found: {root}")
    matches = sorted(_dataset_candidates(root))
    if len(matches) != 1:
        names = ", ".join(child.name for child in matches) or "none"
        mounted = sorted(f"{child.name}/{' '.join(sorted(p.name for p in child.iterdir())[:6])}" for child in root.iterdir()) if root.is_dir() else []
        raise RemoteError(
            f"expected exactly one dataset under {root} containing config.json or {BUNDLE_ARCHIVE}, "
            f"found {len(matches)} ({names}); mount only the capture dataset. "
            f"Actually mounted: {mounted or 'nothing'}"
        )
    return matches[0]


def extract_bundle(bundle_path: Path, destination: Path) -> Path:
    """Extract bundle.zip into destination, rejecting anything that escapes it."""
    bundle = Path(bundle_path)
    destination = Path(destination)
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    try:
        archive = zipfile.ZipFile(bundle)
    except zipfile.BadZipFile as exc:
        raise RemoteError(f"{bundle} is not a valid zip archive: {exc}") from exc
    with archive:
        members = archive.infolist()
        if len(members) > MAX_BUNDLE_MEMBERS:
            raise RemoteError(
                f"{bundle} has {len(members)} members, more than the {MAX_BUNDLE_MEMBERS} allowed"
            )
        total = 0
        for info in members:
            name = info.filename
            relative = PurePosixPath(name)
            if (
                not name
                or relative.is_absolute()
                or ".." in relative.parts
                or ((info.external_attr >> 16) & 0o170000) == 0o120000
            ):
                raise RemoteError(f"{bundle} contains an unsafe member: {name!r}")
            if info.is_dir():
                continue
            if total + info.file_size > MAX_BUNDLE_BYTES:
                raise RemoteError(
                    f"{bundle} exceeds the {MAX_BUNDLE_BYTES // (1024 * 1024)} MiB input limit"
                )
            target = destination.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, target.open("wb") as dst:
                while chunk := src.read(COPY_CHUNK):
                    total += len(chunk)
                    if total > MAX_BUNDLE_BYTES:
                        raise RemoteError(
                            f"{bundle} exceeds the {MAX_BUNDLE_BYTES // (1024 * 1024)} MiB input limit"
                        )
                    dst.write(chunk)
    log(f"bundle extracted: {bundle} -> {destination} ({total} bytes)")
    return destination


def load_config(dataset_dir: Path) -> dict[str, Any]:
    """Read and validate config.json; unknown extra keys are ignored."""
    path = Path(dataset_dir) / "config.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RemoteError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RemoteError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise RemoteError(f"{path} must contain a JSON object")
    missing = [name for name in ("method", *CONFIG_INT_FIELDS) if name not in payload]
    if missing:
        raise RemoteError(f"{path} is missing required field(s): {', '.join(missing)}")
    if payload["method"] not in CONFIG_METHODS:
        raise RemoteError(
            f"{path}: method must be one of {sorted(CONFIG_METHODS)}, got {payload['method']!r}"
        )
    for name in CONFIG_INT_FIELDS:
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RemoteError(f"{path}: {name} must be a positive integer, got {value!r}")
    source_type = payload.get("source_type", "images")
    if source_type not in SOURCE_TYPES:
        raise RemoteError(
            f"{path}: source_type must be one of {sorted(SOURCE_TYPES)}, got {source_type!r}"
        )
    for name, (minimum, maximum) in CONFIG_VIDEO_INT_RANGES.items():
        if name not in payload:
            continue
        value = payload[name]
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise RemoteError(
                f"{path}: {name} must be an integer between {minimum} and {maximum}, got {value!r}"
            )
    return payload


def dataset_images(dataset_dir: Path) -> list[Path]:
    images_dir = Path(dataset_dir) / "images"
    if not images_dir.is_dir():
        raise RemoteError(f"images directory not found: {images_dir}")
    images = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not images:
        raise RemoteError(f"no .jpg/.jpeg/.png images found in {images_dir}")
    return images


def dataset_videos(dataset_dir: Path) -> list[Path]:
    """The single video file of a capture, stored under video/ or the dataset root."""
    root = Path(dataset_dir)
    videos: list[Path] = []
    for folder in (root / "video", root):
        if not folder.is_dir():
            continue
        videos.extend(
            path
            for path in sorted(folder.iterdir())
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in VIDEO_SUFFIXES
        )
    if not videos:
        raise RemoteError(
            f"no video file ({', '.join(sorted(VIDEO_SUFFIXES))}) found under {root}"
        )
    if len(videos) > 1:
        raise RemoteError(f"expected exactly one video under {root}, found {len(videos)}")
    return videos


def extract_video_frames(
    video_path: Path,
    output_dir: Path,
    max_frames: int = MAX_VIDEO_FRAMES,
    fps: int = VIDEO_FPS,
) -> int:
    """Extract capped JPEG frames from a video with ffmpeg (argv list, no shell)."""
    source = Path(video_path)
    if not source.is_file():
        raise RemoteError(f"video file not found: {source}")
    if max_frames < 1 or fps < 1:
        raise RemoteError(f"invalid frame extraction caps: max_frames={max_frames} fps={fps}")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RemoteError(
            "ffmpeg is required to extract frames from a video capture, "
            "but it was not found on PATH"
        )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise RemoteError(f"frame output directory is not empty: {destination}")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(source),
        "-vf",
        f"fps={fps}",
        "-frames:v",
        str(max_frames),
        "-q:v",
        "2",
        str(destination / "f_%05d.jpg"),
    ]
    result = subprocess.run(
        command,
        shell=False,
        check=False,
        capture_output=True,
        text=True,
        timeout=3600,
    )
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        raise RemoteError(
            f"ffmpeg frame extraction failed with exit code {result.returncode}: {stderr}"
        )
    frames = sorted(path for path in destination.glob("f_*.jpg") if path.is_file())
    if not frames:
        raise RemoteError("ffmpeg produced no frames from the video capture")
    if len(frames) > max_frames:
        raise RemoteError(
            f"ffmpeg produced {len(frames)} frames, more than max_frames={max_frames}"
        )
    return len(frames)


def frame_sharpness(path: Path) -> float | None:
    """Variance of the Laplacian for one frame (higher is sharper); None when unreadable."""
    try:
        import cv2

        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is not None:
            return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except ImportError:
        pass
    try:
        from PIL import Image, ImageFilter, ImageStat

        with Image.open(path) as image:
            edges = image.convert("L").filter(
                ImageFilter.Kernel((3, 3), (0, 1, 0, 1, -4, 1, 0, 1, 0), scale=1)
            )
            return float(ImageStat.Stat(edges).var[0])
    except (OSError, ValueError):
        return None


def drop_blurry_frames(frames: list[Path]) -> tuple[list[Path], dict[str, Any]]:
    """Drop the blurriest frames, keeping at least MIN_FRAMES_AFTER_BLUR and the frame order."""
    total = len(frames)
    scores = {path: frame_sharpness(path) for path in frames}
    measured = sorted((score, path) for path, score in scores.items() if score is not None)
    planned = min(int(total * BLUR_DROP_RATIO), max(0, total - MIN_FRAMES_AFTER_BLUR))
    dropped = {path for _, path in measured[:planned]}
    kept = [path for path in frames if path not in dropped]
    for path in dropped:
        Path(path).unlink()
    kept_scores = sorted(scores[path] for path in kept if scores[path] is not None)
    summary: dict[str, Any] = {
        "frames_dropped_blurry": len(dropped),
        "sharpness_min_kept": min(kept_scores) if kept_scores else None,
        "sharpness_median_kept": statistics.median(kept_scores) if kept_scores else None,
    }
    if dropped:
        log(
            f"blur filter: dropped {len(dropped)}/{total} frames, kept sharpness "
            f"min={summary['sharpness_min_kept']} median={summary['sharpness_median_kept']}"
        )
    else:
        log(f"blur filter: kept all {total} frames")
    unmeasured = sum(1 for score in scores.values() if score is None)
    if unmeasured:
        log(f"blur filter: {unmeasured} frame(s) unreadable, kept without a score")
    return kept, summary


def _load_blur_summary(frames_dir: Path) -> dict[str, Any] | None:
    marker = Path(frames_dir) / BLUR_MARKER
    if not marker.is_file():
        return None
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def resolve_source_images(
    dataset_dir: Path, config: dict[str, Any], work_dir: Path
) -> tuple[list[Path], dict[str, Any] | None]:
    """Images of the capture, or frames of its video extracted before preparation."""
    if config.get("source_type", "images") != "video":
        return dataset_images(dataset_dir), None
    videos = dataset_videos(dataset_dir)
    fps = config.get("video_fps", VIDEO_FPS)
    max_frames = config.get("video_max_frames", MAX_VIDEO_FRAMES)
    frames_dir = Path(work_dir) / "data" / "frames"
    # The driver re-executes itself under the GPU venv, so reuse frames
    # extracted by the first pass instead of failing on a non-empty directory.
    frames = (
        sorted(path for path in frames_dir.glob("f_*.jpg") if path.is_file())
        if frames_dir.is_dir()
        else []
    )
    blur_summary = _load_blur_summary(frames_dir) if frames else None
    if frames and blur_summary is not None:
        extracted = int(blur_summary["frames_extracted"])
    else:
        if frames:
            extracted = len(frames)
        else:
            extracted = extract_video_frames(videos[0], frames_dir, max_frames=max_frames, fps=fps)
            frames = sorted(path for path in frames_dir.glob("f_*.jpg") if path.is_file())
        frames, blur_summary = drop_blurry_frames(frames)
        blur_summary["frames_extracted"] = extracted
        write_json_atomic(frames_dir / BLUR_MARKER, blur_summary)
    log(
        f"video frames ready: {len(frames)}/{extracted} kept "
        f"(fps {fps}, cap {max_frames}) from {videos[0].name}"
    )
    return frames, {
        "source_type": "video",
        "video": videos[0].name,
        "frames_extracted": extracted,
        "frames_kept": len(frames),
        "max_frames": max_frames,
        "frames_dropped_blurry": blur_summary["frames_dropped_blurry"],
        "sharpness_min_kept": blur_summary["sharpness_min_kept"],
        "sharpness_median_kept": blur_summary["sharpness_median_kept"],
    }


# ---------------------------------------------------------------------------
# Repository / GPU environment
# ---------------------------------------------------------------------------
def ensure_repo(repo_url: str, repo_dir: Path) -> None:
    if (repo_dir / ".git").is_dir():
        log(f"pulling repository in {repo_dir}")
        command = ["git", "-C", str(repo_dir), "pull", "--ff-only"]
    else:
        log(f"cloning {repo_url} -> {repo_dir}")
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        command = ["git", "clone", "--depth", "1", repo_url, str(repo_dir)]
    result = subprocess.run(command, shell=False, check=False)
    if result.returncode != 0:
        raise RemoteError(f"git command failed with exit code {result.returncode}: {' '.join(command)}")


def in_gpu_venv(venv_python: Path) -> bool:
    try:
        return Path(sys.executable).resolve() == Path(venv_python).resolve()
    except OSError:
        return False


def prepare_images(source_images: list[Path], dest_images: Path, stride: int, max_side: int) -> int:
    """Downscale every stride-th image like the phase1_5 notebook, cached via .ready.

    Returns the number of images left after the stride.
    """
    marker = dest_images.parent / ".ready"
    expected = f"stride={stride} max_side={max_side}"
    if marker.is_file() and dest_images.is_dir() and marker.read_text(encoding="utf-8").strip() == expected:
        cached = len(list(dest_images.glob("*.jpg")))
        log(f"images cached: {cached} in {dest_images}")
        return cached
    if dest_images.exists():
        shutil.rmtree(dest_images)
    dest_images.mkdir(parents=True, exist_ok=True)

    from PIL import Image

    selected = source_images[::stride]
    duplicates = sorted(stem for stem, count in Counter(path.stem for path in selected).items() if count > 1)
    if duplicates:
        raise RemoteError(f"image names collide after .jpg conversion: {', '.join(duplicates)}")
    for index, path in enumerate(selected, 1):
        destination = dest_images / f"{path.stem}.jpg"
        with Image.open(path) as image:
            image = image.convert("RGB")
            scale = min(1.0, max_side / max(image.size))
            if scale < 1.0:
                image = image.resize(
                    (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                    Image.LANCZOS,
                )
            image.save(destination, quality=92)
        if index % 25 == 0:
            log(f"prepared {index}/{len(selected)} images")
    marker.write_text(expected + "\n", encoding="utf-8")
    log(
        f"images prepared: {len(selected)}/{len(source_images)} "
        f"(stride={stride}, max_side={max_side}) -> {dest_images}"
    )
    return len(selected)


def colmap_image_guard(count: int, stride: int, config: dict[str, Any]) -> list[str]:
    """Refuse too few stride-selected images; warn when COLMAP may register only part."""
    hint = "lower the stride"
    if config.get("source_type", "images") == "video":
        hint += " or raise video_fps/video_max_frames"
    else:
        hint += " or add more images"
    if count < MIN_COLMAP_IMAGES:
        raise RemoteError(f"only {count} images after stride {stride} - {hint}")
    if count < RECOMMENDED_COLMAP_IMAGES:
        return [
            f"only {count} images after stride {stride}: COLMAP registration may be partial - {hint}"
        ]
    return []


def load_runner(repo_dir: Path):
    runner_path = repo_dir / "kaggle" / "run_gpu_experiments.py"
    if not runner_path.is_file():
        raise RemoteError(f"runner not found: {runner_path}")
    spec = importlib.util.spec_from_file_location("run_gpu_experiments", runner_path)
    if spec is None or spec.loader is None:
        raise RemoteError(f"cannot import runner from {runner_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_environment(runner) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """Honest software/GPU snapshot plus the list of blocking preflight errors."""
    versions: dict[str, Any] = {"python": sys.version}
    errors: list[str] = []

    torch_version = cuda_runtime = None
    try:
        import torch

        torch_version = getattr(torch, "__version__", None)
        cuda_runtime = getattr(getattr(torch, "version", None), "cuda", None)
        if not torch.cuda.is_available():
            errors.append("torch.cuda.is_available() is False")
    except ImportError as exc:
        errors.append(f"torch: not importable: {exc}")
    versions["torch"] = torch_version
    versions["cuda_runtime"] = cuda_runtime

    for name in ("nerfstudio", "gsplat"):
        try:
            module = importlib.import_module(name)
            versions[name] = getattr(module, "__version__", None) or _distribution_version(name)
        except Exception as exc:
            versions[name] = None
            errors.append(f"{name}: not importable: {exc}")

    for tool, args in (
        ("colmap", ["-h"]),
        ("ffmpeg", ["-version"]),
        ("ns-train", ["--version"]),
        ("ns-eval", ["--version"]),
        ("ns-export", ["--version"]),
    ):
        path = shutil.which(tool)
        versions[tool] = runner._tool_version(path, args) if path else None
        if not path:
            errors.append(f"{tool}: not found on PATH")

    versions["nvcc"] = runner._nvcc_version(shutil.which("nvcc"))
    gpus = runner._parse_physical_gpus()
    versions["nvidia_smi"] = "present" if shutil.which("nvidia-smi") else "absent"
    versions["driver"] = gpus[0]["driver_version"] if gpus else None
    if not gpus:
        errors.append("nvidia-smi reported no physical GPUs")

    versions["tinycudann"] = _distribution_version("tinycudann") or _distribution_version("tiny-cuda-nn")
    return versions, gpus, errors


# ---------------------------------------------------------------------------
# Dataset preparation / point cloud
# ---------------------------------------------------------------------------
def _colmap_model_dir(sparse_dir: Path) -> Path | None:
    sparse = Path(sparse_dir)
    if not sparse.is_dir():
        return None
    candidates = [sparse / "0", sparse, *sorted(p for p in sparse.iterdir() if p.is_dir())]
    for candidate in candidates:
        if (candidate / "cameras.bin").is_file() and (candidate / "images.bin").is_file():
            return candidate
    return None


def ensure_point_cloud(data_dir: Path) -> None:
    """Write sparse_pc.ply + ply_file_path exactly like the notebook's A1b cell."""
    transforms_path = Path(data_dir) / "transforms.json"
    if not transforms_path.is_file():
        raise RemoteError(f"transforms.json not found: {transforms_path}")
    payload = json.loads(transforms_path.read_text(encoding="utf-8"))
    ply_name = payload.get("ply_file_path")
    if isinstance(ply_name, str) and ply_name:
        existing = Path(data_dir) / ply_name
        if existing.is_file() and existing.stat().st_size > 0:
            log(f"point cloud already present: {existing}")
            return

    applied_transform = payload.get("applied_transform")
    if applied_transform is None:
        applied_transform = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
        log("applied_transform absent; using identity")

    recon_dir = _colmap_model_dir(Path(data_dir) / "colmap" / "sparse")
    if recon_dir is None:
        raise RemoteError(f"COLMAP sparse model not found under {Path(data_dir) / 'colmap' / 'sparse'}")

    import torch
    from nerfstudio.process_data.colmap_utils import create_ply_from_colmap

    signature = inspect.signature(create_ply_from_colmap)
    missing = {"filename", "recon_dir", "output_dir", "applied_transform"} - set(signature.parameters)
    if missing:
        raise RemoteError(f"create_ply_from_colmap signature changed (missing {sorted(missing)}): {signature}")
    create_ply_from_colmap(
        filename="sparse_pc.ply",
        recon_dir=recon_dir,
        output_dir=Path(data_dir),
        applied_transform=torch.tensor(applied_transform, dtype=torch.float32),
    )

    ply_path = Path(data_dir) / "sparse_pc.ply"
    if not ply_path.is_file() or ply_path.stat().st_size == 0:
        raise RemoteError(f"create_ply_from_colmap produced no non-empty {ply_path}")
    payload["ply_file_path"] = "sparse_pc.ply"
    write_json_atomic(transforms_path, payload)
    log(f"point cloud: {ply_path} ({ply_path.stat().st_size} bytes), ply_file_path=sparse_pc.ply")


# ---------------------------------------------------------------------------
# Output bundle
# ---------------------------------------------------------------------------
def _peak_bytes(peaks: Any) -> int | None:
    if not isinstance(peaks, dict):
        return None
    values = [value for value in peaks.values() if isinstance(value, int)]
    return max(values) if values else None


def publish_outputs(
    *,
    output_dir: Path,
    run_dir: Path,
    entry: dict[str, Any],
    config: dict[str, Any],
    colmap_summary: dict[str, Any],
    versions: dict[str, Any],
    hardware_info: dict[str, Any],
    setup_returncode: int | None,
    preflight_errors: list[str],
    started_at: str,
    duration_seconds: float,
    video: dict[str, Any] | None = None,
) -> None:
    """Copy the run's artifacts into output_dir and rewrite the manifest to match."""
    output_dir = Path(output_dir)
    run_dir = Path(run_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, Any]] = []

    def add(source: Path, relative: str, kind: str) -> None:
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        artifacts.append(
            {"kind": kind, "relative_path": relative, "size_bytes": destination.stat().st_size}
        )

    warnings = list(entry.get("warnings") or [])
    logs_dir = run_dir / "logs"
    if logs_dir.is_dir():
        for source in sorted(path for path in logs_dir.rglob("*") if path.is_file()):
            add(source, f"logs/{source.name}", "log")

    eval_source = run_dir / "eval" / "eval_metrics.json"
    if eval_source.is_file():
        add(eval_source, "eval_metrics.json", "report")
    else:
        eval_error = next((w for w in warnings if "eval" in w.lower()), None)
        if eval_error is None and entry.get("failure"):
            eval_error = entry["failure"]["message"]
        write_json_atomic(
            output_dir / "eval_metrics.json",
            {
                "psnr": None,
                "ssim": None,
                "lpips": None,
                "error": eval_error or "ns-eval produced no eval_metrics.json",
            },
        )
        artifacts.append(
            {
                "kind": "report",
                "relative_path": "eval_metrics.json",
                "size_bytes": (output_dir / "eval_metrics.json").stat().st_size,
            }
        )

    ply_path: Path | None = None
    if config["method"] == "splatfacto":
        plys = sorted(
            (path for path in run_dir.rglob("*.ply") if path.is_file()),
            key=lambda path: path.stat().st_mtime,
        )
        if plys:
            ply_path = plys[-1]
        else:
            warnings.append("splatfacto produced no .ply export")
    if ply_path is not None:
        add(ply_path, "splat.ply", "gaussian_ply")

    run_manifest: dict[str, Any] = {}
    run_manifest_path = run_dir / "result_manifest.json"
    if run_manifest_path.is_file():
        try:
            loaded = json.loads(run_manifest_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                run_manifest = loaded
        except (OSError, json.JSONDecodeError) as exc:
            warnings.append(f"could not read {run_manifest_path}: {exc}")
    training = run_manifest.get("training_summary")
    training = training if isinstance(training, dict) else {}
    evaluation = run_manifest.get("evaluation_report")
    evaluation = evaluation if isinstance(evaluation, dict) else {}

    metrics = entry.get("metrics") or {"psnr": None, "ssim": None, "lpips": None}
    summary = {
        "status": entry.get("status"),
        "method": config["method"],
        "iterations": config["iterations"],
        "config": config,
        "started_at": started_at,
        "finished_at": now_iso(),
        "durations_seconds": {
            "driver": round(duration_seconds, 3),
            "training": training.get("duration_seconds"),
            "evaluation": evaluation.get("duration_seconds"),
        },
        "peak_gpu_memory_bytes": entry.get("peak_gpu_memory_bytes"),
        "metrics": metrics,
        "failure": entry.get("failure"),
        "warnings": warnings,
        "colmap": colmap_summary,
        "environment": {
            "software_versions": versions,
            "hardware_info": hardware_info,
            "setup_returncode": setup_returncode,
            "preflight_errors": preflight_errors,
        },
    }
    if video is not None:
        summary["video"] = video
    write_json_atomic(output_dir / "summary.json", summary)
    artifacts.append(
        {
            "kind": "report",
            "relative_path": "summary.json",
            "size_bytes": (output_dir / "summary.json").stat().st_size,
        }
    )

    if run_manifest:
        manifest = run_manifest
    else:
        manifest = {
            "schema_version": "1.0",
            "job_id": entry.get("run_id") or "remote-run",
            "method": config["method"],
            "status": entry.get("status"),
            "is_mock": False,
            "started_at": started_at,
            "finished_at": now_iso(),
            "input_manifest": None,
            "software_versions": versions,
            "hardware_info": hardware_info,
            "training_summary": {
                "method": config["method"],
                "duration_seconds": entry.get("duration_seconds"),
                "peak_gpu_memory_bytes": _peak_bytes(entry.get("peak_gpu_memory_bytes")),
            },
            "evaluation_report": None,
            "metrics": {
                name: {
                    "name": name,
                    "value": value,
                    "unit": "dB" if name == "psnr" else "score",
                    "split": "eval",
                    "measured": value is not None,
                }
                for name, value in {"psnr": None, "ssim": None, "lpips": None, **metrics}.items()
            },
            "artifacts": [],
            "warnings": warnings,
            "failure": entry.get("failure"),
        }
    manifest["status"] = entry.get("status")
    manifest["method"] = config["method"]
    manifest["artifacts"] = artifacts
    manifest["warnings"] = warnings
    write_json_atomic(output_dir / "result_manifest.json", manifest)
    log(f"outputs written to {output_dir} ({len(artifacts)} artifacts)")


def write_failure_outputs(
    output_dir: Path,
    *,
    message: str,
    code: str = REMOTE_DRIVER_FAILED,
    hint: str | None = None,
    config: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
    started_at: str | None = None,
    duration_seconds: float | None = None,
) -> None:
    """Honest failure bundle: null metrics, the exact error, no invented values."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    method = config.get("method") if isinstance(config, dict) else None
    metrics = {"psnr": None, "ssim": None, "lpips": None}
    failure: dict[str, Any] = {"code": code, "message": message, "details": context or {}}
    if hint:
        failure["hint"] = hint
    summary = {
        "status": "failed",
        "method": method,
        "iterations": config.get("iterations") if isinstance(config, dict) else None,
        "config": config,
        "started_at": started_at,
        "finished_at": now_iso(),
        "durations_seconds": {"driver": duration_seconds, "training": None, "evaluation": None},
        "peak_gpu_memory_bytes": None,
        "metrics": metrics,
        "failure": failure,
        "warnings": [],
    }
    write_json_atomic(output_dir / "summary.json", summary)
    manifest = {
        "schema_version": "1.0",
        "job_id": f"remote-failed-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}",
        "method": method or "unknown",
        "status": "failed",
        "is_mock": False,
        "started_at": started_at,
        "finished_at": now_iso(),
        "input_manifest": None,
        "software_versions": {},
        "hardware_info": None,
        "training_summary": None,
        "evaluation_report": None,
        "metrics": {
            name: {
                "name": name,
                "value": None,
                "unit": "dB" if name == "psnr" else "score",
                "split": "eval",
                "measured": False,
            }
            for name in metrics
        },
        "artifacts": [
            {
                "kind": "report",
                "relative_path": "summary.json",
                "size_bytes": (output_dir / "summary.json").stat().st_size,
            }
        ],
        "warnings": [],
        "failure": failure,
    }
    write_json_atomic(output_dir / "result_manifest.json", manifest)


# ---------------------------------------------------------------------------
# Working directory cleanup / exit
# ---------------------------------------------------------------------------
def _tree_bytes(path: Path) -> int:
    """Total size of the files under path (symlinks not followed); 0 when unreadable."""
    total = 0
    try:
        if path.is_dir() and not path.is_symlink():
            for root, _dirs, files in os.walk(path, onerror=lambda _exc: None):
                for name in files:
                    try:
                        total += os.path.getsize(os.path.join(root, name))
                    except OSError:
                        pass
        else:
            total = os.path.getsize(path)
    except OSError:
        pass
    return total


def _fsync_dir(path: Path) -> None:
    """Make the already-written output entries durable before the working dir is wiped."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def cleanup_working_dir(work_dir: Path, output_dir: Path) -> None:
    """Delete everything in work_dir except the output directory.

    A pushed Kaggle kernel saves its whole working directory as output, so the
    GPU venv, the extracted dataset and the repo checkout would be downloaded
    (tens of thousands of files) even though only the bundle matters. Each
    deletion is guarded and reports what it freed; the output dir is never a
    deletion target.
    """
    work = Path(work_dir)
    output = Path(output_dir)
    if os.environ.get(KEEP_WORKING_DIR_ENV) == "1":
        log(f"cleanup skipped: {KEEP_WORKING_DIR_ENV}=1")
        return
    if not work.is_dir():
        return
    try:
        relative = output.resolve().relative_to(work.resolve())
        keep = relative.parts[0] if relative.parts else None
    except (OSError, ValueError):
        keep = None
    if keep is None and output.resolve() == work.resolve():
        log(f"cleanup skipped: output dir is the working dir ({work})")
        return
    _fsync_dir(output)
    # Ordered deletions: run artifacts and data first, the repo checkout last
    # because this process is running from the venv inside it.
    targets = [work / name for name in ("runs", "data", "input", "ThreeDee")]
    targets += [path for path in sorted(work.iterdir()) if path not in targets]
    freed_total = 0
    for path in targets:
        if keep is not None and path.name == keep:
            continue
        if not path.exists() and not path.is_symlink():
            continue
        freed = _tree_bytes(path)
        try:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
        except OSError as exc:
            log(f"cleanup: could not remove {path}: {exc}")
            continue
        freed_total += freed
        log(f"cleanup: removed {path} ({freed} bytes)")
    log(f"cleanup: freed {freed_total} bytes, kept {output}")


def hard_exit(returncode: int) -> None:
    """Flush stdio and exit immediately, skipping interpreter shutdown.

    Cleanup deletes the GPU venv this process was started from, so atexit
    handlers, module teardown and garbage collection would run against missing
    files; os._exit skips all of it. Output files are already closed and
    fsynced when this runs.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(returncode)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kaggle remote driver for ThreeDee scene reconstruction.")
    parser.add_argument("--input-dir", default=str(KAGGLE_INPUT), help="Mounted datasets root (default /kaggle/input).")
    parser.add_argument("--output-dir", default=str(KAGGLE_WORKING / "output"), help="Output bundle directory.")
    parser.add_argument("--work-dir", default=str(KAGGLE_WORKING), help="Writable working directory.")
    parser.add_argument("--repo-url", default=REPO_URL, help="ThreeDee repository URL.")
    parser.add_argument("--device", type=int, default=0, help="Physical GPU index (default 0).")
    parser.add_argument("--timeout", type=int, default=14400, help="Per-stage timeout seconds (default 4h).")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    work_dir = Path(args.work_dir)
    started_at = now_iso()
    started = time.monotonic()
    config: dict[str, Any] | None = None
    context: dict[str, Any] = {}
    setup_returncode: int | None = None
    preflight_errors: list[str] = []
    video_summary: dict[str, Any] | None = None

    try:
        dataset_dir = discover_dataset_dir(input_dir)
        log(f"dataset: {dataset_dir}")
        bundle_path = dataset_dir / BUNDLE_ARCHIVE
        if bundle_path.is_file():
            dataset_dir = extract_bundle(bundle_path, work_dir / "input")
        config = load_config(dataset_dir)
        log(
            f"config: method={config['method']} iterations={config['iterations']} "
            f"stride={config['stride']} max_side={config['max_side']} smoke_stride={config['smoke_stride']}"
        )
        source_images, video_summary = resolve_source_images(dataset_dir, config, work_dir)
        if video_summary is not None:
            context["video"] = video_summary
        log(f"source images: {len(source_images)}")

        repo_dir = work_dir / "ThreeDee"
        venv_python = repo_dir / ".venv-gpu" / "bin" / "python"
        if not os.environ.get(REEXEC_ENV):
            ensure_repo(args.repo_url, repo_dir)
            if not venv_python.is_file():
                log("GPU venv missing; running kaggle/setup_gpu_env.py (tiny-cuda-nn failure is expected)")
                setup_result = subprocess.run(
                    [sys.executable, str(repo_dir / "kaggle" / "setup_gpu_env.py")],
                    shell=False,
                    check=False,
                    cwd=str(repo_dir),
                )
                setup_returncode = setup_result.returncode
                context["setup_returncode"] = setup_returncode
                if not venv_python.is_file():
                    raise RemoteError(
                        f"setup_gpu_env.py exited {setup_returncode} and did not create {venv_python}"
                    )
                if setup_returncode != 0:
                    log(
                        f"setup exited {setup_returncode}; tiny-cuda-nn is expected to fail, "
                        "other failures surface in the GPU preflight"
                    )

        data_dir = work_dir / "data" / "scene"
        prepared_images = prepare_images(
            source_images, data_dir / "images", config["stride"], config["max_side"]
        )
        driver_warnings = colmap_image_guard(prepared_images, config["stride"], config)
        for warning in driver_warnings:
            log(f"WARNING {warning}")

        if not in_gpu_venv(venv_python):
            log(f"re-executing under {venv_python}")
            os.execve(
                str(venv_python),
                [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]],
                {**os.environ, REEXEC_ENV: "1"},
            )
            raise AssertionError("unreachable after os.execve")

        # The venv's bin/ is not on PATH when we re-exec into its python, so the
        # runner's preflight would not find ns-train/ns-eval/ns-export.
        os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"
        runner = load_runner(repo_dir)
        versions, gpus, preflight_errors = collect_environment(runner)
        context["preflight_errors"] = preflight_errors
        if preflight_errors:
            raise RemoteError("GPU preflight failed: " + "; ".join(preflight_errors))
        hardware_info = runner.build_hardware_info(versions, gpus)
        tinycudann_available = bool(versions.get("tinycudann"))
        log(f"GPU preflight passed: {[gpu['name'] for gpu in gpus]} tinycudann={tinycudann_available}")

        runner.SMOKE_STRIDE = config["smoke_stride"]
        prep_args = argparse.Namespace(
            data_dir=str(data_dir),
            skip_download=True,
            data_url=None,
            skip_colmap=False,
        )
        log("preparing dataset (COLMAP SfM + transforms.json)")
        _, full_dataset_dir, _, colmap_summary, total_images, registered_images = runner._prepare_dataset(
            prep_args
        )
        context["colmap"] = colmap_summary
        log(f"COLMAP registered {registered_images}/{total_images} images")
        ensure_point_cloud(full_dataset_dir)

        runs_dir = work_dir / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        ledger_path = runs_dir / "ledger.json"
        ledger: dict[str, Any] = {}
        if ledger_path.is_file():
            try:
                ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                ledger = {}

        log(
            f"running {config['method']} for {config['iterations']} iterations "
            f"on physical GPU {args.device}"
        )
        entry = runner.run_experiment(
            method=config["method"],
            scene="captured_scene",
            subset_tag="full",
            dataset_dir=full_dataset_dir,
            iterations=config["iterations"],
            physical_gpu=args.device,
            extra_args=[],
            runs_dir=runs_dir,
            ledger_path=ledger_path,
            ledger=ledger,
            software_versions=versions,
            hardware_info=hardware_info,
            tinycudann_available=tinycudann_available,
            timeout=args.timeout,
        )
        run_dir = runs_dir / entry["run_id"]
        if driver_warnings:
            entry["warnings"] = [*(entry.get("warnings") or []), *driver_warnings]
        publish_outputs(
            output_dir=output_dir,
            run_dir=run_dir,
            entry=entry,
            config=config,
            colmap_summary=colmap_summary,
            versions=versions,
            hardware_info=hardware_info,
            setup_returncode=setup_returncode,
            preflight_errors=preflight_errors,
            started_at=started_at,
            duration_seconds=time.monotonic() - started,
            video=video_summary,
        )
        log(f"done: status={entry['status']} (results in {output_dir})")
        returncode = 0 if entry["status"] == "completed" else 1
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
        code, hint = classify_failure(exc)
        log(f"FAILED {code}: {message}")
        write_failure_outputs(
            output_dir,
            message=message,
            code=code,
            hint=hint,
            config=config,
            context=context,
            started_at=started_at,
            duration_seconds=round(time.monotonic() - started, 3),
        )
        returncode = 1
    try:
        cleanup_working_dir(work_dir, output_dir)
    except Exception as exc:  # cleanup must never block the hard exit
        log(f"cleanup failed: {type(exc).__name__}: {exc}")
    hard_exit(returncode)
    raise AssertionError("unreachable: hard_exit does not return")


if __name__ == "__main__":
    raise SystemExit(main())
