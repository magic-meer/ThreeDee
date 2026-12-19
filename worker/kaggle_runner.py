"""Kaggle execution support for worker runs.

A run selects Kaggle through its ``config_json``::

    {"execution_target": "kaggle", "iterations": 30000, "stride": 1,
     "max_side": 1600, "smoke_stride": 8,
     "video_fps": 8, "video_max_frames": 300}  # video captures only, optional

This module builds the capture dataset bundle and kernel directory, copies the
downloaded output bundle into the run directory, and records its metrics and
artifacts. The Kaggle client itself is injected by the worker so tests can run
against a fake.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.api.routes.runs import _import_artifacts, _import_metrics, _max_import_bytes
from backend.app.db.models import Artifact, Metric
from backend.app.db.session import get_session
from backend.app.services.upload_service import datasets_root

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_DIR = REPO_ROOT / "kaggle" / "remote"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}
KERNEL_METADATA_FILE = "kernel-metadata.json"
RESULT_MANIFEST_FILE = "result_manifest.json"
BUNDLE_ARCHIVE_FILE = "bundle.zip"
# Remote dataset ref cached next to the app dataset, keyed by the bundle's hash.
KAGGLE_DATASET_CACHE_FILE = "kaggle_dataset.json"
# Fixed zip metadata so identical captures produce identical archives.
ARCHIVE_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
DEFAULT_POLL_SECONDS = 60.0
DEFAULT_DATASET_READY_TIMEOUT_SECONDS = 600.0
COPY_CHUNK = 1024 * 1024
SLUG_LIMIT = 50

# Defaults for a run that does not override them in config_json.
DEFAULT_ITERATIONS = 30000
DEFAULT_STRIDE = 1
DEFAULT_MAX_SIDE = 1600
DEFAULT_SMOKE_STRIDE = 8

METRIC_NAMES = ("psnr", "ssim", "lpips")


class KaggleRunError(RuntimeError):
    """A kaggle run failed for a reason worth reporting verbatim."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        value = default
    return max(0.0, value)


def poll_seconds() -> float:
    return _float_env("KAGGLE_POLL_SECONDS", DEFAULT_POLL_SECONDS)


def dataset_ready_timeout() -> float:
    """How long to wait for Kaggle to finish processing an uploaded dataset."""
    return _float_env("KAGGLE_DATASET_READY_TIMEOUT_SECONDS", DEFAULT_DATASET_READY_TIMEOUT_SECONDS)


def dataset_ready_fallback() -> float:
    """Fixed wait when the status endpoint is unavailable (e.g. token lacks the scope)."""
    return _float_env("KAGGLE_DATASET_READY_FALLBACK_SECONDS", 180.0)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _positive_int(config: dict[str, Any], name: str, default: int) -> int:
    value = config.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise KaggleRunError(
            "KAGGLE_INVALID_CONFIG", f"{name} must be a positive integer, got {value!r}"
        )
    return value


def kaggle_config(run: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """The driver's config.json, validated before anything is uploaded."""
    method = str(run.get("method") or "")
    if method not in ("nerfacto", "splatfacto"):
        raise KaggleRunError(
            "KAGGLE_INVALID_CONFIG",
            f"method {method!r} is not supported on Kaggle (nerfacto, splatfacto)",
        )
    driver_config = {
        "method": method,
        "iterations": _positive_int(config, "iterations", DEFAULT_ITERATIONS),
        "stride": _positive_int(config, "stride", DEFAULT_STRIDE),
        "max_side": _positive_int(config, "max_side", DEFAULT_MAX_SIDE),
        "smoke_stride": _positive_int(config, "smoke_stride", DEFAULT_SMOKE_STRIDE),
    }
    # Video capture treatment: passed through only when the run sets it, so
    # the driver's own defaults (8 fps, 300 frames) stay authoritative.
    for name in ("video_fps", "video_max_frames"):
        if name in config:
            driver_config[name] = _positive_int(config, name, 1)
    return driver_config


def _archive_member(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=ARCHIVE_TIMESTAMP)
    info.create_system = 3
    info.external_attr = 0o644 << 16
    info.compress_type = zipfile.ZIP_STORED
    return info


def _safe_member_name(name: str) -> str:
    parts = Path(name).parts
    if Path(name).is_absolute() or any(part in ("", ".", "..") for part in parts):
        raise KaggleRunError("KAGGLE_INVALID_BUNDLE", f"unsafe archive member name: {name!r}")
    return name


def build_bundle(dataset_path: str | Path, config: dict[str, Any], bundle_dir: Path) -> int:
    """Write ``bundle_dir/bundle.zip`` with config.json and images/* or video/*.

    A single archive is uploaded as one plain file: the Kaggle client skips
    folders unless it is in dir-mode. Members are regular files only, in a
    fixed order with fixed metadata, so the same capture gives the same zip.
    A video capture gets ``source_type: video`` in config.json so the driver
    extracts frames before preparing images.
    """
    source = Path(dataset_path)
    if source.is_dir():
        images = sorted(
            p
            for p in source.iterdir()
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        videos = sorted(
            p
            for p in source.iterdir()
            if p.is_file() and not p.is_symlink() and p.suffix.lower() in VIDEO_SUFFIXES
        )
    else:
        images, videos = [], []
    if images and videos:
        raise KaggleRunError(
            "KAGGLE_INVALID_BUNDLE",
            f"{source} contains both images and video; a capture is one or the other",
        )
    if len(videos) > 1:
        raise KaggleRunError(
            "KAGGLE_INVALID_BUNDLE", f"expected one video in {source}, found {len(videos)}"
        )
    if not images and not videos:
        raise KaggleRunError(
            "KAGGLE_DATASET_EMPTY", f"no .jpg/.jpeg/.png images or video found in {source}"
        )
    bundle_dir.mkdir(parents=True, exist_ok=True)
    archive_path = bundle_dir / BUNDLE_ARCHIVE_FILE
    tmp = archive_path.with_name(archive_path.name + ".tmp")
    driver_config = {**config, "source_type": "video"} if videos else config
    with zipfile.ZipFile(tmp, "w") as archive:
        archive.writestr(
            _archive_member(_safe_member_name("config.json")),
            json.dumps(driver_config, indent=2) + "\n",
        )
        for image in images:
            member = _safe_member_name(f"images/{image.name}")
            with image.open("rb") as src, archive.open(_archive_member(member), "w") as dst:
                shutil.copyfileobj(src, dst)
        for video in videos:
            member = _safe_member_name(f"video/{video.name}")
            with video.open("rb") as src, archive.open(_archive_member(member), "w") as dst:
                shutil.copyfileobj(src, dst)
    os.replace(tmp, archive_path)
    return len(images) + len(videos)


def _slug(value: str, limit: int) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return cleaned[:limit].strip("-")


def run_slug(prefix: str, run_id: str, limit: int = SLUG_LIMIT) -> str:
    """Kaggle-safe slug that stays unique per run even after truncation."""
    digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:8]
    head = _slug(prefix, limit - len(digest) - 1) or "run"
    return f"{head}-{digest}"


def dataset_slug(dataset_id: str) -> str:
    """Kaggle dataset slug for an app dataset: stable across every run on it."""
    return run_slug("threedee-data", dataset_id)


def dataset_cache_path(dataset_id: str) -> Path:
    return datasets_root() / dataset_id / KAGGLE_DATASET_CACHE_FILE


def bundle_sha256(bundle_dir: Path) -> str:
    """SHA-256 of the produced ``bundle.zip``, in chunks."""
    digest = hashlib.sha256()
    with (bundle_dir / BUNDLE_ARCHIVE_FILE).open("rb") as handle:
        for chunk in iter(lambda: handle.read(COPY_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_dataset_cache(dataset_id: str) -> dict[str, str] | None:
    """The cached remote ref, or None when the cache is missing or corrupt."""
    try:
        data = json.loads(dataset_cache_path(dataset_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    ref, sha256 = data.get("ref"), data.get("sha256")
    if not isinstance(ref, str) or not ref or not isinstance(sha256, str) or not sha256:
        return None
    return {"ref": ref, "sha256": sha256}


def write_dataset_cache(dataset_id: str, ref: str, sha256: str) -> None:
    _write_json(
        dataset_cache_path(dataset_id),
        {"ref": ref, "sha256": sha256, "updated_at": _now_iso()},
    )


def build_kernel_dir(
    kernel_dir: Path,
    *,
    username: str,
    kernel_prefix: str,
    run_id: str,
    dataset_ref: str,
) -> str:
    """Fill the kernel template, copy driver.py and return the kernel reference."""
    template = json.loads((REMOTE_DIR / "kernel-metadata.template.json").read_text(encoding="utf-8"))
    if not isinstance(template, dict):
        raise KaggleRunError("KAGGLE_INVALID_KERNEL", "kernel metadata template is not an object")
    kernel_slug = run_slug(kernel_prefix, run_id)
    kernel_ref = f"{username}/{kernel_slug}"
    template.update(
        {
            "id": kernel_ref,
            # Kaggle derives a NEW kernel's slug from its title; if they differ the
            # pushed kernel gets another slug and status polling fails with a 403.
            "title": kernel_slug,
            "dataset_sources": [dataset_ref],
            "enable_gpu": True,
            "enable_internet": True,
        }
    )
    kernel_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REMOTE_DIR / "driver.py", kernel_dir / "driver.py")
    _write_json(kernel_dir / KERNEL_METADATA_FILE, template)
    return kernel_ref


def copy_output_bundle(source: Path, target: Path, manifest_path: Path) -> list[str]:
    """Copy the downloaded kernel output into the run directory.

    Regular files only (no symlinks), with the same total-size cap the import
    endpoint enforces. ``result_manifest.json`` is also written to the run's
    manifest path when the two differ.
    """
    limit = _max_import_bytes()
    warnings: list[str] = []
    total = 0
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        relative = path.relative_to(source)
        if path.is_symlink():
            warnings.append(f"{relative}: symlink skipped")
            continue
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with path.open("rb") as src, destination.open("wb") as dst:
            while chunk := src.read(COPY_CHUNK):
                total += len(chunk)
                if total > limit:
                    raise KaggleRunError(
                        "KAGGLE_OUTPUT_TOO_LARGE",
                        f"downloaded output exceeds MAX_IMPORT_MB ({limit // (1024 * 1024)})",
                    )
                dst.write(chunk)
    bundled_manifest = target / RESULT_MANIFEST_FILE
    if bundled_manifest.is_file() and bundled_manifest.resolve() != manifest_path.resolve():
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundled_manifest, manifest_path)
    return warnings


def persist_run_records(run_id: str, manifest: dict[str, Any], output_dir: Path) -> list[str]:
    """Store only measured metrics and present artifacts as Metric/Artifact rows."""
    warnings: list[str] = []
    metrics = _import_metrics(manifest, warnings)
    artifacts = _import_artifacts(manifest, output_dir, warnings)
    session = get_session()
    try:
        session.query(Metric).filter(Metric.run_id == run_id).delete()
        session.query(Artifact).filter(Artifact.run_id == run_id).delete()
        for metric in metrics:
            session.add(Metric(run_id=run_id, **metric))
        for artifact in artifacts:
            session.add(Artifact(run_id=run_id, **artifact))
        session.commit()
    finally:
        session.close()
    return warnings


def write_failure_manifest(
    path: Path,
    *,
    run: dict[str, Any],
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> None:
    """Honest failure bundle: null metrics, the exact error, no invented values."""
    method = run.get("method") or "unknown"
    _write_json(
        path,
        {
            "schema_version": "1.0",
            "job_id": run["id"],
            "method": method,
            "status": "failed",
            "is_mock": False,
            "finished_at": _now_iso(),
            "metrics": {
                name: {
                    "name": name,
                    "value": None,
                    "unit": "dB" if name == "psnr" else "score",
                    "split": "eval",
                    "measured": False,
                }
                for name in METRIC_NAMES
            },
            "artifacts": [],
            "failure": {"code": code, "message": message, "details": details or {}},
        },
    )
