"""Reconstruction run endpoints backed by SQLAlchemy."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from backend.app.api.routes.datasets import (
    EXTERNAL_DATASET_SOURCE_TYPE,
    dataset_effective_status,
    dataset_storage_state,
)
from backend.app.api.serialization import iso_utc
from backend.app.db.session import get_session
from backend.app.db.models import Artifact, Dataset, Metric, Project, Run
from backend.app.services.kaggle_executor import (
    KaggleClient,
    _short_error,
    kaggle_configured,
    kernel_output_pattern,
)

router = APIRouter(tags=["runs"])

REPO_ROOT = Path(__file__).resolve().parents[4]
ACTIVE_RUN_STATUSES = ("CLAIMED", "TRAINING", "CANCELLING")
TERMINAL_RUN_STATUSES = ("COMPLETED", "FAILED", "CANCELLED", "PENDING_GPU_VALIDATION")
# The worker heartbeats every 15s; four missed beats (strictly 60s) means it is gone.
HEARTBEAT_ALIVE_SECONDS = 60.0
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
KNOWN_METHODS = ("nerfacto", "splatfacto", "tiny_nerf", "mock")
DEFAULT_TAIL_LINES = 200
MAX_TAIL_LINES = 5000
MAX_TAIL_BYTES = 256 * 1024
MAX_MANIFEST_BYTES = 32 * 1024 * 1024
ARTIFACT_MEDIA_TYPES = {
    "render": "image/png",
    "config": "application/json",
    "report": "application/json",
    "log": "text/plain",
}
DEFAULT_MEDIA_TYPE = "application/octet-stream"

# External run imports: bundles are dropped under <STORAGE_ROOT>/imports and
# copied into <STORAGE_ROOT>/runs/<run_id> before any database row is created.
IMPORTS_DIRNAME = "imports"
IMPORT_STATUS_MAP = {
    "completed": "COMPLETED",
    "failed": "FAILED",
    "cancelled": "CANCELLED",
    "pending_gpu_validation": "PENDING_GPU_VALIDATION",
}
DEFAULT_MAX_IMPORT_MB = 20480
IMPORT_COPY_CHUNK = 1024 * 1024


def _require_project(project_id: str, session) -> None:
    if session.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")


def _storage_root() -> Path:
    root = Path(os.environ.get("STORAGE_ROOT", "./storage")).expanduser()
    if not root.is_absolute():
        root = REPO_ROOT / root
    return root.resolve()


def _resolve_within_storage(raw: str | None) -> Path | None:
    """Resolve a stored path; ``None`` unless it stays inside STORAGE_ROOT."""
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    resolved = path.resolve()
    return resolved if resolved.is_relative_to(_storage_root()) else None


def _run_output_dir(run: Run) -> Path:
    if run.output_path:
        path = Path(run.output_path).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
        return path.resolve()
    return (_storage_root() / "runs" / run.id).resolve()


def _manifest_path(run: Run) -> Path | None:
    raw = run.result_manifest_path or str(_run_output_dir(run) / "result_manifest.json")
    return _resolve_within_storage(raw)


def _kernel_ref(run: Run) -> str | None:
    """The Kaggle kernel this run executed on, as the worker reported it.

    A failed run's progress can be overwritten without the kernel field, but
    the error details keep it, so check both.
    """
    progress = _json_column(run.progress_json, {})
    if isinstance(progress, dict):
        kernel = progress.get("kernel")
        if isinstance(kernel, str) and kernel.strip():
            return kernel.strip()
    error = _json_column(run.error_json, {})
    details = error.get("details") if isinstance(error, dict) else None
    kernel = details.get("kernel") if isinstance(details, dict) else None
    return kernel.strip() if isinstance(kernel, str) and kernel.strip() else None


def _read_json_object(path: Path | None, warnings: list[str] | None = None) -> dict | None:
    if path is None or not path.is_file():
        return None
    try:
        with path.open("rb") as handle:
            data = handle.read(MAX_MANIFEST_BYTES + 1)
    except OSError:
        if warnings is not None:
            warnings.append("Result manifest could not be read")
        return None
    if len(data) > MAX_MANIFEST_BYTES:
        if warnings is not None:
            warnings.append(
                f"Result manifest exceeds {MAX_MANIFEST_BYTES} bytes; ignoring it"
            )
        return None
    try:
        value = json.loads(data.decode("utf-8"))
    except ValueError:
        if warnings is not None:
            warnings.append("Result manifest is not valid JSON; ignoring it")
        return None
    return value if isinstance(value, dict) else None


def _json_column(raw: str | None, default):
    """Decode a JSON text column; a corrupt value degrades to the raw string."""
    if not raw:
        return default
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _manifest_artifact_entries(manifest: dict) -> list[dict]:
    items = manifest.get("artifacts")
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]


def _is_measured(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_artifact_name(name: str) -> None:
    """Reject names that could escape the run output directory."""
    if (
        not name
        or "\x00" in name
        or Path(name).is_absolute()
        or ".." in PurePosixPath(name).parts
    ):
        raise HTTPException(status_code=400, detail="Unsafe artifact path")


def _manifest_artifacts(run: Run) -> list[dict]:
    manifest = _read_json_object(_manifest_path(run))
    if manifest is None:
        return []
    return _manifest_artifact_entries(manifest)


def _tail_lines(path: Path, limit: int) -> tuple[list[str], bool]:
    """Read at most MAX_TAIL_BYTES from the end of the file, never all of it."""
    size = path.stat().st_size
    start = max(0, size - MAX_TAIL_BYTES)
    with path.open("rb") as handle:
        handle.seek(start)
        data = handle.read()
    if start > 0:
        # Drop the partial first line produced by the byte cut.
        newline = data.find(b"\n")
        data = data[newline + 1 :] if newline != -1 else b""
    lines = data.decode("utf-8", errors="replace").splitlines()
    return lines[-limit:], start > 0 or len(lines) > limit


def _heartbeat_age_seconds(run: Run) -> float | None:
    if run.heartbeat_at is None:
        return None
    heartbeat = run.heartbeat_at
    if heartbeat.tzinfo is None:
        # SQLite drops the offset; the worker always writes UTC.
        heartbeat = heartbeat.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - heartbeat).total_seconds())


def _max_import_bytes() -> int:
    raw = os.environ.get("MAX_IMPORT_MB")
    try:
        megabytes = int(raw) if raw else DEFAULT_MAX_IMPORT_MB
    except ValueError:
        megabytes = DEFAULT_MAX_IMPORT_MB
    return max(1, megabytes) * 1024 * 1024


def _imports_root() -> Path:
    root = (_storage_root() / IMPORTS_DIRNAME).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def _resolve_import_source(raw) -> Path:
    """Resolve source_dir inside <STORAGE_ROOT>/imports, rejecting escapes."""
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise HTTPException(status_code=422, detail="source_dir is required")
    root = _imports_root()
    candidate = Path(raw.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root):
        raise HTTPException(
            status_code=400,
            detail=f"source_dir must stay inside {root}",
        )
    if not resolved.is_dir():
        raise HTTPException(status_code=400, detail="source_dir is not a directory")
    return resolved


def _read_import_manifest(source: Path) -> tuple[dict, bytes]:
    path = source / "result_manifest.json"
    if path.is_symlink() or not path.is_file():
        raise HTTPException(
            status_code=422,
            detail="source_dir must contain a regular result_manifest.json",
        )
    with path.open("rb") as handle:
        data = handle.read(MAX_MANIFEST_BYTES + 1)
    if len(data) > MAX_MANIFEST_BYTES:
        raise HTTPException(
            status_code=422,
            detail=f"result_manifest.json exceeds {MAX_MANIFEST_BYTES} bytes",
        )
    try:
        manifest = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="result_manifest.json is not valid JSON") from exc
    if not isinstance(manifest, dict):
        raise HTTPException(status_code=422, detail="result_manifest.json must be a JSON object")
    return manifest, data


def _import_status(manifest: dict) -> str:
    raw = manifest.get("status")
    status = IMPORT_STATUS_MAP.get(raw.strip().lower()) if isinstance(raw, str) else None
    if status is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "result_manifest.json status must be one of "
                "completed, failed, cancelled, PENDING_GPU_VALIDATION"
            ),
        )
    return status


def _import_method(manifest: dict, override) -> str:
    for candidate in (manifest.get("method"), override):
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        method = candidate.strip()
        if len(method) > 64 or any(ord(char) < 32 for char in method):
            raise HTTPException(status_code=422, detail="method is not a valid name")
        return method
    raise HTTPException(
        status_code=422,
        detail="result_manifest.json has no method and no method was provided",
    )


def _import_metrics(manifest: dict, warnings: list[str]) -> list[dict]:
    """Only finite measured numbers become Metric rows; nulls are reported."""
    sources = [manifest.get("metrics")]
    report = manifest.get("evaluation_report")
    if isinstance(report, dict):
        sources.append(report.get("metrics"))
    rows: dict[str, dict] = {}
    for source in sources:
        if source is None:
            continue
        if not isinstance(source, dict):
            raise HTTPException(
                status_code=422, detail="result_manifest.json metrics must be an object"
            )
        for key, record in source.items():
            name = str(key)
            if isinstance(record, dict):
                raw_name = record.get("name")
                if isinstance(raw_name, str) and raw_name:
                    name = raw_name
                value = record.get("value")
                unit = record.get("unit") if isinstance(record.get("unit"), str) else None
                raw_split = record.get("split")
                split = raw_split if isinstance(raw_split, str) and raw_split else "eval"
            elif _is_measured(record):
                value, unit, split = record, None, "eval"
            else:
                warnings.append(f"Metric {name}: not a metric record; skipped")
                continue
            if value is None:
                warnings.append(f"Metric {name}: no measured value; not stored")
                continue
            try:
                finite = _is_measured(value) and math.isfinite(float(value))
            except OverflowError:  # huge JSON integers overflow float conversion
                finite = False
            if not finite:
                warnings.append(f"Metric {name}: not a finite number; not stored")
                continue
            rows[name] = {
                "name": name,
                "value": float(value),
                "unit": unit,
                "split": split,
            }
    return list(rows.values())


def _finite_json(value, field: str, warnings: list[str]):
    """Return a JSON-safe copy, or None when it holds non-finite numbers."""
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except ValueError:
        warnings.append(f"{field}: contains non-finite numbers; not stored")
        return None


def _import_timestamp(value, field: str, warnings: list[str]) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        warnings.append(f"{field}: not an ISO timestamp; left empty")
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        warnings.append(f"{field}: not an ISO timestamp; left empty")
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _copy_import_bundle(source: Path, target: Path) -> tuple[int, list[str]]:
    """Copy regular files only (no symlinks) with a hard total size cap."""
    limit = _max_import_bytes()
    warnings: list[str] = []
    total = 0
    target.mkdir(parents=False, exist_ok=False)
    for dirpath, dirnames, filenames in os.walk(source, followlinks=False):
        base = Path(dirpath)
        for name in sorted(dirnames):
            if (base / name).is_symlink():
                warnings.append(f"{(base / name).relative_to(source)}: symlink skipped")
        dirnames[:] = sorted(name for name in dirnames if not (base / name).is_symlink())
        for name in sorted(filenames):
            path = base / name
            relative = path.relative_to(source)
            if path.is_symlink():
                warnings.append(f"{relative}: symlink skipped")
                continue
            if not path.is_file():
                warnings.append(f"{relative}: not a regular file; skipped")
                continue
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                with path.open("rb") as src, destination.open("xb") as dst:
                    while chunk := src.read(IMPORT_COPY_CHUNK):
                        total += len(chunk)
                        if total > limit:
                            raise HTTPException(
                                status_code=413,
                                detail=f"Bundle exceeds MAX_IMPORT_MB ({limit // (1024 * 1024)})",
                            )
                        dst.write(chunk)
            except OSError as exc:
                raise HTTPException(
                    status_code=400, detail=f"Could not copy {relative}: {exc}"
                ) from exc
    return total, warnings


def _import_artifacts(manifest: dict, target: Path, warnings: list[str]) -> list[dict]:
    entries = manifest.get("artifacts")
    if entries is None:
        return []
    if not isinstance(entries, list):
        raise HTTPException(
            status_code=422, detail="result_manifest.json artifacts must be a list"
        )
    rows: list[dict] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            warnings.append(f"Artifact #{index}: not an object; skipped")
            continue
        relative = entry.get("relative_path")
        if (
            not isinstance(relative, str)
            or not relative
            or "\x00" in relative
            or Path(relative).is_absolute()
            or ".." in PurePosixPath(relative).parts
        ):
            warnings.append(f"Artifact #{index}: unsafe or missing relative_path; skipped")
            continue
        path = (target / relative).resolve()
        if not path.is_relative_to(target):
            warnings.append(f"{relative}: resolves outside the run directory; skipped")
            continue
        if not path.is_file():
            warnings.append(f"{relative}: not present in the bundle; skipped")
            continue
        kind = entry.get("kind")
        mime_type = entry.get("mime_type")
        rows.append(
            {
                "kind": kind if isinstance(kind, str) and kind else "other",
                "relative_path": relative,
                "mime_type": mime_type if isinstance(mime_type, str) else None,
                "size_bytes": path.stat().st_size,
            }
        )
    return rows


def _find_run_log(target: Path) -> str | None:
    for candidate in (target / "logs" / "run.log", target / "run.log"):
        if candidate.is_file():
            return str(candidate)
    logs = target / "logs"
    if logs.is_dir():
        files = sorted(path for path in logs.rglob("*") if path.is_file())
        if files:
            return str(files[0])
    return None


def _external_dataset(project_id: str, session) -> Dataset:
    """The clearly-labelled dataset that owns externally produced runs."""
    dataset = (
        session.query(Dataset)
        .filter(
            Dataset.project_id == project_id,
            Dataset.source_type == EXTERNAL_DATASET_SOURCE_TYPE,
        )
        .first()
    )
    if dataset is None:
        dataset = Dataset(
            id=str(uuid.uuid4()),
            project_id=project_id,
            name="External imports",
            source_type=EXTERNAL_DATASET_SOURCE_TYPE,
            status="external",
            image_count=0,
        )
        session.add(dataset)
        session.flush()
    return dataset


def _find_imported_run(session, project_id: str, manifest_sha256: str) -> Run | None:
    for run in session.query(Run).filter(Run.project_id == project_id).all():
        config = _json_column(run.config_json, {})
        if isinstance(config, dict) and config.get("manifest_sha256") == manifest_sha256:
            return run
    return None


def _run_to_dict(run: Run) -> dict:
    heartbeat_age = _heartbeat_age_seconds(run)
    return {
        "id": run.id,
        "project_id": run.project_id,
        "dataset_id": run.dataset_id,
        "method": run.method,
        "status": run.status,
        "config": _json_column(run.config_json, {}),
        "progress": _json_column(run.progress_json, {}),
        "error": _json_column(run.error_json, None),
        "worker_id": run.worker_id,
        "worker_alive": (
            run.status in ACTIVE_RUN_STATUSES
            and heartbeat_age is not None
            and heartbeat_age < HEARTBEAT_ALIVE_SECONDS
        ),
        "heartbeat_at": iso_utc(run.heartbeat_at),
        "heartbeat_age_seconds": round(heartbeat_age, 1) if heartbeat_age is not None else None,
        "created_at": iso_utc(run.created_at),
        "started_at": iso_utc(run.started_at),
        "finished_at": iso_utc(run.finished_at),
    }


@router.post("/projects/{project_id}/runs")
async def create_run(project_id: str, run: dict) -> dict:
    """Create and queue a reconstruction run."""
    dataset_id = run.get("dataset_id")
    if not dataset_id:
        raise HTTPException(status_code=422, detail="dataset_id is required")
    method = run.get("method", "nerfacto")
    if not isinstance(method, str) or method not in KNOWN_METHODS:
        raise HTTPException(
            status_code=422,
            detail=f"method must be one of {', '.join(KNOWN_METHODS)}",
        )
    run_id = run.get("id")
    if run_id is None:
        run_id = str(uuid.uuid4())
    elif not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id):
        raise HTTPException(
            status_code=422,
            detail="id must be a string matching [A-Za-z0-9][A-Za-z0-9._-]{0,127}",
        )
    session = get_session()
    try:
        _require_project(project_id, session)
        dataset = session.get(Dataset, dataset_id)
        if dataset is None or dataset.project_id != project_id:
            raise HTTPException(status_code=404, detail="Dataset not found in project")
        storage_present, stored_file_count = dataset_storage_state(dataset)
        effective_status = dataset_effective_status(
            dataset, storage_present, stored_file_count
        )
        if not storage_present or stored_file_count == 0:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Dataset is not runnable ({effective_status}): dataset has no stored "
                    "files (external import or deleted); upload images/video or pick "
                    "another dataset"
                ),
            )
        if session.get(Run, run_id):
            raise HTTPException(status_code=409, detail="Run already exists")
        record = Run(
            id=run_id,
            project_id=project_id,
            dataset_id=dataset_id,
            method=method,
            status="CREATED",
            config_json=json.dumps(run.get("config", {})),
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        return _run_to_dict(record)
    finally:
        session.close()


@router.post("/projects/{project_id}/runs/import")
def import_run(project_id: str, body: dict) -> dict:
    """Import a run bundle produced outside this machine, e.g. on Kaggle.

    The bundle must sit under ``<STORAGE_ROOT>/imports``. Its
    ``result_manifest.json`` is the only source of status, method, metrics and
    artifacts; nothing is invented, and only files actually present are copied.
    """
    source = _resolve_import_source(body.get("source_dir"))
    manifest, manifest_bytes = _read_import_manifest(source)
    status = _import_status(manifest)
    method = _import_method(manifest, body.get("method"))
    title = body.get("title")
    if title is not None and (not isinstance(title, str) or not title.strip()):
        raise HTTPException(status_code=422, detail="title must be a non-empty string")
    warnings: list[str] = []
    metrics = _import_metrics(manifest, warnings)
    started_at = _import_timestamp(manifest.get("started_at"), "started_at", warnings)
    finished_at = _import_timestamp(manifest.get("finished_at"), "finished_at", warnings)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()

    session = get_session()
    target: Path | None = None
    try:
        _require_project(project_id, session)
        duplicate = _find_imported_run(session, project_id, manifest_sha256)
        if duplicate is not None:
            raise HTTPException(
                status_code=409, detail=f"Bundle already imported as run {duplicate.id}"
            )

        run_id = str(uuid.uuid4())
        target = (_storage_root() / "runs" / run_id).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        copied_bytes, copy_warnings = _copy_import_bundle(source, target)
        warnings.extend(copy_warnings)
        artifacts = _import_artifacts(manifest, target, warnings)

        dataset = _external_dataset(project_id, session)
        summary = manifest.get("training_summary")
        failure = manifest.get("failure")
        config: dict = {
            "imported_from": str(source),
            "external": True,
            "manifest_sha256": manifest_sha256,
            "imported_bytes": copied_bytes,
        }
        if title is not None:
            config["title"] = title.strip()
        if isinstance(summary, dict):
            safe_summary = _finite_json(summary, "training_summary", warnings)
            if safe_summary is not None:
                config["training_summary"] = safe_summary
        safe_failure = (
            _finite_json(failure, "failure", warnings)
            if isinstance(failure, dict)
            else None
        )
        if warnings:
            config["import_warnings"] = warnings

        record = Run(
            id=run_id,
            project_id=project_id,
            dataset_id=dataset.id,
            method=method,
            status=status,
            config_json=json.dumps(config),
            result_manifest_path=str(target / "result_manifest.json"),
            output_path=str(target),
            log_path=_find_run_log(target),
            error_json=json.dumps(safe_failure) if safe_failure is not None else None,
            started_at=started_at,
            finished_at=finished_at,
        )
        session.add(record)
        for metric in metrics:
            session.add(Metric(run_id=run_id, **metric))
        for artifact in artifacts:
            session.add(Artifact(run_id=run_id, **artifact))
        session.commit()
        session.refresh(record)
        return _run_to_dict(record)
    except Exception:
        if target is not None:
            shutil.rmtree(target, ignore_errors=True)
        raise
    finally:
        session.close()


@router.get("/runs")
async def list_runs(project_id: str | None = None) -> dict[str, list[dict]]:
    """List runs, optionally filtered by project."""
    session = get_session()
    try:
        query = session.query(Run)
        if project_id:
            query = query.filter(Run.project_id == project_id)
        runs = query.order_by(Run.created_at.desc()).all()
        return {"runs": [_run_to_dict(r) for r in runs]}
    finally:
        session.close()


@router.get("/runs/{run_id}")
async def get_run(run_id: str) -> dict:
    """Get run details and current state."""
    session = get_session()
    try:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return _run_to_dict(run)
    finally:
        session.close()


@router.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: str) -> dict:
    """Request cancellation."""
    session = get_session()
    try:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        if run.status in TERMINAL_RUN_STATUSES:
            raise HTTPException(
                status_code=409,
                detail=f"Run is {run.status} and can no longer be cancelled",
            )
        run.status = "CANCELLING"
        session.commit()
        return {"run_id": run_id, "status": "CANCELLING"}
    finally:
        session.close()


@router.post("/runs/{run_id}/retry")
async def retry_run(run_id: str) -> dict:
    """Create a new attempt from saved config."""
    session = get_session()
    try:
        original = session.get(Run, run_id)
        if original is None:
            raise HTTPException(status_code=404, detail="Run not found")
        config = _json_column(original.config_json, {})
        if isinstance(config, dict) and config.get("external"):
            raise HTTPException(
                status_code=409, detail="Imported runs cannot be retried locally"
            )
        new_id = str(uuid.uuid4())
        record = Run(
            id=new_id,
            project_id=original.project_id,
            dataset_id=original.dataset_id,
            method=original.method,
            status="CREATED",
            config_json=original.config_json,
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        return _run_to_dict(record)
    finally:
        session.close()


@router.get("/runs/{run_id}/logs")
async def get_run_logs(
    run_id: str,
    tail: int = Query(DEFAULT_TAIL_LINES, ge=1, le=MAX_TAIL_LINES),
) -> dict:
    """Read the tail of the run log without loading the whole file."""
    session = get_session()
    try:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        log_path = _resolve_within_storage(run.log_path)
        if run.log_path and log_path is None:
            raise HTTPException(status_code=400, detail="Run log path is outside STORAGE_ROOT")
        if log_path is None or not log_path.is_file():
            raise HTTPException(status_code=404, detail="Log file not found for this run")
        lines, truncated = _tail_lines(log_path, tail)
        return {"run_id": run_id, "logs": lines, "truncated": truncated}
    finally:
        session.close()


@router.get("/runs/{run_id}/artifacts")
async def list_artifacts(run_id: str) -> dict:
    """List artifacts from the result manifest and the Artifact table, verified on disk.

    Each artifact reports ``cached`` (the file is on disk) and ``fetchable``
    (missing locally, but the run has a Kaggle kernel output to fetch it from).
    """
    session = get_session()
    try:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        output_dir = _run_output_dir(run)
        kernel_ref = _kernel_ref(run)
        warnings: list[str] = []
        manifest = _read_json_object(_manifest_path(run), warnings)

        entries: list[dict] = []
        if manifest is not None:
            items = manifest.get("artifacts")
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        entries.append({**item, "source": "manifest"})
            elif items is not None:
                warnings.append("Result manifest 'artifacts' is not a list; ignoring it")
        for record in session.query(Artifact).filter(Artifact.run_id == run_id).all():
            entries.append(
                {
                    "kind": record.kind,
                    "relative_path": record.relative_path,
                    "mime_type": record.mime_type,
                    "size_bytes": record.size_bytes,
                    "source": "database",
                }
            )

        artifacts: list[dict] = []
        missing: list[dict] = []
        seen: set[str] = set()
        for entry in entries:
            relative = str(entry.get("relative_path") or "")
            if not relative or relative in seen:
                continue
            seen.add(relative)
            path = (output_dir / relative).resolve()
            if not path.is_relative_to(_storage_root()):
                warnings.append(f"{relative}: path escapes STORAGE_ROOT")
                missing.append({"relative_path": relative, "reason": "outside_storage_root"})
                continue
            if path.exists() and not path.is_file():
                warnings.append(f"{relative}: not a file")
                missing.append({"relative_path": relative, "reason": "not_a_file"})
                continue
            cached = path.is_file()
            if not cached:
                warnings.append(f"{relative}: missing on disk")
            artifacts.append(
                {
                    "kind": entry.get("kind"),
                    "relative_path": relative,
                    "mime_type": entry.get("mime_type"),
                    "size_bytes": path.stat().st_size if cached else None,
                    "source": entry.get("source"),
                    "cached": cached,
                    "fetchable": (
                        not cached
                        and kernel_ref is not None
                        and entry.get("source") == "manifest"
                    ),
                }
            )
        if manifest is None:
            warnings.append("No result manifest found for this run")
        return {
            "run_id": run_id,
            "artifacts": artifacts,
            "missing": missing,
            "warnings": warnings,
        }
    finally:
        session.close()


@router.get("/runs/{run_id}/artifacts/{artifact_name:path}")
async def download_artifact(run_id: str, artifact_name: str) -> FileResponse:
    """Serve an artifact's bytes, resolved only from the run's result manifest."""
    session = get_session()
    try:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        _validate_artifact_name(artifact_name)
        entry = next(
            (
                item
                for item in _manifest_artifacts(run)
                if item.get("relative_path") == artifact_name
            ),
            None,
        )
        if entry is None:
            raise HTTPException(status_code=404, detail="Artifact not found for this run")
        path = (_run_output_dir(run) / artifact_name).resolve()
        if not path.is_relative_to(_storage_root()):
            raise HTTPException(status_code=400, detail="Artifact path is outside STORAGE_ROOT")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Artifact file is missing on disk")
        mime_type = entry.get("mime_type")
        media_type = (
            mime_type
            if isinstance(mime_type, str) and mime_type
            else ARTIFACT_MEDIA_TYPES.get(str(entry.get("kind")), DEFAULT_MEDIA_TYPE)
        )
        return FileResponse(path, media_type=media_type, filename=path.name)
    finally:
        session.close()


@router.post("/runs/{run_id}/artifacts/{artifact_name:path}/fetch")
def fetch_artifact(run_id: str, artifact_name: str) -> dict:
    """Fetch one remote artifact from the run's Kaggle kernel output into the run dir."""
    session = get_session()
    try:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        _validate_artifact_name(artifact_name)
        entry = next(
            (
                item
                for item in _manifest_artifacts(run)
                if item.get("relative_path") == artifact_name
            ),
            None,
        )
        if entry is None:
            raise HTTPException(status_code=404, detail="Artifact not found for this run")
        output_dir = _run_output_dir(run)
        path = (output_dir / artifact_name).resolve()
        if not path.is_relative_to(_storage_root()):
            raise HTTPException(status_code=400, detail="Artifact path is outside STORAGE_ROOT")

        def cached() -> dict:
            return {
                "status": "cached",
                "relative_path": artifact_name,
                "size_bytes": path.stat().st_size,
            }

        if path.is_file():
            return cached()
        kernel_ref = _kernel_ref(run)
        if kernel_ref is None:
            raise HTTPException(
                status_code=409,
                detail="Run has no Kaggle kernel reference; the artifact cannot be fetched",
            )
        try:
            # Exactly this file, independent of the metadata-only default: the
            # full relative path is the pattern and the end is anchored.
            KaggleClient().download_kernel_output(
                kernel_ref, output_dir, file_pattern=rf"{re.escape(artifact_name)}$"
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail=f"Kaggle fetch failed: {_short_error(exc)}"
            ) from exc
        if not path.is_file():
            raise HTTPException(
                status_code=502, detail=f"Kaggle output did not contain {artifact_name}"
            )
        return cached()
    finally:
        session.close()


@router.post("/runs/{run_id}/reconcile")
def reconcile_run(run_id: str) -> dict:
    """Reconcile a run with its Kaggle kernel after a lost dispatch.

    The kernel keeps running when the app loses the network, so a run can be
    FAILED while its kernel later completes. This asks Kaggle for the real
    status and, when the kernel completed, imports its output with the same
    helpers the worker uses. Safe to click repeatedly: a COMPLETED run is
    returned as-is and artifacts are deduplicated by relative_path.
    """
    session = get_session()
    try:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        kernel_ref = _kernel_ref(run)
        if kernel_ref is None:
            raise HTTPException(
                status_code=409,
                detail="Run has no Kaggle kernel reference to reconcile",
            )
        configured, missing = kaggle_configured()
        if not configured:
            raise HTTPException(
                status_code=409,
                detail=f"Kaggle is not configured (missing {', '.join(missing)})",
            )
        progress = _json_column(run.progress_json, {})
        if not isinstance(progress, dict):
            progress = {}

        if run.status == "COMPLETED":
            return {
                "kernel_status": progress.get("kernel_status"),
                "run_status": run.status,
                "message": "Run is already completed; nothing to reconcile",
                "metrics": [],
                "artifacts_imported": 0,
            }

        try:
            client = KaggleClient()
            kernel = client.get_kernel_status(kernel_ref)
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail=f"Kaggle status check failed: {_short_error(exc)}"
            ) from exc
        kernel_status = str(kernel.get("status") or "").strip().upper()

        def store_progress(stage: str | None = None) -> None:
            progress["kernel_status"] = kernel_status
            if stage is not None:
                progress["stage"] = stage
            run.progress_json = json.dumps(progress)
            session.commit()

        if kernel_status in ("RUNNING", "QUEUED"):
            store_progress("kernel_running" if kernel_status == "RUNNING" else "kernel_queued")
            return {
                "kernel_status": kernel_status,
                "run_status": run.status,
                "message": (
                    f"Kernel still {kernel_status.lower()} on Kaggle; the run status was left "
                    "unchanged - check again later"
                ),
            }

        if kernel_status == "ERROR":
            raw_failure = kernel.get("failure")
            message = (
                raw_failure
                if isinstance(raw_failure, str) and raw_failure
                else "Kaggle kernel failed"
            )
            run.error_json = json.dumps({"code": "KAGGLE_KERNEL_ERROR", "message": message})
            store_progress()
            return {
                "kernel_status": kernel_status,
                "run_status": run.status,
                "message": message,
            }

        if kernel_status != "COMPLETE":
            store_progress()
            return {
                "kernel_status": kernel_status or "UNKNOWN",
                "run_status": run.status,
                "message": (
                    f"Kaggle reported kernel status {kernel_status or 'unknown'}; "
                    "nothing to reconcile"
                ),
            }

        output_dir = _run_output_dir(run)
        try:
            client.download_kernel_output(
                kernel_ref, output_dir, file_pattern=kernel_output_pattern()
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail=f"Kaggle output download failed: {_short_error(exc)}"
            ) from exc

        warnings: list[str] = []
        manifest = _read_json_object(output_dir / "result_manifest.json", warnings)
        if manifest is None:
            manifest = _read_json_object(_manifest_path(run), warnings)
        if manifest is None:
            manifest = _read_json_object(output_dir / "summary.json", warnings)
        if manifest is None:
            store_progress()
            return {
                "kernel_status": kernel_status,
                "run_status": run.status,
                "message": (
                    "Kernel completed but its output has no result_manifest.json or "
                    "summary.json; nothing was imported"
                ),
            }

        if str(manifest.get("status") or "").strip().lower() == "failed":
            failure = manifest.get("failure")
            message = (
                failure.get("message")
                if isinstance(failure, dict) and isinstance(failure.get("message"), str)
                else "Kaggle kernel output reports a failed run"
            )
            run.error_json = json.dumps({"code": "KAGGLE_KERNEL_ERROR", "message": message})
            store_progress()
            return {
                "kernel_status": kernel_status,
                "run_status": run.status,
                "message": message,
            }

        metrics = _import_metrics(manifest, warnings)
        artifact_entries = _import_artifacts(manifest, output_dir, warnings)

        existing_paths = {
            row.relative_path
            for row in session.query(Artifact).filter(Artifact.run_id == run_id).all()
        }
        imported_artifacts = 0
        for entry in artifact_entries:
            if entry["relative_path"] in existing_paths:
                continue
            existing_paths.add(entry["relative_path"])
            session.add(Artifact(run_id=run_id, **entry))
            imported_artifacts += 1

        existing_metrics = {
            row.name: row for row in session.query(Metric).filter(Metric.run_id == run_id).all()
        }
        for item in metrics:
            row = existing_metrics.get(item["name"])
            if row is None:
                session.add(Metric(run_id=run_id, **item))
            else:
                row.value = item["value"]
                row.unit = item["unit"]
                row.split = item["split"]

        run.status = "COMPLETED"
        run.error_json = None
        if run.finished_at is None:
            run.finished_at = datetime.now(timezone.utc)
        store_progress("completed")

        measured = ", ".join(
            f"{item['name']} {item['value']:g}" + (f" {item['unit']}" if item["unit"] else "")
            for item in metrics
        )
        message = f"Kernel completed - imported {imported_artifacts} artifact(s)"
        if measured:
            message += f", {measured}"
        return {
            "kernel_status": kernel_status,
            "run_status": run.status,
            "message": message,
            "metrics": metrics,
            "artifacts_imported": imported_artifacts,
            "warnings": warnings,
        }
    finally:
        session.close()


@router.get("/runs/{run_id}/metrics")
async def get_run_metrics(run_id: str) -> dict:
    """Get measured metrics from the result manifest and the Metric table."""
    session = get_session()
    try:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        warnings: list[str] = []
        manifest = _read_json_object(_manifest_path(run), warnings)

        metrics: dict[str, dict] = {}
        if manifest is not None:
            evaluation_report = manifest.get("evaluation_report")
            evaluation_metrics = (
                evaluation_report.get("metrics")
                if isinstance(evaluation_report, dict)
                else None
            )
            sources = [manifest.get("metrics"), evaluation_metrics]
            for source in sources:
                if not isinstance(source, dict):
                    continue
                for name, record in source.items():
                    if isinstance(record, dict):
                        metrics[name] = {
                            "name": record.get("name", name),
                            "value": record.get("value"),
                            "unit": record.get("unit"),
                            "split": record.get("split", "eval"),
                            "source": "manifest",
                        }
        for record in session.query(Metric).filter(Metric.run_id == run_id).all():
            metrics[record.name] = {
                "name": record.name,
                "value": record.value,
                "unit": record.unit,
                "split": record.split,
                "source": "database",
            }
        measured = any(_is_measured(item["value"]) for item in metrics.values())
        return {
            "run_id": run_id,
            "measured": measured,
            "metrics": metrics,
            "warnings": warnings,
        }
    finally:
        session.close()
