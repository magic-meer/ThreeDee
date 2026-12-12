"""Reconstruction run endpoints backed by SQLAlchemy."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from backend.app.db.session import get_session
from backend.app.db.models import Artifact, Dataset, Metric, Project, Run

router = APIRouter(tags=["runs"])

REPO_ROOT = Path(__file__).resolve().parents[4]
ACTIVE_RUN_STATUSES = ("CLAIMED", "TRAINING", "CANCELLING")
TERMINAL_RUN_STATUSES = ("COMPLETED", "FAILED", "CANCELLED", "PENDING_GPU_VALIDATION")
# The worker heartbeats every 15s; four missed beats (strictly 60s) means it is gone.
HEARTBEAT_ALIVE_SECONDS = 60.0
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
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
        "heartbeat_at": run.heartbeat_at.isoformat() if run.heartbeat_at else None,
        "heartbeat_age_seconds": round(heartbeat_age, 1) if heartbeat_age is not None else None,
        "created_at": run.created_at.isoformat() if run.created_at else None,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
    }


@router.post("/projects/{project_id}/runs")
async def create_run(project_id: str, run: dict) -> dict:
    """Create and queue a reconstruction run."""
    dataset_id = run.get("dataset_id")
    if not dataset_id:
        raise HTTPException(status_code=422, detail="dataset_id is required")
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
        if session.get(Run, run_id):
            raise HTTPException(status_code=409, detail="Run already exists")
        record = Run(
            id=run_id,
            project_id=project_id,
            dataset_id=dataset_id,
            method=run.get("method", "nerfacto"),
            status="CREATED",
            config_json=json.dumps(run.get("config", {})),
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        return _run_to_dict(record)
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
        runs = query.all()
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
    """List artifacts from the result manifest and the Artifact table, verified on disk."""
    session = get_session()
    try:
        run = session.get(Run, run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        output_dir = _run_output_dir(run)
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
            if not path.exists():
                warnings.append(f"{relative}: missing on disk")
                missing.append({"relative_path": relative, "reason": "missing"})
                continue
            if not path.is_file():
                warnings.append(f"{relative}: not a file")
                missing.append({"relative_path": relative, "reason": "not_a_file"})
                continue
            artifacts.append(
                {
                    "kind": entry.get("kind"),
                    "relative_path": relative,
                    "mime_type": entry.get("mime_type"),
                    "size_bytes": path.stat().st_size,
                    "source": entry.get("source"),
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
