"""Dataset metadata, storage location, and manifest operations."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any
from uuid import uuid4

from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.core.paths import resolve_storage_path
from backend.app.db import Dataset, Project
from backend.app.services.projects import ProjectNotFoundError

_MANIFEST_MAX_BYTES = 10 * 1024 * 1024


class DatasetError(RuntimeError):
    """Base error carrying the HTTP response details for a dataset request."""

    status_code = 409
    code = "dataset_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        details: list[Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code


class DatasetNotFoundError(DatasetError):
    """Raised when a dataset id does not exist."""

    status_code = 404
    code = "not_found"

    def __init__(self, dataset_id: str) -> None:
        super().__init__("Dataset not found.", details=[{"dataset_id": dataset_id}])


def _dataset_storage_path(dataset_id: str) -> str:
    return f"uploads/{dataset_id}/original"


def create_dataset(
    session: Session,
    settings: Settings,
    *,
    project_id: str,
    name: str,
    source_type: str,
) -> Dataset:
    """Create dataset metadata and an empty upload directory."""
    if session.get(Project, project_id) is None:
        raise ProjectNotFoundError(project_id)
    if source_type not in {"images", "video"}:
        raise DatasetError(
            "This dataset source type is not supported yet.",
            status_code=422,
            code="unsupported_source_type",
            details=[{"source_type": source_type, "supported": ["images", "video"]}],
        )

    dataset_id = str(uuid4())
    relative_path = _dataset_storage_path(dataset_id)
    directory = resolve_storage_path(settings.storage_root, relative_path)
    dataset = Dataset(
        id=dataset_id,
        project_id=project_id,
        name=name,
        source_type=source_type,
        storage_path=relative_path,
        status="created",
    )
    session.add(dataset)
    created_directory = False
    try:
        directory.mkdir(parents=True, exist_ok=False)
        created_directory = True
        session.flush()
        session.refresh(dataset)
    except Exception:
        if created_directory:
            shutil.rmtree(directory, ignore_errors=True)
        raise
    return dataset


def get_dataset(session: Session, dataset_id: str) -> Dataset:
    """Return one dataset or raise `DatasetNotFoundError`."""
    dataset = session.get(Dataset, dataset_id)
    if dataset is None:
        raise DatasetNotFoundError(dataset_id)
    return dataset


def dataset_directory(settings: Settings, dataset: Dataset) -> Path:
    """Return the validated absolute directory holding uploaded source files."""
    return resolve_storage_path(settings.storage_root, dataset.storage_path)


def apply_validation_report(
    session: Session, dataset: Dataset, report: dict[str, Any]
) -> Dataset:
    """Persist a sanitized engine validation report and resulting status."""
    dataset.status = "ready" if bool(report.get("valid")) else "invalid"
    dataset.image_count = report.get("image_count")
    dataset.width = report.get("uniform_width")
    dataset.height = report.get("uniform_height")
    dataset.validation_report_json = report
    session.flush()
    session.refresh(dataset)
    return dataset


def _portable_manifest_paths(value: Any, storage_root: Path) -> Any:
    if isinstance(value, dict):
        return {
            key: _portable_manifest_paths(item, storage_root)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_portable_manifest_paths(item, storage_root) for item in value]
    if not isinstance(value, str):
        return value

    path = Path(value)
    if not path.is_absolute():
        return value
    try:
        return path.resolve().relative_to(storage_root).as_posix()
    except ValueError:
        return path.name


def read_manifest(settings: Settings, dataset: Dataset) -> dict[str, Any]:
    """Read the prepared dataset manifest, or report that it is not ready."""
    relative = dataset.manifest_path or f"datasets/{dataset.id}/dataset_manifest.json"
    manifest_path = resolve_storage_path(settings.storage_root, relative)
    if not manifest_path.is_file():
        raise DatasetError(
            "Dataset manifest is not available until preprocessing completes.",
            code="manifest_not_ready",
            details=[{"dataset_id": dataset.id}],
        )
    try:
        manifest_size = manifest_path.stat().st_size
    except OSError as exc:
        raise DatasetError(
            "Dataset manifest could not be read.",
            status_code=500,
            code="manifest_invalid",
            details=[{"dataset_id": dataset.id, "reason": str(exc)}],
        ) from exc
    if manifest_size > _MANIFEST_MAX_BYTES:
        raise DatasetError(
            "Dataset manifest is too large to return.",
            status_code=500,
            code="manifest_invalid",
            details=[{"dataset_id": dataset.id}],
        )
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(
            "Dataset manifest could not be read.",
            status_code=500,
            code="manifest_invalid",
            details=[{"dataset_id": dataset.id, "reason": str(exc)}],
        ) from exc
    if not isinstance(payload, dict):
        raise DatasetError(
            "Dataset manifest must be a JSON object.",
            status_code=500,
            code="manifest_invalid",
            details=[{"dataset_id": dataset.id}],
        )
    return _portable_manifest_paths(payload, settings.storage_root)
