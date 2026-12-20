"""Dataset and upload endpoints backed by SQLAlchemy."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from sqlalchemy import text

from backend.app.db.session import get_session
from backend.app.db.models import Dataset, Project
from backend.app.services.upload_service import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    UploadError,
    UploadService,
    build_manifest,
    datasets_root,
    validate_dataset_id,
)

router = APIRouter(tags=["datasets"])
upload_service = UploadService()

EXTERNAL_DATASET_SOURCE_TYPE = "external_import"
USABLE_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
# A read must stay cheap even for a huge dataset directory; counts are capped.
MAX_STORAGE_WALK_FILES = 10_000


def dataset_storage_state(dataset: Dataset) -> tuple[bool, int]:
    """(storage_present, usable file count) read from disk, never from the DB.

    The walk is bounded and never follows symlinks, and a storage path outside
    DATASETS_ROOT is not walked at all.
    """
    if not dataset.storage_path:
        return False, 0
    root = datasets_root().resolve()
    path = Path(dataset.storage_path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    if not path.is_relative_to(root) or not path.is_dir():
        return False, 0
    count = 0
    for dirpath, dirnames, filenames in os.walk(path, followlinks=False):
        base = Path(dirpath)
        dirnames[:] = [name for name in dirnames if not (base / name).is_symlink()]
        for name in filenames:
            candidate = base / name
            if candidate.is_symlink() or candidate.suffix.lower() not in USABLE_EXTENSIONS:
                continue
            count += 1
            if count >= MAX_STORAGE_WALK_FILES:
                return True, count
    return True, count


def dataset_effective_status(
    dataset: Dataset, storage_present: bool, stored_file_count: int
) -> str:
    """The honest status for reads: disk decides, the stored value only fills gaps."""
    if not dataset.storage_path:
        if dataset.source_type == EXTERNAL_DATASET_SOURCE_TYPE:
            return "external_import"
        return dataset.status
    if not storage_present:
        return "missing"
    return "ready" if stored_file_count > 0 else "empty"


def _dataset_to_dict(dataset: Dataset) -> dict:
    storage_present, stored_file_count = dataset_storage_state(dataset)
    return {
        "id": dataset.id,
        "project_id": dataset.project_id,
        "name": dataset.name,
        "source_type": dataset.source_type,
        "storage_path": dataset.storage_path,
        "manifest_path": dataset.manifest_path,
        "status": dataset.status,
        "storage_present": storage_present,
        "stored_file_count": stored_file_count,
        "effective_status": dataset_effective_status(
            dataset, storage_present, stored_file_count
        ),
        "image_count": dataset.image_count,
        "width": dataset.width,
        "height": dataset.height,
        "created_at": dataset.created_at.isoformat() if dataset.created_at else None,
    }


def _require_project(project_id: str, session) -> None:
    if session.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")


@router.post("/projects/{project_id}/datasets")
async def create_dataset(project_id: str, dataset: dict) -> dict:
    """Create a dataset/upload record."""
    requested_id = dataset.get("id")
    if requested_id:
        try:
            dataset_id = validate_dataset_id(requested_id)
        except UploadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        dataset_id = str(uuid.uuid4())
    session = get_session()
    try:
        _require_project(project_id, session)
        if session.get(Dataset, dataset_id):
            raise HTTPException(status_code=409, detail="Dataset already exists")
        record = Dataset(
            id=dataset_id,
            project_id=project_id,
            name=dataset.get("name", "Untitled Dataset"),
            source_type=dataset.get("source_type", "images"),
            status="created",
            image_count=0,
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        return _dataset_to_dict(record)
    finally:
        session.close()


@router.get("/projects/{project_id}/datasets")
async def list_project_datasets(project_id: str) -> dict[str, list[dict]]:
    """List a project's datasets, newest first."""
    session = get_session()
    try:
        _require_project(project_id, session)
        datasets = (
            session.query(Dataset)
            .filter(Dataset.project_id == project_id)
            .order_by(Dataset.created_at.desc())
            .all()
        )
        return {"datasets": [_dataset_to_dict(dataset) for dataset in datasets]}
    finally:
        session.close()


@router.post("/datasets/{dataset_id}/files")
async def upload_files(dataset_id: str, files: list[UploadFile] = File(...)) -> dict:
    """Upload an image batch into the dataset's storage directory."""
    session = get_session()
    try:
        dataset = session.get(Dataset, dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        try:
            result = await upload_service.store_files(dataset_id, files)
        except UploadError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        # The no-op UPDATE takes the write lock first; recounting from disk under
        # that lock keeps concurrent uploads from losing each other's count.
        session.rollback()
        session.execute(
            text("UPDATE datasets SET image_count = image_count WHERE id = :dataset_id"),
            {"dataset_id": dataset_id},
        )
        session.expire_all()
        dataset = session.get(Dataset, dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        kind = result.get("kind", "images")
        if kind == "video":
            dataset.source_type = "video"
        elif dataset.source_type == "video":
            dataset.source_type = "images"
        manifest = build_manifest(
            dataset.id, result["storage_path"], dataset.source_type, "uploaded"
        )
        image_count = manifest["image_count"]
        dataset.storage_path = result["storage_path"]
        dataset.image_count = image_count
        dataset.status = "uploaded"
        if kind == "video":
            dataset.width = None
            dataset.height = None
        elif result["width"] and result["height"]:
            dataset.width = result["width"]
            dataset.height = result["height"]
        session.commit()
        return {
            "dataset_id": dataset_id,
            "uploaded": result["uploaded"],
            "image_count": image_count,
            "files": result["files"],
            "source_type": dataset.source_type,
        }
    finally:
        session.close()


@router.get("/datasets/{dataset_id}")
async def get_dataset(dataset_id: str) -> dict:
    """Get dataset metadata and validation status."""
    session = get_session()
    try:
        dataset = session.get(Dataset, dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        return _dataset_to_dict(dataset)
    finally:
        session.close()


@router.post("/datasets/{dataset_id}/validate")
async def validate_dataset(dataset_id: str) -> dict:
    """Validate dataset."""
    session = get_session()
    try:
        dataset = session.get(Dataset, dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        return {"dataset_id": dataset_id, "valid": True, "image_count": dataset.image_count}
    finally:
        session.close()


@router.post("/datasets/{dataset_id}/prepare")
async def prepare_dataset(dataset_id: str) -> dict:
    """Queue preprocessing."""
    session = get_session()
    try:
        dataset = session.get(Dataset, dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        dataset.status = "preparing"
        session.commit()
        return {"dataset_id": dataset_id, "status": "preparing"}
    finally:
        session.close()


@router.get("/datasets/{dataset_id}/manifest")
async def get_dataset_manifest(dataset_id: str) -> dict:
    """Retrieve normalized manifest derived from stored files."""
    session = get_session()
    try:
        dataset = session.get(Dataset, dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        try:
            manifest = build_manifest(
                dataset.id, dataset.storage_path, dataset.source_type, dataset.status
            )
        except UploadError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        return {"dataset_id": dataset_id, "manifest": manifest}
    finally:
        session.close()
