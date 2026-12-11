"""Dataset and upload endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

router = APIRouter(tags=["datasets"])

_DATASETS: dict[str, dict] = {}


@router.post("/projects/{project_id}/datasets")
async def create_dataset(project_id: str, dataset: dict) -> dict:
    """Create a dataset/upload record."""
    dataset_id = dataset.get("id") or str(len(_DATASETS) + 1)
    _DATASETS[dataset_id] = {
        "id": dataset_id,
        "project_id": project_id,
        "name": dataset.get("name", "Untitled Dataset"),
        "source_type": dataset.get("source_type", "images"),
        "status": "created",
        "image_count": 0,
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    return _DATASETS[dataset_id]


@router.post("/datasets/{dataset_id}/files")
async def upload_files(dataset_id: str, files: dict) -> dict:
    """Upload a file or image batch."""
    if dataset_id not in _DATASETS:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return {"dataset_id": dataset_id, "uploaded": files.get("count", 0)}


@router.get("/datasets/{dataset_id}")
async def get_dataset(dataset_id: str) -> dict:
    """Get dataset metadata and validation status."""
    if dataset_id not in _DATASETS:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return _DATASETS[dataset_id]


@router.post("/datasets/{dataset_id}/validate")
async def validate_dataset(dataset_id: str) -> dict:
    """Validate dataset."""
    if dataset_id not in _DATASETS:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return {"dataset_id": dataset_id, "valid": True, "image_count": _DATASETS[dataset_id]["image_count"]}


@router.post("/datasets/{dataset_id}/prepare")
async def prepare_dataset(dataset_id: str) -> dict:
    """Queue preprocessing."""
    if dataset_id not in _DATASETS:
        raise HTTPException(status_code=404, detail="Dataset not found")
    _DATASETS[dataset_id]["status"] = "preparing"
    return {"dataset_id": dataset_id, "status": "preparing"}


@router.get("/datasets/{dataset_id}/manifest")
async def get_dataset_manifest(dataset_id: str) -> dict:
    """Retrieve normalized manifest."""
    if dataset_id not in _DATASETS:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return {"dataset_id": dataset_id, "manifest": {}}
