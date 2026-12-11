"""Dataset creation, upload, validation, and manifest endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, File, Request, UploadFile, status

from backend.app.api.deps import SessionDep
from backend.app.api.schemas.datasets import (
    DatasetCreate,
    DatasetRead,
    DatasetUploadResponse,
    DatasetValidationResponse,
)
from backend.app.db import Dataset
from backend.app.services import datasets as dataset_service
from backend.app.services.engine_validation import validate_dataset_with_engine
from backend.app.services.uploads import store_uploaded_files

router = APIRouter(tags=["datasets"])


@router.post(
    "/projects/{project_id}/datasets",
    response_model=DatasetRead,
    status_code=status.HTTP_201_CREATED,
    summary="Create a dataset",
)
def create_dataset(
    project_id: str, payload: DatasetCreate, request: Request, session: SessionDep
) -> Dataset:
    return dataset_service.create_dataset(
        session,
        request.app.state.settings,
        project_id=project_id,
        name=payload.name,
        source_type=payload.source_type,
    )


@router.get(
    "/datasets/{dataset_id}", response_model=DatasetRead, summary="Get a dataset"
)
def get_dataset(dataset_id: str, session: SessionDep) -> Dataset:
    return dataset_service.get_dataset(session, dataset_id)


@router.post(
    "/datasets/{dataset_id}/files",
    response_model=DatasetUploadResponse,
    summary="Upload dataset source files",
)
def upload_dataset_files(
    dataset_id: str,
    request: Request,
    session: SessionDep,
    files: list[UploadFile] = File(...),
) -> DatasetUploadResponse:
    dataset = dataset_service.get_dataset(session, dataset_id)
    stored = store_uploaded_files(
        session, request.app.state.settings, dataset, files
    )
    return DatasetUploadResponse(
        dataset=DatasetRead.model_validate(dataset), files=stored
    )


@router.post(
    "/datasets/{dataset_id}/validate",
    response_model=DatasetValidationResponse,
    summary="Validate an image dataset",
)
def validate_dataset(
    dataset_id: str, request: Request, session: SessionDep
) -> dict[str, Any]:
    dataset = dataset_service.get_dataset(session, dataset_id)
    if dataset.source_type == "video":
        raise dataset_service.DatasetError(
            "Video validation is deferred until preprocessing is available.",
            status_code=409,
            code="validation_deferred",
            details=[{"dataset_id": dataset.id, "source_type": dataset.source_type}],
        )
    if dataset.source_type != "images":
        raise dataset_service.DatasetError(
            "This dataset source type cannot be validated yet.",
            status_code=422,
            details=[{"source_type": dataset.source_type}],
        )
    if dataset.status not in {"uploaded", "invalid", "ready"}:
        raise dataset_service.DatasetError(
            "Dataset must be uploaded before validation.",
            details=[{"dataset_id": dataset.id, "status": dataset.status}],
        )

    directory = dataset_service.dataset_directory(request.app.state.settings, dataset)
    report = validate_dataset_with_engine(directory, request.app.state.settings)
    dataset_service.apply_validation_report(session, dataset, report)
    return report


@router.get(
    "/datasets/{dataset_id}/manifest",
    response_model=dict[str, Any],
    summary="Read a prepared dataset manifest",
)
def get_dataset_manifest(
    dataset_id: str, request: Request, session: SessionDep
) -> dict[str, Any]:
    dataset = dataset_service.get_dataset(session, dataset_id)
    return dataset_service.read_manifest(request.app.state.settings, dataset)
