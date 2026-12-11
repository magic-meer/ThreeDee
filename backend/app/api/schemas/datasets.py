"""Request and response schemas for dataset endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DatasetSourceType = Literal["images", "video", "prepared_dataset"]


class DatasetCreate(BaseModel):
    """Payload for creating a dataset under a project."""

    name: str = Field(min_length=1, max_length=200)
    source_type: DatasetSourceType

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("name must not be blank")
        return cleaned


class DatasetRead(BaseModel):
    """Dataset metadata returned by the API."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    name: str
    source_type: str
    status: str
    image_count: int | None
    width: int | None
    height: int | None
    validation_report: dict[str, Any] | None = Field(
        default=None, validation_alias="validation_report_json"
    )
    created_at: datetime


class DatasetUploadResponse(BaseModel):
    """Dataset metadata plus the filenames accepted by an upload request."""

    dataset: DatasetRead
    files: list[str]


class DatasetValidationResponse(BaseModel):
    """Sanitized engine validation report; absolute local paths are omitted."""

    valid: bool
    source_type: str = "unknown"
    image_count: int = 0
    uniform_width: int | None = None
    uniform_height: int | None = None
    has_poses: bool = False
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
