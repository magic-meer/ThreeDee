"""Versioned dataset validation and manifest contracts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from scene_engine.contracts.io import validate_safe_path
from scene_engine.contracts.job import SCHEMA_VERSION

DatasetSourceType = Literal["video", "images", "prepared_dataset"]
ValidationSourceType = Literal["video", "images", "prepared_dataset", "unknown"]
ImageSplit = Literal["train", "eval", "test", "unspecified"]


class ImageEntry(BaseModel):
    """Metadata for a single image frame included in a prepared dataset."""

    relative_path: str = Field(min_length=1)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    split: ImageSplit = "unspecified"
    blur_score: float | None = Field(default=None, allow_inf_nan=False)
    camera_model: str | None = None
    registered: bool | None = None
    sha256: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("relative_path")
    @classmethod
    def _reject_path_traversal(cls, value: str) -> str:
        return validate_safe_path(value, allow_absolute=False)


class FrameSelectionStats(BaseModel):
    """Transparent accounting of candidate, rejected, and retained frames."""

    extracted_count: int = Field(default=0, ge=0)
    rejected_count: int = Field(default=0, ge=0)
    retained_count: int = Field(default=0, ge=0)
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    sampling_policy: str | None = None
    selected_filenames: list[str] = Field(default_factory=list)


class ColmapSummary(BaseModel):
    """Summary of COLMAP SfM camera registration results."""

    executed: bool = False
    succeeded: bool = False
    registered_images: int = Field(default=0, ge=0)
    total_images: int = Field(default=0, ge=0)
    sparse_points: int | None = Field(default=None, ge=0)
    camera_model: str | None = None
    coordinate_convention: str = "opengl_nerfstudio"
    log_path: str | None = None
    error_message: str | None = None

    @field_validator("log_path")
    @classmethod
    def _reject_log_path_traversal(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_safe_path(value)


class ValidationReport(BaseModel):
    """Result of validating an input video, image directory, or prepared dataset."""

    schema_version: str = Field(default=SCHEMA_VERSION)
    valid: bool
    dataset_path: str | None = None
    source_type: ValidationSourceType = "unknown"
    image_count: int = Field(default=0, ge=0)
    uniform_width: int | None = Field(default=None, ge=1)
    uniform_height: int | None = Field(default=None, ge=1)
    has_poses: bool = False
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    checked_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("dataset_path")
    @classmethod
    def _reject_dataset_path_traversal(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_safe_path(value)


class DatasetManifest(BaseModel):
    """Normalized dataset manifest produced by preprocessing and adapters."""

    schema_version: str = Field(default=SCHEMA_VERSION)
    dataset_id: str = Field(min_length=1)
    project_id: str | None = None
    source_type: DatasetSourceType
    dataset_path: str | None = None
    transforms_path: str | None = None
    coordinate_convention: str = "opengl_nerfstudio"
    camera_model: str | None = None
    ready: bool = False
    total_input_frames: int = Field(default=0, ge=0)
    retained_frames: int = Field(default=0, ge=0)
    rejected_frames: int = Field(default=0, ge=0)
    image_count: int = Field(default=0, ge=0)
    uniform_width: int | None = Field(default=None, ge=1)
    uniform_height: int | None = Field(default=None, ge=1)
    images: list[ImageEntry] = Field(default_factory=list)
    train_split: list[str] = Field(default_factory=list)
    eval_split: list[str] = Field(default_factory=list)
    frame_selection: FrameSelectionStats | None = None
    colmap: ColmapSummary | None = None
    validation: ValidationReport | None = None
    subset_hash: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("dataset_path", "transforms_path")
    @classmethod
    def _reject_path_traversal(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_safe_path(value)
