"""Versioned reconstruction job specification contract."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from scene_engine.contracts.io import validate_safe_path

SCHEMA_VERSION = "1.0"

MethodName = Literal["nerfacto", "splatfacto", "tiny_nerf", "mock"]
DevicePolicy = Literal["local_gpu", "external_engine", "cpu_development"]


class JobSpec(BaseModel):
    """Versioned job input contract passed from worker/CLI to scene_engine."""

    schema_version: str = Field(default=SCHEMA_VERSION)
    job_id: str = Field(min_length=1)
    project_id: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    method: MethodName
    dataset_path: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    config: dict[str, Any] = Field(default_factory=dict)
    evaluation_config: dict[str, Any] = Field(default_factory=dict)
    device_policy: DevicePolicy = "cpu_development"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("dataset_path", "output_dir")
    @classmethod
    def _reject_path_traversal(cls, value: str) -> str:
        return validate_safe_path(value)
