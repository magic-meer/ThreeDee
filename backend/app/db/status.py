"""Enumerated values persisted in the metadata database."""

from __future__ import annotations

RUN_STATUSES: tuple[str, ...] = (
    "CREATED",
    "QUEUED",
    "VALIDATING",
    "PREPROCESSING",
    "TRAINING",
    "EVALUATING",
    "EXPORTING",
    "COMPLETED",
    "FAILED",
    "CANCELLING",
    "CANCELLED",
)

RUN_METHODS: tuple[str, ...] = ("nerfacto", "splatfacto", "tiny_nerf", "mock")

DATASET_SOURCE_TYPES: tuple[str, ...] = ("video", "images", "prepared_dataset")

DATASET_STATUSES: tuple[str, ...] = (
    "created",
    "uploaded",
    "validating",
    "ready",
    "invalid",
    "failed",
)


def in_clause(column: str, values: tuple[str, ...]) -> str:
    """Render a SQL ``IN`` predicate with single-quoted literals."""
    rendered = ", ".join(f"'{value}'" for value in values)
    return f"{column} IN ({rendered})"
