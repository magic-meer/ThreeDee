"""Shared serialization helpers for API responses."""

from __future__ import annotations

from datetime import datetime, timezone


def iso_utc(value: datetime | None) -> str | None:
    """Serialize a stored timestamp as UTC ISO 8601 with an explicit offset.

    SQLite returns naive datetimes, which are UTC by construction; attach the
    UTC offset so clients can tell them apart from local time (the engine
    manifest already emits UTC ``Z`` timestamps).
    """
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()
