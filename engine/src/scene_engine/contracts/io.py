"""Atomic JSON file I/O and path-safety helpers for engine contracts."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import BaseModel


def validate_safe_path(value: str) -> str:
    """Reject empty paths, null bytes, and '..' path-traversal segments."""
    if not isinstance(value, str):
        raise ValueError("Path must be a string")
    cleaned = value.strip()
    if not cleaned or "\x00" in cleaned:
        raise ValueError("Path must be non-empty and must not contain null bytes")
    normalized = cleaned.replace("\\", "/")
    if ".." in PurePosixPath(normalized).parts:
        raise ValueError(f"Path traversal ('..') is not allowed in {value!r}")
    return cleaned


def atomic_write_json(path: Path, payload: BaseModel | dict[str, Any]) -> None:
    """Atomically serialize a Pydantic model or dict to JSON on disk.

    Writes to a sibling temporary file, flushes and fsyncs it, then replaces
    the target path via ``os.replace`` so readers never observe partial JSON.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(payload, BaseModel):
        serialized = payload.model_dump_json(indent=2)
    else:
        serialized = json.dumps(payload, indent=2)

    tmp_file: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_file = Path(handle.name)
            handle.write(serialized)
            if not serialized.endswith("\n"):
                handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_file, target)
    except BaseException:
        if tmp_file is not None and tmp_file.exists():
            tmp_file.unlink(missing_ok=True)
        raise
