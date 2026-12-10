"""Storage path resolution with traversal protection."""

from __future__ import annotations

from pathlib import Path

from .config import Settings, get_settings


class UnsafePathError(ValueError):
    """Raised when a requested path leaves its configured storage root."""


def resolve_storage_path(root: Path, relative: str | Path) -> Path:
    """Resolve `relative` inside `root`, rejecting absolute and escaping paths.

    Client-supplied and database-supplied relative paths must always pass
    through this function before touching the filesystem.
    """
    text = str(relative).strip()
    if not text:
        raise UnsafePathError("Path must not be empty")
    if "\x00" in text:
        raise UnsafePathError("Path must not contain null bytes")

    rel = Path(text)
    if rel.is_absolute() or rel.drive or rel.root:
        raise UnsafePathError(f"Path must be relative, got {text!r}")
    if any(part == ".." for part in rel.parts):
        raise UnsafePathError(f"Path must not contain '..' segments, got {text!r}")

    root_resolved = Path(root).expanduser().resolve()
    candidate = (root_resolved / rel).resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise UnsafePathError(f"Path escapes storage root: {text!r}")
    return candidate


def ensure_layout(settings: Settings | None = None) -> dict[str, Path]:
    """Create the runtime storage layout and return the created directories."""
    resolved = settings or get_settings()
    layout = {
        "uploads": resolved.uploads_root,
        "datasets": resolved.storage_root / "datasets",
        "runs": resolved.runs_root,
        "exports": resolved.exports_root,
        "logs": resolved.logs_root,
    }
    for path in layout.values():
        path.mkdir(parents=True, exist_ok=True)
    resolved.datasets_root.mkdir(parents=True, exist_ok=True)
    return layout
