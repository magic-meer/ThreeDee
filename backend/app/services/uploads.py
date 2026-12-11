"""Safe, atomic storage of uploaded dataset source files."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO, Protocol
from uuid import uuid4

from sqlalchemy.orm import Session

from backend.app.core.config import Settings
from backend.app.db import Dataset
from backend.app.services.datasets import (
    DatasetError,
    dataset_directory,
)

_MEBIBYTE = 1024 * 1024
_CHUNK_SIZE = 1024 * 1024
_DISK_RESERVE_BYTES = 100 * _MEBIBYTE

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mts", ".m2ts"}


class UploadSource(Protocol):
    """Minimal interface shared by FastAPI uploads and test doubles."""

    filename: str | None
    size: int | None
    file: BinaryIO


def _rejected(
    status_code: int,
    code: str,
    message: str,
    *,
    filename: str | None = None,
) -> DatasetError:
    details = [{"filename": filename}] if filename is not None else None
    return DatasetError(message, status_code=status_code, code=code, details=details)


def _safe_filename(filename: str | None) -> str:
    if not filename:
        raise _rejected(400, "invalid_filename", "A filename is required.")
    if "/" in filename or "\\" in filename:
        raise _rejected(
            400,
            "invalid_filename",
            "Filenames must not contain path separators.",
            filename=filename,
        )
    name = filename.strip()
    if not name or name in {".", ".."} or len(name) > 200:
        raise _rejected(400, "invalid_filename", "Invalid filename.", filename=filename)
    if any(ord(character) < 32 for character in name):
        raise _rejected(
            400,
            "invalid_filename",
            "Filenames must not contain control characters.",
            filename=filename,
        )
    return name


def _image_magic_matches(suffix: str, header: bytes) -> bool:
    if suffix == ".png":
        return header.startswith(b"\x89PNG\r\n\x1a\n")
    if suffix in {".jpg", ".jpeg"}:
        return header.startswith(b"\xff\xd8\xff")
    if suffix == ".bmp":
        return header.startswith(b"BM")
    if suffix in {".tif", ".tiff"}:
        return header.startswith(b"II*\x00") or header.startswith(b"MM\x00*")
    if suffix == ".webp":
        return len(header) >= 12 and header.startswith(b"RIFF") and header[8:12] == b"WEBP"
    return False


def _video_magic_matches(suffix: str, header: bytes) -> bool:
    if suffix in {".mp4", ".mov", ".m4v"}:
        return len(header) >= 8 and header[4:8] == b"ftyp"
    if suffix == ".avi":
        return len(header) >= 12 and header.startswith(b"RIFF") and header[8:12] == b"AVI "
    if suffix in {".mkv", ".webm"}:
        return header.startswith(b"\x1a\x45\xdf\xa3")
    if suffix in {".mts", ".m2ts"}:
        return len(header) >= 5 and (header[0] == 0x47 or header[4] == 0x47)
    return False


def _check_content(
    dataset: Dataset, filename: str, suffix: str, header: bytes
) -> None:
    if dataset.source_type == "images":
        if suffix not in IMAGE_EXTENSIONS:
            raise _rejected(
                415,
                "unsupported_media_type",
                "Unsupported image file type.",
                filename=filename,
            )
        if not _image_magic_matches(suffix, header):
            raise _rejected(
                415,
                "unsupported_media_type",
                "File content does not match its image extension.",
                filename=filename,
            )
        return

    if suffix not in VIDEO_EXTENSIONS:
        raise _rejected(
            415,
            "unsupported_media_type",
            "Unsupported video file type.",
            filename=filename,
        )
    if not _video_magic_matches(suffix, header):
        raise _rejected(
            415,
            "unsupported_media_type",
            "File content does not match its video extension.",
            filename=filename,
        )


def _existing_files(directory: Path) -> list[Path]:
    return [path for path in directory.iterdir() if path.is_file()]


def _count_images(directory: Path) -> int:
    return sum(
        1
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _check_upload_state(dataset: Dataset) -> None:
    if dataset.source_type == "video":
        allowed = {"created"}
    else:
        allowed = {"created", "uploaded", "invalid"}
    if dataset.status not in allowed:
        raise DatasetError(
            "Dataset is not accepting uploads in its current state.",
            details=[{"dataset_id": dataset.id, "status": dataset.status}],
        )


def _check_disk_space(directory: Path, required_bytes: int) -> None:
    free_bytes = shutil.disk_usage(directory).free
    if free_bytes < required_bytes + _DISK_RESERVE_BYTES:
        raise DatasetError(
            "Not enough free disk space for this upload.",
            status_code=507,
            code="insufficient_storage",
        )


def _write_atomic(
    source: BinaryIO,
    *,
    target: Path,
    max_file_bytes: int,
    max_total_bytes: int,
    already_written: int,
) -> int:
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.part")
    written = 0
    try:
        with temporary.open("xb") as output:
            while chunk := source.read(_CHUNK_SIZE):
                written += len(chunk)
                if written > max_file_bytes or already_written + written > max_total_bytes:
                    raise _rejected(
                        413,
                        "payload_too_large",
                        "Upload exceeds the configured size limit.",
                        filename=target.name,
                    )
                output.write(chunk)
        if written == 0:
            raise _rejected(
                400, "empty_file", "Uploaded file is empty.", filename=target.name
            )
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return written


def store_uploaded_files(
    session: Session,
    settings: Settings,
    dataset: Dataset,
    uploads: Sequence[UploadSource],
) -> list[str]:
    """Store a batch of uploads atomically per file and update dataset metadata."""
    if not uploads:
        raise _rejected(422, "no_files", "At least one file is required.")

    directory = dataset_directory(settings, dataset)
    if not directory.is_dir():
        raise DatasetError(
            "Dataset storage directory is missing.",
            details=[{"dataset_id": dataset.id}],
        )

    _check_upload_state(dataset)
    existing = _existing_files(directory)
    max_file_bytes = settings.max_upload_mb * _MEBIBYTE

    if dataset.source_type == "video":
        if len(uploads) != 1:
            raise _rejected(
                409,
                "video_upload_conflict",
                "Video datasets accept exactly one file per upload.",
            )
        if existing:
            raise _rejected(
                409,
                "video_upload_conflict",
                "This video dataset already has a source file.",
            )
    else:
        if len(existing) + len(uploads) > settings.max_images_per_dataset:
            raise DatasetError(
                "Dataset exceeds the configured image count limit.",
                status_code=409,
                code="too_many_images",
                details=[
                    {
                        "dataset_id": dataset.id,
                        "existing": len(existing),
                        "incoming": len(uploads),
                        "limit": settings.max_images_per_dataset,
                    }
                ],
            )

    sizes = [upload.size or 0 for upload in uploads]
    if any(size > max_file_bytes for size in sizes):
        raise _rejected(
            413,
            "payload_too_large",
            "Upload exceeds the configured size limit.",
        )
    estimated_total = sum(sizes)
    max_total_bytes = max_file_bytes
    if estimated_total > max_total_bytes:
        raise _rejected(
            413,
            "payload_too_large",
            "Upload batch exceeds the configured size limit.",
        )
    _check_disk_space(directory, estimated_total or max_total_bytes)

    stored: list[str] = []
    written_total = 0
    try:
        for upload in uploads:
            filename = _safe_filename(upload.filename)
            suffix = Path(filename).suffix.lower()
            target = directory / filename
            if target.exists():
                raise _rejected(
                    409, "duplicate_file", "File already exists.", filename=filename
                )

            handle = upload.file
            handle.seek(0)
            header = handle.read(32)
            handle.seek(0)
            _check_content(dataset, filename, suffix, header)

            written_total += _write_atomic(
                handle,
                target=target,
                max_file_bytes=max_file_bytes,
                max_total_bytes=max_total_bytes,
                already_written=written_total,
            )
            stored.append(filename)

        dataset.status = "uploaded"
        dataset.image_count = _count_images(directory) if dataset.source_type == "images" else None
        dataset.width = None
        dataset.height = None
        dataset.validation_report_json = None
        dataset.manifest_path = None
        session.flush()
        session.refresh(dataset)
    except Exception:
        for filename in stored:
            (directory / filename).unlink(missing_ok=True)
        raise

    return stored
