"""Validated, atomic storage for uploaded dataset files."""

from __future__ import annotations

import errno
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable, Protocol

from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
_MAGIC_BY_EXTENSION = {
    ".png": "png",
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
    ".webp": "webp",
}
_CHUNK_SIZE = 1024 * 1024
_SAFE_DATASET_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_DISK_RESERVE_BYTES = 64 * 1024 * 1024
_DEFAULT_MAX_BATCH_MB = 8192


class UploadError(ValueError):
    """Upload rejected; status_code is the HTTP status the API should report."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class UploadFileLike(Protocol):
    filename: str | None

    async def read(self, size: int = -1) -> bytes: ...


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise UploadError(f"{name} must be an integer") from exc
    if value < 1:
        raise UploadError(f"{name} must be positive")
    return value


def datasets_root() -> Path:
    return Path(os.environ.get("DATASETS_ROOT", "./storage/datasets")).expanduser()


def max_upload_bytes() -> int:
    return _env_int("MAX_UPLOAD_MB", 2048) * 1024 * 1024


def max_batch_bytes() -> int:
    return _env_int("MAX_BATCH_MB", _DEFAULT_MAX_BATCH_MB) * 1024 * 1024


def max_images_per_dataset() -> int:
    return _env_int("MAX_IMAGES_PER_DATASET", 500)


def validate_dataset_id(dataset_id: str) -> str:
    """Accept only opaque ids that cannot escape the datasets root."""
    if (
        not isinstance(dataset_id, str)
        or not _SAFE_DATASET_ID.fullmatch(dataset_id)
        or ".." in dataset_id
    ):
        raise UploadError("Invalid dataset id")
    return dataset_id


def dataset_dir(dataset_id: str) -> Path:
    """Resolve the storage directory for a dataset, confined under DATASETS_ROOT."""
    validate_dataset_id(dataset_id)
    root = datasets_root().resolve()
    target = (root / dataset_id).resolve()
    if not target.is_relative_to(root):
        raise UploadError("Invalid dataset id")
    return target


def sanitize_filename(filename: str | None) -> str:
    """Reduce a client-supplied filename to a safe basename."""
    if not filename or "\x00" in filename:
        raise UploadError("Missing or invalid filename")
    base = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if base in ("", ".", ".."):
        raise UploadError("Invalid filename")
    if len(base) > 200:
        stem, suffix = os.path.splitext(base)
        base = stem[: 200 - len(suffix)] + suffix
    return base


def _detect_image_kind(header: bytes) -> str | None:
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if header.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return "webp"
    return None


def _image_dimensions(path: Path) -> tuple[int, int]:
    """Fully decode an image, returning (width, height) or raising UploadError."""
    try:
        with Image.open(path) as image:
            width, height = image.size
            image.verify()
        # verify() only checks structure, so reopen and force pixel decoding to
        # reject truncated/corrupt IDAT data as well.
        with Image.open(path) as image:
            image.load()
    except Image.DecompressionBombError as exc:
        raise UploadError(
            f"{path.name}: image exceeds the decompression-bomb limit",
            status_code=413,
        ) from exc
    except Exception as exc:
        raise UploadError(f"Invalid or corrupted image: {path.name}") from exc
    return int(width), int(height)


def _count_images(directory: Path) -> int:
    if not directory.is_dir():
        return 0
    return sum(
        1
        for path in directory.iterdir()
        if not path.is_symlink()
        and path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _reserve_target(directory: Path, filename: str) -> Path:
    """Atomically reserve a free target name; never writes through a symlink."""
    candidate = directory / filename
    stem, suffix = candidate.stem, candidate.suffix
    counter = 1
    while True:
        if candidate.is_symlink():
            raise UploadError(f"{filename}: refusing to write to a symlinked path")
        try:
            fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            candidate = directory / f"{stem}_{counter}{suffix}"
            counter += 1
            continue
        os.close(fd)
        return candidate


async def _store_one(
    upload: UploadFileLike, directory: Path, limit: int, batch_remaining: int
) -> dict[str, Any]:
    filename = sanitize_filename(upload.filename)
    suffix = Path(filename).suffix.lower()
    expected = _MAGIC_BY_EXTENSION.get(suffix)
    if expected is None:
        raise UploadError(f"Unsupported image type: {filename}")

    target = _reserve_target(directory, filename)
    stored_name = target.name
    temp_path: Path | None = None
    committed = False
    total = 0
    try:
        fd, temp_name = tempfile.mkstemp(dir=directory, prefix=".upload-", suffix=".tmp")
        temp_path = Path(temp_name)
        with os.fdopen(fd, "wb") as handle:
            first_chunk = True
            while True:
                chunk = await upload.read(_CHUNK_SIZE)
                if not chunk:
                    break
                if first_chunk:
                    if _detect_image_kind(chunk[:32]) != expected:
                        raise UploadError(
                            f"{filename}: file content does not match the {suffix} extension"
                        )
                    first_chunk = False
                total += len(chunk)
                if total > limit:
                    raise UploadError(
                        f"{filename}: exceeds MAX_UPLOAD_MB", status_code=413
                    )
                if total > batch_remaining:
                    raise UploadError(
                        f"{filename}: exceeds the upload batch limit", status_code=413
                    )
                try:
                    handle.write(chunk)
                except OSError as exc:
                    if exc.errno == errno.ENOSPC:
                        raise UploadError(
                            f"{filename}: no space left on device", status_code=507
                        ) from exc
                    raise
        if total == 0:
            raise UploadError(f"{filename}: empty file")
        dimensions = _image_dimensions(temp_path)
        os.replace(temp_path, target)
        committed = True
        temp_path = None
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise UploadError(
                f"{filename}: no space left on device", status_code=507
            ) from exc
        raise
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        if not committed:
            target.unlink(missing_ok=True)
    return {
        "filename": stored_name,
        "size_bytes": total,
        "width": dimensions[0],
        "height": dimensions[1],
    }


class UploadService:
    async def store_images(
        self, dataset_id: str, files: Iterable[UploadFileLike]
    ) -> dict[str, Any]:
        """Validate and store an image batch atomically (all files or none)."""
        uploads = list(files)
        if not uploads:
            raise UploadError("No files were uploaded")
        directory = dataset_dir(dataset_id)
        limit = max_upload_bytes()
        max_images = max_images_per_dataset()
        existing = _count_images(directory)
        if existing + len(uploads) > max_images:
            raise UploadError(
                f"Dataset image limit exceeded: {existing + len(uploads)} > "
                f"MAX_IMAGES_PER_DATASET={max_images}"
            )
        created_directory = not directory.exists()
        directory.mkdir(parents=True, exist_ok=True)

        stored: list[dict[str, Any]] = []
        try:
            free = shutil.disk_usage(directory).free
            if free <= _DISK_RESERVE_BYTES:
                raise UploadError(
                    f"Insufficient disk space: {free} bytes free", status_code=507
                )
            batch_limit = min(max_batch_bytes(), free - _DISK_RESERVE_BYTES)
            batch_total = 0
            for upload in uploads:
                item = await _store_one(
                    upload, directory, limit, batch_limit - batch_total
                )
                stored.append(item)
                batch_total += item["size_bytes"]
        except BaseException:
            for item in stored:
                (directory / item["filename"]).unlink(missing_ok=True)
            if created_directory and directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
            raise

        sizes = {
            (item["width"], item["height"])
            for item in stored
            if item["width"] and item["height"]
        }
        uniform = sizes.pop() if len(sizes) == 1 else None
        return {
            "dataset_id": dataset_id,
            "storage_path": str(directory),
            "uploaded": len(stored),
            "image_count": _count_images(directory),
            "files": stored,
            "width": uniform[0] if uniform else None,
            "height": uniform[1] if uniform else None,
        }


def build_manifest(
    dataset_id: str,
    storage_path: str | None,
    source_type: str,
    status: str,
) -> dict[str, Any]:
    """Derive an honest manifest from the files actually stored on disk."""
    root = datasets_root().resolve()
    directory = dataset_dir(dataset_id)
    if storage_path:
        stored = Path(storage_path).expanduser().resolve()
        if stored.is_relative_to(root):
            directory = stored

    images: list[dict[str, Any]] = []
    total_bytes = 0
    if directory.is_dir():
        for path in sorted(directory.iterdir()):
            if (
                path.is_symlink()
                or not path.is_file()
                or path.suffix.lower() not in IMAGE_EXTENSIONS
            ):
                continue
            size = path.stat().st_size
            total_bytes += size
            images.append({"filename": path.name, "size_bytes": size})

    return {
        "dataset_id": dataset_id,
        "source_type": source_type,
        "status": status,
        "image_count": len(images),
        "total_bytes": total_bytes,
        "images": images,
    }
