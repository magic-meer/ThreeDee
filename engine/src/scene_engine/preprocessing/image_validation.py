"""Magic-byte image validation and safe archive extraction."""

from __future__ import annotations

import stat
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _invalid_image(path: Path, reason: object) -> ValueError:
    return ValueError(f"Invalid or corrupted image: {path} ({reason})")


def _has_supported_magic(header: bytes) -> bool:
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if header.startswith(b"\xff\xd8\xff"):
        return True
    if header.startswith(b"BM"):
        return True
    if header.startswith(b"II*\x00") or header.startswith(b"MM\x00*"):
        return True
    if len(header) >= 12 and header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return True
    return False


def validate_image_file(path: Path) -> tuple[int, int]:
    """Validate real image content and return width and height."""
    image_path = Path(path)
    if image_path.is_symlink():
        raise _invalid_image(image_path, "symlinks are not accepted")
    if not image_path.is_file():
        raise _invalid_image(image_path, "not a regular file")
    try:
        if image_path.stat().st_size == 0:
            raise _invalid_image(image_path, "empty file")
        with image_path.open("rb") as handle:
            header = handle.read(32)
        if not _has_supported_magic(header):
            raise _invalid_image(image_path, "unsupported or mismatched magic bytes")
        with Image.open(image_path) as image:
            width, height = image.size
            image.verify()
        with Image.open(image_path) as image:
            image.load()
    except Exception as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("Invalid or corrupted image"):
            raise
        raise _invalid_image(image_path, exc) from exc
    if width < 1 or height < 1:
        raise _invalid_image(image_path, "non-positive dimensions")
    return int(width), int(height)


def _unsafe(name: str, reason: str) -> ValueError:
    return ValueError(f"Unsafe archive entry: {name!r} ({reason})")


def _safe_member_relpath(name: str) -> tuple[str, ...] | None:
    if not name or "\x00" in name:
        raise _unsafe(name, "empty or null-containing path")
    if name.startswith("/") or name.startswith("\\"):
        raise _unsafe(name, "absolute path")
    if "\\" in name:
        raise _unsafe(name, "backslash separators are not accepted")
    if PurePosixPath(name).is_absolute() or PureWindowsPath(name).is_absolute():
        raise _unsafe(name, "absolute path")
    if len(name) >= 2 and name[1] == ":":
        raise _unsafe(name, "drive-qualified path")
    parts = [part for part in name.split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise _unsafe(name, "parent traversal")
    if not parts:
        return None
    return tuple(parts)


def safe_extract_archive(
    archive_path: Path,
    dest_dir: Path,
    max_files: int = 2000,
    max_total_bytes: int = 2_000_000_000,
) -> list[Path]:
    """Safely extract a ZIP archive without traversal, symlinks, or size/count overflow."""
    if max_files < 1:
        raise ValueError("max_files must be positive")
    if max_total_bytes < 0:
        raise ValueError("max_total_bytes must be non-negative")

    source = Path(archive_path).expanduser()
    if source.is_symlink():
        raise ValueError(f"Unsafe archive entry: {source.name!r} (archive symlink)")
    source = source.resolve()
    if not source.is_file():
        raise ValueError(f"Archive file not found: {source}")

    destination_input = Path(dest_dir).expanduser()
    if destination_input.is_symlink():
        raise ValueError(f"Unsafe archive destination symlink: {destination_input}")
    destination = destination_input.resolve()
    if destination.exists() and not destination.is_dir():
        raise ValueError(f"Archive destination is not a directory: {destination}")

    try:
        with zipfile.ZipFile(source, "r") as archive:
            infos = archive.infolist()
            planned: list[tuple[zipfile.ZipInfo, tuple[str, ...]]] = []
            seen_files: set[tuple[str, ...]] = set()
            total_bytes = 0
            file_count = 0

            for info in infos:
                name = info.filename
                rel_parts = _safe_member_relpath(name)
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise _unsafe(name, "symlink entry")
                if info.flag_bits & 0x1:
                    raise _unsafe(name, "encrypted entry")
                if rel_parts is None:
                    continue
                if info.is_dir():
                    continue
                file_count += 1
                if file_count > max_files:
                    raise ValueError(f"Archive file count exceeds max_files={max_files}")
                if rel_parts in seen_files:
                    raise _unsafe(name, "duplicate output path")
                seen_files.add(rel_parts)
                if info.file_size < 0:
                    raise _unsafe(name, "negative uncompressed size")
                total_bytes += int(info.file_size)
                if total_bytes > max_total_bytes:
                    raise ValueError(f"Archive uncompressed size exceeds max_total_bytes={max_total_bytes}")
                planned.append((info, rel_parts))

            destination.mkdir(parents=True, exist_ok=True)
            destination_resolved = destination.resolve()
            extracted: list[Path] = []
            actual_total_bytes = 0
            try:
                for info, rel_parts in planned:
                    target = destination_resolved.joinpath(*rel_parts)
                    target_resolved = target.resolve()
                    if not target_resolved.is_relative_to(destination_resolved):
                        raise _unsafe(info.filename, "resolved path escapes destination")
                    if target.is_symlink():
                        raise _unsafe(info.filename, "destination symlink")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    parent_resolved = target.parent.resolve()
                    if not parent_resolved.is_relative_to(destination_resolved):
                        raise _unsafe(info.filename, "parent escapes destination")
                    if target.exists():
                        raise _unsafe(info.filename, "destination already exists")

                    actual_file_bytes = 0
                    try:
                        with archive.open(info, "r") as src, target.open("xb") as dst:
                            while True:
                                chunk = src.read(1024 * 1024)
                                if not chunk:
                                    break
                                actual_file_bytes += len(chunk)
                                actual_total_bytes += len(chunk)
                                if actual_total_bytes > max_total_bytes:
                                    raise ValueError(f"Archive uncompressed size exceeds max_total_bytes={max_total_bytes}")
                                dst.write(chunk)
                    except BaseException:
                        target.unlink(missing_ok=True)
                        raise
                    extracted.append(target)
            except BaseException:
                for created in extracted:
                    created.unlink(missing_ok=True)
                raise
            return sorted(extracted)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid ZIP archive: {source}") from exc


def find_image_files(root: Path) -> list[Path]:
    """Return candidate image files under root without following directory symlinks."""
    source_root = Path(root).expanduser().resolve()
    if not source_root.is_dir():
        return []
    candidates: list[Path] = []
    for path in source_root.rglob("*"):
        if path.suffix.lower() in IMAGE_EXTENSIONS and (path.is_file() or path.is_symlink()):
            candidates.append(path)
    return sorted(candidates, key=lambda item: str(item))
