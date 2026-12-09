"""Deterministic frame subsetting and lightweight frame filtering."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scene_engine.contracts import FrameSelectionStats
from scene_engine.preprocessing.image_validation import validate_image_file


def _deterministic_indices(total: int, count: int) -> list[int]:
    if count <= 0 or total <= 0:
        return []
    if count >= total:
        return list(range(total))
    if count == 1:
        return [0]
    last = total - 1
    divisor = count - 1
    return [(idx * last) // divisor for idx in range(count)]


def deterministic_subset(frames: list[str], count: int) -> list[str]:
    """Return a reproducible, order-preserving, approximately evenly spaced subset."""
    return [frames[idx] for idx in _deterministic_indices(len(frames), count)]


def _blur_score(path: Path) -> float:
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _average_hash(path: Path, size: int = 8) -> np.ndarray:
    with Image.open(path) as image:
        resized = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
        pixels = np.asarray(resized, dtype=np.float32)
    return (pixels > float(pixels.mean())).ravel()


def _unique_destination(output_dir: Path, source: Path, occupied: set[Path]) -> Path:
    destination = output_dir / source.name
    stem = source.stem
    suffix = source.suffix
    counter = 1
    while destination.exists() or destination.is_symlink() or destination in occupied:
        destination = output_dir / f"{stem}_{counter}{suffix}"
        counter += 1
    occupied.add(destination)
    return destination


def select_frames(
    image_paths: list[Path],
    output_dir: Path,
    max_frames: int | None = None,
    blur_threshold: float = 0.0,
    dedup_threshold: float = 0.0,
) -> tuple[list[Path], FrameSelectionStats]:
    """Filter, deterministically subsample, and copy retained frames to output_dir."""
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive or None")
    if not math.isfinite(blur_threshold) or blur_threshold < 0.0:
        raise ValueError("blur_threshold must be a non-negative finite value")
    if not math.isfinite(dedup_threshold) or not 0.0 <= dedup_threshold <= 1.0:
        raise ValueError("dedup_threshold must be in [0, 1]")

    destination_root_input = Path(output_dir).expanduser()
    if destination_root_input.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {destination_root_input}")
    destination_root = destination_root_input.resolve()
    destination_root.mkdir(parents=True, exist_ok=True)

    extracted_count = len(image_paths)
    rejection_reasons: dict[str, int] = {}
    candidates: list[tuple[Path, np.ndarray]] = []

    def reject(reason: str) -> None:
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    for raw_path in image_paths:
        source = Path(raw_path)
        try:
            validate_image_file(source)
        except ValueError:
            reject("invalid_image")
            continue
        if blur_threshold > 0.0 and _blur_score(source) < blur_threshold:
            reject("blur")
            continue
        image_hash = _average_hash(source)
        if dedup_threshold > 0.0:
            duplicate = False
            for _, retained_hash in candidates:
                distance = float(np.count_nonzero(image_hash != retained_hash)) / float(image_hash.size)
                if distance <= dedup_threshold:
                    duplicate = True
                    break
            if duplicate:
                reject("duplicate")
                continue
        candidates.append((source, image_hash))

    if max_frames is not None and len(candidates) > max_frames:
        indices = _deterministic_indices(len(candidates), max_frames)
        chosen = [candidates[idx] for idx in indices]
        rejection_reasons["max_frames"] = rejection_reasons.get("max_frames", 0) + len(candidates) - len(chosen)
        candidates = chosen

    outputs: list[Path] = []
    created_outputs: list[Path] = []
    occupied: set[Path] = set()
    try:
        for source, _ in candidates:
            try:
                resolved_source = source.resolve()
                if resolved_source.is_relative_to(destination_root):
                    outputs.append(resolved_source)
                    continue
            except OSError:
                pass
            destination = _unique_destination(destination_root, source, occupied)
            try:
                shutil.copyfile(source, destination, follow_symlinks=False)
            except BaseException:
                destination.unlink(missing_ok=True)
                raise
            outputs.append(destination)
            created_outputs.append(destination)

        stats = FrameSelectionStats(
            extracted_count=extracted_count,
            rejected_count=extracted_count - len(outputs),
            retained_count=len(outputs),
            rejection_reasons=rejection_reasons,
            sampling_policy="deterministic_evenly_spaced",
            selected_filenames=[path.name for path in outputs],
        )
    except BaseException:
        for created in created_outputs:
            created.unlink(missing_ok=True)
        raise
    return outputs, stats
