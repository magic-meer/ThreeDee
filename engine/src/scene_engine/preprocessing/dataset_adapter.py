"""Dataset adapters and explicit camera-coordinate conversions."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from scene_engine.contracts import DatasetManifest, ImageEntry, atomic_write_json
from scene_engine.preprocessing.image_validation import validate_image_file

_OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


def _validate_c2w(c2w: np.ndarray) -> np.ndarray:
    pose = np.asarray(c2w, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError("c2w must have shape (4, 4)")
    if not np.isfinite(pose).all():
        raise ValueError("c2w must contain only finite values")
    return pose


def opencv_to_opengl_c2w(c2w: np.ndarray) -> np.ndarray:
    """Convert OpenCV camera-to-world pose (+Z forward, +Y down) to OpenGL convention."""
    return _validate_c2w(c2w) @ _OPENCV_TO_OPENGL


def opengl_to_opencv_c2w(c2w: np.ndarray) -> np.ndarray:
    """Convert OpenGL camera-to-world pose (-Z forward, +Y up) to OpenCV convention."""
    return _validate_c2w(c2w) @ _OPENCV_TO_OPENGL


def _root(root: Path, name: str) -> Path:
    root_resolved = root.resolve()
    candidate = (root_resolved / name).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"{name} escapes dataset root")
    return candidate


def _read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return payload


def _resolve_frame_path(root: Path, file_path: object) -> Path:
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("frame file_path must be a non-empty string")
    raw_path = file_path.strip()
    if "\x00" in raw_path:
        raise ValueError("frame file_path must not contain null bytes")
    normalized = raw_path.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    if ".." in parts or normalized.startswith("/") or "\\" in raw_path:
        raise ValueError(f"Unsafe frame file_path: {file_path!r}")
    if Path(raw_path).is_absolute() or (len(normalized) >= 2 and normalized[1] == ":"):
        raise ValueError(f"Frame file_path must be relative: {file_path!r}")

    root_resolved = root.resolve()
    base = root_resolved / raw_path

    def checked(candidate: Path) -> Path | None:
        resolved = candidate.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError(f"Frame file_path escapes dataset root: {file_path!r}")
        if resolved.is_file():
            return resolved
        return None

    candidates = [base]
    if base.suffix == "":
        candidates.extend(
            [
                base.parent / f"{base.name}.png",
                base.parent / f"{base.name}.jpg",
                base.parent / f"{base.name}.jpeg",
            ]
        )
    for candidate in candidates:
        found = checked(candidate)
        if found is not None:
            return found
    raise FileNotFoundError(f"Frame image not found for file_path={file_path!r}")


def _frames(meta: dict[str, Any], source: Path) -> list[dict[str, Any]]:
    frames = meta.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"{source.name} must contain a non-empty frames list")
    for frame in frames:
        if not isinstance(frame, dict):
            raise ValueError(f"{source.name} frames must be JSON objects")
    return frames


def _has_transforms_train(root: Path) -> bool:
    return _root(root, "transforms_train.json").is_file()


def _has_prepared_transforms(root: Path) -> bool:
    return _has_transforms_train(root) or _root(root, "transforms.json").is_file()


def _focal_px(meta: dict[str, Any], width: int, height: int) -> float | None:
    try:
        if meta.get("fl_x") is not None:
            return float(meta["fl_x"])
        if meta.get("fl_y") is not None:
            return float(meta["fl_y"])
        if meta.get("camera_angle_x") is not None:
            angle = float(meta["camera_angle_x"])
            return 0.5 * width / math.tan(0.5 * angle)
        if meta.get("camera_angle_y") is not None:
            angle = float(meta["camera_angle_y"])
            return 0.5 * height / math.tan(0.5 * angle)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return None


def _pose(frame: dict[str, Any]) -> list[list[float]]:
    matrix = frame.get("transform_matrix")
    if not isinstance(matrix, list) or len(matrix) != 4:
        raise ValueError("frame transform_matrix must be a 4x4 array")
    converted: list[list[float]] = []
    for row in matrix:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("frame transform_matrix must be a 4x4 array")
        converted_row: list[float] = []
        for value in row:
            if isinstance(value, bool):
                raise ValueError("transform_matrix values must be finite numbers")
            try:
                number = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("transform_matrix values must be finite numbers") from exc
            if not math.isfinite(number):
                raise ValueError("transform_matrix values must be finite numbers")
            converted_row.append(number)
        converted.append(converted_row)
    return converted


def _add_frame_list(
    root: Path,
    frames: list[dict[str, Any]],
    split: str,
    entries: list[ImageEntry],
    train_split: list[str],
    eval_split: list[str],
) -> list[dict[str, Any]]:
    for frame in frames:
        _pose(frame)
        image_path = _resolve_frame_path(root, frame.get("file_path"))
        width, height = validate_image_file(image_path)
        relative_path = image_path.relative_to(root.resolve()).as_posix()
        entries.append(ImageEntry(relative_path=relative_path, width=width, height=height, split=split))  # type: ignore[arg-type]
        if split == "train":
            train_split.append(relative_path)
        else:
            eval_split.append(relative_path)
    return frames


def _add_frames(
    root: Path,
    meta_path: Path,
    split: str,
    entries: list[ImageEntry],
    train_split: list[str],
    eval_split: list[str],
) -> list[dict[str, Any]]:
    meta = _read_json_object(meta_path)
    frames = _frames(meta, meta_path)
    return _add_frame_list(root, frames, split, entries, train_split, eval_split)


def _subsample(frames: list[dict[str, Any]], count: int | None) -> list[dict[str, Any]]:
    if count is None:
        return frames
    if count < 1:
        raise ValueError("max_frames must be positive or None")
    if len(frames) <= count:
        return frames
    if count == 1:
        return [frames[0]]
    last = len(frames) - 1
    divisor = count - 1
    return [frames[(idx * last) // divisor] for idx in range(count)]


def load_nerf_synthetic_dataset(scene_dir: Path, output_dir: Path, max_frames: int | None = None) -> DatasetManifest:
    """Load NeRF-synthetic transforms and emit a normalized DatasetManifest."""
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be positive or None")
    scene_input = Path(scene_dir).expanduser()
    if scene_input.is_symlink():
        raise ValueError(f"Scene directory symlinks are not accepted: {scene_input}")
    root = scene_input.resolve()
    if not root.is_dir():
        raise ValueError(f"Scene directory not found: {root}")

    train_transforms = _root(root, "transforms_train.json")
    test_transforms = _root(root, "transforms_test.json")
    single_transforms = _root(root, "transforms.json")
    entries: list[ImageEntry] = []
    train_split: list[str] = []
    eval_split: list[str] = []
    transforms_paths: list[str] = []
    focal_source_meta: dict[str, Any] = {}

    if train_transforms.is_file():
        focal_source_meta = _read_json_object(train_transforms)
        train_frames = _frames(focal_source_meta, train_transforms)
        test_frames: list[dict[str, Any]] = []
        if test_transforms.is_file():
            eval_meta = _read_json_object(test_transforms)
            test_frames = _frames(eval_meta, test_transforms)

        if max_frames is not None and len(train_frames) + len(test_frames) > max_frames:
            tagged = [("train", frame) for frame in train_frames] + [("eval", frame) for frame in test_frames]
            chosen = _subsample(tagged, max_frames)  # type: ignore[arg-type]
            train_frames = [frame for split, frame in chosen if split == "train"]  # type: ignore[misc]
            test_frames = [frame for split, frame in chosen if split == "eval"]  # type: ignore[misc]

        _add_frame_list(root, train_frames, "train", entries, train_split, eval_split)
        transforms_paths.append(str(train_transforms))
        if test_transforms.is_file():
            _add_frame_list(root, test_frames, "eval", entries, train_split, eval_split)
            transforms_paths.append(str(test_transforms))
    elif single_transforms.is_file():
        meta = _read_json_object(single_transforms)
        focal_source_meta = meta
        frames = _frames(meta, single_transforms)
        frames = _subsample(frames, max_frames)
        for idx, frame in enumerate(frames):
            _pose(frame)
            image_path = _resolve_frame_path(root, frame.get("file_path"))
            width, height = validate_image_file(image_path)
            relative_path = image_path.relative_to(root).as_posix()
            split = "eval" if idx % 8 == 0 else "train"
            entries.append(ImageEntry(relative_path=relative_path, width=width, height=height, split=split))
            if split == "train":
                train_split.append(relative_path)
            else:
                eval_split.append(relative_path)
        transforms_paths.append(str(single_transforms))
    else:
        raise ValueError("Scene must contain transforms_train.json + transforms_test.json or transforms.json")

    if not entries:
        raise ValueError("No validated images found in NeRF synthetic scene")

    widths = {entry.width for entry in entries}
    heights = {entry.height for entry in entries}
    uniform_width = widths.pop() if len(widths) == 1 else None
    uniform_height = heights.pop() if len(heights) == 1 else None
    width = entries[0].width
    height = entries[0].height
    focal = _focal_px(focal_source_meta, width, height)
    focal_valid = focal is not None and math.isfinite(focal) and focal > 0.0

    destination_input = Path(output_dir).expanduser()
    if destination_input.is_symlink():
        raise ValueError(f"Output directory symlinks are not accepted: {destination_input}")
    destination = destination_input.resolve()
    destination.mkdir(parents=True, exist_ok=True)

    image_count = len(entries)
    retained_frames = image_count
    metadata: dict[str, Any] = {
        "format": "nerf_synthetic",
        "transforms_paths": transforms_paths,
        "focal_valid": focal_valid,
    }
    if focal_valid and focal is not None:
        metadata["focal"] = focal

    manifest = DatasetManifest(
        dataset_id=root.name or "nerf_synthetic",
        source_type="prepared_dataset",
        dataset_path=str(root),
        transforms_path=transforms_paths[0] if transforms_paths else None,
        coordinate_convention="opengl",
        camera_model="PINHOLE",
        ready=focal_valid,
        total_input_frames=image_count,
        retained_frames=retained_frames,
        rejected_frames=0,
        image_count=image_count,
        uniform_width=uniform_width,
        uniform_height=uniform_height,
        images=entries,
        train_split=train_split,
        eval_split=eval_split,
        metadata=metadata,
    )
    atomic_write_json(destination / "dataset_manifest.json", manifest)
    return manifest


def validate_dataset_dir(dataset_dir: Path) -> ValidationReport:
    """Validate a prepared NeRF scene or ordinary image directory."""
    from scene_engine.contracts import ValidationReport
    from scene_engine.preprocessing.image_validation import find_image_files

    dataset_input = Path(dataset_dir).expanduser()
    dataset_path = dataset_input.resolve()
    if not dataset_input.is_dir():
        return ValidationReport(valid=False, dataset_path=str(dataset_path), errors=[f"Dataset directory not found: {dataset_path}"])
    if dataset_input.is_symlink():
        return ValidationReport(valid=False, dataset_path=str(dataset_path), errors=["Dataset directory symlinks are not accepted"])

    try:
        has_prepared_transforms = _has_prepared_transforms(dataset_path)
    except Exception as exc:
        return ValidationReport(valid=False, dataset_path=str(dataset_path), errors=[str(exc)])

    if has_prepared_transforms:
        try:
            import tempfile

            with tempfile.TemporaryDirectory() as tmp_dir:
                manifest = load_nerf_synthetic_dataset(dataset_path, Path(tmp_dir))
            return ValidationReport(
                valid=manifest.ready,
                dataset_path=str(dataset_path),
                source_type="prepared_dataset",
                image_count=manifest.image_count,
                uniform_width=manifest.uniform_width,
                uniform_height=manifest.uniform_height,
                has_poses=True,
                warnings=[] if manifest.eval_split else ["No eval split found; eval PSNR may use a training frame"],
                details={"format": "nerf_synthetic", "train_count": len(manifest.train_split), "eval_count": len(manifest.eval_split)},
            )
        except Exception as exc:
            return ValidationReport(valid=False, dataset_path=str(dataset_path), source_type="prepared_dataset", errors=[str(exc)])

    dataset_manifest = dataset_path / "dataset_manifest.json"
    if dataset_manifest.is_file():
        try:
            manifest = DatasetManifest.model_validate_json(dataset_manifest.read_text(encoding="utf-8"))
            return ValidationReport(
                valid=manifest.ready and manifest.image_count > 0,
                dataset_path=str(dataset_path),
                source_type="prepared_dataset",
                image_count=manifest.image_count,
                uniform_width=manifest.uniform_width,
                uniform_height=manifest.uniform_height,
                has_poses=bool(manifest.train_split or manifest.eval_split or manifest.colmap),
                warnings=[] if manifest.ready else ["Dataset manifest is not marked ready"],
                details={"format": "dataset_manifest", "colmap_succeeded": bool(manifest.colmap and manifest.colmap.succeeded)},
            )
        except Exception as exc:
            return ValidationReport(valid=False, dataset_path=str(dataset_path), source_type="prepared_dataset", errors=[str(exc)])

    image_paths = find_image_files(dataset_path)
    if not image_paths:
        return ValidationReport(valid=False, dataset_path=str(dataset_path), source_type="images", errors=["No supported image files found"])

    validated: list[tuple[int, int]] = []
    errors: list[str] = []
    for image_path in image_paths:
        try:
            validated.append(validate_image_file(image_path))
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        return ValidationReport(valid=False, dataset_path=str(dataset_path), source_type="images", image_count=len(validated), errors=errors)
    if not validated:
        return ValidationReport(valid=False, dataset_path=str(dataset_path), source_type="images", errors=["No validated images found"])

    widths = {width for width, _ in validated}
    heights = {height for _, height in validated}
    return ValidationReport(
        valid=True,
        dataset_path=str(dataset_path),
        source_type="images",
        image_count=len(validated),
        uniform_width=widths.pop() if len(widths) == 1 else None,
        uniform_height=heights.pop() if len(heights) == 1 else None,
        has_poses=False,
        warnings=["No camera poses found; run scene-engine prepare or provide transforms.json / transforms_train.json"],
    )
