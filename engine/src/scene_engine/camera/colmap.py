"""Safe COLMAP Structure-from-Motion subprocess orchestration."""

from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path

from scene_engine.camera.validation import validate_colmap_registration
from scene_engine.contracts import ColmapSummary
from scene_engine.preprocessing.image_validation import find_image_files, validate_image_file


def _run_colmap(command: list[str], stage: str) -> str:
    try:
        result = subprocess.run(
            command,
            shell=False,
            check=False,
            capture_output=True,
            text=True,
            timeout=3600,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "COLMAP is required for camera-pose estimation, but it could not be executed. "
            "Install COLMAP and ensure 'colmap' is available on PATH."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"COLMAP {stage} timed out after 3600 seconds.") from exc
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        stdout = (result.stdout or "").strip()
        detail = stderr or stdout or "no diagnostic output"
        raise RuntimeError(f"COLMAP {stage} failed with exit code {result.returncode}: {detail}")
    return (result.stdout or "") + (result.stderr or "")


def _read_colmap_images_bin(path: Path) -> int:
    if not path.is_file():
        return 0
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"Truncated COLMAP images file: {path}")
    num_images = struct.unpack_from("<Q", data, 0)[0]
    pos = 8
    for _ in range(num_images):
        if pos + 64 > len(data):
            raise ValueError(f"Truncated COLMAP image header in: {path}")
        pos += 64
        name_end = data.find(b"\x00", pos)
        if name_end < 0:
            raise ValueError(f"Truncated COLMAP image name in: {path}")
        pos = name_end + 1
        if pos + 8 > len(data):
            raise ValueError(f"Truncated COLMAP point count in: {path}")
        num_points = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        points_end = pos + num_points * 24
        if points_end > len(data):
            raise ValueError(f"Truncated COLMAP point observations in: {path}")
        pos = points_end
    return int(num_images)


def _read_colmap_points3d_bin(path: Path) -> int:
    if not path.is_file():
        return 0
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"Truncated COLMAP points3D file: {path}")
    num_points = struct.unpack_from("<Q", data, 0)[0]
    pos = 8
    for _ in range(num_points):
        if pos + 43 > len(data):
            raise ValueError(f"Truncated COLMAP point3D header in: {path}")
        pos += 43
        if pos + 8 > len(data):
            raise ValueError(f"Truncated COLMAP track length in: {path}")
        track_length = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        track_end = pos + track_length * 8
        if track_end > len(data):
            raise ValueError(f"Truncated COLMAP point3D track in: {path}")
        pos = track_end
    return int(num_points)


def _model_dir(sparse_dir: Path) -> Path | None:
    if (sparse_dir / "images.bin").is_file() or (sparse_dir / "images.txt").is_file():
        return sparse_dir
    if not sparse_dir.is_dir():
        return None
    for candidate in sorted(sparse_dir.iterdir(), key=lambda item: item.name):
        if candidate.is_dir() and ((candidate / "images.bin").is_file() or (candidate / "images.txt").is_file()):
            return candidate
    return None


def _registered_and_sparse_counts(model_dir: Path) -> tuple[int, int]:
    images_bin = model_dir / "images.bin"
    points_bin = model_dir / "points3D.bin"
    if images_bin.is_file():
        registered = _read_colmap_images_bin(images_bin)
    else:
        images_txt = model_dir / "images.txt"
        lines = [
            line
            for line in images_txt.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        registered = len(lines) // 2
    if points_bin.is_file():
        sparse_points = _read_colmap_points3d_bin(points_bin)
    else:
        points_txt = model_dir / "points3D.txt"
        sparse_points = (
            len([line for line in points_txt.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")])
            if points_txt.is_file()
            else 0
        )
    return registered, sparse_points


def run_colmap_sfm(images_dir: Path, output_dir: Path, min_registered_ratio: float = 0.5) -> ColmapSummary:
    """Run COLMAP feature extraction, matching, mapping, and registration guards."""
    colmap = shutil.which("colmap")
    if colmap is None:
        raise RuntimeError(
            "COLMAP is required for camera-pose estimation, but 'colmap' was not found on PATH. "
            "Install COLMAP and ensure it is available on PATH, or provide an already posed dataset."
        )

    images_root_input = Path(images_dir).expanduser()
    if images_root_input.is_symlink():
        raise ValueError(f"Images directory symlinks are not accepted: {images_root_input}")
    images_root = images_root_input.resolve()
    if not images_root.is_dir():
        raise ValueError(f"Images directory not found: {images_root}")

    image_paths = find_image_files(images_root)
    if not image_paths:
        raise ValueError(f"No candidate images found in: {images_root}; cannot run COLMAP.")
    for image_path in image_paths:
        validate_image_file(image_path)
    total_images = len(image_paths)

    destination_input = Path(output_dir).expanduser()
    if destination_input.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {destination_input}")
    destination = destination_input.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    database_path = destination / "database.db"
    sparse_dir = destination / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    logs: list[str] = []
    logs.append(
        _run_colmap(
            [
                colmap,
                "feature_extractor",
                "--database_path",
                str(database_path),
                "--image_path",
                str(images_root),
                "--ImageReader.camera_model",
                "OPENCV",
                "--ImageReader.single_camera",
                "1",
            ],
            "feature_extractor",
        )
    )
    logs.append(
        _run_colmap(
            [
                colmap,
                "exhaustive_matcher",
                "--database_path",
                str(database_path),
            ],
            "exhaustive_matcher",
        )
    )
    logs.append(
        _run_colmap(
            [
                colmap,
                "mapper",
                "--database_path",
                str(database_path),
                "--image_path",
                str(images_root),
                "--output_path",
                str(sparse_dir),
            ],
            "mapper",
        )
    )

    model_dir = _model_dir(sparse_dir)
    if model_dir is None:
        raise ValueError("COLMAP registration insufficient: no sparse model produced after successful COLMAP exit.")
    registered_images, sparse_points_count = _registered_and_sparse_counts(model_dir)
    summary = validate_colmap_registration(
        total_images=total_images,
        registered_images=registered_images,
        sparse_points_count=sparse_points_count,
        min_registered_ratio=min_registered_ratio,
    )

    log_path = destination / "colmap.log"
    if not log_path.is_symlink():
        log_path.write_text("\n".join(logs), encoding="utf-8")
    summary.log_path = log_path.name
    return summary
