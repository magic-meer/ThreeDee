"""Safe COLMAP Structure-from-Motion subprocess orchestration."""

from __future__ import annotations

import math
import os
import queue
import shutil
import struct
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

from scene_engine.camera.validation import validate_colmap_registration
from scene_engine.contracts import ColmapSummary, atomic_write_json
from scene_engine.preprocessing.dataset_adapter import opencv_to_opengl_c2w
from scene_engine.preprocessing.image_validation import find_image_files, validate_image_file


_LOG_TAIL_LINES = 200
_STAGE_TIMEOUT_SECONDS = 3600


def _run_colmap(command: list[str], stage: str, log_path: Path | None = None) -> str:
    """Run one COLMAP stage, streaming output to stdout and the log file as it arrives."""
    # COLMAP's Qt-linked build aborts on headless machines unless a platform is forced.
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        process = subprocess.Popen(
            command,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "COLMAP is required for camera-pose estimation, but it could not be executed. "
            "Install COLMAP and ensure 'colmap' is available on PATH."
        ) from exc

    output_queue: queue.Queue[str | None] = queue.Queue()

    def _read_output() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            output_queue.put(line)
        output_queue.put(None)

    threading.Thread(target=_read_output, daemon=True).start()
    tail: deque[str] = deque(maxlen=_LOG_TAIL_LINES)
    deadline = time.monotonic() + _STAGE_TIMEOUT_SECONDS
    log_handle = open(log_path, "a", encoding="utf-8") if log_path is not None else None
    try:
        print(f"== COLMAP {stage} ==", flush=True)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                process.kill()
                process.wait()
                raise RuntimeError(f"COLMAP {stage} timed out after {_STAGE_TIMEOUT_SECONDS} seconds.")
            try:
                line = output_queue.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if line is None:
                break
            tail.append(line)
            print(line, end="", flush=True)
            if log_handle is not None:
                log_handle.write(line)
                log_handle.flush()
        returncode = process.wait()
    finally:
        if log_handle is not None:
            log_handle.close()

    output = "".join(tail)
    if returncode != 0:
        detail = output.strip() or "no diagnostic output"
        raise RuntimeError(f"COLMAP {stage} failed with exit code {returncode}: {detail}")
    return output


def _read_colmap_images_bin_records(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        return []
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"Truncated COLMAP images file: {path}")
    num_images = struct.unpack_from("<Q", data, 0)[0]
    pos = 8
    records: list[dict[str, object]] = []
    for _ in range(num_images):
        if pos + 64 > len(data):
            raise ValueError(f"Truncated COLMAP image header in: {path}")
        image_id = struct.unpack_from("<I", data, pos)[0]
        qvec = list(struct.unpack_from("<4d", data, pos + 4))
        tvec = list(struct.unpack_from("<3d", data, pos + 36))
        camera_id = struct.unpack_from("<I", data, pos + 60)[0]
        pos += 64
        name_end = data.find(b"\x00", pos)
        if name_end < 0:
            raise ValueError(f"Truncated COLMAP image name in: {path}")
        try:
            name = data[pos:name_end].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Non-UTF-8 COLMAP image name in: {path}") from exc
        pos = name_end + 1
        if pos + 8 > len(data):
            raise ValueError(f"Truncated COLMAP point count in: {path}")
        num_points = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        points_end = pos + num_points * 24
        if points_end > len(data):
            raise ValueError(f"Truncated COLMAP point observations in: {path}")
        pos = points_end
        records.append(
            {
                "image_id": image_id,
                "qvec": qvec,
                "tvec": tvec,
                "camera_id": camera_id,
                "name": name,
            }
        )
    return records


def _read_colmap_images_bin(path: Path) -> int:
    return len(_read_colmap_images_bin_records(path))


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
    """Pick the LARGEST reconstructed sub-model: the mapper can emit several when
    the scene splits, and sparse/0 is not necessarily the main one."""
    if (sparse_dir / "images.bin").is_file() or (sparse_dir / "images.txt").is_file():
        return sparse_dir
    if not sparse_dir.is_dir():
        return None
    candidates = [
        candidate
        for candidate in sorted(sparse_dir.iterdir(), key=lambda item: item.name)
        if candidate.is_dir() and ((candidate / "images.bin").is_file() or (candidate / "images.txt").is_file())
    ]
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    best = max(candidates, key=lambda candidate: _registered_and_sparse_counts(candidate)[0])
    return best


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

    log_path = destination / "colmap.log"
    log_target = None if log_path.is_symlink() else log_path
    if log_target is not None:
        log_target.write_text("", encoding="utf-8")

    # Headless hosts have no OpenGL context; GPU SIFT aborts there, so fall back to CPU SIFT.
    sift_gpu_args = [] if os.environ.get("DISPLAY") else ["--SiftExtraction.use_gpu", "0"]
    matching_gpu_args = [] if os.environ.get("DISPLAY") else ["--SiftMatching.use_gpu", "0"]

    # Phone-video captures pan fast, so frames are motion-blurred and matches are weak
    # (a 19-frame clip registered only 2/19 with COLMAP defaults). Denser features and a
    # lower SIFT peak threshold recover detail from soft frames, guided matching raises
    # inlier counts on repetitive motion, and the mapper tolerates wider baselines,
    # refines the principal point, and requires 15 inliers before adding an image.
    feature_quality_args = [
        "--SiftExtraction.max_num_features",
        "16384",
        "--SiftExtraction.peak_threshold",
        "0.004",
    ]
    matching_quality_args = ["--SiftMatching.guided_matching", "1"]
    mapper_quality_args = [
        "--Mapper.init_min_tri_angle",
        "4",
        "--Mapper.ba_refine_principal_point",
        "1",
        "--Mapper.abs_pose_min_num_inliers",
        "15",
    ]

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
            *sift_gpu_args,
            *feature_quality_args,
        ],
        "feature_extractor",
        log_target,
    )
    _run_colmap(
        [
            colmap,
            "exhaustive_matcher",
            "--database_path",
            str(database_path),
            *matching_gpu_args,
            *matching_quality_args,
        ],
        "exhaustive_matcher",
        log_target,
    )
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
            *mapper_quality_args,
        ],
        "mapper",
        log_target,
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

    summary.log_path = log_target.name if log_target is not None else None
    return summary


CAMERA_MODEL_NUM_PARAMS = {
    0: 3,
    1: 4,
    2: 4,
    3: 5,
    4: 8,
    5: 8,
    6: 12,
    7: 5,
    8: 4,
    9: 5,
    10: 12,
}


def _read_colmap_cameras_bin(path: Path) -> dict[int, dict[str, object]]:
    if not path.is_file():
        raise ValueError(f"COLMAP cameras.bin not found: {path}")
    data = path.read_bytes()
    if len(data) < 8:
        raise ValueError(f"Truncated COLMAP cameras file: {path}")
    num_cameras = struct.unpack_from("<Q", data, 0)[0]
    pos = 8
    cameras: dict[int, dict[str, object]] = {}
    for _ in range(num_cameras):
        if pos + 24 > len(data):
            raise ValueError(f"Truncated COLMAP camera header in: {path}")
        camera_id = struct.unpack_from("<I", data, pos)[0]
        model_id = struct.unpack_from("<i", data, pos + 4)[0]
        width = struct.unpack_from("<Q", data, pos + 8)[0]
        height = struct.unpack_from("<Q", data, pos + 16)[0]
        pos += 24
        if model_id not in CAMERA_MODEL_NUM_PARAMS:
            raise ValueError(f"Unsupported COLMAP camera model id={model_id} in {path}")
        param_count = CAMERA_MODEL_NUM_PARAMS[model_id]
        params_end = pos + param_count * 8
        if params_end > len(data):
            raise ValueError(f"Truncated COLMAP camera parameters in: {path}")
        params = list(struct.unpack_from(f"<{param_count}d", data, pos))
        pos = params_end
        cameras[int(camera_id)] = {
            "model_id": model_id,
            "width": int(width),
            "height": int(height),
            "params": params,
        }
    return cameras


def _quaternion_rotation(qvec: list[float]) -> object:
    import numpy as np

    q = np.asarray(qvec, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(q).all() or norm == 0.0:
        raise ValueError("COLMAP image has invalid quaternion")
    qw, qx, qy, qz = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _colmap_pose_to_opengl_c2w(record: dict[str, object]) -> list[list[float]]:
    import numpy as np

    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = _quaternion_rotation(list(record["qvec"]))  # type: ignore[arg-type]
    w2c[:3, 3] = np.asarray(record["tvec"], dtype=np.float64)
    c2w_cv = np.linalg.inv(w2c)
    c2w_gl = opencv_to_opengl_c2w(c2w_cv)
    if not np.isfinite(c2w_gl).all():
        raise ValueError("COLMAP image has invalid pose")
    return c2w_gl.tolist()


def _camera_intrinsics(camera: dict[str, object]) -> dict[str, float | int | str]:
    model_id = int(camera["model_id"])  # type: ignore[arg-type]
    params = list(camera["params"])  # type: ignore[arg-type]
    width = int(camera["width"])  # type: ignore[arg-type]
    height = int(camera["height"])  # type: ignore[arg-type]
    if model_id == 0:
        fl_x = fl_y = float(params[0])
        cx, cy = float(params[1]), float(params[2])
    elif model_id in {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}:
        if model_id == 1:
            fl_x, fl_y, cx, cy = map(float, params[:4])
        elif model_id in {2, 3, 8}:
            fl_x = fl_y = float(params[0])
            cx, cy = float(params[1]), float(params[2])
        elif model_id in {4, 5, 6, 10}:
            fl_x, fl_y, cx, cy = map(float, params[:4])
        elif model_id == 7:
            fl_x = fl_y = float(params[0])
            cx, cy = float(params[1]), float(params[2])
        else:
            fl_x = fl_y = float(params[0])
            cx, cy = float(params[1]), float(params[2])
    else:
        raise ValueError(f"Unsupported COLMAP camera model id={model_id}")
    if fl_x <= 0.0 or fl_y <= 0.0 or width < 1 or height < 1:
        raise ValueError("COLMAP camera has invalid intrinsics")
    output: dict[str, float | int | str] = {
        "w": width,
        "h": height,
        "fl_x": fl_x,
        "fl_y": fl_y,
        "cx": cx,
        "cy": cy,
        "camera_model": "OPENCV",
    }
    output["camera_angle_x"] = 2.0 * math.atan(width / (2.0 * fl_x))
    output["camera_angle_y"] = 2.0 * math.atan(height / (2.0 * fl_y))
    return output


def _safe_colmap_image_name(name: str) -> str:
    relative = name.replace("\\", "/")
    parts = [part for part in relative.split("/") if part]
    if relative.startswith("/") or any(part == ".." for part in parts):
        raise ValueError(f"Unsafe COLMAP image name: {name!r}")
    if len(relative) >= 2 and relative[1] == ":":
        raise ValueError(f"Unsafe COLMAP image name: {name!r}")
    if not parts:
        raise ValueError(f"Empty COLMAP image name: {name!r}")
    return "/".join(parts)


def export_colmap_transforms(colmap_output_dir: Path, images_dir: Path, dataset_dir: Path) -> Path:
    """Export a registered COLMAP sparse model as NeRF/OpenGL transforms.json."""
    colmap_root = Path(colmap_output_dir).expanduser().resolve()
    images_root = Path(images_dir).expanduser().resolve()
    dataset_root = Path(dataset_dir).expanduser().resolve()
    model_dir = _model_dir(colmap_root / "sparse")
    if model_dir is None:
        raise ValueError("COLMAP sparse model not found; cannot export camera poses.")
    if not images_root.is_relative_to(dataset_root):
        raise ValueError("images_dir must be inside dataset_dir")

    cameras = _read_colmap_cameras_bin(model_dir / "cameras.bin")
    image_records = _read_colmap_images_bin_records(model_dir / "images.bin")
    if not image_records:
        raise ValueError("COLMAP registered image list is empty; cannot export camera poses.")
    images_relative = images_root.relative_to(dataset_root).as_posix()
    frames: list[dict[str, object]] = []
    first_camera: dict[str, object] | None = None
    for record in sorted(image_records, key=lambda item: str(item["name"])):
        camera_id = int(record["camera_id"])  # type: ignore[arg-type]
        if camera_id not in cameras:
            raise ValueError(f"COLMAP image references missing camera_id={camera_id}")
        camera = cameras[camera_id]
        if first_camera is None:
            first_camera = camera
        name = _safe_colmap_image_name(str(record["name"]))
        image_file = images_root / name
        if image_file.is_file():
            image_file.resolve().relative_to(images_root)
        file_path = f"{images_relative}/{name}" if images_relative != "." else name
        frames.append(
            {
                "file_path": file_path,
                "transform_matrix": _colmap_pose_to_opengl_c2w(record),
            }
        )
    if not frames or first_camera is None:
        raise ValueError("No COLMAP poses to export.")

    payload: dict[str, object] = dict(_camera_intrinsics(first_camera))
    payload["frames"] = frames
    output_path = dataset_root / "transforms.json"
    atomic_write_json(output_path, payload)
    return output_path
