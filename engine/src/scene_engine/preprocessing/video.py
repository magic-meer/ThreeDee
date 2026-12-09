"""Safe FFmpeg video frame extraction."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from scene_engine.preprocessing.image_validation import validate_image_file

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mts", ".m2ts"}
DEFAULT_MAX_VIDEO_FRAMES = 2000
DEFAULT_MAX_VIDEO_BYTES = 2_000_000_000


def _ffmpeg_scale_filter(max_dimension: int) -> str:
    return (
        f"scale=w='min(iw,{max_dimension})':h='min(ih,{max_dimension})'"
        ":force_original_aspect_ratio=decrease"
    )


def _remove_generated_frames(destination: Path) -> None:
    if not destination.is_dir():
        return
    for frame in destination.glob("frame_*.png"):
        if frame.is_file() or frame.is_symlink():
            frame.unlink(missing_ok=True)


def extract_video_frames(
    video_path: Path,
    output_dir: Path,
    max_dimension: int | None = None,
    max_frames: int = DEFAULT_MAX_VIDEO_FRAMES,
    max_total_bytes: int = DEFAULT_MAX_VIDEO_BYTES,
) -> list[Path]:
    """Extract PNG frames using FFmpeg without a shell, with count/size caps."""
    if max_dimension is not None and max_dimension < 1:
        raise ValueError("max_dimension must be positive or None")
    if max_frames < 1:
        raise ValueError("max_frames must be positive")
    if max_total_bytes < 1:
        raise ValueError("max_total_bytes must be positive")
    source = Path(video_path).expanduser()
    if source.is_symlink():
        raise ValueError(f"Video symlinks are not accepted: {source}")
    source = source.resolve()
    if not source.is_file():
        raise ValueError(f"Video file not found: {source}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            "FFmpeg is required to extract video frames, but 'ffmpeg' was not found on PATH. "
            "Install FFmpeg and ensure it is available on PATH."
        )

    destination_input = Path(output_dir).expanduser()
    if destination_input.is_symlink():
        raise ValueError(f"Output directory must not be a symlink: {destination_input}")
    destination = destination_input.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if list(destination.glob("frame_*.png")):
        raise ValueError(f"Output directory already contains extracted frames: {destination}")

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(source),
    ]
    if max_dimension is not None:
        command.extend(["-vf", _ffmpeg_scale_filter(max_dimension)])
    command.extend(
        [
            "-vsync",
            "0",
            "-frames:v",
            str(max_frames),
            "-fs",
            str(max_total_bytes),
            str(destination / "frame_%06d.png"),
        ]
    )

    try:
        result = subprocess.run(
            command,
            shell=False,
            check=False,
            capture_output=True,
            text=True,
            timeout=3600,
        )
        if result.returncode != 0:
            stderr = (result.stderr or "").strip()
            raise RuntimeError(f"FFmpeg frame extraction failed with exit code {result.returncode}: {stderr}")

        frames = sorted(destination.glob("frame_*.png"), key=lambda item: item.name)
        if not frames:
            raise RuntimeError("FFmpeg completed successfully but produced no extracted frames.")
        if len(frames) > max_frames:
            raise RuntimeError(f"FFmpeg output frame count exceeds max_frames={max_frames}")
        total_bytes = sum(frame.stat().st_size for frame in frames if frame.is_file())
        if total_bytes > max_total_bytes:
            raise RuntimeError(f"FFmpeg output size exceeds max_total_bytes={max_total_bytes}")
        for frame in frames:
            validate_image_file(frame)
    except FileNotFoundError as exc:
        _remove_generated_frames(destination)
        raise RuntimeError(
            "FFmpeg is required to extract video frames, but it could not be executed. "
            "Install FFmpeg and ensure it is available on PATH."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        _remove_generated_frames(destination)
        raise RuntimeError("FFmpeg video frame extraction timed out after 3600 seconds.") from exc
    except BaseException:
        _remove_generated_frames(destination)
        raise
    return frames
