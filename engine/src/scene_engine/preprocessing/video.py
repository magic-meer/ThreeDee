"""Safe FFmpeg video frame extraction."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from scene_engine.preprocessing.image_validation import validate_image_file

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mts", ".m2ts"}


def _ffmpeg_scale_filter(max_dimension: int) -> str:
    return (
        f"scale=w='min(iw,{max_dimension})':h='min(ih,{max_dimension})'"
        ":force_original_aspect_ratio=decrease"
    )


def extract_video_frames(video_path: Path, output_dir: Path, max_dimension: int | None = None) -> list[Path]:
    """Extract every decoded video frame as PNG using FFmpeg without a shell."""
    if max_dimension is not None and max_dimension < 1:
        raise ValueError("max_dimension must be positive or None")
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
    command.extend(["-vsync", "0", str(destination / "frame_%06d.png")])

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
            "FFmpeg is required to extract video frames, but it could not be executed. "
            "Install FFmpeg and ensure it is available on PATH."
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("FFmpeg video frame extraction timed out after 3600 seconds.") from exc

    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        raise RuntimeError(f"FFmpeg frame extraction failed with exit code {result.returncode}: {stderr}")

    frames = sorted(destination.glob("frame_*.png"), key=lambda item: item.name)
    if not frames:
        raise RuntimeError("FFmpeg completed successfully but produced no extracted frames.")
    for frame in frames:
        validate_image_file(frame)
    return frames
