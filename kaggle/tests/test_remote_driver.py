"""Dry-run tests for kaggle/remote/driver.py input discovery and bundle extraction."""

from __future__ import annotations

import importlib.util
import io
import json
import statistics
import subprocess
import zipfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "remote" / "driver.py"

CONFIG = {
    "method": "nerfacto",
    "iterations": 100,
    "stride": 1,
    "max_side": 800,
    "smoke_stride": 8,
}


def _load_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("remote_driver", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = _load_module()


def _write_zip(path: Path, members: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def test_bundle_zip_layout_is_discovered_and_extracted(tmp_path: Path) -> None:
    dataset = tmp_path / "input" / "threedee-data-run-abc123"
    _write_zip(
        dataset / "bundle.zip",
        {
            "config.json": json.dumps(CONFIG).encode("utf-8"),
            "images/frame_0001.jpg": b"jpeg-1",
            "images/frame_0002.png": b"png-2",
        },
    )
    (dataset / "dataset-metadata.json").write_text("{}", encoding="utf-8")

    discovered = driver.discover_dataset_dir(tmp_path / "input")
    assert discovered == dataset

    working = tmp_path / "working" / "input"
    extracted = driver.extract_bundle(discovered / "bundle.zip", working)

    assert extracted == working
    assert driver.load_config(extracted) == CONFIG
    assert [path.name for path in driver.dataset_images(extracted)] == [
        "frame_0001.jpg",
        "frame_0002.png",
    ]


def test_plain_directory_layout_is_still_discovered(tmp_path: Path) -> None:
    dataset = tmp_path / "input" / "plain-dataset"
    (dataset / "images").mkdir(parents=True)
    (dataset / "images" / "frame_0001.jpg").write_bytes(b"jpeg-1")
    (dataset / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")

    discovered = driver.discover_dataset_dir(tmp_path / "input")

    assert discovered == dataset
    assert driver.load_config(discovered) == CONFIG
    assert [path.name for path in driver.dataset_images(discovered)] == ["frame_0001.jpg"]


def test_nested_mount_layout_is_discovered(tmp_path: Path) -> None:
    # Kaggle mounts datasets at /kaggle/input/datasets/<owner>/<slug> in some environments.
    dataset = tmp_path / "input" / "datasets" / "alice" / "threedee-data"
    dataset.mkdir(parents=True)
    (dataset / "bundle.zip").write_bytes(b"placeholder")

    discovered = driver.discover_dataset_dir(tmp_path / "input")

    assert discovered == dataset


@pytest.mark.parametrize("member", ["../evil.txt", "/tmp/evil.txt", "images/../../evil.txt"])
def test_bundle_zip_with_escaping_member_is_rejected(tmp_path: Path, member: str) -> None:
    bundle = _write_zip(tmp_path / "bundle.zip", {member: b"boom"})
    destination = tmp_path / "extracted"

    with pytest.raises(driver.RemoteError, match="unsafe member"):
        driver.extract_bundle(bundle, destination)

    assert not (tmp_path / "evil.txt").exists()
    assert not (destination.parent / "evil.txt").exists()


def _video_dataset(tmp_path: Path, name: str = "clip.mp4") -> Path:
    dataset = tmp_path / "input" / "video-dataset"
    (dataset / "video").mkdir(parents=True)
    (dataset / "video" / name).write_bytes(b"fake video bytes")
    (dataset / "config.json").write_text(
        json.dumps({**CONFIG, "source_type": "video"}), encoding="utf-8"
    )
    return dataset


def test_video_config_and_dataset_videos(tmp_path: Path) -> None:
    dataset = _video_dataset(tmp_path)

    config = driver.load_config(dataset)

    assert config["source_type"] == "video"
    assert [path.name for path in driver.dataset_videos(dataset)] == ["clip.mp4"]


def test_unknown_source_type_is_rejected(tmp_path: Path) -> None:
    dataset = _video_dataset(tmp_path)
    (dataset / "config.json").write_text(
        json.dumps({**CONFIG, "source_type": "audio"}), encoding="utf-8"
    )

    with pytest.raises(driver.RemoteError, match="source_type"):
        driver.load_config(dataset)


def test_video_fps_accepts_the_full_60fps_range(tmp_path: Path) -> None:
    dataset = _video_dataset(tmp_path)
    (dataset / "config.json").write_text(
        json.dumps({**CONFIG, "source_type": "video", "video_fps": 60}), encoding="utf-8"
    )

    assert driver.load_config(dataset)["video_fps"] == 60


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("video_fps", 0),
        ("video_fps", 61),
        ("video_fps", True),
        ("video_fps", "8"),
        ("video_max_frames", 0),
        ("video_max_frames", 1001),
        ("video_max_frames", False),
        ("video_max_frames", 8.5),
    ],
)
def test_video_frame_options_are_range_checked(tmp_path: Path, field: str, value) -> None:
    dataset = _video_dataset(tmp_path)
    (dataset / "config.json").write_text(
        json.dumps({**CONFIG, "source_type": "video", field: value}), encoding="utf-8"
    )

    with pytest.raises(driver.RemoteError, match=f"{field} must be an integer between"):
        driver.load_config(dataset)


def test_video_frame_options_reach_extraction(tmp_path: Path, monkeypatch) -> None:
    dataset = _video_dataset(tmp_path)
    (dataset / "config.json").write_text(
        json.dumps({**CONFIG, "source_type": "video", "video_fps": 4, "video_max_frames": 120}),
        encoding="utf-8",
    )
    calls: list[tuple[int, int]] = []

    def fake_extract(video_path, output_dir, max_frames=driver.MAX_VIDEO_FRAMES, fps=driver.VIDEO_FPS):
        calls.append((max_frames, fps))
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        (output / "f_00001.jpg").write_bytes(b"jpeg")
        return 1

    monkeypatch.setattr(driver, "extract_video_frames", fake_extract)

    config = driver.load_config(dataset)
    frames, summary = driver.resolve_source_images(dataset, config, tmp_path / "work")

    assert calls == [(120, 4)]
    assert [path.name for path in frames] == ["f_00001.jpg"]
    assert summary["max_frames"] == 120


def test_video_capture_extracts_frames_before_prepare(tmp_path: Path, monkeypatch) -> None:
    dataset = _video_dataset(tmp_path)
    work = tmp_path / "work"
    calls: list[tuple] = []

    def fake_extract(video_path, output_dir, max_frames=driver.MAX_VIDEO_FRAMES, fps=driver.VIDEO_FPS):
        calls.append(("extract", Path(video_path).name, max_frames))
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        for index in range(1, 4):
            (output / f"f_{index:05d}.jpg").write_bytes(b"jpeg")
        return 3

    def fake_prepare(source_images, dest_images, stride, max_side):
        calls.append(("prepare", [path.name for path in source_images], stride, max_side))

    monkeypatch.setattr(driver, "extract_video_frames", fake_extract)
    monkeypatch.setattr(driver, "prepare_images", fake_prepare)

    config = driver.load_config(dataset)
    frames, summary = driver.resolve_source_images(dataset, config, work)
    driver.prepare_images(frames, work / "data" / "images", config["stride"], config["max_side"])

    assert calls == [
        ("extract", "clip.mp4", driver.MAX_VIDEO_FRAMES),
        ("prepare", ["f_00001.jpg", "f_00002.jpg", "f_00003.jpg"], 1, 800),
    ]
    assert summary == {
        "source_type": "video",
        "video": "clip.mp4",
        "frames_extracted": 3,
        "frames_kept": 3,
        "max_frames": driver.MAX_VIDEO_FRAMES,
        "frames_dropped_blurry": 0,
        "sharpness_min_kept": None,
        "sharpness_median_kept": None,
    }

    # The driver re-executes under the GPU venv: the second pass reuses the frames.
    again, again_summary = driver.resolve_source_images(dataset, config, work)
    assert [path.name for path in again] == ["f_00001.jpg", "f_00002.jpg", "f_00003.jpg"]
    assert again_summary == summary
    assert [call for call in calls if call[0] == "extract"] == [
        ("extract", "clip.mp4", driver.MAX_VIDEO_FRAMES)
    ]


def _write_test_frame(path: Path, sharp: bool) -> None:
    from PIL import Image, ImageFilter

    if sharp:
        image = Image.new("L", (64, 64))
        pixels = image.load()
        for y in range(64):
            for x in range(64):
                pixels[x, y] = 255 if (x // 2 + y // 2) % 2 else 0
        image = image.filter(ImageFilter.SHARPEN)
    else:
        image = Image.new("L", (64, 64), 128)
    image.convert("RGB").save(path, format="JPEG", quality=95)


def test_blurriest_video_frames_are_dropped_and_summarized(tmp_path: Path, monkeypatch) -> None:
    dataset = _video_dataset(tmp_path)
    work = tmp_path / "work"
    blurry = {f"f_{index:05d}.jpg" for index in range(1, 5)}

    def fake_extract(video_path, output_dir, max_frames=driver.MAX_VIDEO_FRAMES, fps=driver.VIDEO_FPS):
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        for index in range(1, 13):
            _write_test_frame(output / f"f_{index:05d}.jpg", sharp=index > 4)
        return 12

    monkeypatch.setattr(driver, "extract_video_frames", fake_extract)

    config = driver.load_config(dataset)
    frames, summary = driver.resolve_source_images(dataset, config, work)

    assert summary["frames_extracted"] == 12
    assert summary["frames_dropped_blurry"] == 3
    assert summary["frames_kept"] == 9
    kept = {path.name for path in frames}
    assert {f"f_{index:05d}.jpg" for index in range(5, 13)} <= kept
    assert len(kept & blurry) == 1
    scores = [driver.frame_sharpness(path) for path in frames]
    assert all(score is not None for score in scores)
    assert summary["sharpness_min_kept"] == min(scores)
    assert summary["sharpness_median_kept"] == statistics.median(scores)

    # The driver re-executes under the GPU venv: the marker prevents a second drop.
    again, again_summary = driver.resolve_source_images(dataset, config, work)
    assert [path.name for path in again] == [path.name for path in frames]
    assert again_summary == summary


def test_blur_filter_keeps_at_least_eight_frames(tmp_path: Path) -> None:
    frames = [tmp_path / f"f_{index:05d}.jpg" for index in range(1, 10)]
    for path in frames:
        _write_test_frame(path, sharp=True)

    kept, summary = driver.drop_blurry_frames(frames)

    assert len(kept) == driver.MIN_FRAMES_AFTER_BLUR
    assert summary["frames_dropped_blurry"] == 1
    assert kept == [path for path in frames if path.exists()]


def test_extract_video_frames_builds_argv_and_applies_cap(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        out = Path(command[-1]).parent
        for index in (1, 2):
            (out / f"f_{index:05d}.jpg").write_bytes(b"jpeg")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(driver.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(driver.subprocess, "run", fake_run)

    count = driver.extract_video_frames(video, tmp_path / "frames", max_frames=7, fps=2)

    assert count == 2
    command = captured["command"]
    assert command[0] == "/usr/bin/ffmpeg"
    assert command[command.index("-i") + 1] == str(video)
    assert command[command.index("-vf") + 1] == "fps=2"
    assert command[command.index("-frames:v") + 1] == "7"
    assert command[-1].endswith("f_%05d.jpg")
    assert captured["kwargs"]["shell"] is False


def test_extract_video_frames_without_ffmpeg_fails_clearly(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    monkeypatch.setattr(driver.shutil, "which", lambda name: None)

    with pytest.raises(driver.RemoteError, match="ffmpeg"):
        driver.extract_video_frames(video, tmp_path / "frames")


def _jpeg_bytes() -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (120, 30, 200)).save(buffer, format="JPEG")
    return buffer.getvalue()


class _HardExit(Exception):
    """Captures os._exit from main() so the cleanup stays testable in-process."""

    def __init__(self, code: int) -> None:
        super().__init__(code)
        self.code = code


def _run_bundle_through_driver(
    tmp_path: Path, monkeypatch, *, image_count: int, stride: int, prepare_dataset=None
) -> tuple[int, Path]:
    """Run main() end to end with the GPU stages stubbed out."""
    dataset = tmp_path / "input" / "capture"
    jpeg = _jpeg_bytes()
    members = {
        "config.json": json.dumps({**CONFIG, "stride": stride}).encode("utf-8"),
        **{f"images/frame_{index:04d}.jpg": jpeg for index in range(image_count)},
    }
    _write_zip(dataset / "bundle.zip", members)
    work = tmp_path / "work"
    output = work / "output"
    # The GPU venv the process would run from; cleanup must delete it.
    venv_python = work / "ThreeDee" / ".venv-gpu" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_bytes(b"#!fake")

    monkeypatch.setenv(driver.REEXEC_ENV, "1")
    monkeypatch.delenv(driver.KEEP_WORKING_DIR_ENV, raising=False)
    monkeypatch.setattr(driver, "in_gpu_venv", lambda venv_python: True)

    def fake_exit(code: int) -> None:
        raise _HardExit(int(code))

    monkeypatch.setattr(driver.os, "_exit", fake_exit)
    runner = SimpleNamespace(
        SMOKE_STRIDE=8,
        build_hardware_info=lambda versions, gpus: {"gpus": gpus},
        _prepare_dataset=prepare_dataset
        or (
            lambda args: (
                work / "data" / "scene",
                work / "data" / "scene",
                None,
                {"succeeded": True},
                image_count,
                image_count,
            )
        ),
        run_experiment=lambda **kwargs: {
            "run_id": "run-test",
            "status": "completed",
            "metrics": {"psnr": None, "ssim": None, "lpips": None},
            "duration_seconds": 0.0,
            "peak_gpu_memory_bytes": None,
            "warnings": [],
            "failure": None,
        },
    )
    monkeypatch.setattr(driver, "load_runner", lambda repo_dir: runner)
    monkeypatch.setattr(
        driver,
        "collect_environment",
        lambda runner: ({"python": "test"}, [{"name": "fake-gpu"}], []),
    )
    monkeypatch.setattr(driver, "ensure_point_cloud", lambda data_dir: None)

    with pytest.raises(_HardExit) as exited:
        driver.main(
            [
                "--input-dir",
                str(tmp_path / "input"),
                "--output-dir",
                str(output),
                "--work-dir",
                str(work),
            ]
        )
    return exited.value.code, output


def test_driver_fails_when_stride_leaves_too_few_images(tmp_path: Path, monkeypatch) -> None:
    # 6 frames at stride 2 leave 3: below MIN_COLMAP_IMAGES, COLMAP cannot register.
    code, output = _run_bundle_through_driver(tmp_path, monkeypatch, image_count=6, stride=2)

    assert code == 1
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert "only 3 images after stride 2" in summary["failure"]["message"]
    assert "lower the stride" in summary["failure"]["message"]


def test_driver_warns_but_proceeds_when_images_are_marginal(tmp_path: Path, monkeypatch) -> None:
    # 12 frames at stride 2 leave 6: usable, but COLMAP registration may be partial.
    code, output = _run_bundle_through_driver(tmp_path, monkeypatch, image_count=12, stride=2)

    assert code == 0
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert any(
        "only 6 images after stride 2" in warning and "may be partial" in warning
        for warning in summary["warnings"]
    )


def test_driver_reports_low_registration_with_a_code_and_hint(tmp_path: Path, monkeypatch) -> None:
    message = (
        "COLMAP registration insufficient: registered 3/15 images (ratio=0.200); "
        "required ratio=0.500."
    )

    def fail_prepare(args):
        raise ValueError(message)

    code, output = _run_bundle_through_driver(
        tmp_path, monkeypatch, image_count=15, stride=1, prepare_dataset=fail_prepare
    )

    assert code == 1
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert summary["failure"]["code"] == driver.LOW_REGISTRATION
    assert message in summary["failure"]["message"]
    assert summary["failure"]["hint"] == driver.LOW_REGISTRATION_HINT
    manifest = json.loads((output / "result_manifest.json").read_text(encoding="utf-8"))
    assert manifest["failure"]["code"] == driver.LOW_REGISTRATION


def test_driver_keeps_the_generic_code_for_other_failures(tmp_path: Path, monkeypatch) -> None:
    def fail_prepare(args):
        raise RuntimeError("COLMAP binary crashed")

    code, output = _run_bundle_through_driver(
        tmp_path, monkeypatch, image_count=15, stride=1, prepare_dataset=fail_prepare
    )

    assert code == 1
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["failure"]["code"] == driver.REMOTE_DRIVER_FAILED
    assert "hint" not in summary["failure"]


def test_colmap_guard_suggests_video_knobs_for_video_captures() -> None:
    with pytest.raises(driver.RemoteError, match="raise video_fps/video_max_frames"):
        driver.colmap_image_guard(2, 4, {**CONFIG, "source_type": "video"})


def test_main_cleans_the_working_dir_keeping_only_output(tmp_path: Path, monkeypatch) -> None:
    code, output = _run_bundle_through_driver(tmp_path, monkeypatch, image_count=12, stride=1)

    assert code == 0
    work = tmp_path / "work"
    assert sorted(path.name for path in work.iterdir()) == ["output"]
    assert (output / "summary.json").is_file()
    assert (output / "result_manifest.json").is_file()
    assert not (work / "ThreeDee").exists()
    assert not (work / "data").exists()
    assert not (work / "input").exists()


def test_keep_working_dir_env_skips_cleanup(tmp_path: Path, monkeypatch) -> None:
    work = tmp_path / "working"
    output = work / "output"
    output.mkdir(parents=True)
    (output / "summary.json").write_text("{}", encoding="utf-8")
    (work / "ThreeDee" / ".venv-gpu" / "bin").mkdir(parents=True)
    (work / "ThreeDee" / ".venv-gpu" / "bin" / "python").write_bytes(b"venv")
    (work / "data" / "scene").mkdir(parents=True)
    (work / "data" / "scene" / "transforms.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv(driver.KEEP_WORKING_DIR_ENV, "1")

    driver.cleanup_working_dir(work, output)

    assert (work / "ThreeDee" / ".venv-gpu" / "bin" / "python").is_file()
    assert (work / "data" / "scene" / "transforms.json").is_file()
    assert (output / "summary.json").is_file()
