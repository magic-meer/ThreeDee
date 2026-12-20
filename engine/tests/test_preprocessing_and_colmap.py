import json
import zipfile
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner
from scene_engine.cli.main import app
from scene_engine.preprocessing.image_validation import safe_extract_archive, validate_image_file
from scene_engine.preprocessing.frame_selection import deterministic_subset
from scene_engine.preprocessing.dataset_adapter import opencv_to_opengl_c2w, opengl_to_opencv_c2w, load_nerf_synthetic_dataset
from scene_engine.camera.validation import validate_colmap_registration


def test_rejects_spoofed_jpg_magic_bytes(tmp_path: Path):
    bad = tmp_path / "fake.jpg"
    bad.write_bytes(b"<html>not an image</html>")
    with pytest.raises(ValueError, match="Invalid or corrupted image"):
        validate_image_file(bad)


def test_safe_extract_archive_blocks_zip_slip(tmp_path: Path):
    zpath = tmp_path / "evil.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../../escape.txt", "pwned")
    with pytest.raises(ValueError, match="Unsafe archive entry"):
        safe_extract_archive(zpath, tmp_path / "out")


def test_deterministic_subset_is_reproducible():
    frames = [f"frame_{i:04d}.png" for i in range(200)]
    assert deterministic_subset(frames, 25) == deterministic_subset(frames, 25)
    assert len(deterministic_subset(frames, 25)) == 25


def test_opencv_opengl_c2w_conversion_is_exact_involution():
    c2w_cv = np.array([
        [1.0, 0.0, 0.0, 1.5],
        [0.0, 1.0, 0.0, -2.0],
        [0.0, 0.0, 1.0, 3.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    c2w_gl = opencv_to_opengl_c2w(c2w_cv)
    assert np.allclose(c2w_gl[:3, 1], [0.0, -1.0, 0.0])
    assert np.allclose(c2w_gl[:3, 2], [0.0, 0.0, -1.0])
    assert np.allclose(opengl_to_opencv_c2w(c2w_gl), c2w_cv)


def test_colmap_registration_guard_rejects_partial_or_empty():
    with pytest.raises(ValueError, match="COLMAP registration insufficient"):
        validate_colmap_registration(total_images=40, registered_images=2, sparse_points_count=100)
    with pytest.raises(ValueError, match="empty sparse point cloud"):
        validate_colmap_registration(total_images=20, registered_images=18, sparse_points_count=0)


def test_validate_dataset_cli_on_synthetic_scene(tmp_path: Path):
    scene = tmp_path / "lego"
    (scene / "train").mkdir(parents=True)
    Image.new("RGBA", (32, 32), (100, 150, 200, 255)).save(scene / "train" / "r_0.png")
    (scene / "transforms_train.json").write_text(json.dumps({
        "camera_angle_x": 0.6911112,
        "frames": [{"file_path": "./train/r_0", "transform_matrix": np.eye(4).tolist()}],
    }))
    manifest = load_nerf_synthetic_dataset(scene, tmp_path / "out")
    assert manifest.coordinate_convention == "opengl"
    runner = CliRunner()
    res = runner.invoke(app, ["validate-dataset", "--data", str(scene), "--json"])
    assert res.exit_code == 0
    assert json.loads(res.stdout)["valid"] is True


def test_select_frames_directly_copies_and_reports_deterministic_subset(tmp_path: Path):
    from scene_engine.preprocessing.frame_selection import select_frames

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    first = source_dir / "a.png"
    second = source_dir / "b.png"
    Image.new("RGB", (4, 4), (255, 0, 0)).save(first)
    Image.new("RGB", (4, 4), (0, 255, 0)).save(second)
    output_dir = tmp_path / "selected"

    outputs, stats = select_frames([first, second], output_dir, max_frames=1)

    assert len(outputs) == 1
    assert outputs[0].parent == output_dir
    assert outputs[0].exists()
    assert outputs[0].read_bytes() in {first.read_bytes(), second.read_bytes()}
    assert stats.extracted_count == 2
    assert stats.retained_count == 1
    assert stats.rejected_count == 1
    assert stats.rejection_reasons["max_frames"] == 1
    again, again_stats = select_frames([first, second], tmp_path / "selected-again", max_frames=1)
    assert [p.name for p in again] == [p.name for p in outputs]
    assert again_stats == stats


def test_prepare_cli_on_image_directory_writes_real_manifest_with_poses(tmp_path: Path, monkeypatch):
    from scene_engine.camera.validation import validate_colmap_registration
    from scene_engine.contracts import DatasetManifest
    source = tmp_path / "images"
    source.mkdir()
    Image.new("RGB", (16, 16), (120, 140, 160)).save(source / "a.png")
    Image.new("RGB", (16, 16), (80, 100, 120)).save(source / "b.png")
    output_dir = tmp_path / "prepared"

    def fake_colmap(images_dir: Path, colmap_output_dir: Path, min_registered_ratio: float = 0.5):
        return validate_colmap_registration(total_images=1, registered_images=1, sparse_points_count=4)

    def fake_export(colmap_output_dir: Path, images_dir: Path, dataset_dir: Path) -> Path:
        import json

        retained = sorted(images_dir.glob("*.png"))
        relative = retained[0].resolve().relative_to(dataset_dir.resolve()).as_posix()
        transforms = {
            "camera_angle_x": 0.6911112,
            "frames": [{"file_path": relative, "transform_matrix": np.eye(4).tolist()}],
        }
        output = dataset_dir / "transforms.json"
        output.write_text(json.dumps(transforms))
        return output

    monkeypatch.setattr("scene_engine.camera.colmap.run_colmap_sfm", fake_colmap)
    monkeypatch.setattr("scene_engine.camera.colmap.export_colmap_transforms", fake_export)

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["prepare", "--input", str(source), "--output", str(output_dir), "--max-frames", "1", "--json"],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["ready"] is True
    manifest_path = output_dir / "dataset_manifest.json"
    assert manifest_path.is_file()
    manifest = DatasetManifest.model_validate_json(manifest_path.read_text())
    assert manifest.image_count == 1
    assert manifest.train_split or manifest.eval_split
    assert (output_dir / "transforms.json").is_file()
    check = runner.invoke(app, ["validate-dataset", "--data", str(output_dir), "--json"])
    assert check.exit_code == 0, check.output
    assert json.loads(check.stdout)["valid"] is True


def test_pose_rejects_non_numeric_values_with_value_error(tmp_path: Path):
    scene = tmp_path / "bad_pose"
    scene.mkdir()
    Image.new("RGB", (4, 4)).save(scene / "a.png")
    matrix = np.eye(4).tolist()
    matrix[0][0] = {"not": "a number"}
    (scene / "transforms_train.json").write_text(json.dumps({
        "camera_angle_x": 0.6911112,
        "frames": [{"file_path": "a.png", "transform_matrix": matrix}],
    }))
    from scene_engine.preprocessing.dataset_adapter import load_nerf_synthetic_dataset

    with pytest.raises(ValueError, match="transform_matrix"):
        load_nerf_synthetic_dataset(scene, tmp_path / "out")


def test_failed_ffmpeg_extraction_cleans_partial_frames_and_allows_retry(tmp_path: Path, monkeypatch):
    from scene_engine.preprocessing.video import extract_video_frames

    video = tmp_path / "input.mp4"
    video.write_bytes(b"not checked without ffmpeg")
    output_dir = tmp_path / "frames"
    monkeypatch.setattr("scene_engine.preprocessing.video.shutil.which", lambda name: "/bin/ffmpeg")

    def fake_failure(command, **kwargs):
        assert kwargs.get("shell") is False
        pattern = Path(command[-1])
        pattern.parent.mkdir(parents=True, exist_ok=True)
        (pattern.parent / "frame_000001.png").write_bytes(b"partial")
        return type("Result", (), {"returncode": 1, "stderr": "boom", "stdout": ""})()

    monkeypatch.setattr("scene_engine.preprocessing.video.subprocess.run", fake_failure)
    with pytest.raises(RuntimeError, match="boom"):
        extract_video_frames(video, output_dir)
    assert not list(output_dir.glob("frame_*.png"))

    calls = {"n": 0}

    def fake_then_check(command, **kwargs):
        calls["n"] += 1
        return fake_failure(command, **kwargs)

    monkeypatch.setattr("scene_engine.preprocessing.video.subprocess.run", fake_then_check)
    with pytest.raises(RuntimeError):
        extract_video_frames(video, output_dir)
    assert calls["n"] == 1


def test_prepared_scene_applies_max_frames(tmp_path: Path):
    scene = tmp_path / "scene"
    scene.mkdir()
    frames = []
    for idx in range(10):
        name = f"r_{idx}.png"
        Image.new("RGB", (4, 4)).save(scene / name)
        frames.append({"file_path": name, "transform_matrix": np.eye(4).tolist()})
    (scene / "transforms.json").write_text(json.dumps({"camera_angle_x": 0.6911112, "frames": frames}))
    from scene_engine.preprocessing.dataset_adapter import load_nerf_synthetic_dataset

    manifest = load_nerf_synthetic_dataset(scene, tmp_path / "out", max_frames=3)

    assert manifest.image_count == 3
    assert len(manifest.images) == 3
    assert len(manifest.train_split) + len(manifest.eval_split) == 3
    assert len(set(manifest.train_split) | set(manifest.eval_split)) == 3


def test_manifest_not_ready_when_focal_invalid(tmp_path: Path):
    scene = tmp_path / "scene"
    scene.mkdir()
    Image.new("RGB", (4, 4)).save(scene / "a.png")
    (scene / "transforms_train.json").write_text(json.dumps({
        "camera_angle_x": 0.0,
        "frames": [{"file_path": "a.png", "transform_matrix": np.eye(4).tolist()}],
    }))
    from scene_engine.preprocessing.dataset_adapter import load_nerf_synthetic_dataset, validate_dataset_dir

    manifest = load_nerf_synthetic_dataset(scene, tmp_path / "out")
    assert manifest.ready is False
    assert manifest.metadata["focal_valid"] is False
    report = validate_dataset_dir(scene)
    assert report.valid is False


def test_prepare_cli_unexpected_errors_are_clean_and_failed_inputs_cleaned(tmp_path: Path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (4, 4)).save(source / "a.png")
    output_dir = tmp_path / "out"

    def denied(*args, **kwargs):
        raise PermissionError("permission denied")

    monkeypatch.setattr("scene_engine.cli.main._prepare_unposed_frames", denied)
    runner = CliRunner()
    result = runner.invoke(app, ["prepare", "--input", str(source), "--output", str(output_dir), "--json"])
    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "failed"
    assert "permission denied" in payload["error"]
    assert "Traceback" not in result.output


def test_prepare_unposed_failure_removes_copied_images_and_extracted_without_manifest(tmp_path: Path, monkeypatch):
    from scene_engine.cli.main import _prepare_unposed_frames

    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (4, 4)).save(source / "a.png")
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    images_dir = output_dir / "images"

    def fail_colmap(*args, **kwargs):
        assert list(images_dir.glob("*"))
        raise RuntimeError("no poses")

    monkeypatch.setattr("scene_engine.camera.colmap.run_colmap_sfm", fail_colmap)
    with pytest.raises(RuntimeError, match="no poses"):
        _prepare_unposed_frames(
            [source / "a.png"],
            output_dir,
            source_type="images",
            source_label="source",
            max_frames=None,
        )
    assert not (output_dir / "dataset_manifest.json").exists()
    assert not list(images_dir.glob("*")) if images_dir.exists() else True
    extracted = output_dir / "extracted"
    assert not list(extracted.rglob("*")) if extracted.exists() else True


def test_colmap_export_converts_opencv_w2c_to_opengl_c2w_and_populates_splits(tmp_path: Path):
    import struct

    from scene_engine.camera.colmap import export_colmap_transforms

    dataset_dir = tmp_path / "dataset"
    images_dir = dataset_dir / "images"
    images_dir.mkdir(parents=True)
    Image.new("RGB", (32, 32)).save(images_dir / "a.png")
    colmap_dir = tmp_path / "colmap"
    model_dir = colmap_dir / "sparse" / "0"
    model_dir.mkdir(parents=True)

    camera_records = [
        struct.pack("<I", 1)
        + struct.pack("<i", 4)
        + struct.pack("<QQ", 32, 32)
        + struct.pack("<8d", 32.0, 32.0, 16.0, 16.0, 0.0, 0.0, 0.0, 0.0)
    ]
    (model_dir / "cameras.bin").write_bytes(struct.pack("<Q", 1) + b"".join(camera_records))
    image_records = [
        struct.pack("<I", 1)
        + struct.pack("<4d", 1.0, 0.0, 0.0, 0.0)
        + struct.pack("<3d", 0.0, 0.0, 0.0)
        + struct.pack("<I", 1)
        + b"a.png\x00"
        + struct.pack("<Q", 0)
    ]
    (model_dir / "images.bin").write_bytes(struct.pack("<Q", 1) + b"".join(image_records))
    (model_dir / "points3D.bin").write_bytes(struct.pack("<Q", 0))

    output = export_colmap_transforms(colmap_dir, images_dir, dataset_dir)
    payload = json.loads(output.read_text())
    assert payload["frames"]
    pose = np.array(payload["frames"][0]["transform_matrix"])
    assert np.allclose(pose[:3, 1], [0.0, -1.0, 0.0])
    assert np.allclose(pose[:3, 2], [0.0, 0.0, -1.0])
    assert payload["frames"][0]["file_path"] == "images/a.png"

    from scene_engine.preprocessing.dataset_adapter import load_nerf_synthetic_dataset

    # Adjust the source file_path from the standalone export check into the real scene layout.
    payload["frames"][0]["file_path"] = "images/a.png"
    output.write_text(json.dumps(payload))
    manifest = load_nerf_synthetic_dataset(dataset_dir, tmp_path / "manifest")
    assert manifest.train_split or manifest.eval_split


def test_run_colmap_streams_output_to_log_file(tmp_path: Path):
    import sys
    from scene_engine.camera.colmap import _run_colmap

    log_path = tmp_path / "colmap.log"
    output = _run_colmap(
        [sys.executable, "-u", "-c", "print('progress 1'); print('progress 2')"],
        "test_stage",
        log_path,
    )
    assert "progress 1" in output
    assert "progress 2" in log_path.read_text(encoding="utf-8")


def test_run_colmap_failure_includes_streamed_tail():
    import sys
    from scene_engine.camera.colmap import _run_colmap

    with pytest.raises(RuntimeError, match="progress before fail"):
        _run_colmap(
            [sys.executable, "-u", "-c", "print('progress before fail'); raise SystemExit(3)"],
            "test_stage",
            None,
        )


def _flag_value(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def test_run_colmap_sfm_passes_video_quality_flags(tmp_path: Path, monkeypatch):
    from scene_engine.camera import colmap as colmap_module

    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (8, 8)).save(images / "a.png")
    commands: list[list[str]] = []

    def fake_run(command, stage, log_path=None):
        commands.append(list(command))
        if stage == "mapper":
            model = tmp_path / "out" / "sparse" / "0"
            model.mkdir(parents=True)
            (model / "images.txt").write_text(
                "1 1 0 0 0 0 0 0 a.png\n0.5 0.5 -1.0 1 1\n", encoding="utf-8"
            )
            (model / "points3D.txt").write_text("1 0 0 0 255 0 0 0.5\n", encoding="utf-8")
        return ""

    monkeypatch.setattr(colmap_module.shutil, "which", lambda name: "/usr/bin/colmap")
    monkeypatch.setattr(colmap_module, "_run_colmap", fake_run)
    monkeypatch.delenv("DISPLAY", raising=False)

    summary = colmap_module.run_colmap_sfm(images, tmp_path / "out")

    assert summary.registered_images == 1
    stages = {command[1]: command for command in commands}
    assert _flag_value(stages["feature_extractor"], "--SiftExtraction.max_num_features") == "16384"
    assert _flag_value(stages["feature_extractor"], "--SiftExtraction.peak_threshold") == "0.004"
    assert _flag_value(stages["feature_extractor"], "--SiftExtraction.use_gpu") == "0"
    assert _flag_value(stages["exhaustive_matcher"], "--SiftMatching.guided_matching") == "1"
    assert _flag_value(stages["exhaustive_matcher"], "--SiftMatching.use_gpu") == "0"
    assert _flag_value(stages["mapper"], "--Mapper.init_min_tri_angle") == "4"
    assert _flag_value(stages["mapper"], "--Mapper.ba_refine_principal_point") == "1"
    assert _flag_value(stages["mapper"], "--Mapper.abs_pose_min_num_inliers") == "15"


def test_model_dir_picks_largest_submodel(tmp_path: Path):
    from scene_engine.camera.colmap import _model_dir

    sparse = tmp_path / "sparse"
    for name, count in (("0", 2), ("1", 5)):
        model = sparse / name
        model.mkdir(parents=True)
        lines = []
        for index in range(count):
            lines.append(f"{index + 1} 1 0 0 0 0 0 0 image_{index}.jpg")
            lines.append("0.5 0.5 -1.0 1 1")
        (model / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert _model_dir(sparse).name == "1"
