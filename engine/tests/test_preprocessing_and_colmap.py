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
