"""Dry-run tests for kaggle/remote/driver.py input discovery and bundle extraction."""

from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path
from types import ModuleType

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
