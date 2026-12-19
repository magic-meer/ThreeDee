"""Tests for validated, atomic dataset uploads."""

from __future__ import annotations

import asyncio
import io
import os

import pytest
from fastapi import HTTPException
from PIL import Image

from backend.app.api.routes.datasets import create_dataset, upload_files
from backend.app.db.models import Dataset, Project
from backend.app.db.session import get_session, init_db
from backend.app.services import upload_service
from backend.app.services.upload_service import (
    UploadError,
    UploadService,
    build_manifest,
    dataset_dir,
    sanitize_filename,
)

service = UploadService()


def _png_bytes(size: tuple[int, int] = (8, 6), color: tuple[int, int, int] = (200, 30, 30)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def _noise_png_bytes(size: tuple[int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3)).save(
        buffer, format="PNG"
    )
    return buffer.getvalue()


class FakeUpload:
    def __init__(self, filename: str, data: bytes, yield_between_chunks: bool = False):
        self.filename = filename
        self._data = data
        self._pos = 0
        self._yield = yield_between_chunks

    async def read(self, size: int = -1) -> bytes:
        if self._yield:
            await asyncio.sleep(0)
        if self._pos >= len(self._data):
            return b""
        end = len(self._data) if size < 0 else min(self._pos + size, len(self._data))
        chunk = self._data[self._pos : end]
        self._pos = end
        return chunk


@pytest.fixture
def storage(tmp_path, monkeypatch):
    root = tmp_path / "datasets"
    root.mkdir()
    monkeypatch.setenv("DATASETS_ROOT", str(root))
    monkeypatch.setenv("MAX_UPLOAD_MB", "5")
    monkeypatch.setenv("MAX_IMAGES_PER_DATASET", "10")
    monkeypatch.delenv("MAX_BATCH_MB", raising=False)
    return root


@pytest.fixture
def db(tmp_path):
    init_db(f"sqlite:///{tmp_path / 'test.db'}")
    yield


def _seed_dataset(dataset_id: str = "ds-1") -> None:
    session = get_session()
    try:
        session.add(Project(id="proj-1", name="Project"))
        session.add(
            Dataset(
                id=dataset_id,
                project_id="proj-1",
                name="Dataset",
                source_type="images",
                status="created",
                image_count=0,
            )
        )
        session.commit()
    finally:
        session.close()


def _stored_files(storage):
    directory = storage / "ds"
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.iterdir() if not path.name.startswith("."))


def test_sanitize_filename_strips_traversal():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("..\\..\\evil.png") == "evil.png"
    assert sanitize_filename("/abs/path/pic.png") == "pic.png"
    with pytest.raises(UploadError):
        sanitize_filename("..")
    with pytest.raises(UploadError):
        sanitize_filename("bad\x00name.png")
    with pytest.raises(UploadError):
        sanitize_filename(None)


def test_dataset_dir_rejects_escape(storage):
    assert dataset_dir("ds-1") == storage.resolve() / "ds-1"
    for bad in ("../escape", "a/b", "..", ".hidden", "x" * 200):
        with pytest.raises(UploadError):
            dataset_dir(bad)


def test_magic_spoof_rejected(storage):
    jpeg = io.BytesIO()
    Image.new("RGB", (8, 6)).save(jpeg, format="JPEG")
    with pytest.raises(UploadError, match="does not match"):
        asyncio.run(
            service.store_images("ds", [FakeUpload("fake.png", jpeg.getvalue())])
        )
    assert _stored_files(storage) == []


def test_truncated_image_rejected(storage):
    truncated = _png_bytes((64, 64))[:120]
    with pytest.raises(UploadError, match="corrupted"):
        asyncio.run(service.store_images("ds", [FakeUpload("cut.png", truncated)]))
    assert _stored_files(storage) == []


def test_decompression_bomb_rejected(storage, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)
    with pytest.raises(UploadError) as excinfo:
        asyncio.run(service.store_images("ds", [FakeUpload("bomb.png", _png_bytes())]))
    assert excinfo.value.status_code == 413
    assert _stored_files(storage) == []


def test_per_file_size_limit(storage, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    payload = b"\x89PNG\r\n\x1a\n" + b"\0" * (1024 * 1024)
    with pytest.raises(UploadError) as excinfo:
        asyncio.run(service.store_images("ds", [FakeUpload("big.png", payload)]))
    assert excinfo.value.status_code == 413
    assert _stored_files(storage) == []


def test_dataset_image_count_limit(storage, monkeypatch):
    monkeypatch.setenv("MAX_IMAGES_PER_DATASET", "1")
    files = [FakeUpload("a.png", _png_bytes()), FakeUpload("b.png", _png_bytes())]
    with pytest.raises(UploadError, match="image limit"):
        asyncio.run(service.store_images("ds", files))


def test_batch_limit_rolls_back(storage, monkeypatch):
    monkeypatch.setenv("MAX_BATCH_MB", "1")
    first = _noise_png_bytes((500, 400))
    second = _noise_png_bytes((500, 400))
    assert len(first) < 1024 * 1024
    assert len(first) + len(second) > 1024 * 1024
    with pytest.raises(UploadError) as excinfo:
        asyncio.run(
            service.store_images(
                "ds", [FakeUpload("a.png", first), FakeUpload("b.png", second)]
            )
        )
    assert excinfo.value.status_code == 413
    assert _stored_files(storage) == []


def test_batch_rolls_back_on_invalid_second_file(storage):
    good = _png_bytes()
    truncated = _png_bytes((64, 64))[:120]
    with pytest.raises(UploadError):
        asyncio.run(
            service.store_images(
                "ds", [FakeUpload("good.png", good), FakeUpload("bad.png", truncated)]
            )
        )
    assert _stored_files(storage) == []


def test_low_disk_space_rejected(storage, monkeypatch):
    class Usage:
        free = 0

    monkeypatch.setattr(upload_service.shutil, "disk_usage", lambda _path: Usage())
    with pytest.raises(UploadError) as excinfo:
        asyncio.run(service.store_images("ds", [FakeUpload("a.png", _png_bytes())]))
    assert excinfo.value.status_code == 507


def test_concurrent_same_name_uploads_keep_both(storage):
    first = _png_bytes(color=(255, 0, 0))
    second = _png_bytes(color=(0, 0, 255))

    async def run():
        return await asyncio.gather(
            service.store_images(
                "ds", [FakeUpload("same.png", first, yield_between_chunks=True)]
            ),
            service.store_images(
                "ds", [FakeUpload("same.png", second, yield_between_chunks=True)]
            ),
        )

    results = asyncio.run(run())
    files = _stored_files(storage)
    assert [path.name for path in files] == ["same.png", "same_1.png"]
    assert sorted(path.stat().st_size for path in files) == sorted(
        [len(first), len(second)]
    )
    assert all(item["files"][0]["width"] == 8 for item in results)


def test_symlinked_target_is_rejected(storage):
    directory = storage / "ds"
    directory.mkdir()
    outside = storage / "outside.txt"
    outside.write_text("do not touch")
    (directory / "same.png").symlink_to(outside)

    with pytest.raises(UploadError, match="symlink"):
        asyncio.run(service.store_images("ds", [FakeUpload("same.png", _png_bytes())]))
    assert (directory / "same.png").is_symlink()
    assert outside.read_text() == "do not touch"


def test_manifest_derived_from_disk_skips_symlinks(storage):
    directory = storage / "ds"
    directory.mkdir()
    (directory / "b.png").write_bytes(_png_bytes())
    (directory / "a.jpg").write_bytes(_png_bytes())
    (directory / "notes.txt").write_text("not an image")
    target = directory / "target.png"
    target.write_bytes(_png_bytes())
    (directory / "link.png").symlink_to(target)

    manifest = build_manifest("ds", str(directory), "images", "uploaded")
    names = [image["filename"] for image in manifest["images"]]
    assert names == ["a.jpg", "b.png", "target.png"]
    assert manifest["image_count"] == 3
    assert manifest["total_bytes"] == sum(
        (directory / name).stat().st_size for name in names
    )


def test_create_dataset_validates_client_id(storage, db):
    session = get_session()
    try:
        session.add(Project(id="proj-1", name="Project"))
        session.commit()
    finally:
        session.close()

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(create_dataset("proj-1", {"id": "../escape"}))
    assert excinfo.value.status_code == 400

    created = asyncio.run(create_dataset("proj-1", {"id": "client-ds-1"}))
    assert created["id"] == "client-ds-1"


def test_upload_recounts_image_count_from_disk(storage, db, monkeypatch):
    _seed_dataset()
    directory = storage / "ds-1"
    directory.mkdir()
    (directory / "one.png").write_bytes(_png_bytes())
    (directory / "two.png").write_bytes(_png_bytes())

    async def stale_store_images(self, dataset_id, files):
        return {
            "dataset_id": dataset_id,
            "storage_path": str(directory),
            "uploaded": 1,
            "image_count": 1,  # stale: a concurrent upload already wrote two.png
            "files": [],
            "width": None,
            "height": None,
        }

    monkeypatch.setattr(UploadService, "store_images", stale_store_images)
    asyncio.run(upload_files("ds-1", files=[FakeUpload("two.png", _png_bytes())]))

    session = get_session()
    try:
        assert session.get(Dataset, "ds-1").image_count == 2
    finally:
        session.close()


def _mp4_bytes() -> bytes:
    return b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2avc1mp41" + b"\x00" * 64


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("clip.mp4", b"\x00\x00\x00\x18ftypisom" + b"\x00" * 32),
        ("clip.mov", b"\x00\x00\x00\x14ftypqt  " + b"\x00" * 32),
        ("clip.mkv", b"\x1aE\xdf\xa3" + b"\x00" * 32),
        ("clip.webm", b"\x1aE\xdf\xa3" + b"\x00" * 32),
        ("clip.avi", b"RIFF\x00\x00\x00\x00AVI " + b"\x00" * 32),
    ],
)
def test_video_containers_accepted(storage, name, payload):
    result = asyncio.run(service.store_files("ds", [FakeUpload(name, payload)]))
    assert result["kind"] == "video"
    assert result["image_count"] == 0
    assert [item["filename"] for item in result["files"]] == [name]
    stored = _stored_files(storage)
    assert [path.name for path in stored] == [name]
    assert stored[0].read_bytes() == payload


def test_video_magic_spoof_rejected(storage):
    with pytest.raises(UploadError, match="does not match"):
        asyncio.run(service.store_files("ds", [FakeUpload("clip.mp4", b"just text")]))
    assert _stored_files(storage) == []


def test_mixed_images_and_video_rejected(storage):
    with pytest.raises(UploadError) as excinfo:
        asyncio.run(
            service.store_files(
                "ds", [FakeUpload("a.png", _png_bytes()), FakeUpload("clip.mp4", _mp4_bytes())]
            )
        )
    assert excinfo.value.status_code == 409
    assert _stored_files(storage) == []


def test_one_video_per_dataset(storage):
    asyncio.run(service.store_files("ds", [FakeUpload("one.mp4", _mp4_bytes())]))
    with pytest.raises(UploadError) as excinfo:
        asyncio.run(service.store_files("ds", [FakeUpload("two.mp4", _mp4_bytes())]))
    assert excinfo.value.status_code == 409
    with pytest.raises(UploadError) as excinfo:
        asyncio.run(service.store_images("ds", [FakeUpload("a.png", _png_bytes())]))
    assert excinfo.value.status_code == 409


def test_video_upload_updates_dataset(storage, db):
    _seed_dataset()
    result = asyncio.run(
        upload_files("ds-1", files=[FakeUpload("clip.mp4", _mp4_bytes())])
    )
    assert result["source_type"] == "video"
    assert result["image_count"] == 0
    session = get_session()
    try:
        dataset = session.get(Dataset, "ds-1")
        assert dataset.source_type == "video"
        assert dataset.image_count == 0
        assert dataset.status == "uploaded"
        assert dataset.storage_path == str(storage / "ds-1")
    finally:
        session.close()


def test_mixed_upload_rejected_by_api(storage, db):
    _seed_dataset()
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(
            upload_files(
                "ds-1",
                files=[FakeUpload("a.png", _png_bytes()), FakeUpload("clip.mp4", _mp4_bytes())],
            )
        )
    assert excinfo.value.status_code == 409


def test_manifest_includes_video(storage):
    directory = storage / "ds"
    directory.mkdir()
    (directory / "clip.mp4").write_bytes(_mp4_bytes())
    manifest = build_manifest("ds", str(directory), "video", "uploaded")
    assert manifest["image_count"] == 0
    assert manifest["video_count"] == 1
    assert manifest["videos"] == [
        {"filename": "clip.mp4", "size_bytes": len(_mp4_bytes())}
    ]
    assert manifest["total_bytes"] == len(_mp4_bytes())


def test_concurrent_uploads_keep_image_count_consistent(storage, db):
    _seed_dataset()
    first = _png_bytes(color=(255, 0, 0))
    second = _png_bytes(color=(0, 0, 255))

    async def run():
        return await asyncio.gather(
            upload_files(
                "ds-1", files=[FakeUpload("same.png", first, yield_between_chunks=True)]
            ),
            upload_files(
                "ds-1", files=[FakeUpload("same.png", second, yield_between_chunks=True)]
            ),
        )

    asyncio.run(run())

    session = get_session()
    try:
        assert session.get(Dataset, "ds-1").image_count == 2
    finally:
        session.close()
    manifest = build_manifest("ds-1", str(storage / "ds-1"), "images", "uploaded")
    assert manifest["image_count"] == 2
    stored = [p for p in (storage / "ds-1").iterdir() if not p.name.startswith(".")]
    assert len(stored) == 2
