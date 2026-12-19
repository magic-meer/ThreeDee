"""Tests for the Kaggle remote-execution driver, with a fake KaggleApi."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.app.db.session import init_db
from backend.app.main import app
from backend.app.services import kaggle_executor as kaggle
from backend.app.services.kaggle_executor import KaggleClient

KAGGLE_ENV = (
    "KAGGLE_USERNAME",
    "KAGGLE_KEY",
    "KAGGLE_EXECUTION_ENABLED",
    "KAGGLE_KERNEL_SLUG_PREFIX",
)


@pytest.fixture(autouse=True)
def clean_kaggle_env(monkeypatch):
    for name in KAGGLE_ENV:
        monkeypatch.delenv(name, raising=False)


class FakeKaggleApi:
    """Records calls and writes fake output files, like the real client would."""

    def __init__(self) -> None:
        self.dataset_versions: list[tuple[str, str]] = []
        self.dataset_creations: list[tuple[str, bool]] = []
        self.pushed: list[str] = []
        self.status_ref: str | None = None
        self.status_response = SimpleNamespace(status="queued", failure_message=None)
        self.output_ref: str | None = None
        self.output_path: str | None = None
        self.output_files = {
            "output/summary.json": '{"status": "completed"}',
            "output/splat.ply": "fake-ply",
            "output/logs/train.log": "step 1\n",
            ".venv-gpu/lib/python3.11/huge.bin": "must not be downloaded",
        }
        self.output_pattern: str | None = None
        self.version_error: Exception | None = None

    def dataset_create_version(self, folder: str, version_notes: str) -> SimpleNamespace:
        if self.version_error is not None:
            raise self.version_error
        self.dataset_versions.append((folder, version_notes))
        return SimpleNamespace(ref="fake/ref")

    def dataset_create_new(self, folder: str, public: bool = False) -> SimpleNamespace:
        self.dataset_creations.append((folder, public))
        return SimpleNamespace(ref="fake/ref")

    def kernels_push(self, folder: str) -> SimpleNamespace:
        self.pushed.append(folder)
        return SimpleNamespace(error=None, versionNumber=1)

    def kernels_status(self, kernel: str) -> SimpleNamespace:
        self.status_ref = kernel
        return self.status_response

    def kernels_output(
        self,
        kernel: str,
        path: str,
        file_pattern: str | None = None,
        force: bool = False,
        quiet: bool = True,
    ):
        import re

        self.output_ref = kernel
        self.output_path = path
        self.output_pattern = file_pattern
        downloaded = []
        for relative, content in self.output_files.items():
            if file_pattern and not re.search(file_pattern, relative):
                continue
            downloaded.append(relative)
            target = Path(path) / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        return downloaded, ""


def test_configured_absent(monkeypatch):
    monkeypatch.setenv("KAGGLE_EXECUTION_ENABLED", "true")
    assert kaggle.kaggle_configured() == (False, ["KAGGLE_USERNAME", "KAGGLE_API_TOKEN"])


def test_configured_partial(monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    assert kaggle.kaggle_configured() == (False, ["KAGGLE_API_TOKEN"])


def test_configured_true_with_access_token(monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_" + "0" * 32)
    assert kaggle.kaggle_configured() == (True, [])


def test_configured_true_with_legacy_key(monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_KEY", "secret")
    assert kaggle.kaggle_configured() == (True, [])


def test_execution_flag_and_prefix_defaults():
    assert kaggle.kaggle_execution_enabled() is False
    assert kaggle.kaggle_kernel_slug_prefix() == "threedee-remote"


def test_execution_flag_and_prefix_from_env(monkeypatch):
    monkeypatch.setenv("KAGGLE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("KAGGLE_KERNEL_SLUG_PREFIX", "custom-prefix")
    assert kaggle.kaggle_execution_enabled() is True
    assert kaggle.kaggle_kernel_slug_prefix() == "custom-prefix"


def test_ensure_dataset_builds_slug_and_calls_api(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    files_dir = tmp_path / "dataset"
    files_dir.mkdir()
    (files_dir / "images.zip").write_text("data")
    fake = FakeKaggleApi()

    ref = KaggleClient(api=fake).ensure_dataset("threedee-data", files_dir)

    assert ref == "alice/threedee-data"
    metadata = json.loads((files_dir / "dataset-metadata.json").read_text())
    assert metadata["id"] == "alice/threedee-data"
    assert fake.dataset_versions == [(str(files_dir), "threedee remote")]
    assert fake.dataset_creations == []


def test_ensure_dataset_creates_on_first_upload(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    files_dir = tmp_path / "dataset"
    files_dir.mkdir()
    fake = FakeKaggleApi()
    fake.version_error = RuntimeError("dataset not found")

    ref = KaggleClient(api=fake).ensure_dataset("threedee-data", files_dir)

    assert ref == "alice/threedee-data"
    assert fake.dataset_versions == []
    assert fake.dataset_creations == [(str(files_dir), False)]


def test_push_kernel_sets_gpu_and_internet(tmp_path):
    kernel_dir = tmp_path / "kernel"
    kernel_dir.mkdir()
    metadata = {
        "id": "alice/threedee-remote-run",
        "title": "threedee remote run",
        "code_file": "driver.py",
        "enable_gpu": False,
        "enable_internet": False,
    }
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps(metadata))
    (kernel_dir / "driver.py").write_text("print('run')")
    fake = FakeKaggleApi()

    ref = KaggleClient(api=fake).push_kernel(kernel_dir)

    assert ref == "alice/threedee-remote-run"
    assert fake.pushed == [str(kernel_dir)]
    pushed_metadata = json.loads((kernel_dir / "kernel-metadata.json").read_text())
    assert pushed_metadata["enable_gpu"] is True
    assert pushed_metadata["enable_internet"] is True
    assert pushed_metadata["code_file"] == "driver.py"


@pytest.mark.parametrize(
    ("raw_status", "expected"),
    [
        ("queued", "QUEUED"),
        ("running", "RUNNING"),
        ("complete", "COMPLETE"),
        ("error", "ERROR"),
        ("cancelRequested", "CANCELLED"),
    ],
)
def test_kernel_status_mapping(raw_status, expected):
    fake = FakeKaggleApi()
    fake.status_response = SimpleNamespace(status=raw_status, failure_message=None)

    result = KaggleClient(api=fake).get_kernel_status("alice/kernel")

    assert result == {"status": expected, "failure": None}
    assert fake.status_ref == "alice/kernel"


def test_kernel_status_error_includes_failure_message():
    fake = FakeKaggleApi()
    fake.status_response = SimpleNamespace(status="error", failure_message="CUDA out of memory")

    result = KaggleClient(api=fake).get_kernel_status("alice/kernel")

    assert result == {"status": "ERROR", "failure": "CUDA out of memory"}


def test_download_kernel_output_copies_only_result_files(tmp_path):
    fake = FakeKaggleApi()
    dest = tmp_path / "output"

    files = KaggleClient(api=fake).download_kernel_output("alice/kernel", dest)

    assert fake.output_ref == "alice/kernel"
    assert fake.output_path == str(dest)
    assert fake.output_pattern  # a filter is always applied
    assert files == sorted(
        str(dest / relative)
        for relative in ("output/logs/train.log", "output/splat.ply", "output/summary.json")
    )
    assert (dest / "output" / "summary.json").read_text() == '{"status": "completed"}'
    assert (dest / "output" / "splat.ply").read_text() == "fake-ply"
    # The kernel's working dir (venv etc.) is never pulled.
    assert not (dest / ".venv-gpu").exists()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'kaggle_test.db'}")
    init_db()
    test_client = TestClient(app)
    yield test_client
    test_client.close()


def test_endpoint_reports_missing_configuration(client):
    response = client.get("/api/v1/system/kaggle")

    assert response.status_code == 200
    assert response.json() == {
        "enabled": False,
        "configured": False,
        "missing": ["KAGGLE_USERNAME", "KAGGLE_API_TOKEN"],
        "kernel_slug_prefix": "threedee-remote",
    }


def test_endpoint_never_leaks_token(client, monkeypatch):
    token = "super-secret-kaggle-token"
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_KEY", token)
    monkeypatch.setenv("KAGGLE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("KAGGLE_KERNEL_SLUG_PREFIX", "my-prefix")

    response = client.get("/api/v1/system/kaggle")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "enabled": True,
        "configured": True,
        "missing": [],
        "kernel_slug_prefix": "my-prefix",
    }
    assert token not in response.text
