"""Tests for the Kaggle remote-execution driver, with a fake KaggleApi."""

from __future__ import annotations

import json
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.app.api.routes import kaggle as kaggle_route
from backend.app.db.session import init_db
from backend.app.main import app
from backend.app.services import kaggle_executor as kaggle
from backend.app.services.kaggle_executor import KaggleClient

KAGGLE_ENV = (
    "KAGGLE_USERNAME",
    "KAGGLE_API_TOKEN",
    "KAGGLE_KEY",
    "KAGGLE_EXECUTION_ENABLED",
    "KAGGLE_KERNEL_SLUG_PREFIX",
    "KAGGLE_API_TIMEOUT_SECONDS",
    "KAGGLE_TRANSFER_TIMEOUT_SECONDS",
    "KAGGLE_DOWNLOAD_ALL_ARTIFACTS",
)


@pytest.fixture(autouse=True)
def clean_kaggle_env(monkeypatch):
    for name in KAGGLE_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(kaggle_route, "_status_cache", None)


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
        self.quota_calls = 0
        self.quota_error: Exception | None = None
        # Simulates a hung Kaggle SDK call: sleeps this long inside every call.
        self.delay = 0.0
        self.quota_response = SimpleNamespace(
            quota_refresh_time=None,
            gpu_quota=SimpleNamespace(
                time_used=timedelta(hours=1),
                total_time_allowed=timedelta(hours=30),
            ),
            tpu_quota=None,
        )

    def quota_view(self) -> SimpleNamespace:
        self.quota_calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.quota_error is not None:
            raise self.quota_error
        return self.quota_response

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
        if self.delay:
            time.sleep(self.delay)
        return self.status_response

    def kernels_output(
        self,
        kernel: str,
        path: str,
        file_pattern: str | None = None,
        force: bool = False,
        quiet: bool = True,
        page_size: int = 20,
    ):
        import re

        self.output_ref = kernel
        self.output_path = path
        self.output_pattern = file_pattern
        self.output_force = force
        self.output_page_size = page_size
        if self.delay:
            time.sleep(self.delay)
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


def test_metadata_pattern_matches_small_files_but_not_the_ply():
    import re

    metadata = re.compile(kaggle.KERNEL_OUTPUT_METADATA_PATTERN)
    full = re.compile(kaggle.KERNEL_OUTPUT_PATTERN)

    for name in (
        "result_manifest.json",
        "summary.json",
        "eval_metrics.json",
        "logs/train.log",
        "threedee-remote-run.log",
    ):
        assert metadata.search(name)
    assert metadata.search("splat.ply") is None
    assert full.search("splat.ply")


def test_kernel_output_pattern_is_metadata_by_default():
    assert kaggle.kaggle_download_all_artifacts() is False
    assert kaggle.kernel_output_pattern() == kaggle.KERNEL_OUTPUT_METADATA_PATTERN


def test_kernel_output_pattern_env_restores_full_download(monkeypatch):
    monkeypatch.setenv("KAGGLE_DOWNLOAD_ALL_ARTIFACTS", "true")
    assert kaggle.kaggle_download_all_artifacts() is True
    assert kaggle.kernel_output_pattern() == kaggle.KERNEL_OUTPUT_PATTERN


def test_verify_credentials_ok():
    fake = FakeKaggleApi()

    assert KaggleClient(api=fake).verify_credentials() == (True, None)
    assert fake.quota_calls == 1


def test_verify_credentials_reports_sdk_error():
    fake = FakeKaggleApi()
    fake.quota_error = RuntimeError("connection reset")

    verified, error = KaggleClient(api=fake).verify_credentials()

    assert verified is False
    assert error is not None and "connection reset" in error


def test_get_gpu_quota_parses_seconds():
    fake = FakeKaggleApi()

    assert KaggleClient(api=fake).get_gpu_quota() == {
        "used_seconds": 3600,
        "allowed_seconds": 108000,
        "remaining_seconds": 104400,
    }


def test_get_gpu_quota_without_gpu_is_null():
    fake = FakeKaggleApi()
    fake.quota_response = SimpleNamespace(gpu_quota=None)

    assert KaggleClient(api=fake).get_gpu_quota() == {
        "used_seconds": None,
        "allowed_seconds": None,
        "remaining_seconds": None,
    }


def test_get_gpu_quota_partial_fields_stay_null():
    fake = FakeKaggleApi()
    fake.quota_response = SimpleNamespace(
        gpu_quota=SimpleNamespace(time_used=timedelta(hours=2), total_time_allowed=None)
    )

    assert KaggleClient(api=fake).get_gpu_quota() == {
        "used_seconds": 7200,
        "allowed_seconds": None,
        "remaining_seconds": None,
    }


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
    assert fake.output_force is True  # a fresh download never trusts stale files
    assert files == sorted(
        str(dest / relative)
        for relative in ("output/logs/train.log", "output/splat.ply", "output/summary.json")
    )
    assert (dest / "output" / "summary.json").read_text() == '{"status": "completed"}'
    assert (dest / "output" / "splat.ply").read_text() == "fake-ply"
    # The kernel's working dir (venv etc.) is never pulled.
    assert not (dest / ".venv-gpu").exists()


def test_download_kernel_output_force_false_resumes(tmp_path):
    fake = FakeKaggleApi()
    dest = tmp_path / "output"

    KaggleClient(api=fake).download_kernel_output("alice/kernel", dest, force=False)

    # A retry keeps the files that already arrived completely.
    assert fake.output_force is False


def test_timeout_defaults():
    assert kaggle.kaggle_api_timeout() == 120.0
    assert kaggle.kaggle_transfer_timeout() == 1800.0


def test_timeout_env_overrides(monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TIMEOUT_SECONDS", "5")
    monkeypatch.setenv("KAGGLE_TRANSFER_TIMEOUT_SECONDS", "60")

    assert kaggle.kaggle_api_timeout() == 5.0
    assert kaggle.kaggle_transfer_timeout() == 60.0


def test_invalid_timeout_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TIMEOUT_SECONDS", "soon")
    monkeypatch.setenv("KAGGLE_TRANSFER_TIMEOUT_SECONDS", "0")

    assert kaggle.kaggle_api_timeout() == 120.0
    assert kaggle.kaggle_transfer_timeout() == 1800.0


def test_fast_call_returns_normally_under_timeout(monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TIMEOUT_SECONDS", "5")
    fake = FakeKaggleApi()

    assert KaggleClient(api=fake).get_kernel_status("alice/kernel") == {
        "status": "QUEUED",
        "failure": None,
    }


def test_status_call_that_hangs_raises_timeout(monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TIMEOUT_SECONDS", "0.02")
    fake = FakeKaggleApi()
    fake.delay = 0.5

    with pytest.raises(kaggle.KaggleTimeoutError):
        KaggleClient(api=fake).get_kernel_status("alice/kernel")


def test_download_uses_transfer_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_TRANSFER_TIMEOUT_SECONDS", "0.02")
    fake = FakeKaggleApi()
    fake.delay = 0.5

    with pytest.raises(kaggle.KaggleTimeoutError):
        KaggleClient(api=fake).download_kernel_output("alice/kernel", tmp_path / "output")


def test_transfer_ignores_the_quick_call_timeout(tmp_path, monkeypatch):
    # Uploads and downloads are long: the quick-call bound must not cut them off.
    monkeypatch.setenv("KAGGLE_API_TIMEOUT_SECONDS", "0.01")
    fake = FakeKaggleApi()
    fake.delay = 0.05

    files = KaggleClient(api=fake).download_kernel_output("alice/kernel", tmp_path / "output")

    assert files  # the 1800s transfer default applied, not the 0.01s API bound


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'kaggle_test.db'}")
    init_db()
    test_client = TestClient(app)
    yield test_client
    test_client.close()


def use_fake_kaggle(monkeypatch, fake: FakeKaggleApi) -> None:
    monkeypatch.setattr(kaggle_route, "KaggleClient", lambda: KaggleClient(api=fake))


def configure_kaggle(monkeypatch) -> None:
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_" + "0" * 32)
    monkeypatch.setenv("KAGGLE_EXECUTION_ENABLED", "true")


def test_endpoint_reports_missing_configuration(client, monkeypatch):
    fake = FakeKaggleApi()
    use_fake_kaggle(monkeypatch, fake)

    response = client.get("/api/v1/system/kaggle")

    assert response.status_code == 200
    assert response.json() == {
        "enabled": False,
        "configured": False,
        "missing": ["KAGGLE_USERNAME", "KAGGLE_API_TOKEN"],
        "kernel_slug_prefix": "threedee-remote",
        "verified": False,
        "verification_error": None,
        "gpu_quota": None,
        "can_dispatch": False,
        "min_gpu_seconds": 3600,
    }
    # Unconfigured: Kaggle is never called.
    assert fake.quota_calls == 0


def test_endpoint_never_leaks_token(client, monkeypatch):
    token = "super-secret-kaggle-token"
    monkeypatch.setenv("KAGGLE_USERNAME", "alice")
    monkeypatch.setenv("KAGGLE_KEY", token)
    monkeypatch.setenv("KAGGLE_EXECUTION_ENABLED", "true")
    monkeypatch.setenv("KAGGLE_KERNEL_SLUG_PREFIX", "my-prefix")
    fake = FakeKaggleApi()
    fake.quota_error = RuntimeError(f"401 Unauthorized for {token}")
    use_fake_kaggle(monkeypatch, fake)

    response = client.get("/api/v1/system/kaggle")

    assert response.status_code == 200
    body = response.json()
    assert body["enabled"] is True
    assert body["configured"] is True
    assert body["missing"] == []
    assert body["kernel_slug_prefix"] == "my-prefix"
    assert body["verified"] is False
    assert body["verification_error"]
    assert body["gpu_quota"] is None
    assert body["can_dispatch"] is False
    assert token not in response.text


def test_endpoint_can_dispatch_with_enough_gpu_quota(client, monkeypatch):
    configure_kaggle(monkeypatch)
    use_fake_kaggle(monkeypatch, FakeKaggleApi())

    body = client.get("/api/v1/system/kaggle").json()

    assert body["verified"] is True
    assert body["verification_error"] is None
    assert body["gpu_quota"] == {
        "used_seconds": 3600,
        "allowed_seconds": 108000,
        "remaining_seconds": 104400,
    }
    assert body["can_dispatch"] is True


@pytest.mark.parametrize(
    ("used", "expected_can_dispatch"),
    [
        (timedelta(hours=30) - timedelta(seconds=3600), True),
        (timedelta(hours=30) - timedelta(seconds=3599), False),
        (timedelta(hours=30), False),
    ],
)
def test_endpoint_dispatch_gate_at_quota_boundary(client, monkeypatch, used, expected_can_dispatch):
    configure_kaggle(monkeypatch)
    fake = FakeKaggleApi()
    fake.quota_response = SimpleNamespace(
        gpu_quota=SimpleNamespace(time_used=used, total_time_allowed=timedelta(hours=30))
    )
    use_fake_kaggle(monkeypatch, fake)

    body = client.get("/api/v1/system/kaggle").json()

    assert body["verified"] is True
    assert body["can_dispatch"] is expected_can_dispatch


def test_endpoint_requires_enabled_flag_for_dispatch(client, monkeypatch):
    configure_kaggle(monkeypatch)
    monkeypatch.setenv("KAGGLE_EXECUTION_ENABLED", "false")
    use_fake_kaggle(monkeypatch, FakeKaggleApi())

    body = client.get("/api/v1/system/kaggle").json()

    assert body["verified"] is True
    assert body["can_dispatch"] is False


def test_endpoint_caches_verification_and_quota(client, monkeypatch):
    configure_kaggle(monkeypatch)
    fake = FakeKaggleApi()
    use_fake_kaggle(monkeypatch, fake)

    first = client.get("/api/v1/system/kaggle").json()
    second = client.get("/api/v1/system/kaggle").json()

    assert first == second
    assert fake.quota_calls == 1


def test_endpoint_does_not_cache_failures(client, monkeypatch):
    configure_kaggle(monkeypatch)
    fake = FakeKaggleApi()
    fake.quota_error = RuntimeError("temporary outage")
    use_fake_kaggle(monkeypatch, fake)

    assert client.get("/api/v1/system/kaggle").json()["verified"] is False

    fake.quota_error = None
    assert client.get("/api/v1/system/kaggle").json()["verified"] is True
    assert fake.quota_calls == 2


def test_endpoint_returns_timeout_error_instead_of_hanging(client, monkeypatch):
    configure_kaggle(monkeypatch)
    monkeypatch.setenv("KAGGLE_API_TIMEOUT_SECONDS", "0.02")
    fake = FakeKaggleApi()
    fake.delay = 0.5
    use_fake_kaggle(monkeypatch, fake)

    body = client.get("/api/v1/system/kaggle").json()

    # Bounded, honest failure: verified=false with a short error, never a hang.
    assert body["verified"] is False
    assert body["gpu_quota"] is None
    assert body["can_dispatch"] is False
    assert "timeout" in (body["verification_error"] or "").lower()
