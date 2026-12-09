# Phase 1: Foundation & Independent Reconstruction Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the monorepo foundation, pinned Python 3.11 reconstruction environment, hardware/dependency checks, versioned JSON contracts and `scene-engine` CLI, deterministic mock engine, custom PyTorch Tiny NeRF, preprocessing/COLMAP pipeline, Nerfacto/Splatfacto adapters with strict GPU guards, and evaluation/experiment manifests — keeping the viewer and web application out of Phase 1.

**Architecture:** Establish `engine/` as an independently executable Python 3.11 package (`engine/.python-version` = `3.11.16`, `engine/pyproject.toml` with `requires-python = ">=3.11,<3.12"`), strictly isolated from the application/worker environment (`pyproject.toml`) and zero imports from `backend`, `worker`, `apps`, FastAPI, SQLite, or React. All subprocess calls (FFmpeg, COLMAP, Nerfstudio) use `shell=False` argument lists. Hardware detection distinguishes `local_gpu`, `external_engine`, and `cpu_development`; full-scale Nerfacto/Splatfacto runs refuse local CPU fallback and mark GPU validation as `PENDING_GPU_VALIDATION` when no CUDA GPU is present locally.

**Tech Stack:** Python 3.11 (`3.11.16` via `uv`, isolated from host Python 3.14), PyTorch, Pydantic v2, Typer, OpenCV, Pillow, scikit-image, psutil, pytest, FFmpeg, COLMAP, Nerfstudio (`nerfacto`, `splatfacto` + `gsplat`).

**Spec:** `docs/3d_scene_reconstruction_project_spec.md`

## Global Constraints

- **Python version isolation:** Pin `engine/` to Python `3.11` (`>=3.11,<3.12`, `3.11.16` in `engine/.python-version`); never assume host Python `3.14` works with PyTorch/Nerfstudio; keep root application/worker `pyproject.toml` independent.
- **Engine isolation:** `engine/` must never import `backend`, `worker`, `apps`, `fastapi`, `sqlalchemy`, or `sqlite3` (except stdlib if unused — forbid `sqlite3` too inside `engine/`).
- **No viewer or web app in Phase 1:** Do not create React/Vite/FastAPI/SQLite application code in Phase 1.
- **Subprocess safety:** Never use `shell=True`; pass explicit argument arrays to `subprocess.run` / `subprocess.Popen`.
- **No silent CPU fallback:** `nerfacto` and `splatfacto` must refuse `cpu_development` with an explicit actionable error; actual full-scale training requires `local_gpu` or `external_engine`.
- **No fake integrations or mock-as-real results:** Never report `mock` outputs as real Nerfacto/Splatfacto reconstructions. When no CUDA GPU is available locally, record GPU validation status explicitly as `PENDING_GPU_VALIDATION`.
- **No fabricated progress or metrics:** Missing or unmeasured values (metrics, GPU memory, indeterminate progress) must remain `None` / `"indeterminate"`, never coerced to `0`.
- **No hardcoded machine paths:** Never commit absolute home paths, GPU names, or CUDA versions in example configs or source code.
- **Untrusted inputs & storage boundaries:** Validate file magic bytes/headers (not MIME/extension alone), reject path traversal and unsafe archive members, and keep all runtime outputs under a configured root.
- **Atomic manifest writes:** Write JSON manifests/snapshots to a temporary file in the target directory and atomically rename (`os.replace`).
- **No auto-download of large datasets:** Never download Mip-NeRF 360, Tanks and Temples, or NeRF Synthetic automatically without explicit user action.

## Review Focus

- **Host Python 3.14 leakage:** Running `python3` directly instead of `uv run --project engine` could hit host Python 3.14; `engine/.python-version` (`3.11.16`), `requires-python`, and `check_environment.py` must enforce/detect the isolated 3.11 environment (`Task 1`).
- **Silent CPU fallback on full baselines:** Invoking `nerfacto` or `splatfacto` on a CPU-only machine (such as this NixOS AMD iGPU host) must fail fast with an actionable `external_engine` / GPU error, never silently run CPU training (`Task 1`, `Task 6`).
- **Spoofed media & zip-slip archives:** Uploading a `.jpg` containing non-image bytes or a `.zip` with `../` or symlink entries must be rejected before extraction (`Task 5`).
- **Coordinate convention mismatch (COLMAP/OpenCV vs Nerfstudio/OpenGL) & partial COLMAP:** Camera-to-world axis transforms must be explicit and unit-tested, and COLMAP runs exiting `0` with too few registered images or zero 3D points must fail validation (`Task 4`, `Task 5`).
- **Interrupted writes & zero-coerced metrics:** Interrupted manifest writes must not corrupt existing files, and unmeasured metrics (e.g., LPIPS when unavailable, GPU VRAM on CPU) must serialize as `null`, never `0.0` (`Task 2`, `Task 7`).

---

### Task 1: Environment, Python 3.11 Pin, Hardware Detection & Dependency Checks

**Files:**
- Create: `.gitignore`
- Create: `.env.example`
- Create: `README.md`
- Create: `AGENTS.md`
- Create: `docs/decisions.md`
- Create: `docs/environment.md`
- Create: `pyproject.toml`
- Create: `engine/.python-version`
- Create: `engine/pyproject.toml`
- Create: `engine/README.md`
- Create: `engine/src/scene_engine/__init__.py`
- Create: `engine/src/scene_engine/hardware.py`
- Create: `scripts/check_environment.py`
- Create: `datasets/README.md`, `datasets/.gitkeep`, `storage/.gitkeep`, `experiments/configs/.gitkeep`, `experiments/manifests/.gitkeep`, `experiments/results/.gitkeep`
- Test: `engine/tests/test_environment_and_isolation.py`

**Interfaces:**
- Consumes: `docs/3d_scene_reconstruction_project_spec.md`
- Produces:
  - Isolated `engine/` Python 3.11 environment (`3.11.16` pinned in `engine/.python-version`) and separate root `pyproject.toml`
  - `ToolStatus(available: bool, path: str | None = None, version: str | None = None)`
  - `GpuInfo(name: str, memory_total: str | None = None, driver_version: str | None = None)`
  - `DoctorReport(os: str, arch: str, python_version: str, cpu_cores: int, ram_bytes: int, disk_free_bytes: int, gpus: list[GpuInfo], torch_cuda: dict[str, Any], tools: dict[str, ToolStatus], recommended_profile: Literal["local_gpu", "cpu_development"], gpu_validation_status: Literal["ready", "PENDING_GPU_VALIDATION"])`
  - `inspect_environment() -> DoctorReport`

- [ ] **Step 1: Write failing tests for isolation, Python <3.12 pin, and hardware CPU-vs-GPU detection**

Create `engine/tests/test_environment_and_isolation.py`:
```python
import ast
import sys
from pathlib import Path
from scene_engine import hardware


def test_engine_python_version_is_pinned_below_3_12():
    assert (3, 11) <= sys.version_info[:2] < (3, 12)


def test_engine_does_not_import_app_layers():
    engine_src = Path(__file__).resolve().parents[1] / "src" / "scene_engine"
    forbidden = {"backend", "worker", "apps", "fastapi", "sqlalchemy", "sqlite3"}
    for py_file in engine_src.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = {node.module.split(".")[0]}
            else:
                names = set()
            assert not (names & forbidden), f"{py_file} imports forbidden module(s): {names & forbidden}"


def test_hardware_reports_cpu_development_and_pending_gpu_when_no_nvidia(monkeypatch):
    monkeypatch.setattr(hardware, "detect_nvidia_gpus", lambda: [])
    monkeypatch.setattr(hardware, "detect_torch_cuda", lambda: {"installed": False, "cuda_available": False, "version": None})
    monkeypatch.setattr(hardware, "which_tool", lambda name: None)

    report = hardware.inspect_environment()
    assert report.recommended_profile == "cpu_development"
    assert report.gpu_validation_status == "PENDING_GPU_VALIDATION"
    assert report.tools["ffmpeg"].available is False
    assert report.tools["colmap"].available is False
```

- [ ] **Step 2: Run test to verify it fails before package setup**

Run: `uv run --project engine pytest engine/tests/test_environment_and_isolation.py -v`
Expected: FAIL (missing `engine/pyproject.toml` / `scene_engine`).

- [ ] **Step 3: Initialize Git, skeleton, pinned Python 3.11 `engine/`, independent root `pyproject.toml`, `hardware.py`, and `scripts/check_environment.py`**

1. Run `git init` in workspace root (if not already initialized).
2. Create `.gitignore`, `.env.example`, `README.md`, `AGENTS.md`, `docs/decisions.md` (Decisions 001–003: isolated Python `3.11.16` for `engine/`, separate API/worker `pyproject.toml`, `cpu_development` + `external_engine` GPU guard), and `docs/environment.md` (recording host NixOS, Python 3.14 host vs pinned `3.11.16` engine, AMD Barcelo iGPU / no CUDA GPU).
3. Create root `pyproject.toml` for the future application/worker environment (`fastapi`, `uvicorn`, `sqlalchemy`, `alembic`, `pydantic-settings`, `websockets` — not coupled to `engine/`).
4. Create `engine/.python-version` containing `3.11.16` and `engine/pyproject.toml` with `name = "scene-engine"`, `requires-python = ">=3.11,<3.12"`, core deps (`pydantic>=2.7`, `typer>=0.12`, `numpy>=1.26`, `pillow>=10.0`, `opencv-python-headless>=4.9`, `psutil>=5.9`, `scikit-image>=0.24`), dev deps (`pytest>=8.0`), optional extras (`torch`, `nerfstudio`, `lpips`), and script `scene-engine = "scene_engine.cli.main:app"`.
5. Implement `engine/src/scene_engine/hardware.py` probing OS, arch, Python version, CPU cores, RAM, disk space, NVIDIA GPUs (`nvidia-smi` via `shell=False`), PyTorch/CUDA, `ffmpeg`, `colmap`, and Nerfstudio (`ns-train`, `ns-process-data`, `ns-eval`, `ns-export`), setting `recommended_profile = "local_gpu"` and `gpu_validation_status = "ready"` only when both NVIDIA GPU and CUDA-enabled PyTorch exist, otherwise `cpu_development` and `PENDING_GPU_VALIDATION`.
6. Create `scripts/check_environment.py` (stdlib-only) to inspect host vs engine Python and external tools (`uv`, `ffmpeg`, `colmap`, `nvidia-smi`).
7. Sync engine env: `uv sync --project engine --extra dev`.

- [ ] **Step 4: Run acceptance test**

Run:
```bash
uv run --project engine pytest engine/tests/test_environment_and_isolation.py -v
python3 scripts/check_environment.py
```
Expected: All 3 tests PASS on Python 3.11.16; `check_environment.py` reports host tools and CPU-only status clearly.

- [ ] **Step 5: Commit**

```bash
git add .gitignore .env.example README.md AGENTS.md docs/decisions.md docs/environment.md pyproject.toml engine/ scripts/ datasets/ storage/ experiments/
git commit -m "chore: initialize skeleton, pin Python 3.11 engine env, and add hardware detection"
```

---

### Task 2: Engine Contracts, Atomic JSON IO, Shared Schemas & `scene-engine` CLI

**Files:**
- Create: `engine/src/scene_engine/contracts/__init__.py`
- Create: `engine/src/scene_engine/contracts/io.py`
- Create: `engine/src/scene_engine/contracts/job.py`
- Create: `engine/src/scene_engine/contracts/dataset.py`
- Create: `engine/src/scene_engine/contracts/result.py`
- Create: `engine/src/scene_engine/cli/__init__.py`
- Create: `engine/src/scene_engine/cli/main.py`
- Create: `shared/schemas/README.md`
- Test: `engine/tests/test_contracts_and_cli.py`

**Interfaces:**
- Consumes: `DoctorReport`, `inspect_environment` from `scene_engine.hardware`
- Produces:
  - `atomic_write_json(path: Path, payload: BaseModel | dict[str, Any]) -> None`
  - `MethodName = Literal["nerfacto", "splatfacto", "tiny_nerf", "mock"]`
  - `DevicePolicy = Literal["local_gpu", "external_engine", "cpu_development"]`
  - `ResultStatus = Literal["completed", "failed", "cancelled", "PENDING_GPU_VALIDATION"]`
  - `JobSpec`, `DatasetManifest`, `ImageEntry`, `FrameSelectionStats`, `ColmapSummary`, `ValidationReport`
  - `ResultManifest`, `Artifact`, `MetricRecord`, `FailureInfo`, `HardwareInfo`, `TrainingSummary`, `EvaluationReport`
  - `export_json_schemas(output_dir: Path) -> list[Path]`
  - Typer CLI `app`: `doctor [--json]`, `validate-dataset`, `prepare`, `run`, `evaluate`, `inspect`.

- [ ] **Step 1: Write failing tests for contracts, atomic writes, null-preserving metrics, and `scene-engine doctor --json`**

Create `engine/tests/test_contracts_and_cli.py`:
```python
import json
from pathlib import Path
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner
from scene_engine.cli.main import app
from scene_engine.contracts.io import atomic_write_json
from scene_engine.contracts.job import JobSpec
from scene_engine.contracts.result import ResultManifest, MetricRecord, FailureInfo


def test_job_spec_round_trip_and_traversal_rejection():
    job = JobSpec(
        job_id="job-1", project_id="proj-1", dataset_id="ds-1",
        method="tiny_nerf", dataset_path="storage/datasets/ds-1",
        output_dir="storage/runs/job-1", device_policy="cpu_development",
    )
    loaded = JobSpec.model_validate_json(job.model_dump_json())
    assert loaded.schema_version == "1.0"

    with pytest.raises(ValidationError):
        JobSpec(
            job_id="job-1", project_id="proj-1", dataset_id="ds-1",
            method="tiny_nerf", dataset_path="../escape",
            output_dir="storage/runs/job-1", device_policy="cpu_development",
        )


def test_result_manifest_preserves_none_metrics_and_is_mock_flag():
    res = ResultManifest(
        job_id="job-1",
        method="nerfacto",
        status="failed",
        is_mock=False,
        metrics={"psnr": MetricRecord(name="psnr", value=None, unit="dB", split="eval")},
        failure=FailureInfo(code="NO_GPU", message="CUDA GPU unavailable"),
    )
    data = json.loads(res.model_dump_json())
    assert data["metrics"]["psnr"]["value"] is None
    assert data["is_mock"] is False


def test_atomic_write_json_leaves_no_temp_files(tmp_path: Path):
    target = tmp_path / "manifest.json"
    atomic_write_json(target, {"status": "ok", "count": 1})
    atomic_write_json(target, {"status": "ok", "count": 2})
    assert json.loads(target.read_text(encoding="utf-8")) == {"status": "ok", "count": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]


def test_cli_doctor_outputs_valid_json():
    runner = CliRunner()
    result = runner.invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["recommended_profile"] in {"local_gpu", "cpu_development"}
    assert "gpu_validation_status" in payload
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --project engine pytest engine/tests/test_contracts_and_cli.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `contracts/*.py`, `cli/main.py`, and export `shared/schemas/*.json`**

Implement:
- `contracts/io.py`: `atomic_write_json` using `tempfile.NamedTemporaryFile(dir=path.parent, delete=False)` + `os.fsync` + `os.replace`.
- `contracts/job.py`, `dataset.py`, `result.py`: Pydantic v2 schemas (`is_mock: bool = False` on `ResultManifest` so mock runs can never be mislabeled as real reconstructions), path-traversal validators, `export_json_schemas`.
- `cli/main.py`: Typer app with `doctor [--json]`, plus typed subcommands `validate-dataset`, `prepare`, `run`, `evaluate`, `inspect`.
- Export `job.schema.json`, `dataset_manifest.schema.json`, `result_manifest.schema.json` into `shared/schemas/`.

- [ ] **Step 4: Run acceptance tests and CLI smoke check**

Run:
```bash
uv run --project engine pytest engine/tests/test_contracts_and_cli.py -v
uv run --project engine scene-engine doctor --json
```
Expected: All 4 tests PASS; `scene-engine doctor --json` exits 0 with valid JSON.

- [ ] **Step 5: Commit**

```bash
git add engine/src/scene_engine/contracts/ engine/src/scene_engine/cli/ shared/schemas/ engine/tests/test_contracts_and_cli.py
git commit -m "feat(engine): add versioned JSON contracts, atomic IO, and scene-engine CLI"
```

---

### Task 3: Method Adapter Interface & Deterministic Mock Engine

**Files:**
- Create: `engine/src/scene_engine/methods/__init__.py`
- Create: `engine/src/scene_engine/methods/base.py`
- Create: `engine/src/scene_engine/methods/mock.py`
- Modify: `engine/src/scene_engine/cli/main.py`
- Test: `engine/tests/test_mock_engine.py`

**Interfaces:**
- Consumes: `JobSpec`, `ResultManifest`, `Artifact`, `EvaluationReport`, `ValidationReport`, `atomic_write_json`, `inspect_environment`
- Produces:
  - `ProgressEvent(stage: str, message: str, step: int | None, total_steps: int | None, indeterminate: bool, timestamp: datetime)`
  - `MethodCallbacks` protocol (`on_progress(event: ProgressEvent)`, `on_log(line: str)`)
  - `ReconstructionMethod` protocol (`name`, `validate(job, env)`, `train(job, callbacks)`, `evaluate(job, result)`, `export(job, result, output_dir)`)
  - `MockMethod` (always sets `is_mock=True` and clearly tags artifacts/warnings as synthetic mock outputs for CI only)
  - `register_method(name: str, cls: type[ReconstructionMethod])`, `get_method(name: str) -> ReconstructionMethod`, `run_job(job: JobSpec, callbacks: MethodCallbacks | None = None) -> ResultManifest`
  - CLI `scene-engine run --method mock ...` and `scene-engine inspect --run ...`

- [ ] **Step 1: Write failing acceptance tests for `MockMethod` lifecycle and `scene-engine run` / `inspect` CLI**

Create `engine/tests/test_mock_engine.py`:
```python
import json
from pathlib import Path
from typer.testing import CliRunner
from scene_engine.cli.main import app
from scene_engine.contracts.job import JobSpec
from scene_engine.methods.base import get_method, run_job


def test_mock_method_writes_is_mock_manifest_and_artifacts(tmp_path: Path):
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "dataset_manifest.json").write_text(json.dumps({
        "schema_version": "1.0", "dataset_id": "d1", "source_type": "images",
        "coordinate_convention": "opengl", "camera_model": "OPENCV",
        "total_input_frames": 2, "retained_frames": 2, "rejected_frames": 0,
        "images": [], "train_split": ["a.png"], "eval_split": ["b.png"],
    }))
    out = tmp_path / "run_mock"
    job = JobSpec(
        job_id="j-mock", project_id="p1", dataset_id="d1",
        method="mock", dataset_path=str(ds), output_dir=str(out),
        device_policy="cpu_development",
    )
    result = run_job(job)
    assert result.status == "completed"
    assert result.is_mock is True
    assert (out / "result_manifest.json").exists()
    assert len(result.artifacts) >= 1


def test_cli_run_mock_and_inspect(tmp_path: Path):
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "dataset_manifest.json").write_text('{"schema_version":"1.0","dataset_id":"d1","source_type":"images","coordinate_convention":"opengl","camera_model":"OPENCV","total_input_frames":2,"retained_frames":2,"rejected_frames":0,"images":[],"train_split":["a.png"],"eval_split":["b.png"]}')
    out = tmp_path / "run_cli"
    runner = CliRunner()
    res = runner.invoke(app, ["run", "--method", "mock", "--data", str(ds), "--output", str(out)])
    assert res.exit_code == 0
    insp = runner.invoke(app, ["inspect", "--run", str(out), "--json"])
    assert insp.exit_code == 0
    data = json.loads(insp.stdout)
    assert data["is_mock"] is True
    assert data["status"] == "completed"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --project engine pytest engine/tests/test_mock_engine.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `methods/base.py`, `methods/mock.py`, and wire `run` and `inspect` in `cli/main.py`**

Implement:
- `methods/base.py`: `ProgressEvent`, `MethodCallbacks`, `ReconstructionMethod`, registry (`register_method`, `get_method`), `run_job(job)` (runs `validate` -> `train` -> `evaluate` -> `export`, writing `job.json` and `result_manifest.json` atomically even on failure).
- `methods/mock.py`: deterministic mock runner writing synthetic PNG render + `result_manifest.json` with `is_mock=True` and explicit warning `"Synthetic mock engine output; not a real reconstruction."`.
- Wire `scene-engine run --method ... --data ... --output ...` and `scene-engine inspect --run ... [--json]` in `cli/main.py`.

- [ ] **Step 4: Run acceptance tests**

Run: `uv run --project engine pytest engine/tests/test_mock_engine.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add engine/src/scene_engine/methods/ engine/src/scene_engine/cli/main.py engine/tests/test_mock_engine.py
git commit -m "feat(engine): implement method contract and deterministic mock engine"
```

---

### Task 4: Custom Tiny NeRF in PyTorch & Synthetic Acceptance Test

**Files:**
- Create: `engine/src/scene_engine/methods/tiny_nerf/__init__.py`
- Create: `engine/src/scene_engine/methods/tiny_nerf/positional_encoding.py`
- Create: `engine/src/scene_engine/methods/tiny_nerf/rays.py`
- Create: `engine/src/scene_engine/methods/tiny_nerf/sampling.py`
- Create: `engine/src/scene_engine/methods/tiny_nerf/model.py`
- Create: `engine/src/scene_engine/methods/tiny_nerf/volume_rendering.py`
- Create: `engine/src/scene_engine/methods/tiny_nerf/train.py`
- Create: `engine/src/scene_engine/methods/tiny_nerf/render.py`
- Create: `engine/src/scene_engine/methods/tiny_nerf_adapter.py`
- Modify: `engine/src/scene_engine/methods/base.py`
- Test: `engine/tests/test_tiny_nerf.py`

**Interfaces:**
- Consumes: `ReconstructionMethod`, `JobSpec`, `ResultManifest`, `atomic_write_json`
- Produces:
  - `PositionalEncoder(num_freqs: int, include_input: bool = True, enabled: bool = True)`
  - `get_rays(height: int, width: int, focal: float, c2w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`
  - `sample_stratified(rays_o: torch.Tensor, rays_d: torch.Tensor, near: float, far: float, num_samples: int, perturb: bool = True) -> tuple[torch.Tensor, torch.Tensor]`
  - `TinyNeRFMLP(pos_dim: int, dir_dim: int | None = None, hidden_dim: int = 128, num_layers: int = 4)`
  - `volume_render(raw_rgb: torch.Tensor, raw_sigma: torch.Tensor, z_vals: torch.Tensor, rays_d: torch.Tensor, white_bkgd: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]`
  - `train_tiny_nerf(...) -> TinyNeRFRunOutput` (saves `checkpoint.pt`, `loss_history.json`, `eval_*.png`, finite PSNR)
  - `TinyNeRFMethod` registered under `"tiny_nerf"` (with CLI alias `"tiny-nerf"`)

- [ ] **Step 1: Write failing unit and synthetic acceptance tests for Tiny NeRF**

Create `engine/tests/test_tiny_nerf.py`:
```python
from pathlib import Path
import pytest
torch = pytest.importorskip("torch")

from scene_engine.methods.tiny_nerf.positional_encoding import PositionalEncoder
from scene_engine.methods.tiny_nerf.rays import get_rays
from scene_engine.methods.tiny_nerf.sampling import sample_stratified
from scene_engine.methods.tiny_nerf.volume_rendering import volume_render
from scene_engine.methods.tiny_nerf.train import train_tiny_nerf


def test_positional_encoder_shapes_and_disabled_mode():
    x = torch.zeros((5, 3))
    enc = PositionalEncoder(num_freqs=6, include_input=True, enabled=True)
    assert enc(x).shape == (5, 3 + 3 * 2 * 6)
    disabled = PositionalEncoder(num_freqs=6, include_input=True, enabled=False)
    assert disabled.output_dim == 3
    assert torch.equal(disabled(x), x)


def test_get_rays_center_pixel_points_along_negative_z_in_opengl():
    c2w = torch.eye(4)
    rays_o, rays_d = get_rays(height=3, width=3, focal=10.0, c2w=c2w)
    assert rays_o.shape == (3, 3, 3)
    assert torch.allclose(rays_o, torch.zeros_like(rays_o))
    assert torch.allclose(rays_d[1, 1], torch.tensor([0.0, 0.0, -1.0]), atol=1e-5)


def test_stratified_sampling_bounds():
    rays_o = torch.zeros((4, 3))
    rays_d = torch.tensor([[0.0, 0.0, -1.0]] * 4)
    pts, z_vals = sample_stratified(rays_o, rays_d, near=2.0, far=6.0, num_samples=16, perturb=False)
    assert pts.shape == (4, 16, 3)
    assert (z_vals >= 2.0).all() and (z_vals <= 6.0).all()


def test_volume_render_opaque_constant_color():
    raw_rgb = torch.ones((2, 8, 3)) * torch.tensor([0.8, 0.2, 0.4])
    raw_sigma = torch.ones((2, 8)) * 100.0
    z_vals = torch.linspace(2.0, 6.0, 8).unsqueeze(0).expand(2, 8)
    rays_d = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    rgb_map, _, weights = volume_render(raw_rgb, raw_sigma, z_vals, rays_d, white_bkgd=True)
    assert torch.allclose(rgb_map[0], torch.tensor([0.8, 0.2, 0.4]), atol=1e-3)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2), atol=1e-3)


def test_tiny_nerf_synthetic_run_produces_checkpoint_loss_render_and_finite_psnr(tmp_path: Path):
    images = torch.full((2, 8, 8, 3), 0.5)
    poses = torch.eye(4).unsqueeze(0).expand(2, 4, 4).clone()
    out_dir = tmp_path / "tiny_run"
    result = train_tiny_nerf(
        train_images=images[:1], train_poses=poses[:1],
        eval_images=images[1:], eval_poses=poses[1:],
        focal=10.0, output_dir=out_dir,
        num_iters=3, num_samples=4, batch_rays=16,
    )
    assert (out_dir / "checkpoint.pt").exists()
    assert (out_dir / "loss_history.json").exists()
    assert (out_dir / "renders" / "eval_000.png").exists()
    assert len(result.loss_history) == 3
    assert result.eval_psnr == result.eval_psnr  # finite
```

- [ ] **Step 2: Install PyTorch CPU wheel in `engine/.venv` and run tests to verify they fail**

Run:
```bash
uv sync --project engine --extra dev --extra torch
uv run --project engine pytest engine/tests/test_tiny_nerf.py -v
```
Expected: FAIL with `ModuleNotFoundError` (PyTorch installed, `tiny_nerf` not yet implemented).

- [ ] **Step 3: Implement `tiny_nerf/` modules and `TinyNeRFMethod` adapter**

Implement `positional_encoding.py`, `rays.py`, `sampling.py`, `model.py`, `volume_rendering.py`, `train.py`, `render.py`, and `tiny_nerf_adapter.py` (supporting `transforms_train.json`/`transforms_test.json` and `transforms.json`), registering `tiny_nerf` in `methods/base.py` (`is_mock=False`).

- [ ] **Step 4: Run acceptance tests (unit + synthetic CLI run)**

Run: `uv run --project engine pytest engine/tests/test_tiny_nerf.py -v`
Expected: All 5 tests PASS (including checkpoint, loss history, held-out render, and finite PSNR).

- [ ] **Step 5: Commit**

```bash
git add engine/src/scene_engine/methods/tiny_nerf/ engine/src/scene_engine/methods/tiny_nerf_adapter.py engine/src/scene_engine/methods/base.py engine/tests/test_tiny_nerf.py
git commit -m "feat(engine): implement custom PyTorch Tiny NeRF and synthetic acceptance test"
```

---

### Task 5: Preprocessing, Untrusted Input Validation & COLMAP Pipeline

**Files:**
- Create: `engine/src/scene_engine/preprocessing/__init__.py`
- Create: `engine/src/scene_engine/preprocessing/image_validation.py`
- Create: `engine/src/scene_engine/preprocessing/video.py`
- Create: `engine/src/scene_engine/preprocessing/frame_selection.py`
- Create: `engine/src/scene_engine/preprocessing/dataset_adapter.py`
- Create: `engine/src/scene_engine/camera/__init__.py`
- Create: `engine/src/scene_engine/camera/colmap.py`
- Create: `engine/src/scene_engine/camera/validation.py`
- Modify: `engine/src/scene_engine/cli/main.py`
- Test: `engine/tests/test_preprocessing_and_colmap.py`

**Interfaces:**
- Consumes: `DatasetManifest`, `ValidationReport`, `FrameSelectionStats`, `ColmapSummary`, `atomic_write_json`
- Produces:
  - `safe_extract_archive(archive_path: Path, dest_dir: Path, max_files: int = 2000, max_total_bytes: int = 2_000_000_000) -> list[Path]`
  - `validate_image_file(path: Path) -> tuple[int, int]`
  - `validate_dataset_dir(dataset_dir: Path) -> ValidationReport`
  - `extract_video_frames(video_path: Path, output_dir: Path, max_dimension: int | None = None) -> list[Path]`
  - `select_frames(image_paths: list[Path], output_dir: Path, max_frames: int | None = None, blur_threshold: float = 0.0, dedup_threshold: float = 0.0) -> tuple[list[Path], FrameSelectionStats]`
  - `deterministic_subset(frames: list[str], count: int) -> list[str]`
  - `opencv_to_opengl_c2w(c2w: np.ndarray) -> np.ndarray`, `opengl_to_opencv_c2w(c2w: np.ndarray) -> np.ndarray`
  - `load_nerf_synthetic_dataset(scene_dir: Path, output_dir: Path) -> DatasetManifest`
  - `validate_colmap_registration(total_images: int, registered_images: int, sparse_points_count: int, min_registered_ratio: float = 0.5) -> ColmapSummary`
  - `run_colmap_sfm(images_dir: Path, output_dir: Path, min_registered_ratio: float = 0.5) -> ColmapSummary`

- [ ] **Step 1: Write failing acceptance tests for spoofed files, zip-slip, subsets, coordinate conversion, COLMAP partial registration, and `validate-dataset` CLI**

Create `engine/tests/test_preprocessing_and_colmap.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --project engine pytest engine/tests/test_preprocessing_and_colmap.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement preprocessing & camera modules and wire `validate-dataset` and `prepare` CLI commands**

Implement `image_validation.py`, `video.py` (`shell=False`), `frame_selection.py`, `dataset_adapter.py`, `camera/colmap.py` (`shell=False`), and `camera/validation.py`, and wire `validate-dataset` and `prepare` in `cli/main.py`.

- [ ] **Step 4: Run acceptance tests**

Run: `uv run --project engine pytest engine/tests/test_preprocessing_and_colmap.py -v`
Expected: PASS (6 passed).

- [ ] **Step 5: Commit**

```bash
git add engine/src/scene_engine/preprocessing/ engine/src/scene_engine/camera/ engine/src/scene_engine/cli/main.py engine/tests/test_preprocessing_and_colmap.py
git commit -m "feat(engine): add input validation, frame selection, coordinate adapters, and COLMAP validation"
```

---

### Task 6: Nerfacto / Splatfacto Adapters, GPU Guard & External GPU Validation Harness

**Files:**
- Create: `engine/src/scene_engine/methods/nerfacto.py`
- Create: `engine/src/scene_engine/methods/splatfacto.py`
- Create: `engine/src/scene_engine/runtime/__init__.py`
- Create: `engine/src/scene_engine/runtime/external.py`
- Create: `scripts/validate_gpu_baselines.py`
- Modify: `engine/src/scene_engine/methods/base.py`
- Test: `engine/tests/test_nerfacto_splatfacto_adapters.py`

**Interfaces:**
- Consumes: `ReconstructionMethod`, `JobSpec`, `ResultManifest`, `DoctorReport`, `atomic_write_json`
- Produces:
  - `NerfactoMethod` (`name = "nerfacto"`)
  - `SplatfactoMethod` (`name = "splatfacto"`)
  - `ExternalEngineConfig` & `run_external_job(job: JobSpec, config: ExternalEngineConfig) -> ResultManifest`
  - `scripts/validate_gpu_baselines.py`: executes real paired `nerfacto` + `splatfacto` smoke validation when a local CUDA GPU or configured `external_engine` exists, or writes/prints explicit `PENDING_GPU_VALIDATION` report when running on a CPU-only host.

- [ ] **Step 1: Write failing acceptance tests for strict GPU guard, argument-array commands, failure manifest persistence, and `PENDING_GPU_VALIDATION` reporting**

Create `engine/tests/test_nerfacto_splatfacto_adapters.py`:
```python
import json
from pathlib import Path
from scene_engine.contracts.job import JobSpec
from scene_engine.hardware import DoctorReport, ToolStatus
from scene_engine.methods.base import run_job
from scene_engine.methods.nerfacto import NerfactoMethod
from scene_engine.methods.splatfacto import SplatfactoMethod


def _cpu_report() -> DoctorReport:
    return DoctorReport(
        os="Linux", arch="x86_64", python_version="3.11.16",
        cpu_cores=8, ram_bytes=16 * 1024**3, disk_free_bytes=50 * 1024**3,
        gpus=[], torch_cuda={"installed": True, "cuda_available": False, "version": "2.4"},
        tools={"ns-train": ToolStatus(available=False), "ns-eval": ToolStatus(available=False), "ns-export": ToolStatus(available=False)},
        recommended_profile="cpu_development",
        gpu_validation_status="PENDING_GPU_VALIDATION",
    )


def test_nerfacto_and_splatfacto_refuse_cpu_host_and_write_pending_gpu_manifest(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("scene_engine.methods.base.inspect_environment", _cpu_report)
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "dataset_manifest.json").write_text('{"schema_version":"1.0","dataset_id":"d1","source_type":"images","coordinate_convention":"opengl","camera_model":"OPENCV","total_input_frames":2,"retained_frames":2,"rejected_frames":0,"images":[],"train_split":["a.png"],"eval_split":["b.png"]}')
    for method in ("nerfacto", "splatfacto"):
        out = tmp_path / f"run_{method}"
        job = JobSpec(
            job_id=f"j-{method}", project_id="p1", dataset_id="d1",
            method=method, dataset_path=str(ds), output_dir=str(out),
            device_policy="cpu_development",
        )
        res = run_job(job)
        assert res.status == "PENDING_GPU_VALIDATION"
        assert res.is_mock is False
        assert (out / "result_manifest.json").exists()


def test_nerfacto_and_splatfacto_build_arg_lists_without_shell(tmp_path: Path):
    for cls, name in [(NerfactoMethod, "nerfacto"), (SplatfactoMethod, "splatfacto")]:
        job = JobSpec(
            job_id="j1", project_id="p1", dataset_id="d1", method=name,
            dataset_path=str(tmp_path / "ds"), output_dir=str(tmp_path / "out"),
            device_policy="local_gpu",
        )
        cmd = cls().build_train_command(job)
        assert isinstance(cmd, list)
        assert cmd[0] == "ns-train"
        assert name in cmd
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --project engine pytest engine/tests/test_nerfacto_splatfacto_adapters.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `nerfacto.py`, `splatfacto.py`, `runtime/external.py`, and `scripts/validate_gpu_baselines.py`**

Implement:
- `nerfacto.py` and `splatfacto.py` with strict GPU guard (`validate` fails on `cpu_development` with explicit `PENDING_GPU_VALIDATION` status when no CUDA GPU exists and `external_engine` is unconfigured), `build_train_command` argument lists (`shell=False`), progress parsing (indeterminate when percentage is absent), `ns-eval`/`ns-export gaussian-splat` PLY registration, and guaranteed `result_manifest.json` creation on failure.
- `runtime/external.py` (`shell=False` SSH/Docker runner configurable via env vars).
- `scripts/validate_gpu_baselines.py` to run real GPU validation when a GPU/external target is available, or emit a clear `PENDING_GPU_VALIDATION` status report on CPU-only hosts.

- [ ] **Step 4: Run acceptance tests & GPU-validation check script**

Run:
```bash
uv run --project engine pytest engine/tests/test_nerfacto_splatfacto_adapters.py -v
uv run --project engine python scripts/validate_gpu_baselines.py
```
Expected: Tests PASS; `validate_gpu_baselines.py` explicitly reports `PENDING_GPU_VALIDATION` (never faking a Nerfacto/Splatfacto result).

- [ ] **Step 5: Commit**

```bash
git add engine/src/scene_engine/methods/nerfacto.py engine/src/scene_engine/methods/splatfacto.py engine/src/scene_engine/methods/base.py engine/src/scene_engine/runtime/ scripts/validate_gpu_baselines.py engine/tests/test_nerfacto_splatfacto_adapters.py
git commit -m "feat(engine): add Nerfacto/Splatfacto adapters, GPU guard, and external runner"
```

---

### Task 7: Evaluation Metrics, Performance Measurement & Experiment Manifests

**Files:**
- Create: `engine/src/scene_engine/evaluation/__init__.py`
- Create: `engine/src/scene_engine/evaluation/image_metrics.py`
- Create: `engine/src/scene_engine/evaluation/performance.py`
- Create: `engine/src/scene_engine/evaluation/report.py`
- Modify: `engine/src/scene_engine/cli/main.py`
- Test: `engine/tests/test_evaluation.py`

**Interfaces:**
- Consumes: `EvaluationReport`, `MetricRecord`, `ResultManifest`, `atomic_write_json`
- Produces:
  - `compute_psnr(pred: np.ndarray, target: np.ndarray) -> float`
  - `compute_ssim(pred: np.ndarray, target: np.ndarray) -> float`
  - `compute_lpips(pred_path: Path, target_path: Path, net: str = "alex") -> float | None` (never returns `0.0` when unavailable)
  - `evaluate_image_pairs(pairs: list[tuple[Path, Path]]) -> EvaluationReport`
  - `ProcessMonitor` (tracks wall-clock duration, peak RSS RAM, peak GPU memory `None` when no CUDA, artifact disk sizes)
  - `summarize_experiment_manifests(manifests: list[ResultManifest], json_out: Path, csv_out: Path) -> None`
  - CLI `scene-engine evaluate --run <run_dir> [--json]`

- [ ] **Step 1: Write failing acceptance tests for PSNR/SSIM, shape mismatch rejection, null LPIPS preservation, and experiment summary CSV/JSON**

Create `engine/tests/test_evaluation.py`:
```python
import json
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from scene_engine.contracts.result import MetricRecord, ResultManifest
from scene_engine.evaluation.image_metrics import compute_psnr, compute_ssim, evaluate_image_pairs
from scene_engine.evaluation.report import summarize_experiment_manifests


def test_psnr_ssim_and_unmeasured_lpips_stays_none(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("scene_engine.evaluation.image_metrics.compute_lpips", lambda *a, **kw: None)
    arr = np.full((32, 32, 3), 128, dtype=np.uint8)
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.png"
    Image.fromarray(arr).save(p1)
    Image.fromarray(arr).save(p2)
    assert compute_ssim(arr / 255.0, arr / 255.0) == pytest.approx(1.0, abs=1e-5)

    noisy = arr.copy()
    noisy[0, 0, 0] = 200
    assert 20.0 < compute_psnr(noisy / 255.0, arr / 255.0) < 60.0

    report = evaluate_image_pairs([(p1, p2)])
    assert report.metrics["ssim"].value == pytest.approx(1.0, abs=1e-5)
    assert report.metrics["lpips"].value is None


def test_evaluate_rejects_resolution_mismatch(tmp_path: Path):
    p1, p2 = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (32, 32)).save(p1)
    Image.new("RGB", (64, 64)).save(p2)
    with pytest.raises(ValueError, match="Resolution mismatch"):
        evaluate_image_pairs([(p1, p2)])


def test_summarize_experiment_manifests_keeps_null_and_is_mock_column(tmp_path: Path):
    m = ResultManifest(
        job_id="j1", method="tiny_nerf", status="completed", is_mock=False,
        metrics={"psnr": MetricRecord(name="psnr", value=22.5, unit="dB", split="eval")},
    )
    j_out = tmp_path / "summary.json"
    c_out = tmp_path / "summary.csv"
    summarize_experiment_manifests([m], j_out, c_out)
    rows = json.loads(j_out.read_text())
    assert rows[0]["is_mock"] is False
    assert rows[0]["ssim"] is None
    assert "is_mock" in c_out.read_text()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run --project engine pytest engine/tests/test_evaluation.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `image_metrics.py`, `performance.py`, `report.py`, and wire `scene-engine evaluate`**

Implement `image_metrics.py`, `performance.py`, `report.py`, and wire `evaluate` in `cli/main.py`.

- [ ] **Step 4: Run full Phase 1 acceptance test suite**

Run: `uv run --project engine pytest engine/tests/ -v`
Expected: Every test in `engine/tests/` passes on Python 3.11.16 with zero skipped/relaxed assertions.

- [ ] **Step 5: Commit**

```bash
git add engine/src/scene_engine/evaluation/ engine/src/scene_engine/cli/main.py engine/tests/test_evaluation.py
git commit -m "feat(engine): add image metrics, performance telemetry, and experiment summaries"
```
