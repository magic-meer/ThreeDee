# Phase 1.5 GPU Validation — Independent Review Report

**Project:** ANNaDL 3D scene reconstruction
**Target:** `engine/` + `kaggle/`
**Review date:** 2026-12-11
**Scope (read-only):** `engine/src/scene_engine/contracts/{job,result,io,dataset}.py`, `engine/src/scene_engine/methods/{base,nerfacto,splatfacto}.py`, `engine/src/scene_engine/evaluation/gpu_monitor.py`, `engine/src/scene_engine/hardware.py`, `engine/src/scene_engine/cli/main.py`, `engine/src/scene_engine/camera/colmap.py`, `kaggle/setup_gpu_env.py`, `kaggle/requirements-gpu.txt`, `kaggle/probe_gpu.py`, `docs/decisions.md` (Decision 004), `docs/environment.md`.

No production code was modified. This is a correctness/Kaggle-readiness review only.

---

## (a) Report path

`/home/meher/projects/ANNaDL Semester Project/docs/plans/phase1_5_review_report.md`

## (b) Overall assessment

**READY** — with zero blocking bugs.

The implementation is internally consistent with its contracts, honors Decision 003 (no silent CPU fallback; `cpu_development` / `PENDING_GPU_VALIDATION` explicit), honors Decision 004 (physical GPU indices distinguished from process-visible `CUDA_VISIBLE_DEVICES`), maintains strict layer isolation, and never fabricates metrics or uses shell=True. Nothing in the reviewed code would prevent the Kaggle T4 x2 experiments from running once the `kaggle/` GPU environment is provisioned.

Number of concerns/bugs found: **0 bugs, 4 non-blocking concerns** (listed below; none require a code change to run experiments).

---

## Per-file findings

| File | Verdict | Summary |
|------|---------|---------|
| `engine/src/scene_engine/contracts/job.py` | PASS | Versioned `JobSpec` with `device_policy` Literal, path-traversal validation on `dataset_path`/`output_dir`. No layer violations. |
| `engine/src/scene_engine/contracts/result.py` | PASS | `ArtifactKind` includes `gaussian_ply`; `MetricRecord.value` is `float \| None` (`allow_inf_nan=False`, default None); `TrainingSummary.duration_seconds` / `peak_gpu_memory_bytes` present; `HardwareInfo.from_doctor_report` maps `recommended_profile`/`gpu_validation_status`. |
| `engine/src/scene_engine/contracts/io.py` | PASS | `validate_safe_path` (null bytes, `..`, absolute rejection); `atomic_write_json` (sibling tmp + fsync + `os.replace`). |
| `engine/src/scene_engine/contracts/dataset.py` | PASS | `DatasetManifest`/`ColmapSummary`/`ValidationReport` with path guards; `coordinate_convention="opengl_nerfstudio"`. |
| `engine/src/scene_engine/methods/base.py` | PASS | `run_job` atomically writes job + result manifests; `get_method` lazy-loads nerfacto/splatfacto/tiny_nerf; `PENDING_GPU_VALIDATION` propagated from validation errors; no silent CPU path. |
| `engine/src/scene_engine/methods/nerfacto.py` | PASS | `has_local_cuda_gpu` requires nvidia-smi GPUs + `torch.cuda` + profile `local_gpu` + status `ready`; refuses CPU fallback (returns `PENDING_GPU_VALIDATION`); `_cuda_device_env` sets `CUDA_VISIBLE_DEVICES=str(physical_index)`; `_run_process` uses `shell=False`; metrics only from finite measured values; unmeasured `psnr` recorded as `value=None, measured=False`. |
| `engine/src/scene_engine/methods/splatfacto.py` | PASS | Subclass of `NerfactoMethod`; `requires_export_tool=True`; `export()` produces `gaussian_ply` via `ns-export gaussian-splat` (falls back to existing `.ply`), raises if no PLY produced. |
| `engine/src/scene_engine/evaluation/gpu_monitor.py` | PASS | `GpuMemorySampler` background `nvidia-smi` sampler (`shell=False`), per-physical-GPU peak bytes; `parse_nvidia_smi_memory` maps `index` (physical) -> bytes; unavailable measurements return `{}`, never fabricated. |
| `engine/src/scene_engine/hardware.py` | PASS | `inspect_environment()` sets `local_gpu`/`ready` only when nvidia-smi GPUs AND torch CUDA AND ns-train/ns-eval present; otherwise `cpu_development`/`PENDING_GPU_VALIDATION`; all subprocess probes `shell=False`. |
| `engine/src/scene_engine/cli/main.py` | PASS | `run` builds `JobSpec` with `device_policy="cpu_development"` (explicit, no hidden GPU assumption); `evaluate` uses `evaluation_report_from_result` (null-preserving); `doctor` reports `gpu_readiness`. |
| `engine/src/scene_engine/camera/colmap.py` | PASS | COLMAP orchestration via `subprocess.run(shell=False)`; binary `.bin` parsing with truncation guards; path-traversal checks on image names. |
| `kaggle/setup_gpu_env.py` | PASS | `DEFAULT_PYTHON="python3.11"` default actually used in `_reexec_into_venv_if_needed`; torch wheel index derived from `nvcc --version` (`_pytorch_index_for_nvcc`); override-contradiction warning printed and ignored; all `subprocess.run(shell=False)`; atomic `kaggle_environment.json` write. |
| `kaggle/requirements-gpu.txt` | PASS | `torch>=2.13,<2.16` (valid PEP 440); `nerfstudio==1.1.5`; `gsplat==1.4.0`; tiny-cuda-nn unpinned/built from git with documented caveat. |
| `kaggle/probe_gpu.py` | PASS | Required items include `real_cuda_tensor_operation` (real CUDA matmul vs CPU); `physical_gpu_indices` from nvidia-smi `query-gpu=index` distinct from `process_visible_gpu_indices` from `torch.cuda.device_count()`; documented in `PHYSICAL_VS_VISIBLE_DOC`; nulls for unknowns, no fabricated values. |
| `docs/decisions.md` (Decision 004) | PASS | Consistent with code: GPU deps under separate `kaggle/` path; `engine/` untouched; physical vs process-visible indices distinguished. |
| `docs/environment.md` | PASS | Records `cpu_development` recommended profile and `PENDING_GPU_VALIDATION` GPU validation status on this AMD-iGPU host (no NVIDIA GPU). |

---

## Bugs that would block Kaggle experiments

**None.** No blocking bugs were found. No code change is required before running the Kaggle experiments.

The engine correctly:
- never falls back to CPU for `nerfacto`/`splatfacto` training (returns `PENDING_GPU_VALIDATION` explicitly),
- never fabricates metrics (unmeasured metrics remain `None` with `measured=False`),
- never uses shell=True (every `subprocess.run`/`Popen` passes `shell=False`),
- never imports `backend`/`worker`/`apps`/`fastapi`/`sqlalchemy`/`sqlite3` from `engine/` (verified by grep; the only "worker" match is a docstring word in `job.py:19`),
- correctly pins a physical GPU via `CUDA_VISIBLE_DEVICES=str(physical_index)` where the physical index is validated against the nvidia-smi GPU count (`nerfacto.py:_cuda_device`, lines 178-193).

---

## tiny-cuda-nn upstream block — confirmed not 'fixed' here

Confirmed: the engine does **not** attempt to patch or work around tiny-cuda-nn. In `kaggle/requirements-gpu.txt` tiny-cuda-nn is intentionally unpinned and commented out of the pinned list; `kaggle/setup_gpu_env.py:_install_tinycudann` builds it from `git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch` with `TORCH_CUDA_ARCH_LIST=7.5` (T4 = sm75). The requirements-gpu.txt comment documents a previously observed Kaggle failure (torch `2.5.1+cu121` vs nvcc 13.0 CUDA mismatch broke the tiny-cuda-nn build) and the `setup_gpu_env.py` torch-index derivation is designed to prevent that mismatch. This is correctly left upstream / environment-provisioned, not 'fixed' in `engine/`. No engine change is warranted.

---

## Non-blocking concerns (no code change required to run experiments)

1. **tiny-cuda-nn build risk (environment, acknowledged upstream).** `setup_gpu_env` builds tiny-cuda-nn from git on Kaggle. If the build fails, `_attempt` records the failure and `setup_gpu_env.py` exits non-zero, but this is a provisioning concern, not an engine bug. Nerfstudio/gsplat themselves install independently. Documented in `requirements-gpu.txt` comments.

2. **`inspect_environment()` called twice per `run_job`.** Once in `base.py:run_job` (line 154) and again in `nerfacto.py:train` (line 313). Redundant re-probe of nvidia-smi/torch/tools; harmless, no correctness impact.

3. **`_NoopCallbacks` defined twice.** `base.py:90` and `nerfacto.py:431` are identical; `splatfacto` imports from `nerfacto`. Pure duplication, no behavioral impact.

4. **Test-only import of a non-existent module.** `engine/tests_gpu/test_gpu_adapters.py:78` imports `scene_engine.evaluation.performance.GpuMemorySampler` (the production symbol lives in `scene_engine.evaluation.gpu_monitor`). It gracefully falls back to `None` via try/except, so it does not break production or the GPU test path. Test hygiene only.

---

## Confirmations

- **No fabricated metrics:** confirmed. `MetricRecord.value` defaults to `None`; `_metric_records` keeps only `math.isfinite` values; `nerfacto._evaluate_local` and `evaluation_report_from_result` explicitly emit `value=None, measured=False` for unmeasured metrics rather than inventing numbers.
- **No silent CPU fallback:** confirmed. `has_local_cuda_gpu` requires the full GPU stack; `nerfacto.train` returns a `PENDING_GPU_VALIDATION` failure when no local GPU/external engine is available; `validate` returns a pending validation report. CPU-only runs land in `cpu_development` / `PENDING_GPU_VALIDATION`.
- **No shell injection:** confirmed. Every `subprocess.run` / `subprocess.Popen` in `engine/` and `kaggle/` uses `shell=False` with an argument list (`nerfacto._run_process`, `colmap._run_colmap`, `hardware._run_probe`, `setup_gpu_env._run`, `probe_gpu`, `external._run`).

---

## Recommendation

Proceed to Kaggle provisioning (`kaggle/setup_gpu_env.py`, then `kaggle/probe_gpu.py`, then `uv run --project engine pytest engine/tests_gpu/ -v` with a GPU accelerator). No engine code changes are required. Re-run this review only if `engine/` contracts, the GPU adapters, or the kaggle provisioning scripts are modified.
