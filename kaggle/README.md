# Phase 1.5 Kaggle GPU validation

Reproducible CPU-safe scaffolding for real GPU validation. It does **not** train, render, fabricate metrics, or claim reconstruction success. Real validation requires Kaggle/local CUDA execution and returned evidence.

## Kaggle setup

1. Get the repository onto Kaggle. From the repository root in a Kaggle notebook/session, or run the included `kaggle/phase1_5.ipynb` thin driver with repo root as the current directory.
2. In Kaggle, select **GPU T4 x2** (or at least one T4; two T4s are separate 15 GiB GPUs, not pooled) and enable **internet**.
3. No secrets, tokens, private datasets, or personal machine paths are required. Only public package indexes are used. No secrets are written to `kaggle_environment.json`.
4. Run:

```bash
python kaggle/setup_gpu_env.py
.venv-gpu/bin/python kaggle/probe_gpu.py
```

Or run `kaggle/phase1_5.ipynb`, which calls those scripts with argument lists (`shell=False`) and prints artifact paths.

`setup_gpu_env.py` creates/reuses `.venv-gpu` and re-executes itself inside it (set `SCENE_ENGINE_GPU_PYTHON` to force a specific python; otherwise the current python is used). It installs a CUDA-enabled torch wheel for Tesla T4 (**sm75**), not CPU torch. The torch CUDA wheel index is selected to match the detected `nvcc` version (e.g. nvcc 13.0 -> `cu130`); override with `PYTORCH_CUDA_INDEX_URL`. **The CUDA runtime/wheel combination must be proven by `probe_gpu.py` on Kaggle before pinning.**

Installation order is intentional: **torch CUDA first, then Nerfstudio, gsplat, tiny-cuda-nn**. `requirements-gpu.txt` pins probe-verified `nerfstudio`/`gsplat` versions; torch is selected by nvcc-matched index and then constrained to the exact installed version for the rest of the run (prevents drift). **`tiny-cuda-nn` remains unpinned until it builds + probes.** `CUDA_HOME` + `TORCH_CUDA_ARCH_LIST=7.5` target T4. Build/install failures are recorded honestly (no silent fallback).

### tiny-cuda-nn source build

`setup_gpu_env.py` does **not** install a package named `tinycudann` from PyPI. For tiny-cuda-nn it runs, in order (argv lists, `shell=False`):

1. `pip install ninja setuptools<81 wheel` (build deps; `setuptools<81` keeps `pkg_resources` for the legacy backend).
2. `pip install --no-build-isolation git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch` (constrained to the captured torch version).

Build env: `CUDA_HOME` from env or detected from `nvcc`; `TORCH_CUDA_ARCH_LIST=7.5` (T4/sm75). If nvcc/CUDA headers/compiler are missing or torch CUDA != nvcc CUDA, the build fails and setup reports `FAILED tinycudann: <exact error>` (nonzero after attempting other components). No silent fallback.

Installed distribution metadata is checked under **`tinycudann`** or **`tiny-cuda-nn`**.

System tools are installed only when missing: `ffmpeg`, `colmap`, using `apt-get` argument lists with `shell=False` (`sudo` only when not root). `apt` calls in a notebook are not needed for `setup_gpu_env.py`. Idempotent re-runs check versions/components first and print `already installed`. Everything is attempted before a non-zero exit; each failure is printed as `FAILED <component>: <exact error>`.

After setup, run the probe with `.venv-gpu/bin/python kaggle/probe_gpu.py` (the notebook selects `.venv-gpu/bin/python` automatically).

## Setup outputs

- `kaggle_environment.json` at repo root. Exact discovered values are recorded when known; missing values are `null`, not `""` or `0`.
  - `python`, `torch`, `cuda_runtime`, `nerfstudio`, `gsplat`, `tinycudann`, `colmap`, `ffmpeg`, `checked_at`, `target`, `venv`, `status`, `failures`.
  - Setup `status=PASSED` only means installation checks passed, **not** reconstruction validation.
- `.venv-gpu/` separate GPU environment.
- `kaggle/gpu_probe_manifest.json` probe output.

## Probe

`probe_gpu.py` prints valid JSON and writes `kaggle/gpu_probe_manifest.json` atomically. Output can be redirected with `SCENE_ENGINE_GPU_PROBE_OUTPUT`. It exits **nonzero if any REQUIRED item fails**. Every item has `status`: `PASSED`, `FAILED`, `UNAVAILABLE`, plus `required`, and exact `error` when not passed. Unknown values are `null`. No value is fabricated.

Required probe items:

1. `nvidia-smi`: physical GPU `index`, name, per-GPU VRAM MiB + bytes, driver. `nvidia-smi` query uses `index,name,memory.total,driver_version`; `CUDA_VISIBLE_DEVICES` does not hide physical GPUs from independent `nvidia-smi`.
2. `python_version`: Python `>=3.11,<3.12`; Kaggle system Python does not imply engine CPU `.venv` changes.
3. `torch_version`: real `torch.__version__` + `torch.version.cuda`.
4. `torch_cuda_available`: `torch.cuda.is_available()`.
5. `device_enumeration`: process-visible `device_count`, per-device name + total memory; `visible_index`.
6. `real_cuda_tensor_operation`: real matmul on `cuda:0`, copied to CPU, `allclose` against CPU; no rendered output.
7. `nerfstudio`: `import nerfstudio` + version.
8. `gsplat`: `import gsplat` + version + minimal compatibility checks (package torch requirements vs actual `torch.__version__`, actual version/requirement attributes when present, rasterization API presence); **no fake rasterization**. A separate real GPU render/evaluation is required later.
9. `colmap`: executable + version; `UNAVAILABLE` when missing; `FAILED` when version command fails.
10. `ffmpeg`: executable + version; `UNAVAILABLE` when missing. FFmpeg status is recorded; it is not counted as a required probe item.

**Physical vs process-visible GPU indices:** `nvidia-smi` reports physical `index`. `CUDA_VISIBLE_DEVICES=1` exposes physical GPU 1 as process-visible `cuda:0`; inside that process `cuda:0` does **not** mean physical GPU 0. `CUDA_VISIBLE_DEVICES=0` exposes physical GPU 0 as `cuda:0`. `CUDA_VISIBLE_DEVICES` restricts which physical devices are visible; it does not rename physical `nvidia-smi` indices. Run one independent experiment per selected physical GPU; do not pool T4 VRAM.

## Evidence to return

Return logs + `kaggle_environment.json` + `kaggle/gpu_probe_manifest.json`. Failed/unavailable items are evidence, not silent success. Record exact errors verbatim. Do **not** return checkpoints, datasets, large PLY files, large renders, or other generated artifacts; full artifacts can stay on Kaggle/local disk for inspection.

## CPU environment boundary

This scaffolding changes only `kaggle/`. **Never** run setup against, modify, recreate, reinstall, or relock the repo's CPU `engine/.venv`. **Never** change `engine/uv.lock`. **Never** change the CPU torch index or dependencies in `engine/pyproject.toml`. Kaggle GPU packages live in `.venv-gpu`, not the CPU environment. No CPU fallback for Nerfacto/Splatfacto. No automatic dataset downloads.
