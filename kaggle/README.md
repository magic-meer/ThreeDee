# Phase 1.5 Kaggle GPU validation

Reproducible CPU-safe scaffolding for real GPU validation. It does **not** train, render, fabricate metrics, or claim reconstruction success. Real validation requires Kaggle/local CUDA execution and returned evidence.

## Kaggle setup

1. Get the repository onto Kaggle. From the repository root in a Kaggle notebook/session, or run the included `kaggle/phase1_5.ipynb` thin driver with repo root as the current directory.
2. In Kaggle, select **GPU T4 x2** (or at least one T4; two T4s are separate 15 GiB GPUs, not pooled) and enable **internet**.
3. No secrets, tokens, private datasets, or personal machine paths are required. Only public package indexes are used. No secrets are written to `kaggle_environment.json`.
4. Run:

```bash
python kaggle/setup_gpu_env.py
python kaggle/probe_gpu.py
```

Or run `kaggle/phase1_5.ipynb`, which calls those scripts with argument lists (`shell=False`) and prints artifact paths.

If Kaggle Python is not 3.11.x, `setup_gpu_env.py` creates `.venv-gpu` with:

```bash
uv venv --python 3.11 .venv-gpu
```

It re-executes itself inside `.venv-gpu`. It installs a CUDA-enabled torch wheel for Tesla T4 (**sm75**), not CPU torch. The torch CUDA wheel variant is selected by `PYTORCH_CUDA_INDEX_URL`; no torch version is pinned in advance. Default public index template: `https://download.pytorch.org/whl/cu121`; **the CUDA runtime/wheel combination must be proven by `probe_gpu.py` on Kaggle before pinning**. Kaggle driver CUDA capability does not by itself prove torch CUDA runtime compatibility.

Installation order is intentional: **torch CUDA first, then Nerfstudio, gsplat, tiny-cuda-nn**. `requirements-gpu.txt` pins only evidence-verified versions: `torch==2.5.1+cu121`, `nerfstudio==1.1.5`, `gsplat==1.4.0`. The exact pin evidence is recorded in `kaggle/kaggle_environment.json` / `kaggle/gpu_probe_manifest.json`; torch `2.5.1+cu121` came from the first successful T4 run, and Nerfstudio/gsplat versions had `PASSED`. **`tiny-cuda-nn` remains unpinned until it builds + probes.** `CUDA_HOME` + `TORCH_CUDA_ARCH_LIST=7.5` target T4. `tinycudann` / `tiny-cuda-nn` availability and any tiny-cuda-nn / gsplat build issues are recorded honestly.

### tiny-cuda-nn source build

`setup_gpu_env.py` does **not** install a package named `tinycudann` from PyPI. For tiny-cuda-nn it runs, in order:

1. `pip install ninja` (using the active `uv pip` / `pip` runner with `shell=False`).
2. `pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch`, as an argument list.

Build environment: `CUDA_HOME` is used when set; otherwise it is detected from `nvcc` (`nvcc` in `<CUDA_HOME>/bin`; e.g. `/usr/local/cuda`); `TORCH_CUDA_ARCH_LIST=7.5` targets Tesla T4 sm75. Both `CUDA_HOME` + `TORCH_CUDA_ARCH_LIST` are passed through the subprocess `env` dict merged over `os.environ`; no shell command string is constructed. If `nvcc`, CUDA headers, compiler, CUDA/PyTorch compatibility, or another build requirement is missing, setup reports `FAILED tinycudann: <exact error>` including subprocess output and returns nonzero after attempting other components. No silent fallback.

Installed distribution metadata is checked under **`tinycudann`** or **`tiny-cuda-nn`**. A verified `tiny-cuda-nn` requirement/pin in `requirements-gpu.txt` can replace the unpinned Git source; bare `tinycudann` is not treated as a valid PyPI package.

System tools are installed only when missing: `ffmpeg`, `colmap`, using `apt-get` argument lists with `shell=False` (`sudo` only when not root). `apt` calls in a notebook are not needed for `setup_gpu_env.py`. Idempotent re-runs check versions/components first and print `already installed`. Everything is attempted before a non-zero exit; each failure is printed as `FAILED <component>: <exact error>`.

On re-execution into Python 3.11, use `.venv-gpu/bin/python kaggle/probe_gpu.py` if `python` still points to Kaggle's system interpreter. The included notebook selects `.venv-gpu/bin/python` automatically.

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
