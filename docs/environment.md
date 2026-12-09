# Development Environment Record

Recorded on 2026-12-09 from direct host and engine environment inspection.

## Host Machine Summary

| Component | Observed Value | Notes |
|---|---|---|
| Operating System | NixOS 27.05 (`Linux 6.18.66 x86_64`) | Local development workstation |
| Host Python | `3.14.10` (`/etc/profiles/per-user/meher/bin/python3`) | Too new for Nerfstudio/CUDA stack |
| Package Manager | `uv 0.13.10` | Manages isolated Python 3.11 engine env |
| CPU | AMD Ryzen 5 7430U with Radeon Graphics | 6 physical cores / 12 logical threads |
| System RAM | `7,691,874,304` bytes (~7.16 GiB) | CPU development only |
| GPU | AMD/ATI Barcelo integrated GPU | No NVIDIA CUDA GPU available |

## Engine Environment (`engine/`)

| Setting / Package | Target / Pin | Status |
|---|---|---|
| Python version | `3.11.16` (`engine/.python-version`, `>=3.11,<3.12`) | Pinned and isolated in `engine/.venv` |
| Core dependencies | `pydantic>=2.7`, `typer>=0.12`, `numpy>=1.26`, `pillow>=10.0`, `opencv-python-headless>=4.9`, `psutil>=5.9`, `scikit-image>=0.24` | Installed via `uv sync --project engine --extra dev` |
| Dev dependencies | `pytest>=8.0` | Installed in `engine/.venv` |
| Optional extras | `torch>=2.1`, `nerfstudio>=1.1`, `lpips>=0.1.4` | Deferred to GPU validation / Tiny NeRF tasks |

## External CLI Tools

| Tool | Host Status | Impact |
|---|---|---|
| `uv` | Available (`/etc/profiles/per-user/meher/bin/uv`) | Used for isolated environment management |
| `nvidia-smi` | Not present | Expected on AMD iGPU workstation |
| `ffmpeg` | Not present on host PATH | Needed before video frame extraction runs |
| `colmap` | Not present on host PATH | Needed before SfM pose estimation runs |
| `ns-train` / Nerfstudio CLIs | Not installed yet | Requires GPU-compatible environment |

## Runtime Profile

- **Recommended Profile:** `cpu_development`
- **GPU Validation Status:** `PENDING_GPU_VALIDATION`

## Verification Commands

```bash
# Stdlib-only host & venv check
python3 scripts/check_environment.py

# Isolated Python 3.11 engine sync and tests
uv sync --project engine --extra dev
uv run --project engine pytest -v
```
