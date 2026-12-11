# Phase 1.5 GPU Validation Protocol — ANNaDL 3D Scene Reconstruction

Goal: run the first real Splatfacto + Nerfacto reconstructions on Kaggle and record only measured evidence. Every claim is `completed`, `failed`, or `blocked`; installation success is not reconstruction success.

## Scene

- **Scene:** Mip-NeRF 360 `Room` (indoor).
- **Source:** public Mip-NeRF 360 archive `http://storage.googleapis.com/gresearch/refraw360/360_v2.zip` (project page: https://jonbarron.info/mipnerf360/). `room` is one of the seven scenes in the archive.
- **COLMAP:** our own SfM run on the selected Room images (`feature_extractor`, `exhaustive_matcher`, `mapper`); pre-existing poses are not reused. Registered vs total images recorded.

## Subset strategy

- Deterministic every-Nth frame selection; indices saved in `subset_manifest.json` (see runbook Step 5).
- **Smoke test:** small subset (step 20), low iterations (100–250).
- **Validation run:** larger subset (step 4), bounded iterations (500–1000).
- The same images, poses, resolution, and held-out eval views are used for nerfacto and splatfacto so the comparison is fair.
- Iteration counts are **phase 1.5 validation levels, not final paper results**.

## Methods

| Method | Backend | Notes |
|---|---|---|
| nerfacto | native PyTorch MLP fallback | tiny-cuda-nn blocked (upstream C++17/C++20 incompatibility with torch 2.x headers); MLP fallback active |
| splatfacto | gsplat 1.4.0 | unaffected by the tiny-cuda-nn block |

Both trained with real CUDA, no silent CPU fallback.

## Hardware / addressing

- 2x Tesla T4, 15360 MiB VRAM each, physical indices 0 and 1 (from `nvidia-smi --query-gpu=index`).
- One independent experiment per physical GPU via `CUDA_VISIBLE_DEVICES`; GPUs are **not pooled**.
- Ledger records both `physical_gpu_index` and `cuda_visible_devices` (process-visible `cuda:0` ≠ physical GPU 0 when `CUDA_VISIBLE_DEVICES=1`).

## Eval views

- Held-out test split from the COLMAP / Nerfstudio dataset (the frames not used for training), matched render/GT pairs per method.

## Metrics

Source: `ns-eval` `eval_metrics.json` per method.

| Metric | Unit | Source field |
|---|---|---|
| PSNR | dB | `psnr` → `psnr_dB` |
| SSIM | — | `ssim` |
| LPIPS | — | `lpips` (null if unavailable) |

Record real measured values only; null if unmeasured; never fabricate.

## VRAM

- Peak per physical GPU, sampled during training via `nvidia-smi` polling (GpuMemorySampler pattern); returns the sampled peak, never 0 when unmeasurable.
- Recorded per physical GPU index (not process-visible index).

## Duration

- Wall-clock training seconds per run (`started_at` → `finished_at`), recorded in the ledger.

## Iteration summary (phase 1.5 validation levels only)

| Stage | Subset | Max iterations | Purpose |
|---|---|---|---|
| Smoke test | small (every-20th) | 100–250 | prove end-to-end training |
| Validation run | larger (every-4th) | 500–1000 | milestone reconstruction + eval |

## Ledger

- File: `kaggle/phase1_5_ledger.json`
- `experiments` array starts **empty**; one entry appended per run (runbook Step 10).
- Entry fields: `run_id`, `method`, `scene`, `subset_size`, `max_iterations`, `device_policy`, `physical_gpu_index`, `cuda_visible_devices`, `status` (`completed` | `failed` | `blocked`), `duration_seconds`, `peak_gpu_memory_bytes`, `metrics` (`{psnr_dB, ssim, lpips}` or null), `checkpoint_path`, `artifacts` ([]), `warnings` ([]), `failure` (`{code, message, details}` or null), `started_at`, `finished_at`, `checked_at`, `notes`.

## Environment (recorded in the ledger `environment` block)

python 3.11.17; torch 2.x+cu130 (CUDA runtime 13.0); nvcc 13.0; nerfstudio 1.1.5; gsplat 1.4.0; colmap 3.9.1; ffmpeg 6.1.1; tiny-cuda-nn unavailable (blocked).

## Warnings

- Do not report installation/imports as reconstruction.
- Do not fabricate metrics, renders, or checkpoints.
- Do not use mock outputs.
- Diagnose failures before changing dependencies; no silent CPU fallback.
- Keep the two T4s independently addressable; record physical + visible indices separately.
