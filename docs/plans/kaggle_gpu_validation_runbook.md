# Kaggle GPU Validation Runbook — Phase 1.5

Purpose: reproduce the first real Splatfacto + Nerfacto reconstructions on Kaggle (2x Tesla T4, Python 3.11.17, torch cu130 / CUDA runtime 13.0, nerfstudio 1.1.5, gsplat 1.4.0, COLMAP 3.9.1, FFmpeg 6.1.1) and record only measured evidence in `kaggle/phase1_5_ledger.json`.

Working directory on Kaggle: `/kaggle/working/ThreeDee` (the repo checkout). All commands run from that directory unless noted.

Target environment (also recorded in the ledger `environment` block):

| Component | Value |
|---|---|
| python | 3.11.17 |
| torch | 2.x+cu130 (CUDA runtime 13.0) |
| cuda_runtime | 13.0 |
| nvcc | 13.0 |
| nerfstudio | 1.1.5 |
| gsplat | 1.4.0 |
| colmap | 3.9.1 |
| ffmpeg | 6.1.1 |
| tiny-cuda-nn | unavailable (blocked; see warnings) |
| GPUs | 2x Tesla T4, 15360 MiB each, physical indices 0 and 1 |

GPU addressing rule (never violate): `nvidia-smi` reports the **physical** index. `CUDA_VISIBLE_DEVICES=N` exposes physical GPU N as process-visible `cuda:0`; inside the process `cuda:0` is **not** physical GPU 0. Each experiment records both `physical_gpu_index` and `cuda_visible_devices`. The two T4s are **not pooled**; one independent experiment per physical GPU.

---

## Prerequisites

- Kaggle session with **GPU T4 x2** selected and **internet enabled**.
- Repository checked out at `/kaggle/working/ThreeDee`.
- No secrets, tokens, private datasets, or personal machine paths required. Only public package indexes are used.
- Do **not** touch the CPU `engine/` environment (`engine/uv.lock`, `engine/.venv`, `engine/pyproject.toml`). GPU packages live in `.venv-gpu/` under `kaggle/`.

---

## Step 1 — Verify environment (probe_gpu.py)

Purpose: confirm every required component is importable/runnable before any training. Confirm all green except tiny-cuda-nn (blocked, not a probe item).

Exact commands:
```bash
cd /kaggle/working/ThreeDee
.venv-gpu/bin/python kaggle/probe_gpu.py
```
(`probe_gpu.py` prints JSON and atomically writes `kaggle/gpu_probe_manifest.json`.)

Expected output:
- JSON with `"status": "PASSED"`, `"failed_required_items": []`.
- `nvidia-smi`: 2 GPUs, `index` 0 and 1, `name` Tesla T4, `memory_total_mib` 15360.
- `python_version`: `3.11.17`.
- `torch_version`: `2.x+cu130`, `cuda_runtime` `13.0`.
- `torch_cuda_available`: `true`.
- `device_enumeration`: `device_count` 2.
- `real_cuda_tensor_operation`: `PASSED` (real matmul on `cuda:0`, compared to CPU).
- `nerfstudio`: `1.1.5`; `gsplat`: `1.4.0`.
- `colmap`: `3.9.1`; `ffmpeg`: `6.1.1` (optional).

Success criteria:
- Probe exit code 0.
- `status == "PASSED"` and `failed_required_items` empty.
- Exactly 2 physical GPUs reported by `nvidia-smi`.

Failure diagnosis:
- Python not 3.11.x → go to Step 2 (create 3.11 venv), do not relax the pin.
- `torch.cuda.is_available()` False → no GPU accelerator selected on Kaggle or wrong torch wheel; re-run setup with the nvcc-matched cu130 index.
- `nvidia-smi` not found → NVIDIA driver / GPU accelerator not enabled in the Kaggle session.
- `real_cuda_tensor_operation` FAILED → driver/CUDA/runtime mismatch; record exact error, do not proceed to training.

---

## Step 2 — Delete stale .venv-gpu (Python 3.13) and re-run setup_gpu_env.py

Purpose: ensure the GPU venv uses Python 3.11. A `.venv-gpu` created with Python 3.13 is stale and must be removed.

Exact commands:
```bash
cd /kaggle/working/ThreeDee
python3 --version
# If the printed version is not 3.11.x:
rm -rf .venv-gpu
python3 kaggle/setup_gpu_env.py
.venv-gpu/bin/python kaggle/probe_gpu.py
```

Expected output:
- `setup_gpu_env.py` creates `.venv-gpu` (python 3.11), installs torch CUDA wheel matched to nvcc (cu130), then nerfstudio 1.1.5, gsplat 1.4.0, ffmpeg, colmap; tiny-cuda-nn build is attempted and recorded as FAILED with its exact error (honest, not silent).
- Writes `kaggle_environment.json`.
- Probe from Step 1 all green.

Success criteria:
- `.venv-gpu/bin/python --version` is `3.11.x`.
- `kaggle_environment.json` present; tiny-cuda-nn failure (if any) is recorded under `failures`, not hidden.
- Probe exit code 0.

Failure diagnosis:
- torch install fails → confirm `nvcc --version` reports 13.0 and the torch index URL is `.../whl/cu130`; a contradicting `PYTORCH_CUDA_INDEX_URL` is ignored by setup.
- component FAILED → record exact error, diagnose before changing dependencies; never silently skip.

---

## Step 3 — Download / prepare the Mip-NeRF 360 Room scene

Purpose: fetch the public dataset and isolate the indoor `room` scene. Expected total download ~2-5 GB.

Exact commands:
```bash
cd /kaggle/working/ThreeDee
mkdir -p datasets/mipnerf360
cd datasets/mipnerf360
wget -O 360_v2.zip http://storage.googleapis.com/gresearch/refraw360/360_v2.zip
unzip -o 360_v2.zip -d 360_v2
# locate the room scene images directory
find 360_v2 -type d -iname '*room*' | head
ls 360_v2/*/room/images | head -n 5   # adjust path to the actual room layout
```

Dataset source: https://jonbarron.info/mipnerf360/ (project page). Archive: `http://storage.googleapis.com/gresearch/refraw360/360_v2.zip` (contains counter, bicycle, stump, garden, room, bonsai, kitchen).

Expected output:
- `360_v2.zip` downloaded; `360_v2/` extracted with per-scene image folders.
- The `room` scene image directory is found and non-empty.

Success criteria:
- Room images directory exists with at least one image; download completed without corruption.

Failure diagnosis:
- `wget` fails → Kaggle internet not enabled; enable it in the session settings and retry.
- Checksum/corrupt zip → delete and re-download.
- Disk full → clean unused files before re-downloading; room alone is smaller than the full archive.

---

## Step 4 — COLMAP preprocessing (feature_extractor, exhaustive_matcher, mapper)

Purpose: run our own SfM on the selected Room images (do not reuse any pre-existing poses). Record registered vs total images.

Exact commands (adjust `$ROOM` to the actual Room images path found in Step 3):
```bash
cd /kaggle/working/ThreeDee
ROOM=datasets/mipnerf360/360_v2/*/room   # adjust to the real room path
DB="$ROOM/database.db"
colmap feature_extractor --database_path "$DB" --image_path "$ROOM/images"
colmap exhaustive_matcher --database_path "$DB"
colmap mapper --database_path "$DB" --image_path "$ROOM/images" --output_path "$ROOM/sparse"
```

Expected output:
- `feature_extractor`: extracts features per image.
- `exhaustive_matcher`: matches all image pairs.
- `mapper`: writes `sparse/0/` (`cameras.bin`, `images.bin`, `points3D.bin`); log lines report the number of registered images and points.

Success criteria:
- `sparse/0/` exists with non-empty `cameras.bin`, `images.bin`, `points3D.bin`.
- Mapper registered count > 0; record `registered_images` vs `total_images`.

Failure diagnosis:
- 0 images registered → insufficient feature overlap / blur / wrong image path; inspect feature_extractor + matcher logs, tune the subset, never fabricate poses.
- Mapper crash → check disk/memory; record exact error and image count, then decide subset tuning.

---

## Step 5 — Convert to Nerfstudio transforms.json + deterministic image subset

Purpose: produce the Nerfstudio dataset (`transforms.json` + images) from the COLMAP model, and save a deterministic every-Nth subset manifest.

Exact commands:
```bash
cd /kaggle/working/ThreeDee
ROOM=datasets/mipnerf360/360_v2/*/room   # adjust to the real room path
NS_DATA=datasets/mipnerf360/nerfstudio/room
mkdir -p "$NS_DATA"
# Convert the COLMAP model to Nerfstudio format. Verify exact flags against
# the installed nerfstudio 1.1.5: .venv-gpu/bin/ns-process-data --help
.venv-gpu/bin/ns-process-data --data "$ROOM" --output-dir "$NS_DATA" --skip-colmap
# If ns-process-data runs COLMAP itself instead of consuming our model, use:
# .venv-gpu/bin/ns-process-data --data "$ROOM/images" --output-dir "$NS_DATA" --downscale-factor 2
```

Then create a deterministic subset (every-Nth frame), saving `subset_manifest.json`:
```bash
cd /kaggle/working/ThreeDee
.venv-gpu/bin/python - <<'PY'
import json, os
from pathlib import Path
ns_data = Path("datasets/mipnerf360/nerfstudio/room")
manifest = {}
for name in ("smoke", "real"):
    img_dir = ns_data / "images"   # adjust if transforms references a subdir
    frames = sorted(p.name for p in img_dir.glob("*") if p.suffix.lower() in {".jpg",".jpeg",".png"})
    step = 20 if name == "smoke" else 4   # deterministic every-Nth
    subset = frames[::step]
    manifest[name] = {"step": step, "total": len(frames), "subset": subset, "subset_size": len(subset)}
(ns_data / "subset_manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
PY
```

Expected output:
- `transforms.json` exists under `NS_DATA` with camera frames (intrinsics + poses).
- `subset_manifest.json` saved with deterministic indices for smoke and real subsets.

Success criteria:
- `transforms.json` valid JSON with at least one frame; poses/intrinsics present.
- Subset sizes recorded (smoke small, real larger).

Failure diagnosis:
- `transforms.json` missing/invalid → confirm the COLMAP model format matches what `ns-process-data --skip-colmap` expects; inspect exact error.
- `ns-process-data` fails → verify flags for nerfstudio 1.1.5 via `--help`; do not guess flags.

---

## Step 6 — Smoke test (nerfacto + splatfacto, low iterations, subset)

Purpose: prove both models can train end-to-end on a small subset before the validation run. Smoke: 100–250 iterations (phase 1.5 validation level, not final paper results).

Exact commands:
```bash
cd /kaggle/working/ThreeDee
DATA=datasets/mipnerf360/nerfstudio/room_subset   # built from the smoke subset

# Nerfacto smoke on physical GPU 0 (process-visible cuda:0)
CUDA_VISIBLE_DEVICES=0 .venv-gpu/bin/ns-train nerfacto \
  --data "$DATA" --max-num-iterations 100 \
  --experiment-name smoke_nerfacto --vis tensorboard

# Splatfacto smoke on physical GPU 1 (process-visible cuda:0 inside that process)
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/ns-train splatfacto \
  --data "$DATA" --max-num-iterations 100 \
  --experiment-name smoke_splatfacto --vis tensorboard
```

Expected output:
- Both runs reach 100 iterations, write `outputs/<method>/<timestamp>/smoke_*/` with `config.yml` and `checkpoints/`.
- Loss decreases over iterations; no CUDA OOM.

Success criteria:
- Both smoke runs complete the iteration bound without crashing.
- Checkpoints exist and load.

Failure diagnosis:
- CUDA OOM → reduce downscale factor or subset size; do not pool the two T4s.
- Crash → record exact error, diagnose before changing dependencies; no silent CPU fallback.

---

## Step 7 — Real training (nerfacto GPU 0, splatfacto GPU 1)

Purpose: the milestone run. Matching data + eval views for both methods. Validation: 500–1000 iterations (phase 1.5 validation level, not final paper results). Run one experiment per physical GPU (concurrent if stable, else sequential).

Exact commands:
```bash
cd /kaggle/working/ThreeDee
DATA=datasets/mipnerf360/nerfstudio/room   # real subset from Step 5

# Terminal A: nerfacto on physical GPU 0
CUDA_VISIBLE_DEVICES=0 .venv-gpu/bin/ns-train nerfacto \
  --data "$DATA" --max-num-iterations 1000 \
  --experiment-name real_nerfacto_room --vis tensorboard

# Terminal B: splatfacto on physical GPU 1
CUDA_VISIBLE_DEVICES=1 .venv-gpu/bin/ns-train splatfacto \
  --data "$DATA" --max-num-iterations 1000 \
  --experiment-name real_splatfacto_room --vis tensorboard
```

Expected output:
- Both runs reach the iteration bound; `outputs/nerfacto/.../real_nerfacto_room/` and `outputs/splatfacto/.../real_splatfacto_room/` contain `config.yml`, `checkpoints/`, `logs/`.
- Peak per-GPU VRAM recorded (see Step 9 / GpuMemorySampler via nvidia-smi sampling).

Success criteria:
- Checkpoints exist at (or near) the final iteration for both methods.
- Wall-clock duration and peak VRAM per physical GPU recorded.
- `physical_gpu_index` (from nvidia-smi) and `cuda_visible_devices` both recorded in the ledger.

Failure diagnosis:
- Either run fails → record exact error; do not silently fall back to CPU or swap dependencies without diagnosing.
- If concurrent execution is unstable, run sequentially (GPU 0 first, then GPU 1); note the change in `warnings`.

---

## Step 8 — Evaluation (ns-eval, record real PSNR / SSIM / LPIPS)

Purpose: evaluate matched render/GT pairs from the held-out test split and record real metrics.

Exact commands:
```bash
cd /kaggle/working/ThreeDee
# Nerfacto eval
.venv-gpu/bin/ns-eval \
  --load-config outputs/nerfacto/*/real_nerfacto_room/config.yml \
  --output-path eval/nerfacto_eval_metrics.json \
  --render-output-path eval/nerfacto_renders

# Splatfacto eval
.venv-gpu/bin/ns-eval \
  --load-config outputs/splatfacto/*/real_splatfacto_room/config.yml \
  --output-path eval/splatfacto_eval_metrics.json \
  --render-output-path eval/splatfacto_renders
```
(Verify exact `ns-eval` flags for nerfstudio 1.1.5 with `.venv-gpu/bin/ns-eval --help`.)

Expected output:
- `eval_metrics.json` per method with `psnr`, `ssim`, `lpips` (LPIPS may be null if unavailable).
- Renders written to the render-output path.

Success criteria:
- `eval_metrics.json` present per method with real measured values.
- Metrics recorded as `psnr_dB`, `ssim`, `lpips`; `null` if unmeasured — never fabricated.

Failure diagnosis:
- Eval fails → confirm checkpoint path and eval views exist; record exact error.

---

## Step 9 — Save checkpoints, renders, configs, logs, experiment manifests

Purpose: bundle every artifact for a run under one experiment directory; keep large artifacts out of git.

Exact commands:
```bash
cd /kaggle/working/ThreeDee
RUN_ID=run_nerfacto_room_001   # unique per run
mkdir -p experiments/phase1.5/"$RUN_ID"
cp outputs/nerfacto/*/real_nerfacto_room/config.yml experiments/phase1.5/"$RUN_ID"/nerfacto_config.yml
cp -r outputs/nerfacto/*/real_nerfacto_room/checkpoints experiments/phase1.5/"$RUN_ID"/
cp eval/nerfacto_eval_metrics.json experiments/phase1.5/"$RUN_ID"/
cp -r eval/nerfacto_renders experiments/phase1.5/"$RUN_ID"/
# same for splatfacto run; save nvidia-smi peak VRAM sample log and wall-clock duration
```

Success criteria:
- All artifacts for a run live under `experiments/phase1.5/<run_id>/`.
- Experiment manifest (paths + durations + VRAM) saved alongside.

Note: checkpoints, large PLY/renders, and datasets are **not committed to git** (per the evidence policy); they stay on Kaggle/local disk for inspection.

---

## Step 10 — Update ledger after each experiment

Purpose: append one experiment entry to `kaggle/phase1_5_ledger.json` (atomically) immediately after each run.

Ledger entry fields (all required unless noted):
`run_id`, `method` (`nerfacto` | `splatfacto`), `scene` (`Mip-NeRF 360 Room`), `subset_size`, `max_iterations`, `device_policy`, `physical_gpu_index`, `cuda_visible_devices`, `status` (`completed` | `failed` | `blocked`), `duration_seconds`, `peak_gpu_memory_bytes`, `metrics` (`{psnr_dB, ssim, lpips}`; null if unmeasured), `checkpoint_path`, `artifacts` ([]), `warnings` ([]), `failure` (`{code, message, details}` or null), `started_at`, `finished_at`, `checked_at`, `notes`.

Success criteria:
- Ledger remains valid JSON (`python3 -m json.tool kaggle/phase1_5_ledger.json`).
- `experiments` array grows by exactly one entry per run.
- Metrics are real (from `eval_metrics.json`) or null; never fabricated.

---

## Explicit warnings

1. **Installation/imports are not reconstruction.** A passing `setup_gpu_env.py` / `probe_gpu.py` proves the environment, not a reconstruction. Never report setup success as reconstruction success.
2. **Do not fabricate metrics.** PSNR/SSIM/LPIPS come only from `ns-eval` `eval_metrics.json`; if unmeasured, record `null`.
3. **Do not use mock outputs.** No fake renders, checkpoints, or metrics.
4. **Keep the 2 GPUs independently addressable.** Record physical and visible indices separately; never pool T4 VRAM or treat the pair as one device.
5. **Diagnose failures before changing dependencies.** Record exact errors; no silent skips, no silent CPU fallback for full nerfacto/splatfacto training.
6. **tiny-cuda-nn is blocked.** nerfacto uses the native PyTorch MLP fallback; splatfacto/gsplat are unaffected. Do not attempt to force tiny-cuda-nn.
