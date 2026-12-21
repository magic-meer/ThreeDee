# Kaggle remote driver

`driver.py` is the static script the app pushes to Kaggle. It runs inside a
Kaggle kernel (GPU + internet), reconstructs a captured scene from a mounted
Kaggle dataset, and writes an importable bundle to `/kaggle/working/output/`.
It does not import `backend`, `worker`, or `apps`.

Locally only the pure functions are tested (config discovery/validation and the
output writers). The GPU path (`setup_gpu_env.py` → COLMAP → training) is
unverified until it runs in a real Kaggle kernel.

## Input dataset

The dataset is mounted read-only at `/kaggle/input/<dataset-slug>/` in either
layout:

```
<dataset-slug>/
├── bundle.zip          # preferred: config.json + images/* inside
└── dataset-metadata.json

<dataset-slug>/         # plain layout, still accepted
├── config.json
└── images/
    ├── frame_0001.jpg
    └── ...
```

`bundle.zip` is the layout the worker uploads: the Kaggle client skips folders
in a dataset upload unless it is in dir-mode, so the capture is packaged as one
archive file. The driver extracts it into a writable working directory, rejecting
absolute paths, `..` members, symlinks and archives over 20 GiB / 20,000 members.
`images/` accepts `.jpg`, `.jpeg`, `.png`. The slug is not known at write time:
the driver scans `/kaggle/input/*/` for the single directory containing
`config.json` or `bundle.zip` and fails clearly if there are zero or more than
one match (so mount only the capture dataset, or give the other datasets
neither file).

`config.json` (exact schema; extra keys are ignored):

| field | type | meaning |
|---|---|---|
| `method` | `"splatfacto"` or `"nerfacto"` | training method |
| `iterations` | positive int | training iterations |
| `stride` | positive int | keep every Nth source image before COLMAP |
| `max_side` | positive int | longest image side after downscale (px) |
| `smoke_stride` | positive int | stride of the runner's deterministic smoke subset |

Example:

```json
{
  "method": "splatfacto",
  "iterations": 2000,
  "stride": 4,
  "max_side": 1200,
  "smoke_stride": 8
}
```

## What the driver does

1. Discover the dataset directory, extract `bundle.zip` when present, and
   validate `config.json`.
2. Clone `https://github.com/magic-meer/ThreeDee.git` to
   `/kaggle/working/ThreeDee` (`git pull --ff-only` if already present), with
   `subprocess` argument lists and `shell=False`.
3. If `.venv-gpu/bin/python` is missing, run `kaggle/setup_gpu_env.py` with the
   kernel Python. tiny-cuda-nn is expected to fail there (known upstream
   C++17/C++20 incompatibility) and is ignored as a component; any other
   provisioning failure surfaces in the GPU preflight.
4. Copy the dataset images to `/kaggle/working/data/scene/images`, keeping every
   `stride`-th image and downscaling to `max_side` with PIL (JPEG q92), cached by
   a `.ready` marker.
5. Re-exec into `.venv-gpu/bin/python`, then run COLMAP SfM + transforms export
   through `run_gpu_experiments._prepare_dataset` (no `--skip-colmap`, no
   `--data-url` since images already exist).
6. Write `sparse_pc.ply` from the COLMAP sparse model and set
   `ply_file_path` in `transforms.json` (the notebook's A1b logic) so
   splatfacto never prompts for an initialization.
7. Run the configured method with `run_experiment` on physical GPU `--device`
   (default 0).
8. Copy logs, `eval_metrics.json`, the splat `.ply` (splatfacto), `summary.json`
   and `result_manifest.json` into `/kaggle/working/output/`.
9. Delete everything else in the working directory (see below) and exit with
   `os._exit(returncode)`.

Progress is printed as `[remote] ...` lines with `flush=True`. The driver exits
non-zero on failure and records the exact error in `summary.json`; unmeasured
metrics are `null`, never invented.

Useful flags: `--input-dir`, `--output-dir`, `--work-dir`, `--repo-url`,
`--device`, `--timeout`.

## Output bundle

```
/kaggle/working/output/
├── result_manifest.json   # job_id, method, status, metrics, training_summary, artifacts
├── summary.json           # method, iterations, durations, peak VRAM, metrics, failure
├── eval_metrics.json      # real ns-eval metrics, or nulls + the exact error
├── splat.ply              # splatfacto export (absent for nerfacto)
└── logs/                  # ns-train / ns-eval / ns-export logs
```

`result_manifest.json` uses the shape of `run_experiments.run_experiment`
(engine `ResultManifest` fields). Its `artifacts[].relative_path` entries point
at files that actually exist in the bundle, which is what the app's
`POST /api/v1/projects/{id}/runs/import` validates.

The worker downloads only the metadata files by default. The manifest still
lists every artifact: ones not on disk appear in the app as
`cached: false, fetchable: true` and are pulled one at a time when the user
fetches them from the run's artifacts list.

## Working directory cleanup

A pushed Kaggle kernel saves its whole working directory as output. Left alone
that is the 7.8 GB GPU venv, the repo checkout, the extracted capture, prepared
images/video frames, COLMAP data and training runs: tens of thousands of files
whose download and listing time out even when filtering to a few files.

So after the output bundle is written and fsynced, the driver deletes every
entry in `--work-dir` except the output directory, in this order: `runs/`,
`data/`, `input/` (the extracted `bundle.zip`), `ThreeDee/` (checkout including
`.venv-gpu`) and then any other leftover entry. The output dir is never a
deletion target; each deletion is guarded (an error is logged and skipped) and
logs the bytes it freed. The saved kernel output is therefore just the bundle
above.

Because the process is running from the venv it just deleted, it finishes with
`os._exit(returncode)` after flushing stdout/stderr: normal interpreter
shutdown would run atexit handlers and module teardown against missing files.

Set `THREEDEE_KEEP_WORKING_DIR=1` to skip the cleanup when debugging.

## How the app pushes it

The app-side client is `backend/app/services/kaggle_executor.py` (it uses the
official `kaggle` package with `KAGGLE_USERNAME` / `KAGGLE_KEY` from the
environment; the driver never sees the credentials):

1. `ensure_dataset(slug, files_dir)` writes `dataset-metadata.json` and uploads
   the folder containing `bundle.zip` (config.json + images inside) as a private
   Kaggle dataset.
2. Fill `kernel-metadata.json` from `kernel-metadata.template.json`: `id`
   (`<username>/<kernel-slug>`), `title`, and `dataset_sources`
   (`<username>/<dataset-slug>`). `code_file` stays `driver.py`.
3. `push_kernel(kernel_dir)` forces `enable_gpu` / `enable_internet` true and
   calls `kernels_push`.
4. `get_kernel_status(kernel_ref)` is polled until the kernel is `COMPLETE`
   (or `ERROR`, with Kaggle's failure message recorded).
5. `download_kernel_output(kernel_ref, dest_dir)` fetches only the small
   metadata by default (`KERNEL_OUTPUT_METADATA_PATTERN`: `result_manifest.json`,
   `summary.json`, `eval_metrics.json`, logs). The heavy artifacts - the
   Gaussian `.ply` above all - stay on Kaggle and are fetched on demand from the
   run's artifacts list in the UI (`POST /api/v1/runs/{id}/artifacts/{name}/fetch`).
   Set `KAGGLE_DOWNLOAD_ALL_ARTIFACTS=true` to download everything up front.
   The downloaded metadata is what the app imports into the run; external
   bundles still go through `POST /api/v1/projects/{id}/runs/import` with
   `{"source_dir": "<bundle-name>"}` (the bundle must live under the backend's
   `<STORAGE_ROOT>/imports`). Only files the manifest references are copied and
   only measured metrics are stored.

## Known limits

- `setup_gpu_env.py` targets Python 3.11 and installs into `.venv-gpu`; set
  `SCENE_ENGINE_GPU_PYTHON` if the Kaggle image needs a specific interpreter.
- COLMAP runs on CPU in a headless kernel (GPU SIFT is disabled when `DISPLAY`
  is unset), so large captures are slow; use `stride`/`max_side` to bound it.
- The kernel timeout is bounded by Kaggle; `--timeout` only bounds the
  training/eval subprocesses.
