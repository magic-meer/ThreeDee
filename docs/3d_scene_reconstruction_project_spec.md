# General-Purpose 3D Scene Reconstruction
## Project Specification, Architecture Decisions, and Implementation Plan

**Project type:** Academic ANN / Deep Learning semester project  
**Primary goal:** Reconstruct navigable 3D scenes from user-provided videos or sets of images, then compare NeRF and 3D Gaussian Splatting (3DGS).  
**Architecture status:** Finalized  
**Document audience:** Local AI coding agent, student development team, and project supervisor  
**Document version:** 1.0  
**Date:** 9 December 2026

---

# 1. Executive summary

Build a local-first application that accepts a video or a set of photographs of a mostly static real-world scene and produces a viewable 3D reconstruction. The system will support two principal reconstruction approaches:

1. **NeRF baseline:** Nerfstudio `nerfacto`.
2. **3D Gaussian Splatting baseline:** Nerfstudio `splatfacto` (using its gsplat backend).

The project will also contain a small **Tiny NeRF implemented directly in PyTorch** as an educational/research component. Tiny NeRF is not intended to replace the full-scale Nerfstudio baseline. It demonstrates the core NeRF mathematics and provides a controlled environment for small experiments.

This is a **per-scene reconstruction pipeline**, not a single pretrained model that generalizes to every scene. Every uploaded scene goes through its own preprocessing, camera-pose estimation or pose import, and model training. A new scene therefore requires its own reconstruction run.

The web application provides project management, uploads, job orchestration, progress reporting, results, comparisons, and a viewer experience. The reconstruction engine must remain independently executable through a command-line interface and must not depend on the frontend, FastAPI, or SQLite.

## 1.1 Final technology decisions

| Area | Decision |
|---|---|
| Frontend | React + TypeScript + Vite |
| UI components | shadcn/ui + Tailwind CSS |
| Backend API | Python + FastAPI |
| Database | SQLite |
| Background processing | Separate Python worker process; subprocess-based engine execution |
| Viewer | Hybrid: Nerfstudio Viewer for development/inspection, application-integrated viewer for final results |
| Deployment | Local-first; no mandatory cloud service |
| File storage | Local filesystem, outside the SQLite database |
| API communication | REST + WebSocket progress, with polling fallback |
| Python package management | `uv` for the application/worker environment |
| Frontend package management | `pnpm` |
| Reconstruction framework | Nerfstudio |
| NeRF baseline | Nerfstudio `nerfacto` |
| 3DGS baseline | Nerfstudio `splatfacto` + gsplat |
| Educational model | Custom Tiny NeRF in PyTorch |
| Camera pose / SfM | COLMAP, normally invoked through Nerfstudio's processing workflow |
| Video and image utilities | FFmpeg and OpenCV |
| Version control | Git; GitHub may be used for source code only |

**Important environment boundary:** Nerfstudio and its CUDA/PyTorch dependencies can be difficult to combine with a general-purpose API environment. Keep the reconstruction runtime isolated from the FastAPI environment. The worker invokes a configured engine executable, environment, or container. Do not install every dependency into one Python environment merely for convenience.

---

# 2. Problem statement and project boundaries

## 2.1 Problem

A collection of overlapping photographs or frames from a video contains multiple 2D observations of the same physical scene. The system should estimate camera parameters and scene representation, optimize a 3D representation, and render views from camera positions not necessarily present in the input.

The project investigates two different scene representations:

- **NeRF:** a learned continuous radiance field queried along camera rays and rendered using volume rendering.
- **3DGS:** a scene represented by a collection of 3D Gaussians projected and rasterized into image space.

The application should make it possible to run both approaches on the same prepared scene and compare their reconstruction quality and computational behavior.

## 2.2 In scope

- Accept one video or a folder of images per reconstruction.
- Validate and store uploaded media.
- Extract video frames and optionally filter near-duplicate or blurry frames.
- Estimate camera poses and sparse geometry using COLMAP, or import already available camera poses where supported.
- Normalize prepared datasets to a documented internal representation.
- Train Nerfacto and Splatfacto using the same prepared input views and compatible camera data.
- Implement Tiny NeRF in PyTorch.
- Track training and processing jobs, logs, errors, and outputs.
- Render or view completed reconstructions.
- Compare methods using quantitative metrics and recorded system measurements.
- Run experiments on public and self-captured scenes.
- Provide a local web interface and an independent CLI.

## 2.3 Out of scope for the first release

- A universal model that reconstructs arbitrary scenes without per-scene optimization.
- Real-time capture-to-reconstruction on a phone.
- Dynamic-scene reconstruction or consistent reconstruction of moving people, vehicles, foliage, or other non-static objects.
- Production multi-user authentication and remote hosting.
- Distributed multi-GPU training.
- Automatic semantic understanding, object recognition, or scene editing.
- Guaranteed mesh generation from every method.
- Guaranteed operation on CPU-only hardware for full Nerfacto or Splatfacto training.

These may be future extensions, not MVP requirements.

## 2.4 Core assumptions and limitations

- Input scenes are mostly static during capture.
- Images have sufficient overlap, sharpness, exposure consistency, and viewpoint variation.
- COLMAP may fail on low-texture, reflective, repetitive, motion-blurred, or very dark scenes.
- A successful camera reconstruction is a prerequisite for reliable training in the normal video/image workflow.
- Full-scale training is expected to require a supported GPU for practical runtimes. The system must detect available hardware and report limitations rather than silently attempting an unsuitable run.
- A failed scene reconstruction is a valid outcome to record and diagnose; the application must not manufacture a successful result.

---

# 3. Research objectives and questions

## 3.1 Objectives

1. Design a general-purpose pipeline for converting videos and image sets into 3D scene reconstructions.
2. Implement a simplified Tiny NeRF from first principles using PyTorch.
3. Integrate a full-scale NeRF baseline using Nerfstudio Nerfacto.
4. Integrate a 3D Gaussian Splatting baseline using Nerfstudio Splatfacto.
5. Compare reconstruction quality and computational performance under controlled conditions.
6. Build a local application that makes the pipeline usable and its results inspectable.
7. Document failure cases, dataset limitations, and reproducible experimental settings.

## 3.2 Research questions

- How do Nerfacto and Splatfacto compare in image reconstruction quality on the selected scenes?
- How do their training times and rendering performance differ?
- How does scene complexity affect quality, training time, memory use, and output size?
- Do the relative results differ between indoor and outdoor scenes?
- How does reducing the number of input frames affect reconstruction quality and runtime?
- How do Tiny NeRF design choices (positional encoding and samples per ray) affect learning on a small controlled scene?

## 3.3 Hypotheses to investigate, not assume

- Splatfacto may provide faster interactive rendering because it uses explicit Gaussian rasterization.
- Nerfacto may provide a useful quality/robustness baseline for real captures.
- Reducing the number of input views may reduce preprocessing and training costs but can reduce coverage and reconstruction quality.
- Scene type and capture quality may influence both methods substantially.

These are hypotheses. The report must use measured results and must not present them as proven before experiments.

---

# 4. System architecture

## 4.1 High-level architecture

```text
┌──────────────────────────────────────────────────────────────┐
│                     React + TypeScript                       │
│  Projects | Upload | Settings | Jobs | Viewer | Comparison   │
└───────────────────────────────┬──────────────────────────────┘
                                │ REST + WebSocket
┌───────────────────────────────▼──────────────────────────────┐
│                         FastAPI                               │
│  Routes | Validation | Project Service | Job Service         │
└───────────────┬───────────────────────────────┬──────────────┘
                │                               │
        ┌───────▼────────┐              ┌───────▼──────────────┐
        │    SQLite      │              │ Local File Storage   │
        │ Metadata only  │              │ uploads / datasets   │
        │ projects/jobs  │              │ checkpoints / exports│
        └────────────────┘              └──────────────────────┘
                                                ▲
                                                │
                                  ┌─────────────┴─────────────┐
                                  │       Python Worker       │
                                  │ Queue polling / lifecycle │
                                  │ logs / status / cancel    │
                                  └─────────────┬─────────────┘
                                                │ Engine Adapter
                         ┌──────────────────────┼──────────────────────┐
                         │                      │                      │
                  ┌──────▼──────┐       ┌───────▼──────┐       ┌───────▼──────┐
                  │ Preprocess  │       │ Nerfstudio   │       │ Tiny NeRF    │
                  │ FFmpeg      │       │ Nerfacto     │       │ PyTorch      │
                  │ OpenCV      │       │ Splatfacto   │       │ from scratch │
                  │ COLMAP      │       │ gsplat       │       │              │
                  └─────────────┘       └──────────────┘       └──────────────┘
                                                │
                                  ┌─────────────▼─────────────┐
                                  │ Outputs / Metrics / Logs  │
                                  │ checkpoints / renders     │
                                  │ PLY exports / JSON reports│
                                  └───────────────────────────┘
```

## 4.2 Architectural principles

1. **Engine independence:** reconstruction algorithms must not import FastAPI, SQLAlchemy models, or frontend code.
2. **Adapter boundary:** the application communicates with engines through a stable job specification and result manifest.
3. **Filesystem for large data:** videos, images, checkpoints, renders, and PLY files must not be stored as SQLite blobs.
4. **SQLite for metadata:** projects, datasets, runs, status, settings, metrics, and output references.
5. **Long-running work is asynchronous:** HTTP requests must never wait for a full reconstruction to finish.
6. **Reproducibility:** each run stores the method, configuration, input dataset identity, software versions, device information, and timestamps.
7. **No fabricated progress:** progress values must come from actual process output, known stages, or explicitly labelled estimates.
8. **Fail explicitly:** missing dependencies, unsupported devices, COLMAP failures, and invalid data must become actionable errors.
9. **Local-first:** no account, cloud storage, external database, or hosted inference service is required.
10. **Incremental delivery:** get one end-to-end scene working before adding advanced experiments or visual polish.

## 4.3 Process model

Run at least three logical processes during normal application use:

- **Frontend development/server process**
- **FastAPI process**
- **Worker process**

The worker is a separate process so a training crash, CUDA failure, or long-running subprocess does not block API requests. The worker can launch engine subprocesses with explicit argument lists and environment configuration.

For the initial single-user local application, SQLite-backed job claiming is sufficient. Do not introduce Celery, Redis, Kafka, or a distributed task queue in the MVP.

---

# 5. Repository and module structure

Use a monorepo with clear boundaries. The exact names can be adjusted, but preserve the separation.

```text
scene-reconstruction/
├── README.md
├── SPECIFICATION.md
├── AGENTS.md
├── .gitignore
├── .env.example
├── pyproject.toml                 # application / worker dependencies
├── uv.lock
├── pnpm-workspace.yaml
│
├── apps/
│   └── web/
│       ├── package.json
│       ├── vite.config.ts
│       ├── tsconfig.json
│       └── src/
│           ├── app/
│           ├── pages/
│           ├── components/
│           ├── features/
│           │   ├── projects/
│           │   ├── upload/
│           │   ├── reconstructions/
│           │   ├── viewer/
│           │   └── comparison/
│           ├── lib/
│           └── services/
│
├── backend/
│   └── app/
│       ├── main.py
│       ├── api/
│       │   ├── routes/
│       │   └── websocket.py
│       ├── core/
│       │   ├── config.py
│       │   ├── logging.py
│       │   └── paths.py
│       ├── db/
│       │   ├── session.py
│       │   ├── models.py
│       │   └── migrations/
│       ├── schemas/
│       ├── services/
│       │   ├── project_service.py
│       │   ├── upload_service.py
│       │   ├── reconstruction_service.py
│       │   └── job_service.py
│       └── main.py
│
├── worker/
│   ├── main.py
│   ├── queue.py
│   ├── executor.py
│   ├── process_runner.py
│   └── stages/
│
├── engine/                         # independent reconstruction package
│   ├── pyproject.toml              # may define a separate environment
│   ├── README.md
│   ├── cli/
│   │   └── main.py
│   ├── contracts/
│   │   ├── job.py
│   │   ├── dataset.py
│   │   └── result.py
│   ├── preprocessing/
│   │   ├── video.py
│   │   ├── image_validation.py
│   │   ├── frame_selection.py
│   │   └── dataset_adapter.py
│   ├── camera/
│   │   ├── colmap.py
│   │   └── validation.py
│   ├── methods/
│   │   ├── base.py
│   │   ├── nerfacto.py
│   │   ├── splatfacto.py
│   │   └── tiny_nerf/
│   │       ├── model.py
│   │       ├── positional_encoding.py
│   │       ├── rays.py
│   │       ├── sampling.py
│   │       ├── volume_rendering.py
│   │       ├── train.py
│   │       └── render.py
│   ├── evaluation/
│   │   ├── image_metrics.py
│   │   ├── performance.py
│   │   └── report.py
│   └── tests/
│
├── shared/
│   └── schemas/                     # JSON schema / API contract fixtures
│
├── datasets/
│   ├── README.md
│   └── .gitkeep
│
├── storage/                         # runtime data; ignored by Git
│   ├── uploads/
│   ├── datasets/
│   ├── runs/
│   ├── exports/
│   └── logs/
│
├── experiments/
│   ├── configs/
│   ├── manifests/
│   └── results/
│
├── docs/
│   ├── architecture.md
│   ├── dataset-guide.md
│   ├── experiment-protocol.md
│   ├── troubleshooting.md
│   └── user-guide.md
│
└── scripts/
    ├── check_environment.py
    ├── download_dataset.py
    └── verify_installation.py
```

The engine must be runnable without importing `backend` or `apps`. It may be installed as a separate Python package/environment. The worker communicates with it using a versioned JSON job file and a versioned result manifest.

---

# 6. Reconstruction engine design

## 6.1 Common engine contract

Every method adapter must implement a common interface conceptually equivalent to:

```python
class ReconstructionMethod:
    name: str

    def validate(self, job, environment) -> ValidationReport:
        ...

    def train(self, job, callbacks) -> ResultManifest:
        ...

    def evaluate(self, job, result) -> EvaluationReport:
        ...

    def export(self, job, result, output_dir) -> list[Artifact]:
        ...
```

This is an architectural contract, not a requirement to force all third-party libraries into one inheritance hierarchy. Adapters can use composition and subprocess execution.

A job specification should include:

- `schema_version`
- `job_id`
- `project_id`
- `dataset_id`
- `method` (`nerfacto`, `splatfacto`, or `tiny_nerf`)
- `dataset_path`
- `output_dir`
- `config`
- `evaluation_config`
- `device_policy`
- `created_at`

A result manifest should include:

- `schema_version`
- `job_id`
- `method`
- `status`
- `started_at`, `finished_at`
- `input_manifest`
- `software_versions`
- `hardware_info`
- `training_summary`
- `metrics`
- `artifacts`
- `warnings`
- `failure` when unsuccessful

Do not place absolute machine-specific paths in committed example configs. Runtime manifests may contain resolved local paths.

## 6.2 Input pipeline

Supported input types:

- One video file.
- A directory or archive containing images.
- A prepared Nerfstudio-compatible dataset with camera metadata, if validation passes.

Processing stages:

1. Validate file type, size, count, and readable content.
2. Copy or safely extract inputs into a unique project dataset directory.
3. For video, extract frames using FFmpeg or the Nerfstudio processing command.
4. Optionally select frames based on interval, blur score, or image similarity.
5. Validate image dimensions and detect obviously unusable inputs.
6. Estimate camera poses and sparse points with COLMAP when poses are not supplied.
7. Convert or validate camera metadata and image references.
8. Produce a normalized dataset manifest.
9. Mark the dataset ready only after required checks pass.

Do not assume that every benchmark dataset should be run through COLMAP. Some public datasets already include calibrated camera poses and scene-specific metadata. Implement dataset adapters and preserve the original camera metadata where valid. Verify coordinate conventions, image splits, camera models, and license terms for each dataset.

## 6.3 Video frame extraction and selection

Provide configurable options:

- Target maximum frame count.
- Uniform temporal sampling.
- Optional blur filtering.
- Optional near-duplicate filtering.
- Maximum input image dimension / resize policy.
- Preserve originals; write processed images to a separate directory.

For the research frame-count experiment, derive subsets from a common ordered candidate set. Use deterministic selection and save the selected filenames in an experiment manifest. Do not independently choose arbitrary frames for each method.

Frame filtering must be transparent: record how many frames were extracted, rejected, and retained, and why.

## 6.4 Camera poses and COLMAP

Use COLMAP for Structure-from-Motion on custom video/image captures when no valid poses are supplied. Nerfstudio's custom-data workflow uses COLMAP and FFmpeg for normal image/video preparation. It provides `ns-process-data images` and `ns-process-data video` workflows.

The pipeline must:
- Preserve COLMAP logs and reconstruction outputs.
- Check that enough images registered successfully.
- Detect empty or incomplete reconstructions.
- Report registered-image count and total-image count.
- Keep a copy of the camera/reconstruction metadata used for training.
- Validate camera intrinsics and extrinsics before conversion.
- Handle coordinate-system conversion explicitly; never silently flip axes or assume two tools share the same convention.

Nerfstudio documents OpenGL/Blender-style camera axes and notes that COLMAP/OpenCV conventions differ. Implement conversions in one tested adapter and add unit tests with known transforms.

## 6.5 Nerfacto adapter

Use Nerfstudio's `nerfacto` as the primary full-scale NeRF baseline.

Responsibilities:
- Validate Nerfstudio environment and method availability.
- Verify dataset path and camera metadata.
- Construct a command using an argument list, not a shell-concatenated string.
- Run training in the configured reconstruction environment.
- Capture stdout/stderr and parse useful progress information.
- Preserve the Nerfstudio config and checkpoints.
- Record training duration, device, versions, and final checkpoint.
- Run evaluation and render exports where supported.
- Write a result manifest even on failure.

Initial defaults should use the standard Nerfacto configuration. Expose a small, documented subset of tunable parameters rather than exposing every CLI flag in the first UI.

## 6.6 Splatfacto adapter

Use Nerfstudio's `splatfacto` as the primary 3DGS baseline, backed by gsplat.

Responsibilities are parallel to the Nerfacto adapter. Use the same prepared input views and camera data for paired comparisons. Preserve the method's exact configuration and output files.

Splatfacto benefits from COLMAP sparse geometry for Gaussian initialization in the standard workflow. The official documentation gives an indicative memory figure of about 6 GB for default `splatfacto` and about 12 GB for `splatfacto-big`; actual requirements depend on data, resolution, versions, and configuration. Start with default `splatfacto`, not `splatfacto-big`.

Export a Gaussian PLY where supported and register it as an artifact. Do not promise that Splatfacto automatically creates a conventional mesh.

## 6.7 Tiny NeRF implementation

Implement a deliberately small NeRF in PyTorch to demonstrate the underlying method. This is a separate research module, not a wrapper around Nerfstudio.

Required components:

1. **Positional encoding:** map coordinates and viewing directions into sinusoidal features using configurable frequency bands.
2. **Ray generation:** derive camera rays from camera intrinsics and camera-to-world transforms.
3. **Sampling:** sample points along rays between near and far bounds; initially use stratified sampling.
4. **Neural field:** MLP predicts density and RGB (or uses a documented density/RGB head arrangement).
5. **Volume rendering:** convert densities to alpha/transmittance/weights and composite RGB values.
6. **Training:** image reconstruction loss, initially MSE, optimized using Adam.
7. **Evaluation:** calculate PSNR from held-out views.
8. **Checkpointing:** save model parameters, optimizer state, configuration, and training step.
9. **Rendering:** render a target camera pose and save an image.

Educational experiments:
- Positional encoding enabled vs disabled.
- Number of encoding frequencies.
- Number of samples per ray.
- Training steps / learning rate where compute allows.

Start Tiny NeRF on the NeRF Synthetic Lego scene, which has known camera poses and is useful for controlled development. Only attempt real captures after the synthetic implementation is correct. Do not claim that a small educational model is equivalent in quality or speed to Nerfacto.

## 6.8 Engine command-line interface

Provide a stable CLI so the engine can run without the web application. Example commands:

```bash
# Inspect dependencies and device availability
scene-engine doctor

# Validate an input dataset
scene-engine validate-dataset --data /path/to/scene

# Prepare a video or image set
scene-engine prepare --input /path/to/input --output /path/to/processed

# Run a method
scene-engine run --method nerfacto --data /path/to/processed --output /path/to/run

scene-engine run --method splatfacto --data /path/to/processed --output /path/to/run

scene-engine run --method tiny-nerf --data /path/to/lego --output /path/to/run

# Evaluate a completed run
scene-engine evaluate --run /path/to/run

# Inspect a result manifest
scene-engine inspect --run /path/to/run
```

The actual CLI framework and exact flags may be selected by the implementation agent. Commands above define expected capabilities, not a requirement to use a particular CLI library.

---

# 7. Backend specification

## 7.1 FastAPI responsibilities

FastAPI handles:
- Project and dataset metadata.
- Upload initiation and validation.
- Reconstruction run creation.
- Job status and cancellation requests.
- Result and artifact metadata.
- Comparison summaries.
- WebSocket event delivery.
- Health and environment endpoints.

FastAPI must not perform training inside request handlers.

## 7.2 API endpoints

Use `/api/v1` as the API prefix.

### Health and environment

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | API and database health |
| GET | `/api/v1/system/info` | CPU, RAM, GPU, disk, and configured engine status |
| GET | `/api/v1/system/engine-check` | Check reconstruction engine availability |

### Projects

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/projects` | List projects |
| POST | `/api/v1/projects` | Create project |
| GET | `/api/v1/projects/{project_id}` | Project details |
| PATCH | `/api/v1/projects/{project_id}` | Update name/description |
| DELETE | `/api/v1/projects/{project_id}` | Delete project and optionally its files after confirmation |

### Datasets and uploads

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/v1/projects/{project_id}/datasets` | Create dataset/upload record |
| POST | `/api/v1/datasets/{dataset_id}/files` | Upload a file or image batch |
| GET | `/api/v1/datasets/{dataset_id}` | Dataset metadata and validation status |
| POST | `/api/v1/datasets/{dataset_id}/validate` | Validate dataset |
| POST | `/api/v1/datasets/{dataset_id}/prepare` | Queue preprocessing |
| GET | `/api/v1/datasets/{dataset_id}/manifest` | Retrieve normalized manifest |

For large uploads, support chunking or resumable upload only if needed after the basic upload path works. Enforce configurable upload limits and free-disk checks.

### Reconstruction runs

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/v1/projects/{project_id}/runs` | Create and queue a reconstruction run |
| GET | `/api/v1/runs` | List runs, optionally filtered by project |
| GET | `/api/v1/runs/{run_id}` | Run details and current state |
| POST | `/api/v1/runs/{run_id}/cancel` | Request cancellation |
| POST | `/api/v1/runs/{run_id}/retry` | Create a new attempt from saved config |
| GET | `/api/v1/runs/{run_id}/logs` | Read bounded log output |
| GET | `/api/v1/runs/{run_id}/artifacts` | List output artifacts |
| GET | `/api/v1/runs/{run_id}/metrics` | Evaluation and performance metrics |

### Comparisons

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/v1/comparisons` | Create a comparison between compatible runs |
| GET | `/api/v1/comparisons/{comparison_id}` | Comparison data and report |

### Live updates

- WebSocket: `/api/v1/ws/runs/{run_id}`
- Send structured events such as `stage_changed`, `progress`, `log`, `warning`, `completed`, `failed`, and `cancelled`.
- The client must fall back to polling `GET /runs/{run_id}` if the WebSocket disconnects.

## 7.3 Run lifecycle

Use explicit states:

```text
CREATED
   │
   ▼
QUEUED ───────────────► CANCELLED
   │
   ▼
VALIDATING
   │
   ▼
PREPROCESSING
   │
   ▼
TRAINING
   │
   ▼
EVALUATING
   │
   ▼
EXPORTING
   │
   ▼
COMPLETED

Any active state ───► FAILED
Any cancellable state ───► CANCELLING ───► CANCELLED
```

Persist state transitions and timestamps. Validate allowed transitions in the job service. A process exit code of zero alone is not enough to mark a run complete: required output artifacts and a valid result manifest must also exist.

## 7.4 Progress model

Represent progress as:
- Overall stage.
- Stage-specific progress when measurable.
- Human-readable message.
- Optional current step / total steps.
- Timestamp.

Do not invent percentage progress when the underlying tool does not expose it. In that case, show the active stage and elapsed time, with an explicitly indeterminate progress indicator.

## 7.5 Worker behavior

The worker must:
- Poll or claim the next queued job transactionally.
- Ensure a job is claimed by only one worker.
- Write a worker heartbeat.
- Load the versioned job JSON.
- Validate paths and configuration.
- Launch the engine process with a controlled environment.
- Stream logs to a run log file and structured event channel.
- Detect cancellation and terminate child processes gracefully, then forcefully after a timeout.
- Record exit code, duration, failure details, and result manifest.
- Recover stale jobs after a worker crash using heartbeat/lease expiry.
- Never delete a partially completed run automatically.
- Enforce a configurable maximum number of simultaneous GPU jobs; default to one.

MVP can run a single worker. Design the queue schema so a second worker does not accidentally claim the same job, but do not build distributed scheduling now.

---

# 8. Database and storage design

## 8.1 SQLite

Use SQLAlchemy 2.x (or a similarly maintained ORM) and Alembic migrations. SQLite stores metadata only.

Suggested tables:

### `projects`
- `id` (UUID or stable string primary key)
- `name`
- `description`
- `created_at`
- `updated_at`

### `datasets`
- `id`
- `project_id`
- `name`
- `source_type` (`video`, `images`, `prepared_dataset`)
- `storage_path`
- `manifest_path`
- `status`
- `image_count`
- `width`, `height` where uniform
- `created_at`
- `validation_report_json`

### `runs`
- `id`
- `project_id`
- `dataset_id`
- `method`
- `status`
- `config_json`
- `job_spec_path`
- `result_manifest_path`
- `output_path`
- `log_path`
- `progress_json`
- `error_json`
- `worker_id`
- `heartbeat_at`
- `created_at`, `started_at`, `finished_at`

### `artifacts`
- `id`
- `run_id`
- `kind` (`checkpoint`, `render`, `point_cloud`, `gaussian_ply`, `config`, `report`, `log`, etc.)
- `relative_path`
- `mime_type`
- `size_bytes`
- `created_at`

### `metrics`
- `id`
- `run_id`
- `name`
- `value`
- `unit`
- `split`
- `metadata_json`

### `comparisons`
- `id`
- `project_id`
- `title`
- `run_ids_json`
- `report_path`
- `created_at`

Use foreign keys and indexes for common lookups. Enable SQLite foreign-key enforcement. Use WAL mode if appropriate for concurrent API/worker access. Keep transactions short; never hold a database transaction open while training.

## 8.2 Filesystem layout

Runtime data should be rooted at a configurable directory, defaulting to `./storage` during development:

```text
storage/
├── uploads/{dataset_id}/original/
├── datasets/{dataset_id}/
│   ├── images/
│   ├── colmap/
│   ├── transforms.json
│   └── dataset_manifest.json
├── runs/{run_id}/
│   ├── job.json
│   ├── logs/
│   ├── engine/
│   ├── renders/
│   ├── exports/
│   └── result_manifest.json
└── comparisons/{comparison_id}/
    └── report.json
```

Store relative paths in the database where practical. Resolve them against the configured storage root and reject path traversal. Never trust a client-supplied filesystem path.

---

# 9. Frontend specification

## 9.1 UI stack

- React + TypeScript + Vite.
- Tailwind CSS.
- shadcn/ui components.
- React Router or another small routing library.
- TanStack Query for server state and cache invalidation.
- A typed API client generated from or aligned with FastAPI's OpenAPI schema.
- WebSocket client for live job updates.

Do not add a large state-management framework unless the implementation demonstrates a real need.

## 9.2 Required screens

### A. Dashboard / projects
- List projects.
- Create a project.
- Show recent datasets and runs.
- Show run status and quick links to results.

### B. Project detail
- Project description.
- Dataset list.
- Reconstruction run history.
- Start a new run.

### C. Upload and dataset preparation
- Upload video or multiple images.
- Show upload progress.
- Configure frame extraction / image resize options.
- Validate dataset and show image count, dimensions, and camera reconstruction summary.
- Display actionable COLMAP/data validation errors.

### D. Reconstruction settings
- Select method: Nerfacto, Splatfacto, Tiny NeRF (Tiny NeRF only for supported datasets).
- Choose a prepared dataset.
- Choose a named quality preset.
- Show estimated hardware suitability based on detected environment, not fabricated runtime predictions.
- Advanced settings should be limited and documented.
- Explain that a run is scene-specific and may take substantial time.

### E. Processing / run detail
- Current stage and status.
- Stage-specific or indeterminate progress.
- Elapsed time.
- Live logs with bounded history.
- Cancel action.
- Clear failure reason and troubleshooting hints.

### F. 3D viewer
- Load a completed reconstruction.
- Provide a method-appropriate viewer.
- Initially embed or link to the Nerfstudio Viewer for inspection where practical.
- For final application experience, support an integrated viewer:
  - Gaussian PLY: use a compatible Three.js Gaussian splat viewer / renderer.
  - Nerfacto: use exported render trajectories/images initially; add a native radiance-field viewer only if a reliable integration is available.
- Do not imply that one viewer can directly load every method's raw checkpoint format.
- Provide orbit/navigation controls where supported, screenshot capture, and artifact download.

### G. Comparison and results
- Select two or more compatible runs.
- Show side-by-side renders from the same evaluation camera poses.
- Show PSNR, SSIM, LPIPS where available.
- Show training time, rendering FPS, peak GPU memory, peak RAM, and output size where measured.
- Clearly label missing metrics; do not replace them with zero.
- Display run configurations and dataset identity for reproducibility.

## 9.3 UX principles

- Research-oriented, clean, responsive desktop-first interface.
- Make long-running work status obvious.
- Distinguish queued, running, completed, failed, and cancelled states.
- Avoid decorative metrics that are not actually measured.
- Keep advanced algorithm settings out of the way of the default workflow.
- Explain errors in plain language and provide the raw log for debugging.

---

# 10. Viewer architecture

The selected viewer strategy is hybrid.

## Phase 1: dependable inspection
- Keep Nerfstudio's own viewer available for Nerfacto and Splatfacto runs.
- Store the viewer URL/session metadata only when a viewer process is actually running.
- Provide exported images and videos as a fallback when interactive viewing is unavailable.

## Phase 2: integrated result viewer
- For Splatfacto, export a Gaussian PLY and render it using a compatible browser-side Gaussian splat viewer.
- For Nerfacto, support generated evaluation renders and camera trajectories first. Investigate a native browser renderer as a separate technical task.
- A common application viewer shell can display method-specific renderers behind a shared interface.

Do not spend the early project weeks building a custom WebGL renderer. First prove the reconstruction pipeline and obtain real model outputs.

---

# 11. Evaluation and experimental methodology

## 11.1 Metrics

| Metric | What it measures | Notes |
|---|---|---|
| PSNR | Pixel-level reconstruction fidelity | Higher is better; report in dB |
| SSIM | Structural similarity | Higher is better |
| LPIPS | Learned perceptual similarity | Lower is better; record model/backbone |
| Training time | Wall-clock time for training | Separate preprocessing time from training |
| Rendering FPS | Interactive/render throughput | Record resolution, device, renderer, and measurement procedure |
| Peak GPU memory | Maximum GPU memory used | Report tool and measurement method |
| Peak system RAM | Maximum process/system RAM | Report measurement method |
| Model/output size | Storage footprint | Distinguish checkpoint and exported asset size |

Use the same held-out camera views and image resolution when comparing methods. Ensure metric implementations use the same image alignment, color handling, and evaluation split. Do not compare metrics produced under incompatible settings.

## 11.2 Dataset plan

### Primary benchmark: Mip-NeRF 360
Start with four scenes:
- Garden (outdoor)
- Bicycle (outdoor)
- Kitchen (indoor)
- Room (indoor)

This gives two indoor and two outdoor scenes for a manageable initial comparison. Verify the official dataset's license, provided camera metadata, train/test conventions, and any method-specific adapter requirements before use.

### Development dataset: NeRF Synthetic
- Start with Lego for Tiny NeRF development and correctness tests.
- Use the provided camera poses and splits.
- Do not treat synthetic results as equivalent to real-world results.

### Optional benchmark: Tanks and Temples
- Add one or two scenes only after the main pipeline is stable.
- Verify availability, licensing, camera metadata, and compatibility before committing to it.

### Custom captures
Target four short captures if time and compute permit:
1. Indoor room.
2. Outdoor street or courtyard.
3. Natural garden/green space.
4. Building/architectural scene.

Start with two custom captures for the MVP. Expand to four only if preprocessing and training time allow. Capture overlapping views with slow camera movement, consistent exposure, sharp images, and a mostly static scene.

Dataset pages:
- Mip-NeRF 360: https://jonbarron.info/mipnerf360/
- Tanks and Temples: https://www.tanksandtemples.org/
- NeRF Synthetic / original NeRF project: https://www.matthewtancik.com/nerf

The implementation must not automatically download large datasets without explicit user action. Provide a dataset guide and a script that reports expected disk requirements before downloading.

## 11.3 Fair comparison protocol

For each paired Nerfacto/Splatfacto experiment:
- Use the same source scene.
- Use the same selected input images.
- Use the same valid camera poses and camera intrinsics.
- Use the same train/evaluation split where the dataset supports it.
- Use the same evaluation camera poses and image resolution.
- Record any method-specific preprocessing or unsupported options.
- Record exact software versions and configurations.
- Repeat runs when feasible; if only one run is possible, state that limitation.
- Separate camera reconstruction/preprocessing time from model training time.
- Do not compare a method trained on more views against another trained on fewer views without explicitly labelling the difference.

Some datasets supply camera poses and splits; others require COLMAP. Build adapters rather than assuming all sources share one format. For custom captures, derive a single processed dataset and use that for both methods.

## 11.4 Ablation studies

Priority order:

1. **Input frame count:** 25, 50, 100, and 200 frames where the scene has enough source frames.
2. **Scene type:** indoor vs outdoor.
3. **Input resolution:** 480p, 720p, and 1080p only where source resolution and hardware allow.
4. **Tiny NeRF positional encoding:** enabled vs disabled.
5. **Tiny NeRF encoding frequencies and samples per ray.**

Use deterministic subsets and save each experiment's manifest. If compute is insufficient, reduce the number of scenes or ablation points and document the reason. Do not quietly change the protocol after seeing results.

## 11.5 Experiment records

Every experiment must have a machine-readable manifest containing:
- experiment ID
- scene/dataset ID
- method
- input image list or subset hash
- train/evaluation split
- resolution
- configuration
- seed where supported
- framework/library versions
- hardware and device
- preprocessing duration
- training duration
- evaluation duration
- metrics
- warnings and failure notes

Generate a CSV or JSON summary for analysis and report writing.

---

# 12. Hardware, runtime, and deployment

## 12.1 Hardware detection

Implement `scene-engine doctor` and `/api/v1/system/info` to detect:
- OS and architecture.
- Python version.
- CPU model and logical cores.
- System RAM.
- Available disk space.
- NVIDIA GPU presence, model, VRAM, and driver where available.
- PyTorch version and CUDA availability in the reconstruction environment.
- COLMAP and FFmpeg availability.
- Nerfstudio method availability.

Never assume that a GPU exists or that the API's Python environment is the same as the reconstruction environment.

## 12.2 Runtime profiles

Support named runtime profiles:

- `local_gpu`: run the reconstruction engine on a compatible local GPU.
- `external_engine`: invoke a configured separate environment or remote/local container command.
- `cpu_development`: run data validation, preprocessing where supported, Tiny NeRF experiments, and tests; do not promise practical full-scale Nerfacto/Splatfacto training.

The first release is local-first. Cloud GPU execution is not required. If later added, it must be an optional engine target with explicit data transfer and privacy implications.

## 12.3 Dependency isolation

Keep separate dependency manifests for:
- Frontend.
- API/worker.
- Reconstruction engine.

Pin tested versions for Python, PyTorch, CUDA-related dependencies, Nerfstudio, gsplat, COLMAP, and frontend packages. Do not blindly install the latest versions on every run. The implementation agent must perform a clean-environment installation test and record the working matrix in `docs/environment.md`.

The official Nerfstudio installation documentation describes GPU-oriented installation paths and a Docker option. Treat the upstream installation guide as authoritative for the selected version; do not copy an old CUDA/PyTorch combination without validating it against current requirements.

## 12.4 Local startup

Provide one documented development workflow, for example:

```bash
# Terminal 1: API
uv run uvicorn backend.app.main:app --reload

# Terminal 2: worker
uv run python -m worker.main

# Terminal 3: frontend
cd apps/web
pnpm install
pnpm dev
```

These are target commands; adjust module names if the implementation chooses a different packaging layout. The README must contain exact, tested commands for setup, migration, startup, tests, and shutdown.

---

# 13. Security, privacy, and reliability

Although this is a local single-user application, treat uploaded files as untrusted.

- Validate extension and actual file content; do not trust MIME type alone.
- Set maximum file size, image count, video duration, and archive expansion limits.
- Reject path traversal and unsafe archive entries.
- Generate server-side IDs and storage paths.
- Never execute user-supplied shell commands.
- Use subprocess argument arrays with `shell=False`.
- Restrict artifact serving to paths inside the configured storage root.
- Avoid exposing arbitrary local filesystem browsing through the API.
- Do not log secrets or unnecessary personal metadata.
- Keep user media local by default.
- Document that optional cloud execution would transfer input media to the selected provider.
- Handle worker crashes and interrupted jobs without corrupting database state.
- Use atomic writes for manifests and state snapshots.
- Do not delete raw uploads when a derived dataset is created unless the user explicitly requests deletion.

---

# 14. Testing and quality gates

## 14.1 Unit tests

- API schemas and validation.
- Run-state transition rules.
- Path resolution and traversal protection.
- Dataset manifest parsing.
- Camera coordinate conversion.
- Frame subset determinism.
- Tiny NeRF positional encoding shapes and values.
- Ray generation on a known camera.
- Volume rendering on a small deterministic example.
- Metric calculations on known images.
- Result manifest validation.

## 14.2 Integration tests

- Create project and dataset.
- Upload a small image set.
- Validate input.
- Prepare a tiny sample dataset.
- Queue a mock engine run.
- Worker claims and completes mock job.
- API returns correct run state and artifacts.
- Cancellation is handled.
- Worker restart recovers stale jobs.
- WebSocket events and polling fallback work.

Use a mock engine in CI; CI must not require a CUDA GPU.

## 14.3 End-to-end acceptance tests

At least one small real reconstruction must be completed manually or in a suitable GPU environment for each integrated method before declaring the corresponding feature complete.

### Tiny NeRF acceptance
- Runs on the synthetic Lego dataset.
- Produces a loss curve and checkpoint.
- Renders at least one held-out view.
- Produces a finite PSNR value.
- Has a reproducible command and saved configuration.

### Nerfacto acceptance
- Processes or loads one valid scene.
- Completes training in a compatible environment.
- Produces a valid checkpoint/config.
- Produces at least one evaluation render.
- Result manifest records versions and runtime.

### Splatfacto acceptance
- Uses the same prepared scene as the paired Nerfacto run.
- Completes training in a compatible environment.
- Produces a valid checkpoint and, where supported, Gaussian PLY export.
- Produces at least one evaluation render.
- Result manifest records versions and runtime.

### Application acceptance
- User can create a project and upload a scene.
- User can prepare/validate it.
- User can queue a run and see its real status.
- User can cancel a run.
- User can inspect logs and failure details.
- User can view completed output or fallback renders.
- User can compare compatible runs and inspect recorded metrics.

---

# 15. Milestones and delivery plan

A 12–14 week plan is proposed. Adjust to the course deadline, but preserve the dependency order.

| Phase | Target | Deliverable / exit condition |
|---|---|---|
| 1. Setup and feasibility | Week 1 | Repository, dependency isolation, environment doctor, one tiny Nerfstudio run in a supported environment |
| 2. Dataset pipeline | Weeks 2–3 | Video/image input, frame extraction, COLMAP processing, validated dataset manifest |
| 3. Tiny NeRF | Weeks 3–5 | From-scratch PyTorch implementation works on Lego and renders held-out views |
| 4. Nerfacto integration | Weeks 5–6 | Engine adapter completes one real/small scene |
| 5. Splatfacto integration | Weeks 6–7 | Engine adapter completes the same scene; paired outputs saved |
| 6. Evaluation | Weeks 8–9 | PSNR/SSIM/LPIPS pipeline and performance measurements |
| 7. Ablations | Week 10 | At least frame-count and indoor/outdoor experiments, scaled to available compute |
| 8. Application | Weeks 10–12 | React UI, FastAPI, SQLite, worker, upload, status, results, viewer integration |
| 9. Validation and report | Weeks 13–14 | Reproducible experiments, limitations, final report, demo |

## 15.1 MVP definition

The MVP is complete when:
1. A user can create a project.
2. A user can upload one short video or image set.
3. The system can prepare a valid dataset and camera poses.
4. The engine can run at least one of Nerfacto or Splatfacto end-to-end in a compatible GPU environment.
5. The worker reports real status and logs.
6. A completed result can be inspected.
7. Tiny NeRF runs separately on the synthetic development dataset.

Do not wait for the full UI before proving engine execution. A CLI-only baseline should be established first.

## 15.2 Critical early checkpoint

By the end of Week 2, prove:
- A clean reconstruction environment can be installed.
- One small scene can be processed.
- One Nerfacto training run can start and finish.
- One Splatfacto training run can start and finish, or a concrete blocker is documented.

If the available hardware cannot run these workloads, use a suitable external GPU environment for the experiment and retain local-first orchestration. Do not spend weeks polishing the UI before validating GPU feasibility.

---

# 16. AI coding agent instructions

The coding agent must follow these rules throughout implementation.

## 16.1 Work process

1. Read this specification and `AGENTS.md` before editing.
2. Inspect the existing repository before creating files.
3. Create a concise implementation plan with dependencies and acceptance criteria.
4. Work in small, testable increments.
5. After each increment, run relevant tests and report exact commands/results.
6. Keep architecture and API contracts documented.
7. Ask before making a major scope or technology change.
8. Do not overwrite user files or delete datasets/checkpoints without explicit approval.
9. If a dependency or upstream command has changed, verify it against the selected version's official documentation.
10. Keep a `docs/decisions.md` log for significant architecture decisions.

## 16.2 Non-negotiable engineering rules

- Do not implement the entire application as one large file.
- Do not couple the reconstruction engine to FastAPI.
- Do not train models in HTTP request handlers.
- Do not store images, videos, checkpoints, or PLY files in SQLite.
- Do not hardcode a user's home directory, GPU model, CUDA version, or absolute paths.
- Do not silently fall back from GPU to CPU for a long training job.
- Do not invent progress percentages, metrics, output files, or benchmark results.
- Do not claim an algorithm is integrated until a real run has been completed.
- Do not fake a 3D viewer with a static image while labelling it interactive.
- Do not make every optional feature a prerequisite for the MVP.
- Do not add Redis/Celery or a remote database without a demonstrated requirement.
- Do not automatically download large datasets.
- Do not commit raw datasets, generated checkpoints, model weights, or large renders.
- Keep generated files under the configured storage root.
- Use type hints, structured logging, clear errors, and tests for important transformations.
- Use `shell=False` for subprocess execution.
- Pin dependencies and document the tested environment.

## 16.3 Implementation order

The agent must follow this order unless a blocker requires a documented adjustment:

1. Repository skeleton and environment check.
2. Engine contracts and CLI.
3. Tiny sample dataset validation.
4. COLMAP / dataset preprocessing.
5. Nerfacto CLI proof.
6. Splatfacto CLI proof.
7. Tiny NeRF implementation.
8. Result manifest and evaluation.
9. Worker and SQLite job lifecycle.
10. FastAPI endpoints.
11. React UI.
12. Viewer integration.
13. Experiment automation and final documentation.

This order prioritizes the highest technical risk: real reconstruction feasibility.

## 16.4 Definition of done for every feature

A feature is done only when:
- Its expected behavior is implemented.
- Inputs and failure cases are validated.
- Tests exist at an appropriate level.
- It is documented.
- It has been run in the intended environment.
- Limitations are stated.
- No fake/mock result is presented as a real model result.

---

# 17. Risks and mitigation

| Risk | Impact | Mitigation |
|---|---|---|
| No compatible local GPU | Full model training impractical | Validate early; keep engine portable; use optional external GPU execution |
| Nerfstudio dependency conflicts | Setup delays | Separate engine environment; pin versions; test clean installation |
| COLMAP fails on capture | No reliable camera poses | Improve capture; inspect logs; try different frame selection; report failure |
| Large dataset storage | Disk exhaustion | Start with four scenes; check disk before download; use external dataset paths |
| Training exceeds time budget | Incomplete comparison | Start with small scenes/default settings; reduce scene count before changing fairness |
| Viewer integration complexity | UI delay | Use Nerfstudio Viewer and render exports first |
| Different dataset conventions | Invalid comparison | Per-dataset adapters; validate camera and split conventions |
| Tiny NeRF takes too long | Research component delayed | Begin on small synthetic scene and reduce image resolution / ray batch |
| Worker crash | Stale jobs | Heartbeat, lease expiry, recovery, persistent logs |
| Metrics are incomparable | Invalid conclusions | Shared held-out views, resolution, and evaluation code |

---

# 18. Final deliverables

The completed project should include:

1. Working local React + FastAPI application.
2. SQLite metadata database and migrations.
3. Separate worker process with job lifecycle and logs.
4. Independent reconstruction engine CLI.
5. Video/image preprocessing and camera-pose pipeline.
6. Nerfacto integration.
7. Splatfacto integration.
8. Custom Tiny NeRF implementation.
9. Evaluation metrics and performance measurement code.
10. Reproducible experiment manifests and result summaries.
11. Viewer and comparison workflow.
12. Dataset and environment documentation.
13. Unit, integration, and end-to-end tests.
14. Final academic report material: methodology, experiments, results, limitations, and conclusion.
15. Demonstration scene(s) with input media, configurations, outputs, and metrics, subject to dataset licensing and storage limits.

---

# 19. Official technical references

Use these as the primary technical references during implementation. Verify documentation against the exact pinned version used in the project.

- Nerfstudio documentation: https://docs.nerf.studio/
- Nerfstudio installation: https://docs.nerf.studio/quickstart/installation.html
- Nerfstudio custom datasets: https://docs.nerf.studio/quickstart/custom_dataset.html
- Nerfstudio data conventions: https://docs.nerf.studio/quickstart/data_conventions.html
- Nerfstudio Nerfacto: https://docs.nerf.studio/nerfology/methods/nerfacto.html
- Nerfstudio Splatfacto: https://docs.nerf.studio/nerfology/methods/splat.html
- Nerfstudio `ns-process-data` reference: https://docs.nerf.studio/reference/cli/ns_process_data.html
- FastAPI documentation: https://fastapi.tiangolo.com/
- React documentation: https://react.dev/
- shadcn/ui: https://ui.shadcn.com/
- PyTorch documentation: https://pytorch.org/docs/stable/index.html
- COLMAP documentation: https://colmap.github.io/
- Mip-NeRF 360 dataset: https://jonbarron.info/mipnerf360/
- Tanks and Temples: https://www.tanksandtemples.org/
- Original NeRF project / synthetic data: https://www.matthewtancik.com/nerf

---

# 20. Final architecture decisions at a glance

- **Frontend:** React + TypeScript + Vite + Tailwind + shadcn/ui.
- **Backend:** FastAPI, versioned REST API, WebSocket updates.
- **Database:** SQLite for metadata only.
- **Worker:** separate Python process, SQLite-backed single-machine queue, subprocess execution.
- **Storage:** local filesystem under a configurable root.
- **Viewer:** Nerfstudio Viewer first; integrated browser viewer for Gaussian PLY and render-based Nerfacto results as a later phase.
- **Engine:** independent Python package and CLI with versioned JSON contracts.
- **Methods:** Nerfacto, Splatfacto, and custom Tiny NeRF.
- **Preprocessing:** FFmpeg, OpenCV, COLMAP, dataset-specific adapters.
- **Evaluation:** PSNR, SSIM, LPIPS, training time, FPS, GPU memory, RAM, and output size.
- **Deployment:** local-first; optional external GPU execution only after the local pipeline is proven.
- **Priority:** prove one complete reconstruction path before investing in advanced UI or viewer work.

**The first engineering milestone is not a polished dashboard. It is a reproducible CLI run that takes one small scene through camera processing, training, evaluation, and export.**
