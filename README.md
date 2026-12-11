<p align="center">
  <img src="logo.svg" alt="ThreeDee — 3D scene reconstruction" width="176" />
</p>

<h1 align="center">ThreeDee</h1>

<p align="center">
  <strong>From multiple views to a 3D scene.</strong><br />
  An experimental, modular pipeline for reconstructing real-world scenes from images and video.
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" /></a>
  <a href="https://docs.nerf.studio/"><img src="https://img.shields.io/badge/Nerfstudio-nerfacto-5B6ABF" alt="Nerfstudio" /></a>
  <a href="https://github.com/graphdeco-inria/gaussian-splatting"><img src="https://img.shields.io/badge/3D_Gaussian_Splatting-research-16A6A1" alt="3D Gaussian Splatting" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI" /></a>
  <a href="https://react.dev/"><img src="https://img.shields.io/badge/UI-React-61DAFB?logo=react&logoColor=222" alt="React" /></a>
  <img src="https://img.shields.io/badge/Status-Research%20prototype-orange" alt="Research prototype" />
</p>

---

**ThreeDee** is an ongoing computer-vision and deep-learning project exploring how a collection of photographs or video frames can be turned into a navigable 3D representation of a scene.

The project focuses on two complementary neural rendering approaches:

- **Neural Radiance Fields (NeRF)** — represented by Nerfstudio's `nerfacto` pipeline.
- **3D Gaussian Splatting (3DGS)** — represented by Nerfstudio's `splatfacto` pipeline and `gsplat`.

Alongside these full-scale methods, the repository contains **Tiny NeRF**, a small educational implementation built from scratch in PyTorch. It is intended to make the core ideas behind neural volume rendering inspectable and understandable.

The long-term goal is a local-first tool where a user can provide images or a video, prepare camera poses, run a reconstruction, inspect the result, and compare methods using reproducible experiments.

> **Project status:** active research prototype. The standalone engine foundation and GPU environment setup are in place. End-to-end reconstruction on real scenes and the integrated application are still being validated and developed. See [Current state](#current-state) before trying to run the full pipeline.

## At a glance

| Area | What it does |
| --- | --- |
| Input | Accepts a set of images or video intended to capture one static scene from multiple viewpoints |
| Preprocessing | Validates media, extracts/selects frames, and prepares a reconstruction dataset |
| Camera estimation | Uses COLMAP structure-from-motion to estimate camera poses when poses are not already available |
| Reconstruction | Provides adapters for Nerfacto and Splatfacto, plus a from-scratch Tiny NeRF |
| Evaluation | Supports image-quality and performance measurements such as PSNR, SSIM, LPIPS (when available), training time, and memory |
| Application | Early FastAPI, worker, and React scaffolding for a future local-first workflow |

## Reconstruction pipeline

```mermaid
flowchart TD
    A["Images or video"] --> B["Validation and frame preparation"]
    B --> C["Camera pose estimation"]
    C --> D["Prepared scene dataset"]
    D --> E["Nerfacto"]
    D --> F["Splatfacto / gsplat"]
    D --> G["Tiny NeRF · PyTorch"]
    E --> H["Checkpoints and rendered views"]
    F --> H
    G --> H
    H --> I["Evaluation and comparison"]
    H --> J["3D viewing / export"]
```

A reconstruction is **per scene**: each input scene has its own media preparation, camera calibration/pose estimation, and model training. This is not a single pretrained model that can reconstruct arbitrary scenes in one forward pass.

## Methods

### Nerfacto — Neural Radiance Fields

Nerfacto is the full-scale NeRF baseline, provided through [Nerfstudio](https://docs.nerf.studio/). It learns a continuous scene representation and renders novel viewpoints using volumetric rendering.

### Splatfacto — 3D Gaussian Splatting

Splatfacto is the 3DGS baseline in Nerfstudio, using [gsplat](https://github.com/nerfstudio-project/gsplat). It represents the scene with optimized 3D Gaussians and rasterizes them to produce novel views.

### Tiny NeRF — educational implementation

Tiny NeRF is implemented in PyTorch to expose the main building blocks:

- Positional encoding
- Camera-ray generation
- Stratified sampling along rays
- An MLP that predicts density and color
- Volume rendering and transmittance
- Photometric loss and optimization
- Checkpointing, rendering, and PSNR measurement

Tiny NeRF is deliberately small. It is a learning and experimentation component, not a replacement for the full Nerfacto pipeline.

## Architecture

The repository is organized around an independently executable reconstruction engine. The application layer is intended to orchestrate that engine rather than contain the reconstruction algorithms.

```text
ThreeDee/
├── engine/          # Standalone Python reconstruction engine
├── kaggle/          # Separate GPU environment setup and experiment tooling
├── backend/         # FastAPI application scaffold
├── worker/          # Background execution scaffold
├── apps/web/        # React + TypeScript frontend scaffold
├── shared/          # Shared contracts and supporting code
├── storage/         # Local artifact/storage area
├── experiments/     # Experiment and ablation tooling
├── datasets/        # User-provided datasets (not bundled)
├── docs/            # Specification, decisions, environment notes and plans
├── DEMO.md          # Current demo/run notes
└── labReport/       # Course lab deliverables (see Coursework archive)
```

### Design principles

- **Engine independence:** the reconstruction engine can be invoked through its CLI without starting the web application.
- **Explicit contracts:** components exchange versioned JSON inputs, manifests, and results.
- **Separate environments:** the CPU development engine and the Kaggle CUDA environment are kept separate.
- **No silent fallbacks:** full Nerfacto/Splatfacto training must not quietly fall back to CPU.
- **Reproducibility:** record dataset identity, preprocessing settings, model configuration, environment versions, and measured outputs.
- **Honest evaluation:** missing or unmeasured values remain unavailable; mock outputs are never presented as real reconstructions.

## Current state

This repository contains meaningful implementation, but not every layer is production-ready. The status below distinguishes implemented code from end-to-end validation.

| Component | Current status |
| --- | --- |
| Standalone engine | Core package, CLI, contracts, preprocessing and method adapters implemented; CPU test suite available |
| Tiny NeRF | Implemented from scratch and exercised on a small synthetic NeRF scene |
| Nerfacto adapter | Implemented; Kaggle environment can install Nerfstudio; real-scene training and output validation remain to be documented with evidence |
| Splatfacto adapter | Implemented; gsplat is available in the Kaggle environment; real-scene training and output validation remain to be documented with evidence |
| GPU environment | Kaggle setup/probe tooling is present for the two-T4 environment; this confirms environment readiness, not reconstruction quality |
| COLMAP | Integration is implemented; a successful real-scene SfM run and inspected camera poses still need to be recorded |
| Evaluation | PSNR/SSIM and optional LPIPS/performance measurement code exists; a controlled, paired real-scene comparison is not yet established here |
| FastAPI backend | Route and service scaffolding exists; several paths still use in-memory placeholder state rather than a complete persistent workflow |
| Background worker | Early scaffold; queue claiming and full engine-job lifecycle are not yet integrated end to end |
| React frontend | Route and page skeleton exists; upload, viewer, and comparison experiences are not yet complete |

### Known environment limitation

The Kaggle setup currently uses a CUDA-enabled PyTorch environment with Nerfstudio and gsplat. The optional `tiny-cuda-nn` extension has an upstream compiler compatibility issue with the current PyTorch headers. Nerfacto can use its native PyTorch MLP implementation instead, which is expected to be slower. This limitation does not by itself establish whether a complete Nerfacto or Splatfacto reconstruction succeeds.

### What counts as a validated result?

A successful installation or passing unit test is not proof of a scene reconstruction. A validated experiment should preserve, at minimum:

1. The source dataset and selected image list.
2. The preprocessing configuration and COLMAP registration/pose outputs.
3. The exact model and training configuration.
4. The trained checkpoint or Gaussian representation.
5. Rendered evaluation views generated from that trained artifact.
6. Measured metrics, runtime, and peak memory, with unavailable measurements clearly identified.

No benchmark values are advertised here until they are backed by those artifacts.

## Getting started

### Requirements

- Python **3.11** for the reconstruction engine.
- [uv](https://docs.astral.sh/uv/) for Python environment management.
- FFmpeg and COLMAP for video processing and structure-from-motion workflows.
- A compatible NVIDIA GPU and CUDA-enabled PyTorch environment for full Nerfacto/Splatfacto training.
- Node.js and pnpm for the frontend scaffold.

The main development environment can run engine tests and smaller CPU-side tasks without an NVIDIA GPU. Full neural reconstruction training is intended for a compatible GPU environment such as the included Kaggle workflow.

### Engine setup (CPU development)

From the repository root:

```bash
uv sync --project engine --extra dev
uv run --project engine pytest -v
```

The engine package also exposes a CLI. Inspect its available commands with:

```bash
uv run --project engine scene-engine --help
```

Use the engine README and CLI help for the current command arguments; dataset-specific preparation options depend on the selected input format.

### GPU environment (Kaggle)

The `kaggle/` directory contains a separate environment setup and GPU probe. It is designed to leave `engine/uv.lock` and the CPU development environment untouched.

1. Open Kaggle and create a notebook with **GPU T4 x2** enabled and internet access.
2. Clone this repository or upload the relevant Kaggle notebook.
3. Follow [the Kaggle runbook](kaggle/README.md).
4. Run the environment probe before attempting any reconstruction.
5. Preserve the generated environment manifest, logs, model artifacts, and renders for review.

The two T4 devices have separate 15 GiB memory pools; their VRAM is not combined into one 30 GiB device. The current GPU tooling documents physical versus process-visible CUDA device indices.

## Datasets

No large dataset is bundled with the repository. Download datasets separately and follow their individual terms of use.

Useful research datasets include:

- [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) — real-world indoor and outdoor scenes for novel-view synthesis.
- [NeRF Synthetic](https://www.matthewtancik.com/nerf) — synthetic scenes with known camera parameters; useful for controlled development and Tiny NeRF validation.
- [Tanks and Temples](https://www.tanksandtemples.org/) — additional real-world multi-view reconstruction scenes.

For a fair Nerfacto-versus-Splatfacto comparison, use the same scene, source images, camera poses, image resolution, and held-out evaluation views wherever the methods permit.

## Evaluation

The project is designed to compare both reconstruction quality and practical cost.

| Category | Measures |
| --- | --- |
| Image quality | PSNR, SSIM, LPIPS (when installed and successfully computed) |
| Training cost | Training duration and peak GPU memory |
| Runtime | Rendering throughput/FPS where measurable |
| Artifacts | Checkpoint or Gaussian model size |

Report preprocessing time separately from model training time. Compare models only when their input data and evaluation protocol are aligned.

## Documentation

- [Project specification](docs/3d_scene_reconstruction_project_spec.md)
- [Architecture decisions](docs/decisions.md)
- [Development environment record](docs/environment.md)
- [Kaggle GPU runbook](kaggle/README.md)
- [Demo and run guide](DEMO.md)
- [Engine package notes](engine/README.md)

## Coursework archive

This project originated as part of the **Artificial Neural Networks and Deep Learning** course at COMSATS University Islamabad, Attock Campus.

The `labReport/` directory preserves the submitted Lab Assignment 3 and Lab Assignment 4 reports and their associated code/results. Those assignments contain separate classification exercises required by the course. **They are not the 3D reconstruction method, training objective, or evaluation protocol of ThreeDee.** The central project remains multi-view 2D-to-3D scene reconstruction using NeRF and 3D Gaussian Splatting.

---

<p align="center">
  Built as an ongoing exploration of neural scene representations, differentiable rendering, and practical 3D reconstruction.
</p>
