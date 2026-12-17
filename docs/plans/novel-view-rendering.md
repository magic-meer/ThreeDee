# Novel-view rendering: execution backend and rendering architecture

**Status:** decision document (no code changes)
**Scope:** ThreeDee web app + engine, Kaggle remote execution, browser splat viewer
**Date:** 2026-12-17

Context: the project has no local NVIDIA GPU. GPU work runs as **batch kernels on
Kaggle** (2x Tesla T4), driven by the app's existing executor
(`backend/app/services/kaggle_executor.py`: push kernel, poll status, download output).
The web app already ships a Three.js/WebGL Gaussian-splat viewer
(`apps/web/src/components/splat-viewer.tsx`, `@mkkellogg/gaussian-splats-3d`).
This document decides how a user can ask for a view at an arbitrary pose after training.

---

## 1. Verified facts

### 1.1 Kaggle sessions (can a run be continued or interacted with?)

| Fact | What is actually true | Source |
|---|---|---|
| Session length | 12 h for CPU and GPU sessions, 9 h for TPU | https://www.kaggle.com/docs/notebooks |
| Saved output | 20 GB in `/kaggle/working`; scratch outside it is discarded | https://www.kaggle.com/docs/notebooks |
| Interactive sessions | Exist in the web editor, but stop after idle (20 min per the notebooks docs; the GPU-tips page says 60 min) | https://www.kaggle.com/docs/notebooks ; https://www.kaggle.com/docs/efficient-gpu-usage |
| Batch ("commit") runs | Run all code top-to-bottom and end; not a workspace | https://www.kaggle.com/docs/efficient-gpu-usage |
| API surface | Only batch operations: `kernels push/pull/status/output/files`; there is no API to attach to a live kernel | https://github.com/Kaggle/kaggle-api/blob/main/docs/kernels.md |
| Second kernel reading the first's output | Yes, but only as saved output mounted as input: "Up to 20 GBs of output from a Notebook may be saved ... you can then reuse that data in any future Notebook" (Add Input → Notebooks, or New Dataset from the Output tab) | https://www.kaggle.com/docs/notebooks |
| `kaggle kernels output` | Downloads the output of a run/version (`<kernel>/<version>`); without a version, the latest one | https://github.com/Kaggle/kaggle-api/blob/main/docs/kernels.md |
| GPU quota | ~30 GPU-hours/week, resets weekly ("30 hours or sometimes higher") | https://www.kaggle.com/docs/efficient-gpu-usage |

**Conclusion:** a run cannot be continued or queried mid-run. The usable pattern is
**run 1 finishes and saves artifacts → artifacts become a dataset/notebook input → run 2 loads them**.
Our executor already implements exactly this chaining (`ensure_dataset`, poll to
`COMPLETE`, `download_kernel_output`; see `kaggle/remote/README.md`).

### 1.2 Rendering an arbitrary pose from a checkpoint

**nerfstudio `ns-render camera-path`** (source of truth: the pinned v1.1.5 tree):
`ns-render camera-path --load-config <config.yml> --camera-path-filename <camera_path.json> --output-format images|video --output-path <path>`
(https://github.com/nerfstudio-project/nerfstudio/blob/v1.1.5/nerfstudio/scripts/render.py).
Because Splatfacto and Nerfacto are both nerfstudio models, the same command renders
either checkpoint; `--rendered-output-names rgb` selects the RGB output.

**Exact camera-path JSON schema** as consumed by `get_path_from_json`
(https://github.com/nerfstudio-project/nerfstudio/blob/v1.1.5/nerfstudio/cameras/camera_paths.py):

- `render_height`, `render_width` (int, required)
- `camera_path`: list; each entry has
  - `camera_to_world`: 16 floats, row-major 4x4 (viewed as 4x4, first 3 rows used)
  - `fov`: vertical field of view in degrees (required; converted to focal length)
- `seconds` (required by `RenderCameraPath.main`, used only for video fps)
- optional: `camera_type` (`perspective` default; fisheye/equirectangular/etc.),
  `render_time` per camera, `crop` (crop box passed to `get_crop_from_json`)

**Correction to a common assumption:** there are no `fx/fy/cx/cy/k1...` keys in this file.
`cx = render_width/2`, `cy = render_height/2`, and `fx = fy = focal(fov, render_height)`
are derived; lens-distortion coefficients are not read at all. The viewer's exported file
also carries `keyframes`, `fps`, `smoothness_value`, `is_cycle`, but the renderer ignores them
(example in https://github.com/nerfstudio-project/nerfstudio/issues/2174).

Minimal working file:

```json
{
  "render_height": 480, "render_width": 640, "seconds": 1,
  "camera_path": [
    {"camera_to_world": [1,0,0,0, 0,1,0,0, 0,0,1,3, 0,0,0,1], "fov": 50}
  ]
}
```

Important caveat: `camera_to_world` must be in the **trained model's world frame**.
Dataset poses need `(dataparser_transform @ pose) * dataparser_scale`
(https://github.com/nerfstudio-project/nerfstudio/issues/2174), and the Gaussian PLY
exported by `ns-export gaussian-splat` is already in that model frame.

**Splatfacto Gaussian PLY + pose in Python:** `gsplat.rasterization(means, quats,
scales, opacities, colors, viewmats, Ks, width, height)` renders a batch of cameras
from Gaussian parameters (`viewmats` = world-to-camera 4x4, `Ks` = 3x3 intrinsics;
https://docs.gsplat.studio/main/apis/rasterization.html). Loading a PLY into those
tensors is done in gsplat's own example
(https://github.com/nerfstudio-project/gsplat/blob/main/examples/simple_viewer.py).
gsplat rasterization is a CUDA kernel, so this path needs the T4 (no CPU renderer).

**Browser-side pose render:** the installed viewer exposes `viewer.camera`,
`viewer.controls`, `viewer.renderer`, `viewer.start()/stop()`, and accepts an
**external Three.js renderer/camera** in its options
(https://github.com/mkkellogg/GaussianSplats3D). Capturing the canvas at the chosen
orbit pose is therefore a genuine rasterized novel view of the same Gaussians.
Caveat: Three.js `WebGLRenderer` defaults to `preserveDrawingBuffer: false`
(https://threejs.org/docs/#api/en/renderers/WebGLRenderer), so a naive
`canvas.toDataURL()` can be blank; pass our own renderer with that flag (or capture in
the same frame). Fidelity is the viewer shader, not gsplat, and is not metric-comparable
to `ns-eval`.

### 1.3 Colab as an execution backend

The premise "Colab has no official API" is **outdated as of late 2026**:

| Fact | What is actually true | Source |
|---|---|---|
| Official programmatic access | **Yes, now.** Colab REST API v1beta (runtime create/get/list/delete) plus a hosted MCP endpoint with `execute_code`; also the official `google-colab-cli` (`colab new/exec/run/download/stop`) | https://developers.google.com/colab/api/reference/rest ; https://github.com/googlecolab/google-colab-cli ; https://developers.googleblog.com/en/introducing-the-google-colab-cli |
| How code executes | Create a runtime, then drive its Jupyter kernel (standard Jupyter REST) or call MCP `execute_code`; there is no "commit notebook" endpoint | https://developers.google.com/colab/api/reference/rest/v1beta/runtimes |
| Session limits | Free notebooks at most 12 h; idle timeouts and GPU quotas are **not published** and vary; Pro+ can run up to 24 h in the background | https://research.google.com/colaboratory/faq.html |
| GPU | T4 16 GB is the free GPU *when available*; GPU access on the free tier is "heavily restricted"; paid plans add L4/A100 (H100/G4 Pro+ only) | https://research.google.com/colaboratory/faq.html ; https://github.com/googlecolab/google-colab-cli |
| Persistence | VM disk is ephemeral (deleted when idle); durable storage is Google Drive (`colab drivemount`) or GCS | https://research.google.com/colaboratory/faq.html ; https://github.com/googlecolab/google-colab-cli |
| Preinstalled stack | torch is preinstalled, but the current runtime is **Python 3.13** (2026.10 image, PyTorch 2.11.0) | https://github.com/googlecolab/backend-info ; https://research.google.com/colaboratory/runtime-version-faq.html |
| Free-tier terms | SSH shells / remote control are disallowed on free runtimes without compute units; notebook-interface use is what is supported | https://research.google.com/colaboratory/faq.html |
| Keeping a session for later | Yes: `colab exec` can run more code in the same session while it stays alive; `colab run` tears down unless `--keep` | https://github.com/googlecolab/google-colab-cli |

**Python 3.13 matters:** nerfstudio requires Python <3.12 (Decision 001,
`docs/decisions.md`), so Colab still needs a separate 3.11 venv and a full
nerfstudio/gsplat/COLMAP install; the preinstalled torch saves little.
Estimated install time is comparable to Kaggle (~10-20 min), not measured.

---

## 2. Architecture options for our app

| | (a) Browser capture | (b) Kaggle render kernel | (c) Pre-rendered look-around | (d) Colab interactive render |
|---|---|---|---|---|
| Latency | <1 s | 10-30+ min/job (fresh container, venv install, queue, training-load) | 0 s (already rendered) | ~1-5 min cold, seconds if session is warm |
| GPU cost | none | one GPU session per render (~10-30 GPU-min) | a few GPU-min inside the training run | one T4 session per warm window |
| Methods | splatfacto PLY only | nerfacto + splatfacto | nerfacto + splatfacto | nerfacto + splatfacto |
| Fidelity | viewer shader; no metrics | official `ns-render` output | official `ns-render` output | official `ns-render` output |
| Arbitrary pose | yes (orbit) | yes | no (fixed ring/path) | yes |
| Complexity | low: pose readout + canvas capture in an existing component | high: checkpoint→dataset chaining, pose JSON, kernel metadata, output import | low-medium: extra render step in the driver + video scrub UI | medium-high: new backend, OAuth2/GCP project, Drive sync, new runbook |

- **(a)** reuses the existing viewer; the pose is by construction consistent with the PLY it
  displays. Only works for Gaussian PLY, and the image is not the training renderer.
- **(b)** is the general solution but every render pays a full cold start. Our runbook
  already shows setup is the dominant cost (`docs/plans/kaggle_gpu_validation_runbook.md`),
  and a checkpoint must be re-uploaded as a dataset version per render.
- **(c)** costs almost nothing extra if rendered while the model is still loaded at the
  end of the training kernel; it is the only option that covers nerfacto with no new
  backend. It cannot answer "render *this* pose".
- **(d)** removes cold starts only while a session stays alive; free-tier availability is
  unpublished and the VM can be reclaimed, so it is not a dependable batch backend.

---

## 3. Kaggle vs Colab for this project

| Criterion | Kaggle | Colab |
|---|---|---|
| Official API | Yes: `kaggle` CLI/API, already integrated in our executor | Yes since 2026: REST runtime API + MCP + CLI |
| Headless from our local app | Already works (API key in env) | Requires OAuth2 client + GCP project setup |
| GPU for our stack | T4 x2, ~30 h/week quota | T4 when available; quota unpublished; compute units on paid plans |
| Environment for nerfstudio | Already validated: Python 3.11.17, nerfstudio 1.1.5, gsplat 1.4.0, COLMAP 3.9.1 | Python 3.13 default → own 3.11 venv anyway; stack unvalidated |
| Data in/out | Datasets + 20 GB notebook output, chained via API | Drive/GCS mount; VM disk ephemeral |
| Session model | Batch, bounded, reproducible | Interactive, keepable, but preemptible and unpublished limits |
| Reproducibility | Every run is a fresh container from a pinned script | Depends on session state; runtime image is versioned but mutable |
| Cost | free within quota | free tier limited; Pro $9.99/mo (100 units) as of Dec 2026 |

**Verdict:** keep Kaggle as the GPU backend. Colab's new API makes it a legitimate
future option, but adopting it now would duplicate an already-working executor for no
gain: its main advantage (a warm interactive session) is exactly what its limits make
unreliable, and its Python 3.13 image would still need our 3.11 stack rebuilt.

---

## 4. Recommendation

**Primary architecture for the demo: (a) browser-side capture** from the existing splat
viewer, because it is instant, costs no GPU quota, and needs no new backend.
**Complement: (c) a pre-rendered look-around** generated at the end of the training
kernel, so nerfacto also has a novel-view artifact. **(b) is deferred**; **Colab is not
adopted now.**

Build order:

1. In `splat-viewer.tsx`: read the current `camera` pose, pass a `preserveDrawingBuffer`
   renderer, and add "Capture view" → PNG download; display the pose so it can be saved.
2. In the web app: a small pose record + gallery of captures attached to a run.
3. In the Kaggle driver: after training, render a fixed ring with
   `ns-render camera-path --output-format images` and store the frames + `camera_path.json`
   as run artifacts; add a scrubber in the result viewer.
4. Only if a real need appears: (b), reusing the same `camera_path.json` schema and the
   existing kernel-chaining code.

Verification for step 1: capture a training-view pose, render it, and compare with the
dataset image before trusting arbitrary poses.

---

## 5. Open risks

- **Coordinate frames:** three.js and nerfstudio both use an OpenGL-style camera, but
  the PLY world frame vs the model frame must be verified (render a known training pose).
- **Canvas capture:** without `preserveDrawingBuffer`, captures may be blank; the
  library's own renderer must be replaced or the capture done inside the render frame.
- **Viewer fidelity:** browser output differs from gsplat (sorting, AA, SH handling);
  do not present it as an evaluation render.
- **Kaggle churn:** a render kernel re-installs the GPU stack every run; if this becomes
  hot, cache `.venv-gpu` as a notebook output, at the risk of version drift.
- **Colab drift:** its API and limits are new (2026) and may change; revisit only if a
  paid plan is on the table.
- **Quota:** ~30 GPU-h/week is shared with training; pre-rendering during training is
  cheap, a separate render kernel per pose is not.
