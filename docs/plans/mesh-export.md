# Mesh export for nerfacto runs

Research only; no code changed. Facts read from nerfstudio v1.1.5 source and docs on 2026-12-19.
Cost figures are **estimates** derived from our own measured runs; verify on Kaggle before quoting.

## 1. What `ns-export` offers in 1.1.5

The subcommand union in
[`nerfstudio/scripts/exporter.py@v1.1.5`](https://github.com/nerfstudio-project/nerfstudio/blob/v1.1.5/nerfstudio/scripts/exporter.py)
is: `pointcloud`, `tsdf`, `poisson`, `marching-cubes`, `cameras`, `gaussian-splat`.
There is **no `mesh` and no `texture` subcommand** in 1.1.5: texturing is an option of
`tsdf`/`poisson` (`--texture-method nerf`) plus the separate `nerfstudio/scripts/texture.py`
script described in [Export geometry](https://docs.nerf.studio/quickstart/export_geometry.html).
`--load-config` and `--output-dir` are required for every subcommand.

| subcommand | produces | needs | notes |
|---|---|---|---|
| `pointcloud` | `point_cloud.ply` (colored points) | depth, rgb | `--num-points 1000000`, `--normal-method`, `--save-world-frame` |
| `tsdf` | `tsdf_mesh.ply` (vertex colors); `--texture-method nerf` adds `mesh.obj`, `material_0.mtl`, `material_0.png` | depth | docs: works for all models |
| `poisson` | `poisson_mesh.ply` (no colors); texturing adds the same obj/mtl/png trio | normals | docs: highest quality meshes |
| `marching-cubes` | `sdf_marching_cubes_mesh.ply` + textured obj | an SDF field | asserts `model.config.sdf_field`; resolution % 512 == 0; not nerfacto |
| `cameras` | `transforms_train.json`, `transforms_eval.json` | – | camera poses only |
| `gaussian-splat` | `splat.ply` | splatfacto | already wired in our runner (`export_gaussian_ply`) |

Filenames are fixed in
[`tsdf_utils.py`](https://github.com/nerfstudio-project/nerfstudio/blob/v1.1.5/nerfstudio/exporter/tsdf_utils.py)
(`tsdf_mesh.ply`) and [`texture_utils.py`](https://github.com/nerfstudio-project/nerfstudio/blob/v1.1.5/nerfstudio/exporter/texture_utils.py)
(`mesh.obj`, `material_0.mtl`, `material_0.png`).
Defaults that matter: `tsdf` – `--downscale-factor 2`, `--resolution [128,128,128]` (or
`--resolution 256 256 256`), `--batch-size 10`, `--use-bounding-box True` over `(-1,-1,-1)..(1,1,1)`
in the model frame, `--texture-method nerf`, `--target-num-faces 50000`, `--num-pixels-per-side 2048`.
`poisson` – `--num-points 1000000`, `--num-rays-per-batch 32768`, `--normal-method model_output`,
`--save-point-cloud False`, same texture defaults. CLI reference:
<https://docs.nerf.studio/reference/cli/ns_export.html>.

## 2. `--normal-method`

- Choices: `open3d` or `model_output` ([source](https://github.com/nerfstudio-project/nerfstudio/blob/v1.1.5/nerfstudio/scripts/exporter.py)).
- `model_output` (default): `validate_pipeline` exits early unless the model renders a `normals`
  output. Nerfacto only emits `normals`/`pred_normals` when trained with `predict_normals=True`
  ([nerfacto.py](https://github.com/nerfstudio-project/nerfstudio/blob/v1.1.5/nerfstudio/models/nerfacto.py),
  default `False`); docs show `ns-train nerfacto --pipeline.model.predict-normals True`.
- `open3d`: estimates normals from the generated point cloud (`estimate_normals`), re-oriented
  toward the view direction. No retraining, noisier on thin structures.
- Indoor scenes: prefer `model_output` when a predict-normals checkpoint exists (coherent normals
  on walls/floor); otherwise `open3d`. `tsdf` sidesteps normals entirely.

## 3. Memory and time bounds (T4 16 GB, Kaggle 30 GB RAM)

- TSDF volume VRAM, derived from `TSDF.from_aabb`: 32 bytes/voxel (coords + value + weight +
  3 colors) → 128³ ≈ 67 MB, 256³ ≈ 537 MB, 512³ ≈ 4.3 GB, plus render buffers.
- Point generation is `num_points / num_rays_per_batch` forwards; docs say to lower
  `--num-rays-per-batch` on OOM. Poisson `depth=9` is hardcoded
  ([Open3D call](https://www.open3d.org/docs/latest/python_api/open3d.geometry.TriangleMesh.html)) and is CPU/RAM bound.
- Texturing renders `num_pixels_per_side²` rays in one forward pass (2048² = 4.19 M by default,
  1024² = 1.05 M) – the highest OOM risk.
- Measured anchor from `kaggle/phase1_5_ledger.json`: nerfacto/Room 20k iterations took 7456 s and
  peaked at **14.28 GB VRAM** on a 16 GB T4. Exports must lower `--num-rays-per-batch` (e.g. 8192),
  `--downscale-factor` (tsdf) and `--num-pixels-per-side` (texture).
- Kaggle quota: 30 GPU h/week; session cap per Kaggle docs (9 h on the
  [GPU tips page](https://www.kaggle.com/page/GPU-tips-and-tricks); community trackers report 12 h).
  Our runs take 0.5–2 h, so export fits in the same session.

## 4. Cost estimate (ESTIMATE – not measured)

Room has ≈300 train views at ~1200 px (assumption; count on Kaggle). TSDF rays ≈ 300 × (600 × 480)
≈ 86 M, comparable to the 82 M rays of the measured 20k-iteration run (7456 s including backward);
forward-only is cheaper.

| step | basis | estimate |
|---|---|---|
| `tsdf` render + integrate 128³ + marching cubes | ~86 M forward rays + 67 MB volume | 15–40 min |
| `poisson` point generation (1 M) | ~31 forwards × 32 k rays | 1–3 min |
| `poisson` solve depth 9 | CPU/RAM | minutes, GB-scale RAM |
| texture at 1024² | 1.05 M-ray forward | 3–10 min |
| texture at 2048² | 4.19 M-ray forward | 10–30 min, OOM risk |

No extra GPU quota beyond the existing training run; wall time is well under the session cap.

## 5. Showing the mesh in the web app

- `three@0.187.0` is already a dependency (`apps/web/package.json`); `node_modules/three/examples/jsm`
  ships `PLYLoader`, `OBJLoader`, `MTLLoader`, `GLTFLoader` and `OrbitControls` (verified locally).
- `PLYLoader` reads mesh PLY (faces, normals, vertex colors) → `tsdf_mesh.ply` renders directly with
  `MeshStandardMaterial` + `vertexColors`. `OBJLoader` + `MTLLoader` handles textured poisson;
  `GLTFLoader` is the upgrade path if we convert OBJ → GLB server-side.
- Today the viewer **cannot** show it: `viewer.tsx` only lists `.ply` artifacts and `SplatViewer`
  rejects any PLY without Gaussian fields ("This file is a plain point cloud…").
- `@types/three` is not installed; add it as a devDependency (or a local `.d.ts`).
- MVP: a `MeshViewer` (PLYLoader + OrbitControls, same framing math as `splat-viewer.tsx`) routed
  by artifact kind/extension on the same viewer page.

## 6. Registering the mesh as a run artifact

- `mesh` is already an allowed kind (`shared/schemas/result_manifest.schema.json`, engine
  `ArtifactKind` in `contracts/result.py`); the DB `kind` is a free string.
- Backend listing/download is kind-agnostic: it serves whatever the manifest lists and verifies it
  on disk (`backend/app/api/routes/runs.py`, `/runs/{id}/artifacts[/{name}]`). No backend change
  is needed to serve a mesh.
- The manifest entry **must** use the run-relative path (`export/mesh/tsdf_mesh.ply`), not
  `p.name`: import and listing resolve `run_output_dir / relative_path` (`runs.py` ~401, ~758).
  `export_gaussian_ply` records `p.name`; fix that while touching it.
- `mesh` is absent from `ARTIFACT_MEDIA_TYPES` → downloads are `application/octet-stream`; fine
  for MVP, add `model/gltf-binary` when GLB lands. Drop the `.ply`-only viewer filter with OBJ/GLB.

## 7. Recommendation: implement `ns-export tsdf` first

TSDF first because it has no normal dependency (works with our default nerfacto checkpoints),
yields one colored PLY artifact (smallest app change), is the cheapest GPU path, and the docs say
it works for all models. Poisson is the quality upgrade to add second (`--normal-method open3d`,
or `model_output` after a predict-normals run).

Command template for `kaggle/run_gpu_experiments.py`, after a successful nerfacto train
(mirroring `export_gaussian_ply`, but with run-relative artifact paths and its own log files):

```bash
ns-export tsdf \
  --load-config <run_dir>/nerfacto/<timestamp>/config.yml \
  --output-dir <run_dir>/export/mesh \
  --downscale-factor 2 --resolution 128 --batch-size 4 \
  --use-bounding-box True --texture-method tsdf
```

`--texture-method tsdf` skips the heavy NeRF texture pass; the PLY already carries vertex colors.
Use `--downscale-factor 4` if the T4 OOMs.

Acceptance criteria:
1. A nerfacto run with mesh export enabled produces a non-empty `export/mesh/tsdf_mesh.ply`.
2. The result manifest contains `{"kind": "mesh", "relative_path": "export/mesh/tsdf_mesh.ply",
   "size_bytes": <actual>}`; on failure the run records a warning and **no** artifact (never a
   fabricated one), mirroring the Gaussian export.
3. `GET /api/v1/runs/{id}/artifacts` lists it and `GET /api/v1/runs/{id}/artifacts/export/mesh/tsdf_mesh.ply`
   returns the bytes.
4. The viewer page renders it with orbit/zoom and shows kind and size; a mesh PLY no longer
   dead-ends in `SplatViewer`.
5. The ledger records export duration and output size.

Caveat: our `--real-iters` default is 500 (smoke level, measured PSNR ≈ 19–20). A viewable mesh
needs the 20k-iteration class run (measured 7456 s); mesh quality scales with training length.
