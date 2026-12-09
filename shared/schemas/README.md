# Shared Engine JSON Schemas

This directory stores the exported Pydantic v2 JSON Schema documents for the
versioned contracts used between the FastAPI backend/worker and the isolated
`scene-engine` CLI (`schema_version = "1.0"`).

## Files

- `job.schema.json` — schema for `scene_engine.contracts.job.JobSpec`
- `dataset_manifest.schema.json` — schema for `scene_engine.contracts.dataset.DatasetManifest`
- `result_manifest.schema.json` — schema for `scene_engine.contracts.result.ResultManifest`

## Regenerating

```bash
uv run --project engine python -c "from pathlib import Path; from scene_engine.contracts import export_json_schemas; export_json_schemas(Path('shared/schemas'))"
```
