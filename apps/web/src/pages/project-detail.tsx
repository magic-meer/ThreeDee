import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import StatusBadge from "../components/status-badge";
import {
  cancelRun,
  createRun,
  errorMessage,
  getKaggleStatus,
  getProject,
  importRun,
  listDatasets,
  listRuns,
  retryRun,
} from "../lib/api";
import type { Dataset, KaggleStatus, Project, Run } from "../lib/api";
import { formatDate, shortId } from "../lib/format";
import { MAX_SIDE_CHOICES } from "../lib/image-prep";

// Cancel is offered only while a run can still be stopped; retry only once it is done.
const CANCELABLE_STATUSES = new Set(["CREATED", "QUEUED", "CLAIMED", "TRAINING"]);
const TERMINAL_STATUSES = new Set([
  "COMPLETED",
  "FAILED",
  "CANCELLED",
  "PENDING_GPU_VALIDATION",
]);
const ITERATION_PRESETS = [1000, 3000, 20000] as const;
const RECOMMENDED_STRIDE = 4;
const RECOMMENDED_MAX_SIDE = 1200;
const DEFAULT_SMOKE_STRIDE = 8;

function runTimestamp(run: Run): number {
  const time = run.created_at ? new Date(run.created_at).getTime() : Number.NaN;
  return Number.isNaN(time) ? Number.NEGATIVE_INFINITY : time;
}

function sortRunsNewestFirst(runs: Run[]): Run[] {
  return [...runs].sort((a, b) => runTimestamp(b) - runTimestamp(a));
}

export default function ProjectDetail() {
  const { projectId } = useParams();
  const navigate = useNavigate();
  const [project, setProject] = useState<Project | null>(null);
  const [runs, setRuns] = useState<Run[]>([]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [sourceDir, setSourceDir] = useState("");
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [busyRunId, setBusyRunId] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const [showNewRun, setShowNewRun] = useState(false);
  const [newRunDatasetId, setNewRunDatasetId] = useState("");
  const [newRunMethod, setNewRunMethod] = useState("splatfacto");
  const [newRunIterations, setNewRunIterations] = useState(3000);
  const [newRunStride, setNewRunStride] = useState(RECOMMENDED_STRIDE);
  const [newRunMaxSide, setNewRunMaxSide] = useState(RECOMMENDED_MAX_SIDE);
  const [newRunTarget, setNewRunTarget] = useState<"local" | "kaggle">("local");
  const [kaggleStatus, setKaggleStatus] = useState<KaggleStatus | null>(null);
  const [kaggleError, setKaggleError] = useState<string | null>(null);
  const [newRunBusy, setNewRunBusy] = useState(false);
  const [newRunError, setNewRunError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    getKaggleStatus()
      .then((status) => {
        if (!cancelled) setKaggleStatus(status);
      })
      .catch((err) => {
        if (!cancelled) setKaggleError(errorMessage(err));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  function toggleNewRun() {
    setNewRunError(null);
    if (!showNewRun && !newRunDatasetId) {
      setNewRunDatasetId(datasets[0]?.id ?? "");
    }
    setShowNewRun((open) => !open);
  }

  async function handleCreateRun(event: FormEvent) {
    event.preventDefault();
    if (!projectId || newRunBusy) return;
    setNewRunError(null);
    if (!newRunDatasetId) {
      setNewRunError("Choose a dataset.");
      return;
    }
    if (newRunTarget === "kaggle" && !kaggleStatus?.configured) {
      setNewRunError("Kaggle GPU execution is not configured on the backend.");
      return;
    }
    if (!Number.isInteger(newRunIterations) || newRunIterations < 1) {
      setNewRunError("Iterations must be a positive integer.");
      return;
    }
    if (!Number.isInteger(newRunStride) || newRunStride < 1) {
      setNewRunError("Stride must be a positive integer.");
      return;
    }
    const config: Record<string, unknown> = {
      execution_target: newRunTarget,
      iterations: newRunIterations,
      stride: newRunStride,
      max_side: newRunMaxSide,
      smoke_stride: DEFAULT_SMOKE_STRIDE,
    };
    if (newRunTarget === "local") {
      // The local engine reads max_num_iterations; Kaggle's driver reads iterations.
      config.max_num_iterations = newRunIterations;
    }
    setNewRunBusy(true);
    try {
      const created = await createRun(projectId, {
        dataset_id: newRunDatasetId,
        method: newRunMethod,
        config,
      });
      setRuns(await listRuns(projectId));
      navigate(`/runs/${created.id}`);
    } catch (err) {
      setNewRunError(errorMessage(err));
    } finally {
      setNewRunBusy(false);
    }
  }

  async function handleRunAction(run: Run, action: "retry" | "cancel") {
    if (!projectId) return;
    setBusyRunId(run.id);
    setActionError(null);
    try {
      if (action === "retry") await retryRun(run.id);
      else await cancelRun(run.id);
      setRuns(await listRuns(projectId));
    } catch (err) {
      setActionError(`${shortId(run.id)}: ${errorMessage(err)}`);
    } finally {
      setBusyRunId(null);
    }
  }

  async function handleImport(event: FormEvent) {
    event.preventDefault();
    if (!projectId || !sourceDir.trim()) return;
    setImporting(true);
    setImportError(null);
    try {
      await importRun(projectId, { source_dir: sourceDir.trim() });
      setSourceDir("");
      const [nextRuns, nextDatasets] = await Promise.all([
        listRuns(projectId),
        listDatasets(projectId),
      ]);
      setRuns(nextRuns);
      setDatasets(nextDatasets);
    } catch (err) {
      setImportError(errorMessage(err));
    } finally {
      setImporting(false);
    }
  }

  useEffect(() => {
    if (!projectId) {
      setError("Missing project id in the URL.");
      setLoading(false);
      return;
    }
    let cancelled = false;
    setActionError(null);
    Promise.all([getProject(projectId), listRuns(projectId), listDatasets(projectId)])
      .then(([nextProject, nextRuns, nextDatasets]) => {
        if (cancelled) return;
        setProject(nextProject);
        setRuns(nextRuns);
        setDatasets(nextDatasets);
      })
      .catch((err) => {
        if (!cancelled) setError(errorMessage(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [projectId]);

  if (loading) {
    return <div className="p-6 text-gray-600">Loading project…</div>;
  }

  if (!project) {
    return (
      <div className="p-6">
        <p className="rounded border border-red-300 bg-red-50 p-3 text-red-700">
          {error ?? "Project not found."}
        </p>
        <Link to="/" className="mt-3 inline-block underline">
          Back to projects
        </Link>
      </div>
    );
  }

  const sortedRuns = sortRunsNewestFirst(runs);

  return (
    <div className="mx-auto max-w-5xl p-6">
      <p className="text-sm text-gray-500">
        <Link to="/" className="underline">
          Projects
        </Link>{" "}
        / {project.name}
      </p>
      <div className="mt-1 flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">{project.name}</h1>
          <p className="text-sm text-gray-600">
            {project.description || "No description."}
          </p>
          <p className="mt-1 text-xs text-gray-500">
            Created {formatDate(project.created_at)} · id{" "}
            <span className="font-mono">{project.id}</span>
          </p>
        </div>
        <Link
          to={`/projects/${project.id}/upload`}
          className="rounded bg-gray-900 px-4 py-2 text-sm text-white hover:bg-gray-700"
        >
          Upload images
        </Link>
      </div>

      {error && (
        <p className="mt-3 rounded border border-red-300 bg-red-50 p-3 text-sm text-red-700">
          {error}
        </p>
      )}

      <section className="mt-8">
        <h2 className="mb-2 text-xl font-bold">Datasets</h2>
        {datasets.length === 0 ? (
          <p className="rounded border border-gray-200 p-4 text-sm text-gray-600">
            No datasets yet. Upload images to create one.
          </p>
        ) : (
          <div className="overflow-x-auto rounded border border-gray-200">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-gray-200 text-gray-600">
                  <th className="px-3 py-2 font-normal">Dataset</th>
                  <th className="px-3 py-2 font-normal">Status</th>
                  <th className="px-3 py-2 font-normal">Images</th>
                  <th className="px-3 py-2 font-normal">Created</th>
                </tr>
              </thead>
              <tbody>
                {datasets.map((dataset) => (
                  <tr key={dataset.id} className="border-t border-gray-100">
                    <td className="px-3 py-2">
                      <span className="font-mono">{shortId(dataset.id)}</span>{" "}
                      {dataset.name}
                    </td>
                    <td className="px-3 py-2">
                      <StatusBadge status={dataset.status} />
                    </td>
                    <td className="px-3 py-2">{dataset.image_count}</td>
                    <td className="px-3 py-2">{formatDate(dataset.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="mt-8">
        <div className="mb-2 flex items-center justify-between gap-2">
          <h2 className="text-xl font-bold">Runs</h2>
          <button
            type="button"
            onClick={toggleNewRun}
            disabled={datasets.length === 0}
            className="rounded bg-gray-900 px-3 py-1 text-sm text-white hover:bg-gray-700 disabled:opacity-50"
          >
            {showNewRun ? "Close" : "New run"}
          </button>
        </div>
        {showNewRun && (
          <form onSubmit={handleCreateRun} className="mb-4 rounded border border-gray-200 p-4">
            <div className="grid gap-4 sm:grid-cols-2">
              <label className="text-sm">
                <span className="mb-1 block font-medium">Dataset</span>
                <select
                  value={newRunDatasetId}
                  onChange={(event) => setNewRunDatasetId(event.target.value)}
                  className="w-full rounded border border-gray-300 px-2 py-1.5"
                >
                  {datasets.map((dataset) => (
                    <option key={dataset.id} value={dataset.id}>
                      {shortId(dataset.id)} · {dataset.name} ({dataset.image_count} images)
                    </option>
                  ))}
                </select>
              </label>

              <label className="text-sm">
                <span className="mb-1 block font-medium">Method</span>
                <select
                  value={newRunMethod}
                  onChange={(event) => setNewRunMethod(event.target.value)}
                  className="w-full rounded border border-gray-300 px-2 py-1.5"
                >
                  <option value="splatfacto">Splatfacto (faster)</option>
                  <option value="nerfacto">Nerfacto (denser)</option>
                </select>
              </label>

              <div className="text-sm">
                <span className="mb-1 block font-medium">Iterations</span>
                <input
                  type="number"
                  min={1}
                  step={1}
                  value={newRunIterations}
                  onChange={(event) => setNewRunIterations(Number(event.target.value))}
                  className="w-full rounded border border-gray-300 px-2 py-1.5"
                />
                <div className="mt-1 flex flex-wrap gap-1">
                  {ITERATION_PRESETS.map((preset) => (
                    <button
                      key={preset}
                      type="button"
                      onClick={() => setNewRunIterations(preset)}
                      className={`rounded border px-2 py-0.5 text-xs ${
                        newRunIterations === preset
                          ? "border-gray-900 bg-gray-900 text-white"
                          : "border-gray-300 text-gray-700 hover:bg-gray-100"
                      }`}
                    >
                      {preset.toLocaleString()}
                    </button>
                  ))}
                </div>
              </div>

              <label className="text-sm">
                <span className="mb-1 block font-medium">Stride</span>
                <input
                  type="number"
                  min={1}
                  step={1}
                  value={newRunStride}
                  onChange={(event) => setNewRunStride(Number(event.target.value))}
                  className="w-full rounded border border-gray-300 px-2 py-1.5"
                />
              </label>

              <label className="text-sm">
                <span className="mb-1 block font-medium">Max side (COLMAP)</span>
                <select
                  value={newRunMaxSide}
                  onChange={(event) => setNewRunMaxSide(Number(event.target.value))}
                  className="w-full rounded border border-gray-300 px-2 py-1.5"
                >
                  {MAX_SIDE_CHOICES.map((size) => (
                    <option key={size} value={size}>
                      {size}px
                    </option>
                  ))}
                </select>
              </label>

              <label className="text-sm">
                <span className="mb-1 block font-medium">Execution</span>
                <select
                  value={newRunTarget}
                  onChange={(event) =>
                    setNewRunTarget(event.target.value === "kaggle" ? "kaggle" : "local")
                  }
                  className="w-full rounded border border-gray-300 px-2 py-1.5"
                >
                  <option value="local">Local worker</option>
                  <option value="kaggle" disabled={!kaggleStatus?.configured}>
                    Kaggle GPU
                  </option>
                </select>
                {!kaggleStatus && !kaggleError && (
                  <span className="mt-1 block text-xs text-gray-500">
                    Checking Kaggle availability…
                  </span>
                )}
                {kaggleError && (
                  <span className="mt-1 block text-xs text-amber-700">
                    Kaggle status unavailable ({kaggleError}); only the local worker can run
                    this.
                  </span>
                )}
                {kaggleStatus && !kaggleStatus.configured && (
                  <span className="mt-1 block text-xs text-gray-500">
                    Kaggle GPU is disabled until the backend environment has{" "}
                    <span className="font-mono">{kaggleStatus.missing.join(", ")}</span>.
                  </span>
                )}
              </label>
            </div>

            <button
              type="submit"
              disabled={newRunBusy}
              className="mt-4 rounded bg-gray-900 px-4 py-2 text-sm text-white hover:bg-gray-700 disabled:opacity-50"
            >
              {newRunBusy ? "Creating run…" : "Create run"}
            </button>
            {newRunError && (
              <p className="mt-3 rounded border border-red-300 bg-red-50 p-3 text-sm text-red-700">
                {newRunError}
              </p>
            )}
          </form>
        )}
        <form onSubmit={handleImport} className="mb-3 flex flex-wrap items-center gap-2">
          <input
            value={sourceDir}
            onChange={(event) => setSourceDir(event.target.value)}
            placeholder="<bundle>"
            className="w-72 rounded border border-gray-300 px-3 py-1 text-sm"
          />
          <button
            type="submit"
            disabled={importing || !sourceDir.trim()}
            className="rounded border border-gray-300 px-3 py-1 text-sm hover:bg-gray-100 disabled:opacity-50"
          >
            {importing ? "Importing…" : "Import run"}
          </button>
          <span className="text-xs text-gray-500">
            Imports a Kaggle bundle (result_manifest.json, metrics, logs, PLY) from the imports folder.
          </span>
          {importError && (
            <span className="text-sm text-red-700">{importError}</span>
          )}
        </form>
        {actionError && (
          <p className="mb-2 rounded border border-red-300 bg-red-50 p-3 text-sm text-red-700">
            {actionError}
          </p>
        )}
        {sortedRuns.length === 0 ? (
          <p className="rounded border border-gray-200 p-4 text-sm text-gray-600">
            No runs yet. Upload images to create a dataset and start a reconstruction run.
          </p>
        ) : (
          <div className="overflow-x-auto rounded border border-gray-200">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-gray-200 text-gray-600">
                  <th className="px-3 py-2 font-normal">Run</th>
                  <th className="px-3 py-2 font-normal">Method</th>
                  <th className="px-3 py-2 font-normal">Status</th>
                  <th className="px-3 py-2 font-normal">Created</th>
                  <th className="px-3 py-2 font-normal">Finished</th>
                  <th className="px-3 py-2 font-normal">Actions</th>
                </tr>
              </thead>
              <tbody>
                {sortedRuns.map((run) => {
                  const status = run.status.toUpperCase();
                  const busy = busyRunId === run.id;
                  return (
                    <tr key={run.id} className="border-t border-gray-100">
                      <td className="px-3 py-2">
                        <Link to={`/runs/${run.id}`} className="font-mono underline">
                          {shortId(run.id)}
                        </Link>
                      </td>
                      <td className="px-3 py-2 font-mono">
                        {run.method}
                        {run.config?.external === true && (
                          <span className="ml-2 rounded border border-gray-400 px-1 text-xs text-gray-600">
                            imported
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2">
                        <StatusBadge status={run.status} />
                      </td>
                      <td className="px-3 py-2">{formatDate(run.created_at)}</td>
                      <td className="px-3 py-2">{formatDate(run.finished_at)}</td>
                      <td className="px-3 py-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <Link to={`/runs/${run.id}`} className="underline">
                            Open
                          </Link>
                          {TERMINAL_STATUSES.has(status) && (
                            <button
                              type="button"
                              onClick={() => handleRunAction(run, "retry")}
                              disabled={busy}
                              className="rounded border border-gray-300 px-2 py-0.5 text-xs hover:bg-gray-100 disabled:opacity-50"
                            >
                              Retry
                            </button>
                          )}
                          {CANCELABLE_STATUSES.has(status) && (
                            <button
                              type="button"
                              onClick={() => handleRunAction(run, "cancel")}
                              disabled={busy}
                              className="rounded border border-gray-300 px-2 py-0.5 text-xs hover:bg-gray-100 disabled:opacity-50"
                            >
                              Cancel
                            </button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
