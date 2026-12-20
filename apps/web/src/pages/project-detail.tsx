import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import StatusBadge from "../components/status-badge";
import KaggleStatusPanel, { kaggleDispatchBlockedReason } from "../components/kaggle-status";
import ResizableSplit from "../components/resizable-split";
import {
  cancelRun,
  createRun,
  datasetRunnableReason,
  datasetStatusLabel,
  errorMessage,
  getKaggleStatus,
  getProject,
  importRun,
  isDatasetRunnable,
  listDatasets,
  listRuns,
  retryRun,
} from "../lib/api";
import type { Dataset, KaggleStatus, Project, Run } from "../lib/api";
import { formatDate, shortId } from "../lib/format";
import { describeEstimate, estimateRun } from "../lib/estimate";
import { MAX_SIDE_CHOICES } from "../lib/image-prep";
import { clickableRowClass, rowActivation } from "../lib/rows";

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
// Video frame sampling: mirrors the driver's validated ranges (1..60 fps, 1..1000 frames).
const VIDEO_FPS_CHOICES = [2, 4, 8, 15, 30, 60] as const;
const RECOMMENDED_VIDEO_FPS = 15;
const VIDEO_MAX_FRAME_CHOICES = [100, 300, 600, 1000] as const;
const RECOMMENDED_VIDEO_MAX_FRAMES = 300;
const SPLIT_STORAGE_KEY = "threedee:project-split";

function runTimestamp(run: Run): number {
  const time = run.created_at ? new Date(run.created_at).getTime() : Number.NaN;
  return Number.isNaN(time) ? Number.NEGATIVE_INFINITY : time;
}

function sortRunsNewestFirst(runs: Run[]): Run[] {
  return [...runs].sort((a, b) => runTimestamp(b) - runTimestamp(a));
}

function CountBadge({ count }: { count: number }) {
  return (
    <span className="ml-1.5 rounded-sm border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 px-1 font-mono text-[10px] font-normal leading-4 tabular-nums tracking-normal text-neutral-500 dark:text-neutral-400">
      {count}
    </span>
  );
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
  const [newRunVideoFps, setNewRunVideoFps] = useState<number>(RECOMMENDED_VIDEO_FPS);
  const [newRunVideoMaxFrames, setNewRunVideoMaxFrames] = useState<number>(
    RECOMMENDED_VIDEO_MAX_FRAMES,
  );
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
    if (!showNewRun) {
      const current = datasets.find((item) => item.id === newRunDatasetId);
      if (!current || !isDatasetRunnable(current)) {
        setNewRunDatasetId((datasets.find(isDatasetRunnable) ?? datasets[0])?.id ?? "");
      }
    }
    setShowNewRun((open) => !open);
  }

  async function handleCreateRun(event: FormEvent) {
    event.preventDefault();
    if (!projectId || newRunBusy) return;
    setNewRunError(null);
    const selectedDataset = datasets.find((item) => item.id === newRunDatasetId);
    if (!selectedDataset) {
      setNewRunError("Choose a dataset.");
      return;
    }
    const notRunnable = datasetRunnableReason(selectedDataset);
    if (notRunnable) {
      setNewRunError(`This dataset cannot start a run: ${notRunnable}.`);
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
    if (selectedDataset.source_type === "video") {
      config.video_fps = newRunVideoFps;
      config.video_max_frames = newRunVideoMaxFrames;
    }
    if (newRunTarget === "local") {
      // The local engine reads max_num_iterations; Kaggle's driver reads iterations.
      config.max_num_iterations = newRunIterations;
    }
    if (newRunTarget === "kaggle") {
      // The page may be stale (quota can drain while it is open): re-check now.
      let fresh: KaggleStatus;
      try {
        fresh = await getKaggleStatus();
      } catch (err) {
        const message = errorMessage(err);
        setKaggleError(message);
        setNewRunError(`Kaggle run refused: could not refresh Kaggle status (${message}).`);
        return;
      }
      setKaggleStatus(fresh);
      setKaggleError(null);
      const blocked = kaggleDispatchBlockedReason(fresh, null);
      if (blocked) {
        setNewRunError(`Kaggle run refused: ${blocked}`);
        return;
      }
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
    return <div className="p-4 text-sm text-neutral-600 dark:text-neutral-400">Loading project…</div>;
  }

  if (!project) {
    return (
      <div className="p-4">
        <p className="rounded-sm border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-2 text-sm text-red-700 dark:text-red-300">
          {error ?? "Project not found."}
        </p>
        <Link to="/" className="mt-3 inline-block text-sm underline">
          Back to projects
        </Link>
      </div>
    );
  }

  const sortedRuns = sortRunsNewestFirst(runs);
  const kaggleAvailable = kaggleDispatchBlockedReason(kaggleStatus, kaggleError) === null;
  const newRunDataset = datasets.find((item) => item.id === newRunDatasetId) ?? null;
  const newRunIsVideo = newRunDataset?.source_type === "video";
  const newRunEstimate = estimateRun(
    { method: newRunMethod, iterations: newRunIterations, stride: newRunStride },
    {
      imageCount: newRunDataset?.image_count ?? 0,
      executionTarget: newRunTarget,
    },
  );

  return (
    <div className="flex flex-col xl:h-full xl:min-h-0">
      <div className="flex flex-wrap items-start justify-between gap-2 border-b border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 px-4 py-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-baseline gap-x-2">
            <h1 className="truncate text-base font-semibold">{project.name}</h1>
            <span className="truncate font-mono text-[11px] text-neutral-500 dark:text-neutral-400" title={project.id}>
              {project.id}
            </span>
          </div>
          <p className="truncate text-xs text-neutral-500 dark:text-neutral-400" title={project.description ?? undefined}>
            {project.description || "No description."} · created {formatDate(project.created_at)}
          </p>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <Link to={`/projects/${project.id}/upload`} className="btn">
            Upload images
          </Link>
          <button
            type="button"
            onClick={toggleNewRun}
            disabled={datasets.length === 0}
            className="btn-primary"
          >
            {showNewRun ? "Close" : "New run"}
          </button>
        </div>
      </div>

      {error && (
        <p className="mx-3 mt-2 rounded-sm border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-2 text-xs text-red-700 dark:text-red-300">
          {error}
        </p>
      )}

      <ResizableSplit
        storageKey={SPLIT_STORAGE_KEY}
        className="p-3 xl:min-h-0 xl:flex-1"
        start={
          <section className="panel flex min-w-0 flex-1 flex-col xl:min-h-0">
            <header className="panel-header">
              <h2 className="panel-title">
                Runs <CountBadge count={sortedRuns.length} />
              </h2>
            </header>
            <div className="min-h-0 flex-1 overflow-auto">
              {showNewRun && (
                <form onSubmit={handleCreateRun} className="border-b border-neutral-200 dark:border-neutral-800 p-3">
                  <div className="grid gap-3 sm:grid-cols-2">
                    <label className="text-xs">
                      <span className="mb-1 block font-medium text-neutral-600 dark:text-neutral-400">Dataset</span>
                      <select
                        value={newRunDatasetId}
                        onChange={(event) => setNewRunDatasetId(event.target.value)}
                        className="field w-full"
                      >
                        {datasets.map((dataset) => {
                          const reason = datasetRunnableReason(dataset);
                          return (
                            <option
                              key={dataset.id}
                              value={dataset.id}
                              disabled={reason !== null}
                            >
                              {shortId(dataset.id)} · {dataset.name} ·{" "}
                              {datasetStatusLabel(dataset)}
                              {reason ? ` · ${reason}` : ""}
                            </option>
                          );
                        })}
                      </select>
                    </label>

                    <label className="text-xs">
                      <span className="mb-1 block font-medium text-neutral-600 dark:text-neutral-400">Method</span>
                      <select
                        value={newRunMethod}
                        onChange={(event) => setNewRunMethod(event.target.value)}
                        className="field w-full"
                      >
                        <option value="splatfacto">Splatfacto (faster)</option>
                        <option value="nerfacto">Nerfacto (denser)</option>
                      </select>
                    </label>

                    <div className="text-xs">
                      <span className="mb-1 block font-medium text-neutral-600 dark:text-neutral-400">Iterations</span>
                      <input
                        type="number"
                        min={1}
                        step={1}
                        value={newRunIterations}
                        onChange={(event) => setNewRunIterations(Number(event.target.value))}
                        className="field w-full"
                      />
                      <div className="mt-1 flex flex-wrap gap-1">
                        {ITERATION_PRESETS.map((preset) => (
                          <button
                            key={preset}
                            type="button"
                            onClick={() => setNewRunIterations(preset)}
                            className={`rounded-sm border px-1.5 py-0.5 font-mono text-[10px] ${
                              newRunIterations === preset
                                ? "border-neutral-900 bg-neutral-900 text-white dark:border-neutral-100 dark:bg-neutral-100 dark:text-neutral-900"
                                : "border-neutral-300 dark:border-neutral-700 text-neutral-700 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800"
                            }`}
                          >
                            {preset.toLocaleString()}
                          </button>
                        ))}
                      </div>
                    </div>

                    <label className="text-xs">
                      <span className="mb-1 block font-medium text-neutral-600 dark:text-neutral-400">Stride</span>
                      <input
                        type="number"
                        min={1}
                        step={1}
                        value={newRunStride}
                        onChange={(event) => setNewRunStride(Number(event.target.value))}
                        className="field w-full"
                      />
                    </label>

                    <label className="text-xs">
                      <span className="mb-1 block font-medium text-neutral-600 dark:text-neutral-400">
                        Max side (COLMAP)
                      </span>
                      <select
                        value={newRunMaxSide}
                        onChange={(event) => setNewRunMaxSide(Number(event.target.value))}
                        className="field w-full"
                      >
                        {MAX_SIDE_CHOICES.map((size) => (
                          <option key={size} value={size}>
                            {size}px
                          </option>
                        ))}
                      </select>
                    </label>

                    {newRunIsVideo && (
                      <>
                        <label className="text-xs">
                          <span className="mb-1 flex items-center gap-1.5 font-medium text-neutral-600 dark:text-neutral-400">
                            Frames per second
                            <span className="rounded-sm border border-green-600 px-1 text-[10px] font-normal text-green-700 dark:border-green-500 dark:text-green-300">
                              recommended {RECOMMENDED_VIDEO_FPS}
                            </span>
                          </span>
                          <select
                            value={newRunVideoFps}
                            onChange={(event) => setNewRunVideoFps(Number(event.target.value))}
                            className="field w-full"
                          >
                            {VIDEO_FPS_CHOICES.map((value) => (
                              <option key={value} value={value}>
                                {value} fps
                              </option>
                            ))}
                          </select>
                          <span className="mt-1 block text-[11px] text-neutral-500 dark:text-neutral-400">
                            Frames sampled per second of the video. 15 is recommended for handheld
                            video; raise it for fast camera motion.
                          </span>
                        </label>

                        <label className="text-xs">
                          <span className="mb-1 flex items-center gap-1.5 font-medium text-neutral-600 dark:text-neutral-400">
                            Max frames
                            <span className="rounded-sm border border-green-600 px-1 text-[10px] font-normal text-green-700 dark:border-green-500 dark:text-green-300">
                              recommended {RECOMMENDED_VIDEO_MAX_FRAMES}
                            </span>
                          </span>
                          <select
                            value={newRunVideoMaxFrames}
                            onChange={(event) =>
                              setNewRunVideoMaxFrames(Number(event.target.value))
                            }
                            className="field w-full"
                          >
                            {VIDEO_MAX_FRAME_CHOICES.map((value) => (
                              <option key={value} value={value}>
                                {value} frames
                              </option>
                            ))}
                          </select>
                          <span className="mt-1 block text-[11px] text-neutral-500 dark:text-neutral-400">
                            More frames = better overlap but slower COLMAP.
                          </span>
                        </label>
                      </>
                    )}

                    <label className="text-xs">
                      <span className="mb-1 block font-medium text-neutral-600 dark:text-neutral-400">Execution</span>
                      <select
                        value={newRunTarget}
                        onChange={(event) =>
                          setNewRunTarget(event.target.value === "kaggle" ? "kaggle" : "local")
                        }
                        className="field w-full"
                      >
                        <option value="local">Local worker</option>
                        <option value="kaggle" disabled={!kaggleAvailable}>
                          Kaggle GPU
                        </option>
                      </select>
                      <KaggleStatusPanel status={kaggleStatus} error={kaggleError} />
                    </label>
                  </div>

                  <p
                    className="mt-3 text-xs text-neutral-500 dark:text-neutral-400"
                    title={newRunEstimate?.basis.join("\n")}
                  >
                    {newRunEstimate ? describeEstimate(newRunEstimate) : "Estimate unavailable."}
                  </p>

                  <button type="submit" disabled={newRunBusy} className="btn-primary mt-3">
                    {newRunBusy ? "Creating run…" : "Create run"}
                  </button>
                  {newRunError && (
                    <p className="mt-2 rounded-sm border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-2 text-xs text-red-700 dark:text-red-300">
                      {newRunError}
                    </p>
                  )}
                </form>
              )}
              <form
                onSubmit={handleImport}
                className="flex flex-wrap items-center gap-2 border-b border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900 px-3 py-2"
              >
                <input
                  value={sourceDir}
                  onChange={(event) => setSourceDir(event.target.value)}
                  placeholder="<bundle>"
                  aria-label="Kaggle bundle folder to import"
                  className="field w-64"
                />
                <button type="submit" disabled={importing || !sourceDir.trim()} className="btn">
                  {importing ? "Importing…" : "Import run"}
                </button>
                <span className="hidden text-[11px] text-neutral-500 dark:text-neutral-400 xl:inline">
                  Imports a Kaggle bundle (result_manifest.json, metrics, logs, PLY) from the imports
                  folder.
                </span>
                {importError && <span className="text-xs text-red-700 dark:text-red-300">{importError}</span>}
              </form>
              {actionError && (
                <p className="m-2 rounded-sm border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-2 text-xs text-red-700 dark:text-red-300">
                  {actionError}
                </p>
              )}
              {sortedRuns.length === 0 ? (
                <p className="p-3 text-xs text-neutral-500 dark:text-neutral-400">
                  No runs yet. Upload images to create a dataset and start a reconstruction run.
                </p>
              ) : (
                <table className="w-full min-w-[420px] text-left text-xs">
                  <thead className="sticky top-0 bg-neutral-50 dark:bg-neutral-900 text-[10px] uppercase tracking-wider text-neutral-500 dark:text-neutral-400">
                    <tr className="border-b border-neutral-200 dark:border-neutral-800">
                      <th className="px-3 py-1.5 font-medium">Run</th>
                      <th className="px-3 py-1.5 font-medium">Status</th>
                      <th className="px-3 py-1.5 font-medium">Created</th>
                      <th className="px-3 py-1.5 font-medium">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sortedRuns.map((run) => {
                      const status = run.status.toUpperCase();
                      const busy = busyRunId === run.id;
                      return (
                        <tr
                          key={run.id}
                          {...rowActivation(() => navigate(`/runs/${run.id}`))}
                          className={`border-t border-neutral-100 dark:border-neutral-800 hover:bg-neutral-50 dark:hover:bg-neutral-800/60 ${clickableRowClass}`}
                        >
                          <td className="px-3 py-1.5">
                            <Link
                              to={`/runs/${run.id}`}
                              onClick={(event) => event.stopPropagation()}
                              className="font-mono underline"
                            >
                              {shortId(run.id)}
                            </Link>
                            <span className="ml-1.5 font-mono text-[11px] text-neutral-500 dark:text-neutral-400">
                              {run.method}
                            </span>
                            {run.config?.external === true && (
                              <span className="ml-1.5 rounded-sm border border-neutral-400 dark:border-neutral-600 px-1 text-[10px] uppercase text-neutral-600 dark:text-neutral-400">
                                imported
                              </span>
                            )}
                          </td>
                          <td className="px-3 py-1.5">
                            <StatusBadge status={run.status} />
                          </td>
                          <td className="whitespace-nowrap px-3 py-1.5 font-mono text-[11px] text-neutral-600 dark:text-neutral-400">
                            {formatDate(run.created_at)}
                            <div className="text-[10px] text-neutral-400 dark:text-neutral-500">
                              → {formatDate(run.finished_at)}
                            </div>
                          </td>
                          <td className="px-3 py-1.5">
                            <div className="flex flex-wrap items-center gap-2">
                              {TERMINAL_STATUSES.has(status) && (
                                <button
                                  type="button"
                                  onClick={(event) => {
                                    event.stopPropagation();
                                    void handleRunAction(run, "retry");
                                  }}
                                  disabled={busy}
                                  className="btn px-2 py-0.5 text-[11px]"
                                >
                                  Retry
                                </button>
                              )}
                              {CANCELABLE_STATUSES.has(status) && (
                                <button
                                  type="button"
                                  onClick={(event) => {
                                    event.stopPropagation();
                                    void handleRunAction(run, "cancel");
                                  }}
                                  disabled={busy}
                                  className="btn px-2 py-0.5 text-[11px]"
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
              )}
            </div>
          </section>
        }
        end={
          <section className="panel flex min-w-0 flex-1 flex-col xl:min-h-0">
            <header className="panel-header">
              <h2 className="panel-title">
                Datasets <CountBadge count={datasets.length} />
              </h2>
            </header>
            <div className="min-h-0 flex-1 overflow-auto">
              {datasets.length === 0 ? (
                <p className="p-3 text-xs text-neutral-500 dark:text-neutral-400">
                  No datasets yet. Upload images to create one.
                </p>
              ) : (
                <table className="w-full min-w-[320px] text-left text-xs">
                  <thead className="sticky top-0 bg-neutral-50 dark:bg-neutral-900 text-[10px] uppercase tracking-wider text-neutral-500 dark:text-neutral-400">
                    <tr className="border-b border-neutral-200 dark:border-neutral-800">
                      <th className="px-3 py-1.5 font-medium">Dataset</th>
                      <th className="px-3 py-1.5 font-medium">Status</th>
                      <th className="px-3 py-1.5 text-right font-medium">Images</th>
                    </tr>
                  </thead>
                  <tbody>
                    {datasets.map((dataset) => (
                      <tr
                        key={dataset.id}
                        className="border-t border-neutral-100 dark:border-neutral-800 hover:bg-neutral-50 dark:hover:bg-neutral-800/60"
                      >
                        <td className="px-3 py-1.5">
                          <div className="truncate" title={dataset.name}>
                            <span className="font-mono text-[11px] text-neutral-500 dark:text-neutral-400">
                              {shortId(dataset.id)}
                            </span>{" "}
                            {dataset.name}
                          </div>
                          <div className="font-mono text-[10px] text-neutral-400 dark:text-neutral-500">
                            {formatDate(dataset.created_at)}
                          </div>
                        </td>
                        <td className="px-3 py-1.5">
                          <StatusBadge status={datasetStatusLabel(dataset)} />
                          <span className="ml-1 font-mono text-[10px] text-neutral-500 dark:text-neutral-400">
                            {dataset.stored_file_count ?? dataset.image_count} files
                          </span>
                        </td>
                        <td className="px-3 py-1.5 text-right font-mono tabular-nums">
                          {dataset.image_count}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </section>
        }
      />
    </div>
  );
}
