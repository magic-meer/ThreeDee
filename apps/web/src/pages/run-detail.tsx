import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import StageLadder from "../components/stage-ladder";
import type { StageRow, StageState } from "../components/stage-ladder";
import StatusBadge, { statusClasses } from "../components/status-badge";
import {
  cancelRun,
  downloadArtifactWithProgress,
  errorMessage,
  fetchArtifact,
  getKaggleStatus,
  getRun,
  getRunArtifacts,
  getRunLogs,
  getRunMetrics,
  isNotFound,
  listDatasets,
  reconcileRun,
  retryRun,
} from "../lib/api";
import type { Artifact, MissingArtifact, ReconcileRunResult, Run } from "../lib/api";
import { elapsedSeconds, formatBytes, formatDate, formatDuration } from "../lib/format";
import { describeEstimate, estimateRun, formatEstimateSpan } from "../lib/estimate";

const POLL_INTERVAL_MS = 3000;
const MAX_REFRESH_FAILURES = 3;
const ACTIVE_STATUSES = new Set([
  "CREATED",
  "QUEUED",
  "PREPROCESSING",
  "CLAIMED",
  "TRAINING",
  "RUNNING",
  "EVALUATING",
  "EXPORTING",
  "CANCELLING",
]);

const RUN_STAGES = [
  "Uploaded",
  "Queued",
  "Claimed",
  "Training",
  "Evaluating",
  "Rendering",
  "Downloading",
  "Completed",
] as const;

/** The stage index the worker's progress payload actually names, if any. */
function progressStageIndex(progress: Record<string, unknown>): number | null {
  const stage = typeof progress.stage === "string" ? progress.stage.toLowerCase() : "";
  if (!stage) return null;
  if (stage.includes("upload")) return 0;
  // Pushing the kernel is still pre-queue dispatch: mapping it later made the
  // ladder jump back to Queued once the kernel actually queued.
  if (stage.includes("queue") || stage.includes("wait") || stage.includes("push")) return 1;
  if (stage.includes("claim")) return 2;
  if (stage.includes("train")) return 3;
  if (stage.includes("eval")) return 4;
  if (stage.includes("render") || stage.includes("export") || stage.includes("mesh")) return 5;
  if (stage.includes("download") || stage.includes("import")) return 6;
  if (stage.includes("complet")) return 7;
  if (stage === "kaggle") {
    const kernel = typeof progress.kernel_status === "string" ? progress.kernel_status.toUpperCase() : "";
    if (kernel === "RUNNING") return 3;
    if (kernel === "QUEUED") return 1;
    if (kernel === "COMPLETE") return 6;
  }
  return null;
}

/**
 * The status to SHOW: a terminal status, or the real stage when one is reported.
 * The run status alone says TRAINING while a Kaggle kernel is still queued.
 */
export function displayStatus(run: Run): string {
  const status = run.status.toUpperCase();
  if (["COMPLETED", "FAILED", "CANCELLED", "CANCELLING", "PENDING_GPU_VALIDATION"].includes(status)) {
    return status;
  }
  const progress = run.progress ?? {};
  const stage = typeof progress.stage === "string" ? progress.stage.toLowerCase() : "";
  const kernel = typeof progress.kernel_status === "string" ? progress.kernel_status.toUpperCase() : "";
  if (stage.includes("upload")) return "UPLOADING";
  if (stage.includes("wait") || stage.includes("queue")) return "QUEUED";
  if (stage.includes("push")) return "DISPATCHING";
  if (stage.includes("kernel")) {
    if (kernel === "RUNNING") return "TRAINING";
    if (kernel === "ERROR") return "FAILED";
    return "QUEUED";
  }
  if (stage.includes("download") || stage.includes("import")) return "IMPORTING";
  return status;
}

function statusStageIndex(status: string): number | null {
  switch (status) {
    case "CREATED":
    case "QUEUED":
      return 1;
    case "CLAIMED":
    case "PREPROCESSING":
      return 2;
    case "TRAINING":
    case "RUNNING":
      return 3;
    case "EVALUATING":
      return 4;
    case "EXPORTING":
      return 5;
    case "COMPLETED":
      return 7;
    default:
      return null;
  }
}

/**
 * Map the run's real API fields onto the stage ladder. A stage is only marked
 * reached when the API reports it; later stages stay "unknown".
 */
export function deriveStages(run: Run): StageRow[] {
  const status = run.status.toUpperCase();
  const progress = run.progress ?? {};
  // A reported stage is the truth. The status is only a claim-level fallback:
  // the worker sets TRAINING on claim even while the kernel is still queued.
  const reached = progressStageIndex(progress) ?? statusStageIndex(status) ?? -1;

  if (status === "COMPLETED") {
    return RUN_STAGES.map((name) => ({ name, state: "done" as StageState }));
  }

  if (status === "FAILED" || status === "PENDING_GPU_VALIDATION") {
    // Without a reported stage, a started run was at least claimed for training
    // (the worker sets TRAINING on claim); an unstarted one was at most queued.
    const at = reached >= 0 ? reached : run.started_at ? 3 : 1;
    return RUN_STAGES.map((name, index) => ({
      name,
      state: index < at ? "done" : index === at ? "failed" : "unknown",
    }));
  }

  if (status === "CANCELLED" || status === "CANCELLING") {
    const at = reached >= 0 ? reached : run.started_at ? 3 : 1;
    return RUN_STAGES.map((name, index) => ({
      name,
      state: index < at ? "done" : index === at ? "cancelled" : "unknown",
    }));
  }

  const at = reached >= 0 ? reached : 0;
  return RUN_STAGES.map((name, index) => ({
    name,
    state: index < at ? "done" : index === at ? "current" : "unknown",
  }));
}

export interface MetricRow {
  name: string;
  value: number | null;
  unit: string | null;
  split: string | null;
}

interface ProgressSummary {
  stage: string | null;
  message: string | null;
  percent: number | null;
  step: number | null;
  totalSteps: number | null;
  elapsed: number | null;
  extras: Array<[string, unknown]>;
}

const PROGRESS_KEYS = new Set([
  "stage",
  "message",
  "percent",
  "progress",
  "step",
  "completed_steps",
  "total_steps",
  "elapsed_seconds",
]);

function summarizeProgress(progress: Record<string, unknown>): ProgressSummary {
  const percentRaw = progress.percent;
  const percent =
    typeof percentRaw === "number" && Number.isFinite(percentRaw) && percentRaw >= 0 && percentRaw <= 100
      ? percentRaw
      : null;
  const step =
    typeof progress.completed_steps === "number"
      ? progress.completed_steps
      : typeof progress.step === "number"
        ? progress.step
        : null;
  const totalSteps = typeof progress.total_steps === "number" ? progress.total_steps : null;
  const elapsed = typeof progress.elapsed_seconds === "number" ? progress.elapsed_seconds : null;
  return {
    stage: typeof progress.stage === "string" ? progress.stage : null,
    message: typeof progress.message === "string" ? progress.message : null,
    percent,
    step,
    totalSteps,
    elapsed,
    extras: Object.entries(progress).filter(([key]) => !PROGRESS_KEYS.has(key)),
  };
}

function normalizeLogs(entries: unknown[]): string[] {
  return entries.map((entry) => {
    if (typeof entry === "string") return entry;
    if (entry && typeof entry === "object") {
      const record = entry as Record<string, unknown>;
      const timestamp =
        typeof record.timestamp === "string"
          ? record.timestamp
          : typeof record.time === "string"
            ? record.time
            : null;
      const level = typeof record.level === "string" ? record.level : null;
      const message =
        typeof record.message === "string"
          ? record.message
          : typeof record.line === "string"
            ? record.line
            : JSON.stringify(record);
      return [timestamp, level, message].filter(Boolean).join(" ");
    }
    return String(entry);
  });
}

function metricRow(name: string, record: unknown): MetricRow {
  if (record && typeof record === "object") {
    // The API returns records like
    // {"psnr": {"name": "psnr", "value": 24.5, "unit": "dB", "split": "eval", ...}}.
    const fields = record as Record<string, unknown>;
    return {
      name: typeof fields.name === "string" ? fields.name : name,
      value: typeof fields.value === "number" && Number.isFinite(fields.value) ? fields.value : null,
      unit: typeof fields.unit === "string" ? fields.unit : null,
      split: typeof fields.split === "string" ? fields.split : null,
    };
  }
  return {
    name,
    value: typeof record === "number" ? record : null,
    unit: null,
    split: null,
  };
}

export function normalizeMetrics(raw: unknown): MetricRow[] {
  if (Array.isArray(raw)) {
    return raw.map((item, index) => {
      if (item && typeof item === "object") {
        const record = item as Record<string, unknown>;
        return metricRow(
          typeof record.name === "string" ? record.name : `metric_${index}`,
          record,
        );
      }
      return metricRow(`metric_${index}`, item);
    });
  }
  if (raw && typeof raw === "object") {
    return Object.entries(raw as Record<string, unknown>).map(([name, value]) =>
      metricRow(name, value),
    );
  }
  return [];
}

function renderValue(value: unknown): string {
  if (value === null || value === undefined) return "not measured";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

function runErrorMessage(error: unknown): string | null {
  if (error && typeof error === "object" && "message" in error) {
    const message = (error as { message: unknown }).message;
    if (typeof message === "string") return message;
  }
  return null;
}

interface RegistrationFailure {
  message: string;
  measured: string | null;
  hint: string | null;
}

/** The low-registration failure, whether the API sent its code or only the message. */
export function registrationFailure(error: unknown): RegistrationFailure | null {
  if (!error || typeof error !== "object") return null;
  const record = error as Record<string, unknown>;
  const code = typeof record.code === "string" ? record.code : null;
  const message = typeof record.message === "string" ? record.message : null;
  if (
    code !== "LOW_REGISTRATION" &&
    !(message ?? "").toLowerCase().includes("registration insufficient")
  ) {
    return null;
  }
  const details =
    record.details && typeof record.details === "object"
      ? (record.details as Record<string, unknown>)
      : null;
  const hint = details && typeof details.hint === "string" ? details.hint : null;
  const measured = message?.match(
    /registered (\d+)\/(\d+) images \(ratio=([\d.]+)\)(?:; required ratio=([\d.]+))?/,
  );
  return {
    message: message ?? "COLMAP registration insufficient",
    hint,
    measured: measured
      ? `${measured[1]} of ${measured[2]} images registered (ratio ${measured[3]}${
          measured[4] ? `, ${measured[4]} required` : ""
        })`
      : null,
  };
}

type ArtifactDownloadState =
  | { status: "idle" }
  | { status: "downloading"; path: string; received: number; total: number | null; startedAt: number }
  | { status: "error"; path: string; message: string };

function saveBlob(blob: Blob, fileName: string) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = fileName;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  // Give the browser a moment to start the save before releasing the URL.
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

function viewerLink(runId: string, relativePath: string): string {
  return `/viewer?run=${encodeURIComponent(runId)}&artifact=${encodeURIComponent(relativePath)}`;
}

// Older servers omit `cached`; an artifact listed without it was verified on disk.
function isCached(artifact: Artifact): boolean {
  return artifact.cached !== false;
}

function isPly(artifact: Artifact): boolean {
  return (artifact.relative_path ?? "").toLowerCase().endsWith(".ply");
}

export default function RunDetail() {
  const { runId } = useParams();
  const navigate = useNavigate();

  const [run, setRun] = useState<Run | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [logsError, setLogsError] = useState<string | null>(null);
  const [artifacts, setArtifacts] = useState<Artifact[]>([]);
  const [artifactsError, setArtifactsError] = useState<string | null>(null);
  const [artifactWarnings, setArtifactWarnings] = useState<string[]>([]);
  const [missingArtifacts, setMissingArtifacts] = useState<MissingArtifact[]>([]);
  const [metrics, setMetrics] = useState<MetricRow[]>([]);
  const [metricsError, setMetricsError] = useState<string | null>(null);
  const [metricsWarnings, setMetricsWarnings] = useState<string[]>([]);
  const [actionBusy, setActionBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [reconciling, setReconciling] = useState(false);
  const [reconcileResult, setReconcileResult] = useState<ReconcileRunResult | null>(null);
  const [reconcileError, setReconcileError] = useState<string | null>(null);
  const [kaggleConfigured, setKaggleConfigured] = useState<boolean | null>(null);
  const [download, setDownload] = useState<ArtifactDownloadState>({ status: "idle" });
  const [downloadedPaths, setDownloadedPaths] = useState<Set<string>>(() => new Set());
  const [fetchingPath, setFetchingPath] = useState<string | null>(null);
  const [fetchErrors, setFetchErrors] = useState<Record<string, string>>({});
  const [now, setNow] = useState(() => Date.now());
  const [datasetImageCount, setDatasetImageCount] = useState(0);

  const logRef = useRef<HTMLPreElement | null>(null);
  const runIdRef = useRef<string | undefined>(runId);
  const downloadAbortRef = useRef<AbortController | null>(null);
  const timerAnchor = run?.started_at ?? run?.created_at ?? null;
  const timerFrozenAt = run?.finished_at ?? null;
  const rawProgress = run?.progress ?? {};
  // A failed run's progress may lose the kernel field; the error details keep it.
  const errorDetails =
    run?.error && typeof run.error === "object"
      ? (run.error as { details?: Record<string, unknown> }).details
      : undefined;
  const kernelRef =
    (typeof rawProgress.kernel === "string" && rawProgress.kernel.trim() ? rawProgress.kernel : null) ??
    (errorDetails && typeof errorDetails.kernel === "string" ? errorDetails.kernel : null);

  const load = useCallback(async (): Promise<Run | null> => {
    if (!runId) return null;
    const requestedRunId = runId;
    // A response for a previous run id must never overwrite the current run.
    const isCurrent = () => runIdRef.current === requestedRunId;
    try {
      const next = await getRun(requestedRunId);
      if (!isCurrent()) return null;
      setRun(next);
      setError(null);
      const [logsResult, artifactsResult, metricsResult] = await Promise.allSettled([
        getRunLogs(requestedRunId),
        getRunArtifacts(requestedRunId),
        getRunMetrics(requestedRunId),
      ]);
      if (!isCurrent()) return null;
      if (logsResult.status === "fulfilled") {
        setLogs(normalizeLogs(logsResult.value.logs));
        setLogsError(null);
      } else if (isNotFound(logsResult.reason)) {
        setLogs([]);
        setLogsError(null);
      } else {
        setLogsError(errorMessage(logsResult.reason));
      }
      if (artifactsResult.status === "fulfilled") {
        setArtifacts(artifactsResult.value.artifacts);
        setArtifactWarnings(artifactsResult.value.warnings ?? []);
        setMissingArtifacts(artifactsResult.value.missing ?? []);
        setArtifactsError(null);
      } else if (isNotFound(artifactsResult.reason)) {
        setArtifacts([]);
        setArtifactWarnings([]);
        setMissingArtifacts([]);
        setArtifactsError(null);
      } else {
        setArtifactsError(errorMessage(artifactsResult.reason));
      }
      if (metricsResult.status === "fulfilled") {
        setMetrics(normalizeMetrics(metricsResult.value.metrics));
        setMetricsWarnings(metricsResult.value.warnings ?? []);
        setMetricsError(null);
      } else if (isNotFound(metricsResult.reason)) {
        setMetrics([]);
        setMetricsWarnings([]);
        setMetricsError(null);
      } else {
        setMetricsError(errorMessage(metricsResult.reason));
      }
      return next;
    } catch (err) {
      if (isCurrent()) setError(errorMessage(err));
      return null;
    } finally {
      if (isCurrent()) setLoading(false);
    }
  }, [runId]);

  useEffect(() => {
    // Resetting on every run id change keeps the previous run's data from
    // rendering under the new URL while the first request is in flight.
    runIdRef.current = runId;
    setRun(null);
    setLoading(true);
    setError(null);
    setLogs([]);
    setLogsError(null);
    setArtifacts([]);
    setArtifactsError(null);
    setArtifactWarnings([]);
    setMissingArtifacts([]);
    setMetrics([]);
    setMetricsError(null);
    setMetricsWarnings([]);
    setActionError(null);
    setReconciling(false);
    setReconcileResult(null);
    setReconcileError(null);
    setKaggleConfigured(null);
    downloadAbortRef.current?.abort();
    downloadAbortRef.current = null;
    setDownload({ status: "idle" });
    setDownloadedPaths(new Set());
    setFetchingPath(null);
    setFetchErrors({});

    let stopped = false;
    let timer: number | undefined;
    let failures = 0;
    const tick = async () => {
      const next = await load();
      if (stopped) return;
      if (!next) {
        // One transient refresh failure must not stop polling permanently.
        failures += 1;
        if (failures >= MAX_REFRESH_FAILURES) return;
      } else {
        failures = 0;
        if (!ACTIVE_STATUSES.has(next.status.toUpperCase())) return;
      }
      timer = window.setTimeout(() => {
        void tick();
      }, POLL_INTERVAL_MS);
    };
    void tick();
    return () => {
      stopped = true;
      if (timer !== undefined) window.clearTimeout(timer);
      downloadAbortRef.current?.abort();
      downloadAbortRef.current = null;
    };
  }, [load, runId]);

  useEffect(() => {
    // Only needed to disable "Check Kaggle" when the server has no credentials;
    // an unreachable status endpoint leaves it enabled and the server decides.
    if (!run || run.status.toUpperCase() !== "FAILED" || !kernelRef) return;
    let cancelled = false;
    getKaggleStatus()
      .then((status) => {
        if (!cancelled) setKaggleConfigured(status.configured);
      })
      .catch(() => {
        if (!cancelled) setKaggleConfigured(null);
      });
    return () => {
      cancelled = true;
    };
  }, [run?.id, run?.status, kernelRef]);

  useEffect(() => {
    // One second ticks only while the run is live; a finished run is frozen at
    // finished_at and a run change clears the interval.
    setNow(Date.now());
    if (!timerAnchor || timerFrozenAt) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [runId, timerAnchor, timerFrozenAt]);

  useEffect(() => {
    // The run payload has no image count; the dataset is the only source for it.
    setDatasetImageCount(0);
    const datasetId = run?.dataset_id;
    const projectId = run?.project_id;
    if (!datasetId || !projectId) return;
    let cancelled = false;
    listDatasets(projectId)
      .then((items) => {
        if (!cancelled) {
          setDatasetImageCount(items.find((item) => item.id === datasetId)?.image_count ?? 0);
        }
      })
      .catch(() => {
        // Unknown image count: the estimate stays unavailable rather than guessed.
      });
    return () => {
      cancelled = true;
    };
  }, [run?.dataset_id, run?.project_id]);

  useEffect(() => {
    const node = logRef.current;
    if (node) node.scrollTop = node.scrollHeight;
  }, [logs]);

  async function handleCancel() {
    if (!run) return;
    setActionBusy(true);
    setActionError(null);
    try {
      await cancelRun(run.id);
      await load();
    } catch (err) {
      setActionError(errorMessage(err));
    } finally {
      setActionBusy(false);
    }
  }

  async function handleRetry() {
    if (!run) return;
    setActionBusy(true);
    setActionError(null);
    try {
      const next = await retryRun(run.id);
      navigate(`/runs/${next.id}`);
    } catch (err) {
      setActionError(errorMessage(err));
    } finally {
      setActionBusy(false);
    }
  }

  async function handleReconcile() {
    if (!run) return;
    setReconciling(true);
    setReconcileError(null);
    setReconcileResult(null);
    try {
      // The server asks Kaggle for the kernel's real status and imports its
      // output only when the kernel actually completed.
      const result = await reconcileRun(run.id);
      setReconcileResult(result);
      await load();
    } catch (err) {
      setReconcileError(errorMessage(err));
    } finally {
      setReconciling(false);
    }
  }

  async function handleDownload(artifact: Artifact) {
    const path = artifact.relative_path;
    if (!path || !run || download.status === "downloading") return;
    // Export uses the local copy when present and pulls it from Kaggle first otherwise.
    if (!isCached(artifact)) {
      if (!artifact.fetchable) return;
      if (!(await handleFetch(artifact))) return;
    }
    const controller = new AbortController();
    downloadAbortRef.current = controller;
    const startedAt = Date.now();
    setDownload({ status: "downloading", path, received: 0, total: null, startedAt });
    try {
      const blob = await downloadArtifactWithProgress(run.id, path, {
        signal: controller.signal,
        onProgress: ({ receivedBytes, totalBytes }) =>
          setDownload({
            status: "downloading",
            path,
            received: receivedBytes,
            total: totalBytes,
            startedAt,
          }),
      });
      // A run change or unmount already reset the state; do not resurrect it.
      if (downloadAbortRef.current !== controller) return;
      saveBlob(blob, path.split("/").pop() ?? "artifact");
      setDownloadedPaths((prev) => new Set(prev).add(path));
      setDownload({ status: "idle" });
    } catch (error) {
      if (downloadAbortRef.current !== controller) return;
      setDownload(
        controller.signal.aborted
          ? { status: "idle" }
          : { status: "error", path, message: errorMessage(error) },
      );
    } finally {
      if (downloadAbortRef.current === controller) downloadAbortRef.current = null;
    }
  }

  async function handleFetch(artifact: Artifact): Promise<boolean> {
    const path = artifact.relative_path;
    if (!path || !run || fetchingPath !== null) return false;
    setFetchingPath(path);
    setFetchErrors((prev) => {
      const next = { ...prev };
      delete next[path];
      return next;
    });
    try {
      await fetchArtifact(run.id, path);
      await load();
      return true;
    } catch (err) {
      setFetchErrors((prev) => ({ ...prev, [path]: errorMessage(err) }));
      return false;
    } finally {
      setFetchingPath(null);
    }
  }

  async function handleRender(artifact: Artifact) {
    const path = artifact.relative_path;
    if (!path || !run) return;
    if (!isCached(artifact)) {
      if (!artifact.fetchable) return;
      // The viewer downloads through the artifact endpoint, so the file must be local first.
      if (!(await handleFetch(artifact))) return;
    }
    navigate(viewerLink(run.id, path));
  }

  function renderExportCell(artifact: Artifact) {
    const path = artifact.relative_path;
    if (!path || artifact.source === "database") return "—";
    if (!isCached(artifact)) {
      if (!artifact.fetchable) return <span className="text-xs text-gray-500 dark:text-gray-400">Not on disk</span>;
      return (
        <button type="button" onClick={() => void handleDownload(artifact)} className="underline">
          Export (fetch first)
        </button>
      );
    }
    const current = download.status !== "idle" && download.path === path ? download : null;

    if (current?.status === "downloading") {
      const elapsed = Math.max((Date.now() - current.startedAt) / 1000, 0.001);
      const speed = `${formatBytes(current.received / elapsed)}/s`;
      const percent =
        current.total !== null && current.total > 0
          ? Math.min(100, Math.floor((current.received / current.total) * 100))
          : null;
      return (
        <div className="flex w-44 flex-col items-start gap-1">
          <div
            className="h-1.5 w-full overflow-hidden rounded bg-gray-200 dark:bg-neutral-700"
            role="progressbar"
            aria-label={`Exporting ${path}`}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={percent ?? undefined}
          >
            {percent !== null ? (
              <div className="h-full bg-blue-600" style={{ width: `${percent}%` }} />
            ) : (
              <div className="h-full w-full animate-pulse bg-blue-600" />
            )}
          </div>
          <span className="text-xs text-gray-600 dark:text-gray-400">
            {percent !== null ? `${percent}% · ` : "Exporting · "}
            {formatBytes(current.received)}
            {current.total !== null ? ` of ${formatBytes(current.total)}` : ""} · {speed}
          </span>
          <button
            type="button"
            onClick={() => downloadAbortRef.current?.abort()}
            className="text-xs underline"
          >
            Cancel
          </button>
        </div>
      );
    }

    if (current?.status === "error") {
      return (
        <div className="flex w-44 flex-col items-start gap-1">
          <button type="button" onClick={() => void handleDownload(artifact)} className="underline">
            Retry export
          </button>
          <p className="text-xs text-red-700 dark:text-red-300">{current.message}</p>
        </div>
      );
    }

    if (downloadedPaths.has(path)) {
      return <span className="text-xs text-green-700 dark:text-green-300">Exported</span>;
    }

    return (
      <button
        type="button"
        onClick={() => void handleDownload(artifact)}
        disabled={download.status === "downloading"}
        className="underline disabled:opacity-50"
      >
        Export
      </button>
    );
  }

  function renderActionsCell(artifact: Artifact) {
    const path = artifact.relative_path;
    const cached = isCached(artifact);
    const fetchError = path ? fetchErrors[path] : undefined;
    const chip = cached
      ? { label: "Cached", className: "bg-green-100 text-green-800 dark:bg-green-950/50 dark:text-green-300" }
      : artifact.fetchable
        ? { label: "On Kaggle", className: "bg-amber-100 text-amber-800 dark:bg-amber-950/50 dark:text-amber-200" }
        : { label: "Missing", className: "bg-red-100 text-red-800 dark:bg-red-950/50 dark:text-red-300" };
    const busy = fetchingPath !== null || download.status === "downloading";
    return (
      <div className="flex w-56 flex-col items-start gap-1">
        <span className={`rounded px-1.5 py-0.5 text-xs ${chip.className}`}>{chip.label}</span>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          {isPly(artifact) && (
            <button
              type="button"
              onClick={() => void handleRender(artifact)}
              disabled={busy || (!cached && !artifact.fetchable)}
              title={
                !cached && !artifact.fetchable
                  ? "The PLY is not on disk and cannot be fetched"
                  : undefined
              }
              className="underline disabled:opacity-50"
            >
              Render in viewer
            </button>
          )}
          {renderExportCell(artifact)}
          {!cached && artifact.fetchable && (
            <button
              type="button"
              onClick={() => void handleFetch(artifact)}
              disabled={fetchingPath !== null}
              className="underline disabled:opacity-50"
            >
              {fetchingPath === path ? "Fetching…" : "Fetch"}
            </button>
          )}
        </div>
        {fetchError && <p className="text-xs text-red-700 dark:text-red-300">{fetchError}</p>}
      </div>
    );
  }

  if (!runId) {
    return (
      <div className="p-6">
        <p className="rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-3 text-red-700 dark:text-red-300">
          Missing run id in the URL.
        </p>
      </div>
    );
  }

  if (loading && !run) {
    return <div className="p-6 text-gray-600 dark:text-gray-400">Loading run…</div>;
  }

  if (!run) {
    return (
      <div className="p-6">
        <p className="rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-3 text-red-700 dark:text-red-300">
          {error ?? "Run not found."}
        </p>
        <Link to="/" className="mt-3 inline-block underline">
          Back to projects
        </Link>
      </div>
    );
  }

  const status = run.status.toUpperCase();
  const active = ACTIVE_STATUSES.has(status);
  const canRetry = status === "FAILED" || status === "CANCELLED" || status === "PENDING_GPU_VALIDATION";
  const anchorMs = timerAnchor ? new Date(timerAnchor).getTime() : Number.NaN;
  const clockEndMs = timerFrozenAt ? new Date(timerFrozenAt).getTime() : now;
  const liveSeconds =
    Number.isNaN(anchorMs) || Number.isNaN(clockEndMs)
      ? null
      : Math.max(0, (clockEndMs - anchorMs) / 1000);
  const executionTarget = run.config?.execution_target === "kaggle" ? "kaggle" : "local";
  const runEstimate = estimateRun(
    { ...(run.config ?? {}), method: run.method },
    { imageCount: datasetImageCount, executionTarget },
  );
  const progress = summarizeProgress(run.progress ?? {});
  const stages = deriveStages(run);
  const barPercent =
    progress.percent ??
    (progress.step !== null && progress.totalSteps
      ? Math.min(100, Math.round((progress.step / progress.totalSteps) * 100))
      : null);
  const elapsed = progress.elapsed ?? elapsedSeconds(run.started_at, run.finished_at);
  const errorText =
    run.error === null || run.error === undefined
      ? null
      : typeof run.error === "string"
        ? run.error
        : JSON.stringify(run.error, null, 2);
  const errorHeadline = runErrorMessage(run.error);
  const registration = registrationFailure(run.error);

  return (
    <div className="mx-auto max-w-5xl p-6">
      <p className="text-sm text-gray-500 dark:text-gray-400">
        <Link to={`/projects/${run.project_id}`} className="underline">
          Project
        </Link>{" "}
        / run
      </p>

      <div className="mt-1 flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">
            Run <span className="font-mono text-lg">{run.id}</span>
          </h1>
          <p className="text-sm text-gray-600 dark:text-gray-400">
            Method <span className="font-mono">{run.method}</span> · Dataset{" "}
            <span className="font-mono">{run.dataset_id}</span>
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge status={displayStatus(run)} />
          {liveSeconds !== null && (
            <span
              className="font-mono text-sm tabular-nums text-gray-600 dark:text-gray-400"
              title={`Started ${formatDate(timerAnchor)}`}
            >
              {formatDuration(liveSeconds)}
            </span>
          )}
          {runEstimate ? (
            <span
              className="text-xs text-gray-500 dark:text-gray-400"
              title={[describeEstimate(runEstimate), ...runEstimate.basis].join("\n")}
            >
              Est. {formatEstimateSpan(runEstimate.totalSeconds)}
              {runEstimate.confidence === "low" ? " (low confidence)" : ""}
              {timerFrozenAt !== null && liveSeconds !== null
                ? ` · actual ${formatDuration(liveSeconds)}`
                : ""}
            </span>
          ) : (
            <span
              className="text-xs text-gray-500 dark:text-gray-400"
              title="Needs a known image count, iteration count and method"
            >
              estimate unavailable
            </span>
          )}
          {active && status !== "CANCELLING" && (
            <button
              type="button"
              onClick={handleCancel}
              disabled={actionBusy}
              className="rounded border border-gray-300 dark:border-neutral-700 px-3 py-1 text-sm hover:bg-gray-100 dark:hover:bg-neutral-800 disabled:opacity-50"
            >
              Cancel run
            </button>
          )}
          {canRetry && (
            <button
              type="button"
              onClick={handleRetry}
              disabled={actionBusy}
              className="rounded border border-gray-300 dark:border-neutral-700 px-3 py-1 text-sm hover:bg-gray-100 dark:hover:bg-neutral-800 disabled:opacity-50"
            >
              Retry
            </button>
          )}
        </div>
      </div>

      {actionError && (
        <p className="mt-3 rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-3 text-sm text-red-700 dark:text-red-300">
          {actionError}
        </p>
      )}

      {error && (
        <p className="mt-3 rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-3 text-sm text-red-700 dark:text-red-300">
          Could not refresh the run: {error}
        </p>
      )}

      {status === "PENDING_GPU_VALIDATION" && (
        <div className={`mt-4 rounded border p-4 text-sm ${statusClasses(status)}`}>
          <p className="font-semibold">PENDING_GPU_VALIDATION</p>
          <p className="mt-1">
            This run stopped because GPU execution has not been validated on this hardware. It
            is not a completed reconstruction.
          </p>
        </div>
      )}

      {status === "FAILED" && (
        <div className={`mt-4 rounded border p-4 text-sm ${statusClasses(status)}`}>
          <p className="font-semibold">Run failed</p>
          {errorHeadline && <p className="mt-1">{errorHeadline}</p>}
          <p className="mt-1">See the error details and log tail below.</p>
          {kernelRef && (
            <div className="mt-3 flex flex-wrap items-center gap-3">
              <button
                type="button"
                onClick={() => void handleReconcile()}
                disabled={reconciling || kaggleConfigured === false}
                title={
                  kaggleConfigured === false
                    ? "Kaggle is not configured on the server"
                    : "Ask Kaggle for this run's kernel status and import its output if it completed"
                }
                className="rounded border border-gray-300 px-3 py-1 text-sm hover:bg-gray-100 disabled:opacity-50 dark:border-neutral-700 dark:hover:bg-neutral-800"
              >
                {reconciling ? "Checking Kaggle…" : "Check Kaggle"}
              </button>
              <span className="text-xs text-gray-600 dark:text-gray-400">
                Kernel <span className="font-mono">{kernelRef}</span>
                {kaggleConfigured === false ? " · Kaggle is not configured" : ""}
              </span>
            </div>
          )}
        </div>
      )}

      {(reconcileError || reconcileResult) && (
        <div className="mt-3 rounded border border-gray-300 p-3 text-sm dark:border-neutral-700">
          <p className="font-semibold">Kaggle reconcile</p>
          {reconcileError && (
            <p className="mt-1 text-red-700 dark:text-red-300">{reconcileError}</p>
          )}
          {reconcileResult && (
            <p className="mt-1 text-gray-700 dark:text-gray-300">{reconcileResult.message}</p>
          )}
        </div>
      )}

      {registration !== null && (
        <div className="mt-4 rounded border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900 dark:border-amber-800 dark:bg-amber-950/40 dark:text-amber-200">
          <p className="font-semibold">Too few camera poses could be recovered</p>
          <p className="mt-1">
            COLMAP could not match enough frames into a consistent camera path, so training never
            started. This usually means the camera moved too fast, the frames overlap too little,
            or many frames are blurry.
          </p>
          {registration.measured && (
            <p className="mt-2 font-mono text-xs">Measured: {registration.measured}</p>
          )}
          <p className="mt-3 font-medium">What to try</p>
          <ul className="mt-1 list-disc space-y-0.5 pl-5">
            <li>Raise the video FPS (15-30 for handheld video) so consecutive frames overlap more.</li>
            <li>Use stride 1 so every extracted frame reaches COLMAP.</li>
            <li>Re-capture more slowly, with steady motion and more overlap between views.</li>
            <li>Or upload sharp still images instead of a video.</li>
          </ul>
          {registration.hint && (
            <p className="mt-2 text-xs text-amber-800 dark:text-amber-300">
              Driver hint: {registration.hint}
            </p>
          )}
          <div className="mt-3 flex flex-wrap items-center gap-3">
            <button
              type="button"
              onClick={handleRetry}
              disabled={actionBusy}
              className="rounded border border-amber-400 px-3 py-1 text-sm hover:bg-amber-100 disabled:opacity-50 dark:border-amber-700 dark:hover:bg-amber-900/40"
            >
              Retry
            </button>
            <Link to={`/projects/${run.project_id}/upload`} className="text-xs underline">
              Upload stills instead
            </Link>
          </div>
        </div>
      )}

      {status === "CANCELLED" && (
        <div className={`mt-4 rounded border p-4 text-sm ${statusClasses(status)}`}>
          <p className="font-semibold">Run cancelled</p>
          <p className="mt-1">The worker stopped this run on request.</p>
        </div>
      )}

      <section className="mt-6 rounded border border-gray-200 dark:border-neutral-800 p-4">
        <h2 className="mb-3 text-lg font-bold">Progress</h2>
        <StageLadder stages={stages} />
        <p className="mt-2 text-xs text-gray-500 dark:text-gray-400">
          Stages come only from the run status and progress the API reports; stages it does not
          report stay marked as not reported.
        </p>
        {progress.stage && (
          <p className="mt-3 text-sm">
            API stage: <span className="font-mono">{progress.stage}</span>
          </p>
        )}
        {progress.message && <p className="mt-1 text-sm text-gray-700 dark:text-gray-300">{progress.message}</p>}
        {barPercent !== null ? (
          <div className="mt-3">
            <div className="h-2 w-full rounded bg-gray-200 dark:bg-neutral-700">
              <div
                className="h-2 rounded bg-blue-600"
                style={{ width: `${barPercent}%` }}
                role="progressbar"
                aria-valuenow={barPercent}
                aria-valuemin={0}
                aria-valuemax={100}
              />
            </div>
            <p className="mt-1 text-sm text-gray-600 dark:text-gray-400">
              {progress.step !== null && progress.totalSteps
                ? `${progress.step} / ${progress.totalSteps} steps (${barPercent}%)`
                : `${barPercent}%`}
            </p>
          </div>
        ) : (
          <p className="mt-3 text-sm text-gray-600 dark:text-gray-400">
            No measured progress percentage is available; the API reports only the active stage
            and elapsed time.
          </p>
        )}
        <p className="mt-2 text-sm text-gray-600 dark:text-gray-400">
          Elapsed: {elapsed !== null ? formatDuration(elapsed) : "unknown"}
        </p>
        {progress.extras.length > 0 && (
          <details className="mt-3">
            <summary className="cursor-pointer text-sm text-gray-700 dark:text-gray-300">
              Additional progress data
            </summary>
            <table className="mt-2 w-full text-left text-sm">
              <tbody>
                {progress.extras.map(([key, value]) => (
                  <tr key={key} className="border-t border-gray-100 dark:border-neutral-800">
                    <th className="py-1 pr-3 align-top font-mono font-normal text-gray-600 dark:text-gray-400">
                      {key}
                    </th>
                    <td className="break-all py-1 font-mono text-xs">{renderValue(value)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>
        )}
      </section>

      <section className="mt-4 rounded border border-gray-200 dark:border-neutral-800 p-4">
        <h2 className="mb-3 text-lg font-bold">Timestamps</h2>
        <table className="w-full text-left text-sm">
          <tbody>
            {[
              ["Created", run.created_at],
              ["Started", run.started_at],
              ["Finished", run.finished_at],
              ["Worker heartbeat", run.heartbeat_at],
            ].map(([label, value]) => (
              <tr key={label} className="border-t border-gray-100 dark:border-neutral-800">
                <th className="w-40 py-1 font-normal text-gray-600 dark:text-gray-400">{label}</th>
                <td className="py-1">{formatDate(value)}</td>
              </tr>
            ))}
            <tr className="border-t border-gray-100 dark:border-neutral-800">
              <th className="py-1 font-normal text-gray-600 dark:text-gray-400">Worker</th>
              <td className="py-1 font-mono">{run.worker_id ?? "not assigned"}</td>
            </tr>
          </tbody>
        </table>
      </section>

      <section className="mt-4 rounded border border-gray-200 dark:border-neutral-800 p-4">
        <h2 className="mb-2 text-lg font-bold">Configuration</h2>
        {Object.keys(run.config ?? {}).length === 0 ? (
          <p className="text-sm text-gray-600 dark:text-gray-400">No configuration recorded for this run.</p>
        ) : (
          <pre className="overflow-auto rounded bg-gray-50 dark:bg-neutral-800/60 p-3 text-xs">
            {JSON.stringify(run.config, null, 2)}
          </pre>
        )}
      </section>

      <section className="mt-4 rounded border border-gray-200 dark:border-neutral-800 p-4">
        <h2 className="mb-2 text-lg font-bold">Error details</h2>
        {errorText === null ? (
          <p className="text-sm text-gray-600 dark:text-gray-400">No error recorded for this run.</p>
        ) : (
          <pre className="overflow-auto rounded border border-red-200 bg-red-50 dark:bg-red-950/40 p-3 text-xs text-red-800 dark:text-red-300">
            {errorText}
          </pre>
        )}
      </section>

      <section className="mt-4 rounded border border-gray-200 dark:border-neutral-800 p-4">
        <h2 className="mb-2 text-lg font-bold">Log tail</h2>
        {logsError ? (
          <p className="rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-3 text-sm text-red-700 dark:text-red-300">
            Logs unavailable: {logsError}
          </p>
        ) : logs.length === 0 ? (
          <p className="text-sm text-gray-600 dark:text-gray-400">No log output has been recorded yet.</p>
        ) : (
          <pre
            ref={logRef}
            className="max-h-80 overflow-auto rounded bg-gray-900 p-3 text-xs leading-5 text-gray-100"
          >
            {logs.join("\n")}
          </pre>
        )}
      </section>

      <section className="mt-4 rounded border border-gray-200 dark:border-neutral-800 p-4">
        <h2 className="mb-2 text-lg font-bold">Metrics</h2>
        {metricsWarnings.length > 0 && (
          <div className="mb-3 rounded border border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 p-3 text-sm text-amber-900 dark:text-amber-200">
            <p className="font-semibold">Metric warnings</p>
            <ul className="mt-1 list-disc space-y-0.5 pl-5">
              {metricsWarnings.map((warning, index) => (
                <li key={index}>{warning}</li>
              ))}
            </ul>
          </div>
        )}
        {metricsError ? (
          <p className="rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-3 text-sm text-red-700 dark:text-red-300">
            Metrics unavailable: {metricsError}
          </p>
        ) : metrics.length === 0 ? (
          <p className="text-sm text-gray-600 dark:text-gray-400">
            No metrics recorded. Values appear only when the engine actually measures them.
          </p>
        ) : (
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-gray-200 dark:border-neutral-800 text-gray-600 dark:text-gray-400">
                <th className="py-1 font-normal">Metric</th>
                <th className="py-1 font-normal">Value</th>
                <th className="py-1 font-normal">Unit</th>
                <th className="py-1 font-normal">Split</th>
              </tr>
            </thead>
            <tbody>
              {metrics.map((metric, index) => (
                <tr
                  key={`${metric.name}-${metric.split ?? ""}-${index}`}
                  className="border-t border-gray-100 dark:border-neutral-800"
                >
                  <td className="py-1 font-mono">{metric.name}</td>
                  <td className="py-1">
                    {metric.value === null ? (
                      <span className="italic text-gray-500 dark:text-gray-400">not measured</span>
                    ) : (
                      metric.value
                    )}
                  </td>
                  <td className="py-1">{metric.unit ?? "—"}</td>
                  <td className="py-1">{metric.split ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="mt-4 rounded border border-gray-200 dark:border-neutral-800 p-4">
        <h2 className="mb-2 text-lg font-bold">Artifacts</h2>
        {(artifactWarnings.length > 0 || missingArtifacts.length > 0) && (
          <div className="mb-3 rounded border border-amber-300 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 p-3 text-sm text-amber-900 dark:text-amber-200">
            <p className="font-semibold">Artifact warnings</p>
            <ul className="mt-1 list-disc space-y-0.5 pl-5">
              {missingArtifacts.map((item) => (
                <li key={`missing-${item.relative_path}`}>
                  Missing <span className="font-mono">{item.relative_path}</span> ({item.reason})
                </li>
              ))}
              {artifactWarnings.map((warning, index) => (
                <li key={`warning-${index}`}>{warning}</li>
              ))}
            </ul>
          </div>
        )}
        {artifactsError ? (
          <p className="rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-3 text-sm text-red-700 dark:text-red-300">
            Artifacts unavailable: {artifactsError}
          </p>
        ) : artifacts.length === 0 ? (
          <p className="text-sm text-gray-600 dark:text-gray-400">No artifacts registered for this run yet.</p>
        ) : (
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-gray-200 dark:border-neutral-800 text-gray-600 dark:text-gray-400">
                <th className="py-1 font-normal">Kind</th>
                <th className="py-1 font-normal">Path</th>
                <th className="py-1 font-normal">Type</th>
                <th className="py-1 font-normal">Size</th>
                <th className="py-1 font-normal">Created</th>
                <th className="py-1 font-normal">Actions</th>
              </tr>
            </thead>
            <tbody>
              {artifacts.map((artifact, index) => (
                <tr
                  key={artifact.id ?? `${artifact.relative_path ?? "artifact"}-${index}`}
                  className="border-t border-gray-100 dark:border-neutral-800"
                >
                  <td className="py-1">{artifact.kind ?? "—"}</td>
                  <td className="break-all py-1 font-mono text-xs">
                    {artifact.relative_path ?? "—"}
                  </td>
                  <td className="py-1">{artifact.mime_type ?? "—"}</td>
                  <td className="py-1">{formatBytes(artifact.size_bytes)}</td>
                  <td className="py-1">{formatDate(artifact.created_at)}</td>
                  <td className="py-1">
                    {renderActionsCell(artifact)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </div>
  );
}
