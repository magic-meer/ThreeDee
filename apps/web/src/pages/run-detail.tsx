import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import StatusBadge, { statusClasses } from "../components/status-badge";
import {
  artifactDownloadUrl,
  cancelRun,
  errorMessage,
  getRun,
  getRunArtifacts,
  getRunLogs,
  getRunMetrics,
  isNotFound,
  retryRun,
} from "../lib/api";
import type { Artifact, MissingArtifact, Run } from "../lib/api";
import { elapsedSeconds, formatBytes, formatDate, formatDuration } from "../lib/format";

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

  const logRef = useRef<HTMLPreElement | null>(null);
  const runIdRef = useRef<string | undefined>(runId);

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
    };
  }, [load, runId]);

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

  if (!runId) {
    return (
      <div className="p-6">
        <p className="rounded border border-red-300 bg-red-50 p-3 text-red-700">
          Missing run id in the URL.
        </p>
      </div>
    );
  }

  if (loading && !run) {
    return <div className="p-6 text-gray-600">Loading run…</div>;
  }

  if (!run) {
    return (
      <div className="p-6">
        <p className="rounded border border-red-300 bg-red-50 p-3 text-red-700">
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
  const progress = summarizeProgress(run.progress ?? {});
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

  return (
    <div className="mx-auto max-w-5xl p-6">
      <p className="text-sm text-gray-500">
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
          <p className="text-sm text-gray-600">
            Method <span className="font-mono">{run.method}</span> · Dataset{" "}
            <span className="font-mono">{run.dataset_id}</span>
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge status={run.status} />
          {active && status !== "CANCELLING" && (
            <button
              type="button"
              onClick={handleCancel}
              disabled={actionBusy}
              className="rounded border border-gray-300 px-3 py-1 text-sm hover:bg-gray-100 disabled:opacity-50"
            >
              Cancel run
            </button>
          )}
          {canRetry && (
            <button
              type="button"
              onClick={handleRetry}
              disabled={actionBusy}
              className="rounded border border-gray-300 px-3 py-1 text-sm hover:bg-gray-100 disabled:opacity-50"
            >
              Retry
            </button>
          )}
        </div>
      </div>

      {actionError && (
        <p className="mt-3 rounded border border-red-300 bg-red-50 p-3 text-sm text-red-700">
          {actionError}
        </p>
      )}

      {error && (
        <p className="mt-3 rounded border border-red-300 bg-red-50 p-3 text-sm text-red-700">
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
        </div>
      )}

      {status === "CANCELLED" && (
        <div className={`mt-4 rounded border p-4 text-sm ${statusClasses(status)}`}>
          <p className="font-semibold">Run cancelled</p>
          <p className="mt-1">The worker stopped this run on request.</p>
        </div>
      )}

      <section className="mt-6 rounded border border-gray-200 p-4">
        <h2 className="mb-3 text-lg font-bold">Progress</h2>
        {progress.stage && (
          <p className="text-sm">
            Stage: <span className="font-mono">{progress.stage}</span>
          </p>
        )}
        {progress.message && <p className="mt-1 text-sm text-gray-700">{progress.message}</p>}
        {barPercent !== null ? (
          <div className="mt-3">
            <div className="h-2 w-full rounded bg-gray-200">
              <div
                className="h-2 rounded bg-blue-600"
                style={{ width: `${barPercent}%` }}
                role="progressbar"
                aria-valuenow={barPercent}
                aria-valuemin={0}
                aria-valuemax={100}
              />
            </div>
            <p className="mt-1 text-sm text-gray-600">
              {progress.step !== null && progress.totalSteps
                ? `${progress.step} / ${progress.totalSteps} steps (${barPercent}%)`
                : `${barPercent}%`}
            </p>
          </div>
        ) : (
          <p className="mt-3 text-sm text-gray-600">
            No measured progress percentage is available; the API reports only the active stage
            and elapsed time.
          </p>
        )}
        <p className="mt-2 text-sm text-gray-600">
          Elapsed: {elapsed !== null ? formatDuration(elapsed) : "unknown"}
        </p>
        {progress.extras.length > 0 && (
          <details className="mt-3">
            <summary className="cursor-pointer text-sm text-gray-700">
              Additional progress data
            </summary>
            <table className="mt-2 w-full text-left text-sm">
              <tbody>
                {progress.extras.map(([key, value]) => (
                  <tr key={key} className="border-t border-gray-100">
                    <th className="py-1 pr-3 align-top font-mono font-normal text-gray-600">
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

      <section className="mt-4 rounded border border-gray-200 p-4">
        <h2 className="mb-3 text-lg font-bold">Timestamps</h2>
        <table className="w-full text-left text-sm">
          <tbody>
            {[
              ["Created", run.created_at],
              ["Started", run.started_at],
              ["Finished", run.finished_at],
              ["Worker heartbeat", run.heartbeat_at],
            ].map(([label, value]) => (
              <tr key={label} className="border-t border-gray-100">
                <th className="w-40 py-1 font-normal text-gray-600">{label}</th>
                <td className="py-1">{formatDate(value)}</td>
              </tr>
            ))}
            <tr className="border-t border-gray-100">
              <th className="py-1 font-normal text-gray-600">Worker</th>
              <td className="py-1 font-mono">{run.worker_id ?? "not assigned"}</td>
            </tr>
          </tbody>
        </table>
      </section>

      <section className="mt-4 rounded border border-gray-200 p-4">
        <h2 className="mb-2 text-lg font-bold">Configuration</h2>
        {Object.keys(run.config ?? {}).length === 0 ? (
          <p className="text-sm text-gray-600">No configuration recorded for this run.</p>
        ) : (
          <pre className="overflow-auto rounded bg-gray-50 p-3 text-xs">
            {JSON.stringify(run.config, null, 2)}
          </pre>
        )}
      </section>

      <section className="mt-4 rounded border border-gray-200 p-4">
        <h2 className="mb-2 text-lg font-bold">Error details</h2>
        {errorText === null ? (
          <p className="text-sm text-gray-600">No error recorded for this run.</p>
        ) : (
          <pre className="overflow-auto rounded border border-red-200 bg-red-50 p-3 text-xs text-red-800">
            {errorText}
          </pre>
        )}
      </section>

      <section className="mt-4 rounded border border-gray-200 p-4">
        <h2 className="mb-2 text-lg font-bold">Log tail</h2>
        {logsError ? (
          <p className="rounded border border-red-300 bg-red-50 p-3 text-sm text-red-700">
            Logs unavailable: {logsError}
          </p>
        ) : logs.length === 0 ? (
          <p className="text-sm text-gray-600">No log output has been recorded yet.</p>
        ) : (
          <pre
            ref={logRef}
            className="max-h-80 overflow-auto rounded bg-gray-900 p-3 text-xs leading-5 text-gray-100"
          >
            {logs.join("\n")}
          </pre>
        )}
      </section>

      <section className="mt-4 rounded border border-gray-200 p-4">
        <h2 className="mb-2 text-lg font-bold">Metrics</h2>
        {metricsWarnings.length > 0 && (
          <div className="mb-3 rounded border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900">
            <p className="font-semibold">Metric warnings</p>
            <ul className="mt-1 list-disc space-y-0.5 pl-5">
              {metricsWarnings.map((warning, index) => (
                <li key={index}>{warning}</li>
              ))}
            </ul>
          </div>
        )}
        {metricsError ? (
          <p className="rounded border border-red-300 bg-red-50 p-3 text-sm text-red-700">
            Metrics unavailable: {metricsError}
          </p>
        ) : metrics.length === 0 ? (
          <p className="text-sm text-gray-600">
            No metrics recorded. Values appear only when the engine actually measures them.
          </p>
        ) : (
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-gray-200 text-gray-600">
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
                  className="border-t border-gray-100"
                >
                  <td className="py-1 font-mono">{metric.name}</td>
                  <td className="py-1">
                    {metric.value === null ? (
                      <span className="italic text-gray-500">not measured</span>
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

      <section className="mt-4 rounded border border-gray-200 p-4">
        <h2 className="mb-2 text-lg font-bold">Artifacts</h2>
        {(artifactWarnings.length > 0 || missingArtifacts.length > 0) && (
          <div className="mb-3 rounded border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900">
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
          <p className="rounded border border-red-300 bg-red-50 p-3 text-sm text-red-700">
            Artifacts unavailable: {artifactsError}
          </p>
        ) : artifacts.length === 0 ? (
          <p className="text-sm text-gray-600">No artifacts registered for this run yet.</p>
        ) : (
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-gray-200 text-gray-600">
                <th className="py-1 font-normal">Kind</th>
                <th className="py-1 font-normal">Path</th>
                <th className="py-1 font-normal">Type</th>
                <th className="py-1 font-normal">Size</th>
                <th className="py-1 font-normal">Created</th>
                <th className="py-1 font-normal">Download</th>
              </tr>
            </thead>
            <tbody>
              {artifacts.map((artifact, index) => (
                <tr
                  key={artifact.id ?? `${artifact.relative_path ?? "artifact"}-${index}`}
                  className="border-t border-gray-100"
                >
                  <td className="py-1">{artifact.kind ?? "—"}</td>
                  <td className="break-all py-1 font-mono text-xs">
                    {artifact.relative_path ?? "—"}
                  </td>
                  <td className="py-1">{artifact.mime_type ?? "—"}</td>
                  <td className="py-1">{formatBytes(artifact.size_bytes)}</td>
                  <td className="py-1">{formatDate(artifact.created_at)}</td>
                  <td className="py-1">
                    {artifact.relative_path && artifact.source !== "database" ? (
                      <a
                        href={artifactDownloadUrl(run.id, artifact.relative_path)}
                        className="underline"
                      >
                        Download
                      </a>
                    ) : (
                      "—"
                    )}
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
