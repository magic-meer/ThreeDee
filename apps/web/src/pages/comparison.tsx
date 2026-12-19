import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import StatusBadge from "../components/status-badge";
import {
  artifactDownloadUrl,
  createComparison,
  errorMessage,
  getComparison,
  getRunArtifacts,
  getRunMetrics,
  listProjects,
  listRuns,
} from "../lib/api";
import type { Artifact, Comparison, Project, Run } from "../lib/api";
import { elapsedSeconds, formatBytes, formatDate, formatDuration, shortId } from "../lib/format";

interface RunData {
  metrics: Record<string, number | null> | null;
  metricsError: string | null;
  artifacts: Artifact[] | null;
  artifactsError: string | null;
}

function flattenMetrics(raw: unknown): Record<string, number | null> {
  const out: Record<string, number | null> = {};
  const add = (name: unknown, value: unknown) => {
    if (typeof name !== "string") return;
    const key = name.toLowerCase();
    if (typeof value === "number" && Number.isFinite(value)) out[key] = value;
    else if (value === null) out[key] = null;
  };
  if (Array.isArray(raw)) {
    for (const item of raw) {
      if (item && typeof item === "object") {
        const record = item as Record<string, unknown>;
        add(record.name, record.value);
      }
    }
  } else if (raw && typeof raw === "object") {
    for (const [name, value] of Object.entries(raw as Record<string, unknown>)) {
      if (value && typeof value === "object" && "value" in value) {
        add(name, (value as { value: unknown }).value);
      } else {
        add(name, value);
      }
    }
  }
  return out;
}

function trainingSummary(run: Run): Record<string, unknown> | null {
  const value = run.progress?.training_summary;
  return value && typeof value === "object" ? (value as Record<string, unknown>) : null;
}

function runDuration(run: Run): number | null {
  const duration = trainingSummary(run)?.duration_seconds;
  if (typeof duration === "number" && Number.isFinite(duration)) return duration;
  return elapsedSeconds(run.started_at, run.finished_at);
}

function durationLabel(run: Run): string {
  const seconds = runDuration(run);
  if (seconds === null) return "not recorded";
  const text = formatDuration(seconds);
  return run.finished_at ? text : `${text} (running)`;
}

function peakVram(run: Run, metrics: Record<string, number | null> | null): number | null {
  const fromSummary = trainingSummary(run)?.peak_gpu_memory_bytes;
  // 0 is what an unmeasured value degrades to; the contract says None or positive.
  if (typeof fromSummary === "number" && fromSummary > 0) return fromSummary;
  const fromMetrics = metrics?.peak_gpu_memory_bytes;
  if (typeof fromMetrics === "number" && fromMetrics > 0) return fromMetrics;
  return null;
}

function MetricValue({ data, name }: { data: RunData | undefined; name: string }) {
  if (!data) return <span className="text-gray-500 dark:text-gray-400">loading…</span>;
  if (data.metricsError) {
    return <span className="text-red-700 dark:text-red-300">unavailable: {data.metricsError}</span>;
  }
  if (!data.metrics) return <span className="text-gray-500 dark:text-gray-400">loading…</span>;
  const value = data.metrics[name];
  if (value === undefined || value === null) {
    return <span className="italic text-gray-500 dark:text-gray-400">not measured</span>;
  }
  return <span className="font-mono">{value.toFixed(3)}</span>;
}

function ArtifactsCell({ runId, data }: { runId: string; data: RunData | undefined }) {
  if (!data) return <span className="text-gray-500 dark:text-gray-400">loading…</span>;
  if (data.artifactsError) {
    return <span className="text-red-700 dark:text-red-300">unavailable: {data.artifactsError}</span>;
  }
  if (!data.artifacts) return <span className="text-gray-500 dark:text-gray-400">loading…</span>;
  if (data.artifacts.length === 0) {
    return <span className="italic text-gray-500 dark:text-gray-400">no artifacts</span>;
  }
  const sizes = data.artifacts
    .map((artifact) => artifact.size_bytes)
    .filter((size): size is number => typeof size === "number");
  const total = sizes.reduce((sum, size) => sum + size, 0);
  const sizeText =
    sizes.length === data.artifacts.length
      ? formatBytes(total)
      : `${formatBytes(total)} + unknown sizes`;
  return (
    <div>
      <p>
        {data.artifacts.length} file{data.artifacts.length === 1 ? "" : "s"} · {sizeText}
      </p>
      <details>
        <summary className="cursor-pointer text-xs text-gray-600 dark:text-gray-400">paths</summary>
        <ul className="mt-1 space-y-0.5">
          {data.artifacts.map((artifact, index) =>
            artifact.relative_path ? (
              <li key={artifact.relative_path} className="truncate" title={artifact.relative_path}>
                {artifact.source === "database" ? (
                  <span className="font-mono text-xs text-gray-600 dark:text-gray-400">{artifact.relative_path}</span>
                ) : (
                  <a
                    href={artifactDownloadUrl(runId, artifact.relative_path)}
                    className="font-mono text-xs underline"
                  >
                    {artifact.relative_path}
                  </a>
                )}
              </li>
            ) : (
              <li key={index} className="text-xs text-gray-500 dark:text-gray-400">
                {artifact.kind ?? "artifact"} (no path)
              </li>
            ),
          )}
        </ul>
      </details>
    </div>
  );
}

export default function ComparisonPage() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectsError, setProjectsError] = useState<string | null>(null);
  const [projectId, setProjectId] = useState("");

  const [runs, setRuns] = useState<Run[]>([]);
  const [runsLoading, setRunsLoading] = useState(false);
  const [runsError, setRunsError] = useState<string | null>(null);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [runData, setRunData] = useState<Record<string, RunData>>({});

  const [title, setTitle] = useState("");
  const [createBusy, setCreateBusy] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const [created, setCreated] = useState<Comparison | null>(null);

  const [lookupId, setLookupId] = useState("");
  const [lookupBusy, setLookupBusy] = useState(false);
  const [lookupError, setLookupError] = useState<string | null>(null);
  const [lookupResult, setLookupResult] = useState<Comparison | null>(null);

  useEffect(() => {
    let cancelled = false;
    listProjects()
      .then((next) => {
        if (cancelled) return;
        setProjects(next);
        setProjectId((current) => current || next[0]?.id || "");
      })
      .catch((error) => {
        if (!cancelled) setProjectsError(errorMessage(error));
      });
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!projectId) {
      setRuns([]);
      setSelectedIds([]);
      return;
    }
    let cancelled = false;
    setRunsLoading(true);
    setRunsError(null);
    setSelectedIds([]);
    setCreated(null);
    listRuns(projectId)
      .then((next) => {
        if (!cancelled) setRuns(next);
      })
      .catch((error) => {
        if (!cancelled) setRunsError(errorMessage(error));
      })
      .finally(() => {
        if (!cancelled) setRunsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [projectId]);

  const selectionKey = selectedIds.join(",");

  useEffect(() => {
    const ids = selectionKey ? selectionKey.split(",") : [];
    if (ids.length === 0) return;
    let cancelled = false;
    void Promise.all(
      ids.map(async (id) => {
        const [metricsResult, artifactsResult] = await Promise.allSettled([
          getRunMetrics(id),
          getRunArtifacts(id),
        ]);
        if (cancelled) return;
        setRunData((previous) => ({
          ...previous,
          [id]: {
            metrics:
              metricsResult.status === "fulfilled"
                ? flattenMetrics(metricsResult.value.metrics)
                : null,
            metricsError:
              metricsResult.status === "fulfilled" ? null : errorMessage(metricsResult.reason),
            artifacts:
              artifactsResult.status === "fulfilled" ? artifactsResult.value.artifacts : null,
            artifactsError:
              artifactsResult.status === "fulfilled"
                ? null
                : errorMessage(artifactsResult.reason),
          },
        }));
      }),
    );
    return () => {
      cancelled = true;
    };
  }, [selectionKey]);

  const selectedRuns = selectedIds
    .map((id) => runs.find((run) => run.id === id))
    .filter((run): run is Run => run !== undefined);

  const datasetIds = new Set(selectedRuns.map((run) => run.dataset_id));
  const mixedDatasets = datasetIds.size > 1;
  const statuses = new Set(selectedRuns.map((run) => run.status.toUpperCase()));
  const mixedStatuses = statuses.size > 1;

  function toggleRun(runId: string) {
    setSelectedIds((current) =>
      current.includes(runId) ? current.filter((id) => id !== runId) : [...current, runId],
    );
  }

  async function handleCreate() {
    if (!projectId || selectedIds.length < 2 || createBusy) return;
    setCreateBusy(true);
    setCreateError(null);
    try {
      const comparison = await createComparison({
        project_id: projectId,
        title: title.trim() || undefined,
        run_ids: selectedIds,
      });
      setCreated(comparison);
      setLookupResult(null);
      setLookupId(comparison.id);
    } catch (error) {
      setCreateError(errorMessage(error));
    } finally {
      setCreateBusy(false);
    }
  }

  async function handleLookup() {
    const id = lookupId.trim();
    if (!id || lookupBusy) return;
    setLookupBusy(true);
    setLookupError(null);
    try {
      setLookupResult(await getComparison(id));
    } catch (error) {
      setLookupResult(null);
      setLookupError(errorMessage(error));
    } finally {
      setLookupBusy(false);
    }
  }

  return (
    <div className="p-3">
      <h1 className="mb-1 text-base font-semibold">Comparison</h1>
      <p className="mb-3 max-w-3xl text-xs text-neutral-600 dark:text-neutral-400">
        Compare runs of one project side by side. Numbers are shown only when the engine actually
        recorded them; nothing here is estimated.
      </p>

      <section className="panel p-3">
        <h2 className="mb-2 text-sm font-semibold">Select runs</h2>
        {projectsError ? (
          <p className="rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-3 text-sm text-red-700 dark:text-red-300">
            Projects unavailable: {projectsError}
          </p>
        ) : projects.length === 0 ? (
          <p className="text-sm text-gray-600 dark:text-gray-400">No projects yet.</p>
        ) : (
          <>
            <label className="flex flex-wrap items-center gap-2 text-sm">
              <span className="text-gray-600 dark:text-gray-400">Project</span>
              <select
                value={projectId}
                onChange={(event) => setProjectId(event.target.value)}
                className="rounded border border-gray-300 dark:border-neutral-700 px-2 py-1"
              >
                {projects.map((project) => (
                  <option key={project.id} value={project.id}>
                    {project.name}
                  </option>
                ))}
              </select>
            </label>

            {runsError ? (
              <p className="mt-3 rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-3 text-sm text-red-700 dark:text-red-300">
                Runs unavailable: {runsError}
              </p>
            ) : runsLoading ? (
              <p className="mt-3 text-sm text-gray-600 dark:text-gray-400">Loading runs…</p>
            ) : runs.length === 0 ? (
              <p className="mt-3 text-sm text-gray-600 dark:text-gray-400">This project has no runs yet.</p>
            ) : (
              <div className="mt-3 overflow-x-auto rounded border border-gray-200 dark:border-neutral-800">
                <table className="w-full text-left text-sm">
                  <thead>
                    <tr className="border-b border-gray-200 dark:border-neutral-800 text-gray-600 dark:text-gray-400">
                      <th className="px-3 py-2 font-normal">Pick</th>
                      <th className="px-3 py-2 font-normal">Run</th>
                      <th className="px-3 py-2 font-normal">Method</th>
                      <th className="px-3 py-2 font-normal">Status</th>
                      <th className="px-3 py-2 font-normal">Dataset</th>
                      <th className="px-3 py-2 font-normal">Created</th>
                    </tr>
                  </thead>
                  <tbody>
                    {runs.map((run) => (
                      <tr key={run.id} className="border-t border-gray-100 dark:border-neutral-800">
                        <td className="px-3 py-2">
                          <input
                            type="checkbox"
                            checked={selectedIds.includes(run.id)}
                            onChange={() => toggleRun(run.id)}
                            aria-label={`Select run ${run.id}`}
                          />
                        </td>
                        <td className="px-3 py-2 font-mono">
                          <Link to={`/runs/${run.id}`} className="underline">
                            {shortId(run.id)}
                          </Link>
                        </td>
                        <td className="px-3 py-2 font-mono">{run.method}</td>
                        <td className="px-3 py-2">
                          <StatusBadge status={run.status} />
                        </td>
                        <td className="px-3 py-2 font-mono text-xs">{shortId(run.dataset_id)}</td>
                        <td className="px-3 py-2">{formatDate(run.created_at)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}

        {mixedDatasets && (
          <p className="mt-3 rounded border border-amber-500 dark:border-amber-600 bg-amber-50 dark:bg-amber-950/40 p-3 text-sm text-amber-900 dark:text-amber-200">
            <span className="font-semibold">Not a controlled comparison.</span> The selected runs
            were trained on different datasets ({datasetIds.size} distinct dataset ids). Differences
            in metrics may come from the inputs, not from the method or configuration.
          </p>
        )}
        {mixedStatuses && (
          <p className="mt-3 rounded border border-amber-500 dark:border-amber-600 bg-amber-50 dark:bg-amber-950/40 p-3 text-sm text-amber-900 dark:text-amber-200">
            <span className="font-semibold">Not a controlled comparison.</span> The selected runs
            have different statuses ({[...statuses].join(", ")}). A completed run and a failed,
            cancelled or still-running run did not produce the same kind of result.
          </p>
        )}
      </section>

      <section className="panel mt-3 p-3">
        <h2 className="mb-2 text-sm font-semibold">Side by side</h2>
        {selectedRuns.length === 0 ? (
          <p className="text-sm text-gray-600 dark:text-gray-400">
            Select runs above to see their recorded data side by side.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-gray-200 dark:border-neutral-800 text-gray-600 dark:text-gray-400">
                  <th className="px-4 py-2 font-normal">Attribute</th>
                  {selectedRuns.map((run) => (
                    <th key={run.id} className="px-4 py-2 align-top font-normal">
                      <Link to={`/runs/${run.id}`} className="font-mono underline">
                        {shortId(run.id)}
                      </Link>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr className="border-t border-gray-100 dark:border-neutral-800">
                  <th className="px-4 py-2 text-left font-normal text-gray-600 dark:text-gray-400">Method</th>
                  {selectedRuns.map((run) => (
                    <td key={run.id} className="px-4 py-2 font-mono">
                      {run.method}
                    </td>
                  ))}
                </tr>
                <tr className="border-t border-gray-100 dark:border-neutral-800">
                  <th className="px-4 py-2 text-left font-normal text-gray-600 dark:text-gray-400">Status</th>
                  {selectedRuns.map((run) => (
                    <td key={run.id} className="px-4 py-2">
                      <StatusBadge status={run.status} />
                    </td>
                  ))}
                </tr>
                <tr className="border-t border-gray-100 dark:border-neutral-800">
                  <th className="px-4 py-2 text-left font-normal text-gray-600 dark:text-gray-400">Dataset</th>
                  {selectedRuns.map((run) => (
                    <td key={run.id} className="px-4 py-2 font-mono text-xs">
                      {run.dataset_id}
                    </td>
                  ))}
                </tr>
                {(["psnr", "ssim", "lpips"] as const).map((name) => (
                  <tr key={name} className="border-t border-gray-100 dark:border-neutral-800">
                    <th className="px-4 py-2 text-left font-normal text-gray-600 dark:text-gray-400">
                      {name.toUpperCase()}
                    </th>
                    {selectedRuns.map((run) => (
                      <td key={run.id} className="px-4 py-2">
                        <MetricValue data={runData[run.id]} name={name} />
                      </td>
                    ))}
                  </tr>
                ))}
                <tr className="border-t border-gray-100 dark:border-neutral-800">
                  <th className="px-4 py-2 text-left font-normal text-gray-600 dark:text-gray-400">Duration</th>
                  {selectedRuns.map((run) => (
                    <td key={run.id} className="px-4 py-2">
                      {durationLabel(run)}
                    </td>
                  ))}
                </tr>
                <tr className="border-t border-gray-100 dark:border-neutral-800">
                  <th className="px-4 py-2 text-left font-normal text-gray-600 dark:text-gray-400">Peak VRAM</th>
                  {selectedRuns.map((run) => {
                    const bytes = peakVram(run, runData[run.id]?.metrics ?? null);
                    return (
                      <td key={run.id} className="px-4 py-2">
                        {bytes === null ? (
                          <span className="italic text-gray-500 dark:text-gray-400">not recorded</span>
                        ) : (
                          formatBytes(bytes)
                        )}
                      </td>
                    );
                  })}
                </tr>
                <tr className="border-t border-gray-100 dark:border-neutral-800">
                  <th className="px-4 py-2 text-left font-normal text-gray-600 dark:text-gray-400">Artifacts</th>
                  {selectedRuns.map((run) => (
                    <td key={run.id} className="px-4 py-2 align-top">
                      <ArtifactsCell runId={run.id} data={runData[run.id]} />
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="panel mt-3 p-3">
        <h2 className="mb-2 text-sm font-semibold">Create comparison</h2>
        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-2 text-sm">
            <span className="text-gray-600 dark:text-gray-400">Title</span>
            <input
              value={title}
              onChange={(event) => setTitle(event.target.value)}
              placeholder="Optional"
              className="w-64 rounded border border-gray-300 dark:border-neutral-700 px-2 py-1 text-sm"
            />
          </label>
          <button
            type="button"
            onClick={() => void handleCreate()}
            disabled={createBusy || selectedIds.length < 2}
            className="rounded bg-gray-900 px-3 py-1 text-sm text-white hover:bg-gray-700 disabled:opacity-50 dark:bg-neutral-100 dark:text-neutral-900 dark:hover:bg-neutral-300"
          >
            {createBusy ? "Creating…" : "Create comparison"}
          </button>
          <span className="text-sm text-gray-600 dark:text-gray-400">
            {selectedIds.length} run{selectedIds.length === 1 ? "" : "s"} selected
            {selectedIds.length < 2 ? " (at least two required)" : ""}
          </span>
        </div>
        {createError && (
          <p className="mt-2 rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-2 text-sm text-red-700 dark:text-red-300">
            {createError}
          </p>
        )}
        {created && (
          <div className="mt-3 rounded border border-green-300 dark:border-green-800 bg-green-50 dark:bg-green-950/40 p-3 text-sm text-green-900 dark:text-green-200">
            <p className="font-semibold">Comparison created</p>
            <p className="mt-1">
              <span className="font-mono">{created.id}</span> · {created.title} ·{" "}
              {formatDate(created.created_at)}
            </p>
            <p className="mt-1 font-mono text-xs">{created.run_ids.join(", ")}</p>
          </div>
        )}
      </section>

      <section className="panel mt-3 p-3">
        <h2 className="mb-2 text-sm font-semibold">Look up a comparison</h2>
        <p className="mb-2 text-sm text-gray-600 dark:text-gray-400">
          The API serves comparisons by id only; it has no list endpoint.
        </p>
        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-2 text-sm">
            <span className="text-gray-600 dark:text-gray-400">Comparison id</span>
            <input
              value={lookupId}
              onChange={(event) => setLookupId(event.target.value)}
              placeholder="Paste a comparison id"
              className="w-72 rounded border border-gray-300 dark:border-neutral-700 px-2 py-1 font-mono text-sm"
            />
          </label>
          <button
            type="button"
            onClick={() => void handleLookup()}
            disabled={lookupBusy || !lookupId.trim()}
            className="rounded border border-gray-300 dark:border-neutral-700 px-3 py-1 text-sm hover:bg-gray-100 dark:hover:bg-neutral-800 disabled:opacity-50"
          >
            {lookupBusy ? "Loading…" : "Open"}
          </button>
        </div>
        {lookupError && (
          <p className="mt-2 rounded border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-2 text-sm text-red-700 dark:text-red-300">
            {lookupError}
          </p>
        )}
        {lookupResult && (
          <div className="mt-3 rounded border border-gray-300 dark:border-neutral-700 p-3 text-sm">
            <p className="font-semibold">{lookupResult.title}</p>
            <p className="mt-1 text-gray-600 dark:text-gray-400">
              <span className="font-mono">{lookupResult.id}</span> · project{" "}
              <span className="font-mono">{lookupResult.project_id}</span> ·{" "}
              {formatDate(lookupResult.created_at)}
            </p>
            <ul className="mt-1 flex flex-wrap gap-3">
              {lookupResult.run_ids.map((id) => (
                <li key={id}>
                  <Link to={`/runs/${id}`} className="font-mono text-xs underline">
                    {shortId(id)}
                  </Link>
                </li>
              ))}
            </ul>
          </div>
        )}
      </section>
    </div>
  );
}
