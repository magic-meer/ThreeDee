import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { Link, useParams } from "react-router-dom";
import StatusBadge from "../components/status-badge";
import {
  cancelRun,
  errorMessage,
  getProject,
  importRun,
  listDatasets,
  listRuns,
  retryRun,
} from "../lib/api";
import type { Dataset, Project, Run } from "../lib/api";
import { formatDate, shortId } from "../lib/format";

// Cancel is offered only while a run can still be stopped; retry only once it is done.
const CANCELABLE_STATUSES = new Set(["CREATED", "QUEUED", "CLAIMED", "TRAINING"]);
const TERMINAL_STATUSES = new Set([
  "COMPLETED",
  "FAILED",
  "CANCELLED",
  "PENDING_GPU_VALIDATION",
]);

function runTimestamp(run: Run): number {
  const time = run.created_at ? new Date(run.created_at).getTime() : Number.NaN;
  return Number.isNaN(time) ? Number.NEGATIVE_INFINITY : time;
}

function sortRunsNewestFirst(runs: Run[]): Run[] {
  return [...runs].sort((a, b) => runTimestamp(b) - runTimestamp(a));
}

export default function ProjectDetail() {
  const { projectId } = useParams();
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
        <h2 className="mb-2 text-xl font-bold">Runs</h2>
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
