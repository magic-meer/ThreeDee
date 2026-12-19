import { useEffect, useMemo, useState } from "react";
import type { FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { createProject, errorMessage, listProjects, listRuns } from "../lib/api";
import type { Project, Run } from "../lib/api";
import { formatDate } from "../lib/format";
import { clickableRowClass, rowActivation } from "../lib/rows";

interface ProjectActivity {
  runs: number;
  last: string | null;
}

export default function Dashboard() {
  const navigate = useNavigate();
  const [projects, setProjects] = useState<Project[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [runsFailed, setRunsFailed] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [showForm, setShowForm] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    // A failed runs fetch only blanks the run columns; the project list still renders.
    Promise.allSettled([listProjects(), listRuns()]).then(([projectsResult, runsResult]) => {
      if (cancelled) return;
      if (projectsResult.status === "fulfilled") setProjects(projectsResult.value);
      else setError(errorMessage(projectsResult.reason));
      if (runsResult.status === "fulfilled") setRuns(runsResult.value);
      else setRunsFailed(true);
      setLoading(false);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const activity = useMemo(() => {
    const map = new Map<string, ProjectActivity>();
    for (const run of runs) {
      const entry = map.get(run.project_id) ?? { runs: 0, last: null };
      entry.runs += 1;
      if (run.created_at && (!entry.last || run.created_at > entry.last)) {
        entry.last = run.created_at;
      }
      map.set(run.project_id, entry);
    }
    return map;
  }, [runs]);

  async function handleCreate(event: FormEvent) {
    event.preventDefault();
    if (!name.trim() || creating) return;
    setCreating(true);
    setCreateError(null);
    try {
      const project = await createProject({
        name: name.trim(),
        description: description.trim() || undefined,
      });
      navigate(`/projects/${project.id}`);
    } catch (err) {
      setCreateError(errorMessage(err));
    } finally {
      setCreating(false);
    }
  }

  function closeForm() {
    setShowForm(false);
    setName("");
    setDescription("");
    setCreateError(null);
  }

  return (
    <div className="flex flex-col lg:h-full lg:min-h-0">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-200 dark:border-neutral-800 bg-white dark:bg-neutral-900 px-4 py-2">
        <div className="flex items-baseline gap-2">
          <h1 className="text-base font-semibold">Projects</h1>
          <span className="font-mono text-xs text-neutral-500 dark:text-neutral-400">{projects.length} total</span>
        </div>
        {!showForm && (
          <button type="button" onClick={() => setShowForm(true)} className="btn-primary">
            New project
          </button>
        )}
      </div>

      {showForm && (
        <form onSubmit={handleCreate} className="border-b border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900 px-4 py-3">
          <div className="grid gap-2 sm:grid-cols-2">
            <label className="text-xs">
              <span className="mb-1 block font-medium text-neutral-600 dark:text-neutral-400">Name (required)</span>
              <input
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder="e.g. Kitchen scan"
                autoFocus
                className="field w-full"
              />
            </label>
            <label className="text-xs">
              <span className="mb-1 block font-medium text-neutral-600 dark:text-neutral-400">Description (optional)</span>
              <input
                value={description}
                onChange={(event) => setDescription(event.target.value)}
                placeholder="What is being captured?"
                className="field w-full"
              />
            </label>
          </div>
          {createError && (
            <p className="mt-2 rounded-sm border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-2 text-xs text-red-700 dark:text-red-300">
              Could not create the project: {createError}
            </p>
          )}
          <div className="mt-2 flex items-center gap-2">
            <button type="submit" disabled={creating || !name.trim()} className="btn-primary">
              {creating ? "Creating…" : "Create project"}
            </button>
            <button type="button" onClick={closeForm} disabled={creating} className="btn">
              Cancel
            </button>
          </div>
        </form>
      )}

      {loading && <p className="p-4 text-sm text-neutral-600 dark:text-neutral-400">Loading projects…</p>}

      {error && (
        <p className="m-4 rounded-sm border border-red-300 dark:border-red-800 bg-red-50 dark:bg-red-950/40 p-2 text-sm text-red-700 dark:text-red-300">
          Could not load projects: {error}
        </p>
      )}

      {!loading && !error && projects.length === 0 && (
        <p className="m-4 rounded-sm border border-dashed border-neutral-300 dark:border-neutral-700 p-6 text-center text-sm text-neutral-600 dark:text-neutral-400">
          No projects yet. Create one to start capturing a scene.
        </p>
      )}

      {projects.length > 0 && (
        <div className="min-h-0 flex-1 overflow-auto">
          <table className="w-full min-w-[520px] text-left text-xs">
            <thead className="sticky top-0 z-10 border-b border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900 text-[10px] uppercase tracking-wider text-neutral-500 dark:text-neutral-400">
              <tr>
                <th className="px-4 py-2 font-medium">Project</th>
                <th className="px-4 py-2 font-medium">Description</th>
                <th className="px-4 py-2 text-right font-medium">Runs</th>
                <th className="px-4 py-2 font-medium">Last activity</th>
                <th className="hidden px-4 py-2 font-medium xl:table-cell">Created</th>
              </tr>
            </thead>
            <tbody>
              {projects.map((project) => {
                const entry = activity.get(project.id);
                return (
                  <tr
                    key={project.id}
                    {...rowActivation(() => navigate(`/projects/${project.id}`))}
                    className={`border-t border-neutral-100 dark:border-neutral-800 hover:bg-neutral-50 dark:hover:bg-neutral-800/60 ${clickableRowClass}`}
                  >
                    <td className="px-4 py-2 align-top">
                      <Link
                        to={`/projects/${project.id}`}
                        onClick={(event) => event.stopPropagation()}
                        className="font-medium text-neutral-900 dark:text-neutral-100 hover:underline"
                      >
                        {project.name}
                      </Link>
                      <div className="truncate font-mono text-[10px] text-neutral-400 dark:text-neutral-500">
                        {project.id}
                      </div>
                    </td>
                    <td className="px-4 py-2 align-top text-neutral-600 dark:text-neutral-400">
                      <div className="max-w-md truncate">
                        {project.description || <span className="text-neutral-400 dark:text-neutral-500">No description</span>}
                      </div>
                    </td>
                    <td className="px-4 py-2 text-right align-top font-mono tabular-nums">
                      {runsFailed ? <span className="text-neutral-400 dark:text-neutral-500">—</span> : (entry?.runs ?? 0)}
                    </td>
                    <td className="whitespace-nowrap px-4 py-2 align-top font-mono text-[11px] text-neutral-600 dark:text-neutral-400">
                      {entry?.last ? (
                        formatDate(entry.last)
                      ) : (
                        <span className="text-neutral-400 dark:text-neutral-500">No runs yet</span>
                      )}
                    </td>
                    <td className="hidden whitespace-nowrap px-4 py-2 align-top font-mono text-[11px] text-neutral-600 dark:text-neutral-400 xl:table-cell">
                      {formatDate(project.created_at)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
