import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { createProject, errorMessage, listProjects } from "../lib/api";
import type { Project } from "../lib/api";

export default function Dashboard() {
  const navigate = useNavigate();
  const [projects, setProjects] = useState<Project[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [showForm, setShowForm] = useState(false);
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [creating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    listProjects()
      .then((next) => {
        if (!cancelled) setProjects(next);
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
  }, []);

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
    <div className="mx-auto max-w-4xl p-6">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-2xl font-bold">Projects</h1>
        {!showForm && (
          <button
            type="button"
            onClick={() => setShowForm(true)}
            className="rounded bg-gray-900 px-4 py-2 text-sm text-white hover:bg-gray-700"
          >
            New project
          </button>
        )}
      </div>

      {showForm && (
        <form onSubmit={handleCreate} className="mb-4 rounded border border-gray-200 p-4">
          <h2 className="mb-3 font-semibold">Create project</h2>
          <div className="flex flex-col gap-3">
            <label className="text-sm">
              <span className="mb-1 block font-medium">Name (required)</span>
              <input
                value={name}
                onChange={(event) => setName(event.target.value)}
                placeholder="e.g. Kitchen scan"
                autoFocus
                className="w-full rounded border border-gray-300 px-3 py-1.5"
              />
            </label>
            <label className="text-sm">
              <span className="mb-1 block font-medium">Description (optional)</span>
              <input
                value={description}
                onChange={(event) => setDescription(event.target.value)}
                placeholder="What is being captured?"
                className="w-full rounded border border-gray-300 px-3 py-1.5"
              />
            </label>
          </div>
          {createError && (
            <p className="mt-3 rounded border border-red-300 bg-red-50 p-2 text-sm text-red-700">
              Could not create the project: {createError}
            </p>
          )}
          <div className="mt-3 flex items-center gap-2">
            <button
              type="submit"
              disabled={creating || !name.trim()}
              className="rounded bg-gray-900 px-4 py-2 text-sm text-white hover:bg-gray-700 disabled:opacity-50"
            >
              {creating ? "Creating…" : "Create project"}
            </button>
            <button
              type="button"
              onClick={closeForm}
              disabled={creating}
              className="rounded border border-gray-300 px-4 py-2 text-sm hover:bg-gray-100 disabled:opacity-50"
            >
              Cancel
            </button>
          </div>
        </form>
      )}

      {loading && <p className="text-gray-600">Loading projects…</p>}

      {error && (
        <p className="rounded border border-red-300 bg-red-50 p-3 text-sm text-red-700">
          Could not load projects: {error}
        </p>
      )}

      {!loading && !error && projects.length === 0 && (
        <p className="rounded border border-gray-200 p-4 text-gray-600">
          No projects yet. Create one to start capturing a scene.
        </p>
      )}

      <ul className="space-y-2">
        {projects.map((project) => (
          <li key={project.id} className="rounded border border-gray-200 p-3">
            <Link to={`/projects/${project.id}`} className="font-semibold underline">
              {project.name}
            </Link>
            {project.description && (
              <p className="mt-1 text-sm text-gray-600">{project.description}</p>
            )}
            <p className="mt-1 font-mono text-xs text-gray-500">{project.id}</p>
          </li>
        ))}
      </ul>
    </div>
  );
}
