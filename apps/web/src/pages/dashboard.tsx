import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { errorMessage, listProjects } from "../lib/api";
import type { Project } from "../lib/api";

export default function Dashboard() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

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

  return (
    <div className="mx-auto max-w-4xl p-6">
      <h1 className="mb-4 text-2xl font-bold">Projects</h1>

      {loading && <p className="text-gray-600">Loading projects…</p>}

      {error && (
        <p className="rounded border border-red-300 bg-red-50 p-3 text-sm text-red-700">
          Could not load projects: {error}
        </p>
      )}

      {!loading && !error && projects.length === 0 && (
        <p className="rounded border border-gray-200 p-4 text-gray-600">
          No projects yet. Create one through the API to get started.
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
