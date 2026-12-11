import { useState, useEffect } from "react";

export default function Dashboard() {
  const [projects, setProjects] = useState<{ id: string; name: string }[]>([]);

  useEffect(() => {
    fetch("/api/v1/projects")
      .then((r) => r.json())
      .then((data) => setProjects(data.projects || []))
      .catch(() => setProjects([]));
  }, []);

  return (
    <div className="p-6">
      <h1 className="text-2xl font-bold mb-4">Projects</h1>
      <ul className="space-y-2">
        {projects.map((p) => (
          <li key={p.id} className="p-2 border rounded">
            <a href={`/projects/${p.id}`}>{p.name}</a>
          </li>
        ))}
        {projects.length === 0 && <li className="text-gray-500">No projects yet.</li>}
      </ul>
    </div>
  );
}
