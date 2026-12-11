import { useParams } from "react-router-dom";

export default function ProjectDetail() {
  const { projectId } = useParams();
  return (
    <div className="p-6">
      <h1 className="text-2xl font-bold mb-4">Project {projectId}</h1>
      <p className="text-gray-600">Project detail page.</p>
    </div>
  );
}
