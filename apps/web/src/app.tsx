import { BrowserRouter, Link, Routes, Route } from "react-router-dom";
import AppShell from "./components/layout/app-shell";
import Dashboard from "./pages/dashboard";
import ProjectDetail from "./pages/project-detail";
import UploadPage from "./pages/upload";
import RunDetail from "./pages/run-detail";
import ViewerPage from "./pages/viewer";
import ComparisonPage from "./pages/comparison";

function NotFound() {
  return (
    <div className="mx-auto max-w-2xl p-6">
      <h1 className="text-2xl font-bold">Page not found</h1>
      <p className="mt-2 text-sm text-gray-600 dark:text-gray-400">No page matches this URL.</p>
      <Link to="/" className="mt-3 inline-block underline">
        Back to projects
      </Link>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        {/* The viewer owns the whole viewport (fixed inset-0): keep it outside the shell. */}
        <Route path="/viewer" element={<ViewerPage />} />
        <Route element={<AppShell />}>
          <Route path="/" element={<Dashboard />} />
          <Route path="/projects/:projectId" element={<ProjectDetail />} />
          <Route path="/projects/:projectId/upload" element={<UploadPage />} />
          <Route path="/runs/:runId" element={<RunDetail />} />
          <Route path="/comparison" element={<ComparisonPage />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
