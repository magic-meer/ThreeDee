import { BrowserRouter, Routes, Route } from "react-router-dom";
import Dashboard from "./pages/dashboard";
import ProjectDetail from "./pages/project-detail";
import UploadPage from "./pages/upload";
import RunDetail from "./pages/run-detail";
import ViewerPage from "./pages/viewer";
import ComparisonPage from "./pages/comparison";

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Dashboard />} />
        <Route path="/projects/:projectId" element={<ProjectDetail />} />
        <Route path="/projects/:projectId/upload" element={<UploadPage />} />
        <Route path="/runs/:runId" element={<RunDetail />} />
        <Route path="/viewer" element={<ViewerPage />} />
        <Route path="/comparison" element={<ComparisonPage />} />
      </Routes>
    </BrowserRouter>
  );
}
