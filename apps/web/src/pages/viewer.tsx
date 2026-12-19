import { useCallback, useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import { useSearchParams } from "react-router-dom";
import MeshViewer, { readMeshHeader } from "../components/mesh-viewer";
import type { MeshHeaderInfo } from "../components/mesh-viewer";
import SplatViewer from "../components/splat-viewer";
import { downloadArtifact, errorMessage, getRun, getRunArtifacts } from "../lib/api";
import type { Artifact } from "../lib/api";
import { formatBytes } from "../lib/format";
import { DEFAULT_MAX_POINTS, parsePly } from "../lib/ply";
import type { SplatCloud } from "../lib/ply";

interface RunIdentity {
  runId: string;
  method: string;
  status: string;
  artifactPath: string;
}

type LoadedScene =
  | { kind: "cloud"; cloud: SplatCloud }
  | { kind: "mesh"; mesh: MeshHeaderInfo; buffer: ArrayBuffer };

type ViewerState =
  | { status: "empty" }
  | { status: "parsing"; fileName: string; fraction: number; message: string }
  | {
      status: "ready";
      scene: LoadedScene;
      blob: Blob;
      fileName: string;
      runInfo: RunIdentity | null;
    }
  | { status: "error"; fileName: string | null; message: string };

function modeLabel(cloud: SplatCloud): string {
  return cloud.mode === "gaussian" ? "Gaussian splats" : "Point cloud";
}

export default function ViewerPage() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const parseToken = useRef(0);

  const [state, setState] = useState<ViewerState>({ status: "empty" });
  const [dragging, setDragging] = useState(false);

  const [runId, setRunId] = useState("");
  // The listed artifacts are tagged with the run id they came from, so a
  // download can never be requested for a different run than the one listed.
  const [listed, setListed] = useState<{ runId: string; artifacts: Artifact[] } | null>(null);
  const [runBusy, setRunBusy] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const runIdRef = useRef("");

  const loadBuffer = useCallback(
    async (buffer: ArrayBuffer, blob: Blob, fileName: string, runInfo: RunIdentity | null) => {
      const token = parseToken.current + 1;
      parseToken.current = token;
      setState({ status: "parsing", fileName, fraction: 0, message: "Reading PLY header…" });
      try {
        // Mesh PLYs (face indices) are rendered by the three.js mesh viewer;
        // parsePly only reads vertices and would call them a point cloud.
        const mesh = readMeshHeader(buffer);
        if (mesh) {
          if (parseToken.current !== token) return;
          setState({
            status: "ready",
            scene: { kind: "mesh", mesh, buffer },
            blob,
            fileName,
            runInfo,
          });
          return;
        }
        const cloud = await parsePly(buffer, {
          maxPoints: DEFAULT_MAX_POINTS,
          onProgress: (fraction, message) => {
            if (parseToken.current === token) setState({ status: "parsing", fileName, fraction, message });
          },
          isCancelled: () => parseToken.current !== token,
        });
        if (parseToken.current !== token) return;
        setState({ status: "ready", scene: { kind: "cloud", cloud }, blob, fileName, runInfo });
      } catch (error) {
        if (parseToken.current !== token) return;
        setState({ status: "error", fileName, message: errorMessage(error) });
      }
    },
    [],
  );

  const loadFile = useCallback(
    async (file: File) => {
      if (!file.name.toLowerCase().endsWith(".ply")) {
        setState({
          status: "error",
          fileName: file.name,
          message: "Unsupported file type: this viewer only accepts .ply files.",
        });
        return;
      }
      if (file.size === 0) {
        setState({ status: "error", fileName: file.name, message: "The file is empty." });
        return;
      }
      try {
        const buffer = await file.arrayBuffer();
        await loadBuffer(buffer, file, file.name, null);
      } catch (error) {
        setState({
          status: "error",
          fileName: file.name,
          message: `Could not read the file: ${errorMessage(error)}`,
        });
      }
    },
    [loadBuffer],
  );

  function handleInput(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) void loadFile(file);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    const file = Array.from(event.dataTransfer.files)[0];
    if (file) void loadFile(file);
  }

  function handleRunIdChange(value: string) {
    runIdRef.current = value;
    setRunId(value);
    setListed(null);
    setRunError(null);
  }

  async function listRunArtifacts() {
    const id = runId.trim();
    if (!id || runBusy) return;
    setRunBusy(true);
    setRunError(null);
    setListed(null);
    try {
      const result = await getRunArtifacts(id);
      // Ignore a response that arrives after the input moved on to another run.
      if (runIdRef.current.trim() !== id) return;
      setListed({
        runId: id,
        artifacts: result.artifacts.filter((artifact) =>
          (artifact.relative_path ?? "").toLowerCase().endsWith(".ply"),
        ),
      });
    } catch (error) {
      if (runIdRef.current.trim() === id) setRunError(errorMessage(error));
    } finally {
      setRunBusy(false);
    }
  }

  async function loadRunArtifact(id: string, path: string) {
    setRunBusy(true);
    setRunError(null);
    try {
      const [buffer, run] = await Promise.all([downloadArtifact(id, path), getRun(id)]);
      await loadBuffer(buffer, new Blob([buffer]), path.split("/").pop() ?? path, {
        runId: run.id,
        method: run.method,
        status: run.status,
        artifactPath: path,
      });
    } catch (error) {
      setRunError(errorMessage(error));
    } finally {
      setRunBusy(false);
    }
  }

  function loadListedArtifact(artifact: Artifact) {
    const path = artifact.relative_path;
    if (!path || !listed || runBusy) return;
    void loadRunArtifact(listed.runId, path);
  }

  // Deep link from the run page: /viewer?run=<runId>&artifact=<relativePath>.
  // The same loader as the manual picker is used, so the identity bar and all
  // error handling behave identically. The ref keeps StrictMode's double effect
  // from downloading the artifact twice.
  const [searchParams] = useSearchParams();
  const deepLinkHandled = useRef<string | null>(null);
  useEffect(() => {
    const id = (searchParams.get("run") ?? "").trim();
    const path = (searchParams.get("artifact") ?? "").trim();
    if (!id && !path) return;
    if (!id || !path) {
      setRunError(
        "Invalid viewer link: both the run and artifact query parameters are required.",
      );
      return;
    }
    const key = `${id}\n${path}`;
    if (deepLinkHandled.current === key) return;
    deepLinkHandled.current = key;
    if (path.startsWith("/") || path.split(/[\\/]/).includes("..")) {
      setRunError(`Invalid artifact path "${path}": it must be a relative path inside the run.`);
      return;
    }
    if (!path.toLowerCase().endsWith(".ply")) {
      setRunError(`Artifact "${path}" is not a .ply file; the viewer only renders .ply artifacts.`);
      return;
    }
    setRunId(id);
    runIdRef.current = id;
    void loadRunArtifact(id, path);
  }, [searchParams]);

  return (
    <div className="mx-auto max-w-6xl p-6">
      <h1 className="mb-2 text-2xl font-bold">3D Viewer</h1>

      <div className="mb-4 rounded border border-blue-200 bg-blue-50 p-3 text-sm text-blue-900">
        <p className="font-semibold">Real artifact viewer</p>
        <p>
          This page renders actual exported PLY artifacts: Gaussian-splat PLY exports (the{" "}
          <span className="font-mono">gaussian_ply</span> output of{" "}
          <span className="font-mono">ns-export gaussian-splat</span>) and triangle-mesh PLYs such as
          nerfacto&apos;s <span className="font-mono">tsdf_mesh.ply</span>. It does not draw a
          simulated or placeholder reconstruction: everything you see comes from the file you load.
        </p>
      </div>

      <div
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={handleDrop}
        className={`rounded border-2 border-dashed p-6 text-center ${
          dragging ? "border-blue-500 bg-blue-50" : "border-gray-300"
        }`}
      >
        <p className="mb-2 text-gray-700">
          Drag and drop a <span className="font-mono">.ply</span> file here.
        </p>
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          className="rounded border border-gray-300 px-3 py-1 text-sm hover:bg-gray-100"
        >
          Choose .ply file
        </button>
        <input ref={inputRef} type="file" accept=".ply" onChange={handleInput} className="hidden" />
        <p className="mt-2 text-xs text-gray-500">
          Gaussian-splat PLY exports are rendered with GPU-accelerated sorting; triangle-mesh PLYs
          (vertex colors, faces) are rendered with orbit controls; plain point clouds can be
          inspected above but are not drawn. The identity bar parses the first{" "}
          {DEFAULT_MAX_POINTS.toLocaleString()} points of very large files; the renderer draws the
          whole file.
        </p>
      </div>

      <section className="mt-4 rounded border border-gray-200 p-3">
        <h2 className="mb-2 text-sm font-semibold">Load a PLY artifact from a run</h2>
        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-2 text-sm">
            <span className="text-gray-600">Run id</span>
            <input
              value={runId}
              onChange={(event) => handleRunIdChange(event.target.value)}
              placeholder="Paste a run id"
              className="w-72 rounded border border-gray-300 px-2 py-1 font-mono text-sm"
            />
          </label>
          <button
            type="button"
            onClick={listRunArtifacts}
            disabled={runBusy || !runId.trim()}
            className="rounded bg-gray-900 px-3 py-1 text-sm text-white hover:bg-gray-700 disabled:opacity-50"
          >
            {runBusy ? "Working…" : "List PLY artifacts"}
          </button>
        </div>
        {runError && (
          <p className="mt-2 rounded border border-red-300 bg-red-50 p-2 text-sm text-red-700">
            {runError}
          </p>
        )}
        {listed && listed.artifacts.length === 0 && (
          <p className="mt-2 text-sm text-gray-600">This run has no .ply artifacts on disk.</p>
        )}
        {listed && listed.artifacts.length > 0 && (
          <ul className="mt-2 divide-y divide-gray-100 rounded border border-gray-200">
            {listed.artifacts.map((artifact) => (
              <li
                key={artifact.relative_path}
                className="flex items-center justify-between gap-3 px-2 py-1.5 text-sm"
              >
                <span className="truncate font-mono">{artifact.relative_path}</span>
                <span className="flex shrink-0 items-center gap-3 text-gray-500">
                  {typeof artifact.size_bytes === "number" ? formatBytes(artifact.size_bytes) : null}
                  <button
                    type="button"
                    onClick={() => loadListedArtifact(artifact)}
                    disabled={runBusy}
                    className="underline disabled:opacity-50"
                  >
                    Load
                  </button>
                </span>
              </li>
            ))}
          </ul>
        )}
        <p className="mt-2 text-xs text-gray-500">
          Loading from a run downloads artifacts listed in that run's result manifest. A 404 here
          means the artifact is not in the manifest.
        </p>
      </section>

      {state.status === "parsing" && (
        <div className="mt-4 rounded border border-gray-200 p-3">
          <p className="text-sm text-gray-700">
            Parsing <span className="font-mono">{state.fileName}</span>: {state.message}
          </p>
          <div className="mt-2 h-2 w-full overflow-hidden rounded bg-gray-200">
            <div
              className="h-full bg-blue-600"
              style={{ width: `${Math.round(state.fraction * 100)}%` }}
            />
          </div>
        </div>
      )}

      {state.status === "error" && (
        <div className="mt-4 rounded border border-red-300 bg-red-50 p-3 text-sm text-red-700">
          <p className="font-semibold">Could not load {state.fileName ?? "the file"}</p>
          <p>{state.message}</p>
        </div>
      )}

      {state.status === "empty" && (
        <p className="mt-4 rounded border border-gray-200 p-4 text-gray-600">
          No scene loaded yet. Choose a .ply file above.
        </p>
      )}

      {state.status === "ready" && (
        <section className="mt-4">
          <div className="mb-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-sm">
            <span className="font-semibold">{state.fileName}</span>
            {state.scene.kind === "mesh" ? (
              <>
                <span>{state.scene.mesh.vertexCount.toLocaleString()} vertices</span>
                <span>{state.scene.mesh.faceCount.toLocaleString()} faces</span>
                <span>Triangle mesh</span>
                <span className="text-gray-500">{state.scene.mesh.format}</span>
              </>
            ) : (
              <>
                <span>{state.scene.cloud.count.toLocaleString()} points</span>
                <span>{modeLabel(state.scene.cloud)}</span>
                <span className="text-gray-500">{state.scene.cloud.format}</span>
                {state.scene.cloud.truncated && (
                  <span className="rounded bg-amber-100 px-2 py-0.5 text-amber-800">
                    Identity parsed from the first {state.scene.cloud.count.toLocaleString()} of{" "}
                    {state.scene.cloud.totalCount.toLocaleString()} points
                  </span>
                )}
              </>
            )}
          </div>
          {state.runInfo && (
            <p className="mb-2 flex flex-wrap items-center gap-x-3 gap-y-1 rounded border border-blue-200 bg-blue-50 px-2 py-1 text-xs text-blue-900">
              <span>
                Run <span className="font-mono">{state.runInfo.runId}</span>
              </span>
              <span>Method {state.runInfo.method}</span>
              <span>Status {state.runInfo.status}</span>
              <span className="font-mono">{state.runInfo.artifactPath}</span>
            </p>
          )}
          {state.scene.kind === "mesh" ? (
            <MeshViewer buffer={state.scene.buffer} />
          ) : (
            <SplatViewer blob={state.blob} cloud={state.scene.cloud} />
          )}
          <p className="mt-1 text-xs text-gray-500">
            Drag to orbit, scroll to zoom, right-drag to pan.{" "}
            {state.scene.kind === "mesh"
              ? "The mesh is drawn with its vertex colors (neutral grey when the file has none) and smooth shading."
              : "Splats are depth-sorted on the GPU every frame, so the draw order stays correct while you orbit."}
          </p>
        </section>
      )}
    </div>
  );
}
