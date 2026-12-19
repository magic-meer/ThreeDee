import { useCallback, useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import { useSearchParams } from "react-router-dom";
import CustomSplatViewer from "../components/custom-splat-viewer";
import MeshViewer, { readMeshHeader } from "../components/mesh-viewer";
import type { MeshHeaderInfo } from "../components/mesh-viewer";
import SplatViewer from "../components/splat-viewer";
import { downloadArtifact, errorMessage, getRun, getRunArtifacts } from "../lib/api";
import type { Artifact } from "../lib/api";
import { formatBytes } from "../lib/format";
import { DEFAULT_MAX_POINTS, parsePly } from "../lib/ply";
import type { SplatCloud } from "../lib/ply";
import {
  DEFAULT_RENDERER_KIND,
  RENDERER_KIND_LABELS,
  RENDERER_KIND_STORAGE_KEY,
  parseRendererKind,
} from "../lib/renderer-settings";
import type { RendererKind } from "../lib/renderer-settings";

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

const RENDERER_KINDS = Object.keys(RENDERER_KIND_LABELS) as RendererKind[];

function modeLabel(cloud: SplatCloud): string {
  return cloud.mode === "gaussian" ? "Gaussian splats" : "Point cloud";
}

function loadStoredRendererKind(): RendererKind {
  try {
    return parseRendererKind(window.localStorage.getItem(RENDERER_KIND_STORAGE_KEY));
  } catch {
    return DEFAULT_RENDERER_KIND;
  }
}

export default function ViewerPage() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const parseToken = useRef(0);

  const [state, setState] = useState<ViewerState>({ status: "empty" });
  const [dragging, setDragging] = useState(false);
  const [loaderOpen, setLoaderOpen] = useState(true);
  const [rendererKind, setRendererKind] = useState<RendererKind>(loadStoredRendererKind);

  const [runId, setRunId] = useState("");
  // The listed artifacts are tagged with the run id they came from, so a
  // download can never be requested for a different run than the one listed.
  const [listed, setListed] = useState<{ runId: string; artifacts: Artifact[] } | null>(null);
  const [runBusy, setRunBusy] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const runIdRef = useRef("");

  // The renderer choice survives reloads; storage may be unavailable (private
  // mode, quota), in which case the choice still applies to this session.
  useEffect(() => {
    try {
      window.localStorage.setItem(RENDERER_KIND_STORAGE_KEY, rendererKind);
    } catch {
      // Ignore: see comment above.
    }
  }, [rendererKind]);

  // A loaded scene should fill the page; the loader collapses to a toggle.
  useEffect(() => {
    if (state.status === "ready") setLoaderOpen(false);
  }, [state.status]);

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

  const loaderContent = (
    <>
      <div
        className={`rounded-lg border-2 border-dashed p-4 text-center ${
          dragging ? "border-blue-400 bg-blue-500/10" : "border-white/20"
        }`}
      >
        <p className="mb-2 text-sm text-gray-200">
          Drag and drop a <span className="font-mono">.ply</span> file here.
        </p>
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          className="rounded border border-white/25 bg-white/10 px-3 py-1 text-sm hover:bg-white/20"
        >
          Choose .ply file
        </button>
        <input ref={inputRef} type="file" accept=".ply" onChange={handleInput} className="hidden" />
        <p className="mt-2 text-[11px] leading-tight text-gray-400">
          Gaussian-splat PLY exports are rendered with GPU-accelerated sorting; triangle-mesh PLYs
          (vertex colors, faces) are rendered with orbit controls; plain point clouds can be
          inspected above but are not drawn. The identity bar parses the first{" "}
          {DEFAULT_MAX_POINTS.toLocaleString()} points of very large files; the renderer draws the
          whole file.
        </p>
      </div>

      <section className="mt-3" aria-label="Load a PLY artifact from a run">
        <h3 className="mb-1 text-xs font-semibold text-gray-200">Load a PLY artifact from a run</h3>
        <div className="flex flex-wrap items-center gap-2">
          <label className="flex items-center gap-2 text-xs">
            <span className="text-gray-400">Run id</span>
            <input
              value={runId}
              onChange={(event) => handleRunIdChange(event.target.value)}
              placeholder="Paste a run id"
              className="w-56 rounded border border-white/20 bg-gray-800 px-2 py-1 font-mono text-xs text-gray-100 placeholder:text-gray-500"
            />
          </label>
          <button
            type="button"
            onClick={listRunArtifacts}
            disabled={runBusy || !runId.trim()}
            className="rounded bg-gray-100 px-3 py-1 text-xs font-medium text-gray-900 hover:bg-white disabled:opacity-50"
          >
            {runBusy ? "Working…" : "List PLY artifacts"}
          </button>
        </div>
        {runError && (
          <p role="alert" className="mt-2 rounded border border-red-400/40 bg-red-950/60 p-2 text-xs text-red-100">
            {runError}
          </p>
        )}
        {listed && listed.artifacts.length === 0 && (
          <p className="mt-2 text-xs text-gray-400">This run has no .ply artifacts on disk.</p>
        )}
        {listed && listed.artifacts.length > 0 && (
          <ul className="mt-2 divide-y divide-white/10 rounded border border-white/15">
            {listed.artifacts.map((artifact) => (
              <li
                key={artifact.relative_path}
                className="flex items-center justify-between gap-3 px-2 py-1.5 text-xs"
              >
                <span className="truncate font-mono">{artifact.relative_path}</span>
                <span className="flex shrink-0 items-center gap-3 text-gray-400">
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
        <p className="mt-2 text-[11px] text-gray-500">
          Loading from a run downloads artifacts listed in that run&apos;s result manifest. A 404
          here means the artifact is not in the manifest.
        </p>
      </section>

      <details className="mt-3 text-[11px] leading-tight text-gray-400">
        <summary className="cursor-pointer text-gray-300">About this viewer</summary>
        <p className="mt-1">
          This page renders actual exported PLY artifacts: Gaussian-splat PLY exports (the{" "}
          <span className="font-mono">gaussian_ply</span> output of{" "}
          <span className="font-mono">ns-export gaussian-splat</span>) and triangle-mesh PLYs such as
          nerfacto&apos;s <span className="font-mono">tsdf_mesh.ply</span>. It does not draw a
          simulated or placeholder reconstruction: everything you see comes from the file you load.
        </p>
      </details>
    </>
  );

  return (
    <div
      onDragOver={(event) => {
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(event) => {
        const next = event.relatedTarget;
        if (!(next instanceof Node) || !event.currentTarget.contains(next)) setDragging(false);
      }}
      onDrop={handleDrop}
      className="fixed inset-0 overflow-hidden bg-gray-950 text-gray-100"
    >
      <h1 className="sr-only">3D Viewer</h1>

      {/* Render layer: the canvas fills the viewport; every control floats above it. */}
      {state.status === "ready" && (
        <div className="absolute inset-0">
          {state.scene.kind === "mesh" ? (
            // MeshViewer keeps its own page-sized frame; the arbitrary variants
            // stretch it to the viewport without editing that component. Its
            // white buttons inherit no text color, so they are forced dark.
            <div className="absolute inset-0 [&>div]:h-full [&>div]:min-h-0 [&>div]:rounded-none [&>div]:border-0 [&_button]:text-gray-900">
              <MeshViewer buffer={state.scene.buffer} />
            </div>
          ) : rendererKind === "custom" ? (
            <CustomSplatViewer blob={state.blob} cloud={state.scene.cloud} />
          ) : (
            <SplatViewer blob={state.blob} cloud={state.scene.cloud} />
          )}
        </div>
      )}

      {dragging && (
        <div className="pointer-events-none absolute inset-0 z-30 border-4 border-blue-500 bg-blue-500/10" />
      )}

      {/* Floating overlay layer: only the panels take pointer events. */}
      <div className="pointer-events-none absolute inset-0 z-20">
        {/* Top-left stack: identity, renderer switch, loader toggle. */}
        <div className="absolute left-3 top-3 flex max-h-[calc(100%-1.5rem)] w-[min(23rem,calc(100%-1.5rem))] flex-col gap-2 overflow-y-auto">
          {state.status === "ready" && (
            <section
              aria-label="Loaded scene"
              className="pointer-events-auto rounded-lg border border-white/10 bg-gray-900/80 p-2.5 text-xs shadow-lg backdrop-blur"
            >
              <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                <span className="max-w-full truncate text-sm font-semibold" title={state.fileName}>
                  {state.fileName}
                </span>
                {state.scene.kind === "mesh" ? (
                  <>
                    <span>{state.scene.mesh.vertexCount.toLocaleString()} vertices</span>
                    <span>{state.scene.mesh.faceCount.toLocaleString()} faces</span>
                    <span>Triangle mesh</span>
                    <span className="text-gray-400">{state.scene.mesh.format}</span>
                  </>
                ) : (
                  <>
                    <span>{state.scene.cloud.count.toLocaleString()} points</span>
                    <span>{modeLabel(state.scene.cloud)}</span>
                    <span className="text-gray-400">{state.scene.cloud.format}</span>
                    {state.scene.cloud.truncated && (
                      <span className="rounded bg-amber-200/20 px-2 py-0.5 text-amber-200">
                        Identity parsed from the first{" "}
                        {state.scene.cloud.count.toLocaleString()} of{" "}
                        {state.scene.cloud.totalCount.toLocaleString()} points
                      </span>
                    )}
                  </>
                )}
              </div>
              {state.runInfo && (
                <p className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 text-[11px] text-gray-300">
                  <span>
                    Run <span className="font-mono">{state.runInfo.runId}</span>
                  </span>
                  <span>Method {state.runInfo.method}</span>
                  <span>Status {state.runInfo.status}</span>
                  <span className="w-full truncate font-mono" title={state.runInfo.artifactPath}>
                    {state.runInfo.artifactPath}
                  </span>
                </p>
              )}
            </section>
          )}

          {state.status === "ready" &&
            state.scene.kind === "cloud" &&
            state.scene.cloud.mode === "gaussian" && (
              <section
                aria-label="Renderer"
                className="pointer-events-auto rounded-lg border border-white/10 bg-gray-900/80 p-2.5 text-xs shadow-lg backdrop-blur"
              >
                <label className="flex items-center justify-between gap-2">
                  <span className="font-medium">Renderer</span>
                  <select
                    value={rendererKind}
                    onChange={(event) => setRendererKind(parseRendererKind(event.target.value))}
                    className="rounded border border-white/20 bg-gray-800 px-1.5 py-1 text-xs text-gray-100"
                  >
                    {RENDERER_KINDS.map((kind) => (
                      <option key={kind} value={kind}>
                        {RENDERER_KIND_LABELS[kind]}
                      </option>
                    ))}
                  </select>
                </label>
                <p className="mt-1 text-[11px] leading-tight text-gray-400">
                  {rendererKind === "library"
                    ? "Library renderer: exact splats, depth-sorted on the GPU every frame."
                    : "Approximate renderer: one initial depth sort, approximate ellipses (see the note on the canvas)."}
                </p>
              </section>
            )}

          {state.status !== "empty" && (
            <div className="pointer-events-auto">
              <button
                type="button"
                aria-expanded={loaderOpen}
                aria-controls="viewer-loader"
                onClick={() => setLoaderOpen((open) => !open)}
                className="rounded border border-white/20 bg-gray-900/80 px-2 py-1 text-xs backdrop-blur hover:bg-gray-900"
              >
                {loaderOpen ? "▾" : "▸"} File &amp; run loader
              </button>
              {loaderOpen && (
                <div
                  id="viewer-loader"
                  className="mt-2 max-h-[60vh] overflow-y-auto rounded-lg border border-white/10 bg-gray-900/85 p-3 text-gray-100 shadow-lg backdrop-blur"
                >
                  {loaderContent}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Transient status: parsing progress and load errors float top-center. */}
        {state.status === "parsing" && (
          <div
            role="status"
            aria-live="polite"
            className="pointer-events-auto absolute left-1/2 top-3 w-[min(24rem,calc(100%-1.5rem))] -translate-x-1/2 rounded-lg border border-white/10 bg-gray-900/85 p-3 text-xs shadow-lg backdrop-blur"
          >
            <p>
              Parsing <span className="font-mono">{state.fileName}</span>: {state.message}
            </p>
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded bg-white/20">
              <div
                className="h-full bg-blue-500"
                style={{ width: `${Math.round(state.fraction * 100)}%` }}
              />
            </div>
          </div>
        )}

        {state.status === "error" && (
          <div
            role="alert"
            className="pointer-events-auto absolute left-1/2 top-3 w-[min(28rem,calc(100%-1.5rem))] -translate-x-1/2 rounded-lg border border-red-400/40 bg-red-950/85 p-3 text-sm text-red-100 shadow-lg backdrop-blur"
          >
            <p className="font-semibold">Could not load {state.fileName ?? "the file"}</p>
            <p>{state.message}</p>
          </div>
        )}

        {/* Empty state: one centered card holds the drop zone and run loader. */}
        {state.status === "empty" && (
          <div className="absolute inset-0 flex items-center justify-center p-4">
            <div className="pointer-events-auto max-h-[calc(100%-2rem)] w-full max-w-xl overflow-y-auto rounded-xl border border-white/10 bg-gray-900/85 p-4 text-gray-100 shadow-2xl backdrop-blur">
              <h2 className="text-lg font-semibold">Load a scene</h2>
              <p className="mb-3 mt-1 text-xs text-gray-400">
                Drop a .ply anywhere on this page, or use the loader below.
              </p>
              {loaderContent}
            </div>
          </div>
        )}

        {/* Orbit hints, when a scene is loaded and nothing else needs the space. */}
        {state.status === "ready" && (
          <p className="pointer-events-none absolute inset-x-0 bottom-2 hidden text-center text-[11px] text-gray-300/80 [text-shadow:0_1px_2px_rgba(0,0,0,0.8)] sm:block">
            Drag to orbit · scroll to zoom · right-drag to pan ·{" "}
            {state.scene.kind === "mesh"
              ? "vertex-colored mesh with smooth shading"
              : rendererKind === "library"
                ? "splats sorted on the GPU every frame"
                : "approximate splat renderer"}
          </p>
        )}
      </div>
    </div>
  );
}
