import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { LogLevel, SceneFormat, Viewer } from "@mkkellogg/gaussian-splats-3d";
import type { ViewerCamera, ViewerControls } from "@mkkellogg/gaussian-splats-3d";
import type { SplatCloud } from "../lib/ply";
import {
  DEFAULT_RENDERER_SETTINGS,
  ORBIT_STEP,
  RENDERER_SETTINGS_STORAGE_KEY,
  RENDERER_SETTING_RANGES,
  SPHERICAL_HARMONICS_DEGREES,
  VIEWER_BUTTON,
  VIEWER_FOCUS_RING,
  VIEWER_INPUT,
  VIEWER_PANEL,
  ZOOM_FACTOR,
  handleViewerKey,
  orbitCamera,
  parseRendererSettings,
  sameRendererSettings,
  serializeRendererSettings,
  shaderSafeKernel2DSize,
  zoomCamera,
} from "../lib/renderer-settings";
import type { RendererSettings } from "../lib/renderer-settings";

const BACKGROUNDS = { dark: "#111318", light: "#eef1f5" } as const;
type BackgroundName = keyof typeof BACKGROUNDS;

// Camera direction used to frame the initial view.
const VIEW_DIRECTION = (() => {
  const [x, y, z] = [0.55, 0.35, 0.75];
  const length = Math.hypot(x, y, z);
  return [x / length, y / length, z / length] as const;
})();

// The library's camera has a fixed 50° vertical FOV.
const CAMERA_FOV = 50;

// Rebuild only after the user stops moving a slider.
const REBUILD_DEBOUNCE_MS = 300;

// Captures kept in component state (no server storage).
const MAX_CAPTURES = 5;

/**
 * A pose read from the live viewer camera. This is three.js viewer space
 * (Y-up, OpenGL-style camera looking down -Z); the loaded PLY may be
 * transformed relative to the model's training frame, so it is not
 * guaranteed to be reusable by nerfstudio without a dataparser transform.
 */
export interface NovelViewPose {
  space: "viewer-space";
  note: string;
  render_width: number;
  render_height: number;
  /** Vertical field of view in degrees; null when the viewer is orthographic. */
  fov: number | null;
  camera_position: [number, number, number];
  look_at: [number, number, number];
  /** Row-major 4x4, the same layout as nerfstudio's camera_path entries. */
  camera_to_world: number[];
}

interface ViewCapture {
  id: number;
  filename: string;
  dataUrl: string;
  poseJson: string;
  pose: NovelViewPose;
}

const POSE_NOTE =
  "three.js viewer coordinates (Y-up); not verified against the model's training frame.";

function rounded(value: number): number {
  return Number(value.toFixed(6));
}

function readPose(
  camera: ViewerCamera,
  controls: ViewerControls | null,
  width: number,
  height: number,
): NovelViewPose {
  const position: [number, number, number] = [
    rounded(camera.position.x),
    rounded(camera.position.y),
    rounded(camera.position.z),
  ];
  // matrixWorld.elements is column-major; the -Z column is the view direction.
  const e = camera.matrixWorld.elements;
  const target: [number, number, number] = controls
    ? [rounded(controls.target.x), rounded(controls.target.y), rounded(controls.target.z)]
    : [
        rounded(position[0] - e[8]),
        rounded(position[1] - e[9]),
        rounded(position[2] - e[10]),
      ];
  // Reorder column-major to row-major, matching nerfstudio's camera_to_world.
  const cameraToWorld = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15].map((index) =>
    rounded(e[index]),
  );
  return {
    space: "viewer-space",
    note: POSE_NOTE,
    render_width: width,
    render_height: height,
    // The "O" key switches the viewer to an orthographic camera, which has no fov.
    fov: typeof camera.fov === "number" ? rounded(camera.fov) : null,
    camera_position: position,
    look_at: target,
    camera_to_world: cameraToWorld,
  };
}

function formatVector(vector: readonly number[]): string {
  return vector.map((value) => value.toFixed(3)).join(", ");
}

function framing(cloud: SplatCloud) {
  const radius = Math.max(cloud.radius, 1e-3);
  const distance = (radius / Math.sin((CAMERA_FOV * Math.PI) / 360)) * 1.05;
  const [dx, dy, dz] = VIEW_DIRECTION;
  const [cx, cy, cz] = cloud.center;
  return {
    position: [cx + dx * distance, cy + dy * distance, cz + dz * distance] as [
      number,
      number,
      number,
    ],
    target: cloud.center,
    near: Math.max(radius / 1000, 1e-5),
    far: radius * 1000,
  };
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function loadStoredSettings(): RendererSettings {
  try {
    return parseRendererSettings(window.localStorage.getItem(RENDERER_SETTINGS_STORAGE_KEY));
  } catch {
    return DEFAULT_RENDERER_SETTINGS;
  }
}

function storeSettings(settings: RendererSettings): void {
  try {
    window.localStorage.setItem(
      RENDERER_SETTINGS_STORAGE_KEY,
      serializeRendererSettings(settings),
    );
  } catch {
    // Storage can be unavailable (private mode, quota); the panel still works this session.
  }
}

function RangeRow(props: {
  label: string;
  display: string;
  value: number;
  min: number;
  max: number;
  step: number;
  note?: string;
  onChange: (value: number) => void;
}) {
  const { label, display, value, min, max, step, note, onChange } = props;
  return (
    <label className="block">
      <span className="flex items-center justify-between gap-2">
        <span className="font-medium text-gray-200">{label}</span>
        <span className="font-mono text-gray-400">{display}</span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="mt-1 w-full accent-blue-400"
      />
      {note && <span className="block text-[11px] leading-tight text-gray-400">{note}</span>}
    </label>
  );
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      onClick={() => {
        void navigator.clipboard?.writeText(text).then(
          () => {
            setCopied(true);
            window.setTimeout(() => setCopied(false), 1500);
          },
          () => undefined,
        );
      }}
      className={VIEWER_BUTTON.ghost}
    >
      {copied ? "Copied" : "Copy JSON"}
    </button>
  );
}

export default function SplatViewer({ blob, cloud }: { blob: Blob; cloud: SplatCloud }) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const resetRef = useRef<() => void>(() => {});
  const orbitRef = useRef<(deltaTheta: number, deltaPhi: number) => void>(() => {});
  const zoomRef = useRef<(factor: number) => void>(() => {});
  // Set only while a loaded viewer can draw synchronously; cleared on dispose.
  const captureRef = useRef<(backgroundColor: string) => ViewCapture | null>(() => null);
  // Disposal is async; in StrictMode the next viewer must not be created until
  // the previous one has finished disposing, or the library removes DOM nodes
  // that belong to the new instance and its sort worker never starts.
  const disposeChainRef = useRef<Promise<void>>(Promise.resolve());
  const [background, setBackground] = useState<BackgroundName>("dark");
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<{ fraction: number; message: string } | null>(null);
  const [panelOpen, setPanelOpen] = useState(false);
  const [settings, setSettings] = useState<RendererSettings>(loadStoredSettings);
  const [appliedSettings, setAppliedSettings] = useState<RendererSettings>(settings);
  const [rebuilding, setRebuilding] = useState(false);
  const [captureReady, setCaptureReady] = useState(false);
  const [captures, setCaptures] = useState<ViewCapture[]>([]);
  const [capturesOpen, setCapturesOpen] = useState(false);
  const [objectUrl, setObjectUrl] = useState<{ blob: Blob; url: string } | null>(null);

  // The scene URL outlives individual viewers so a settings change can re-add
  // the same scene; it is revoked when the blob changes or the component unmounts.
  useEffect(() => {
    const url = URL.createObjectURL(blob);
    setObjectUrl({ blob, url });
    return () => {
      setObjectUrl(null);
      URL.revokeObjectURL(url);
    };
  }, [blob]);

  // Persist every change immediately; rebuild the viewer only once the user stops.
  useEffect(() => {
    storeSettings(settings);
    if (sameRendererSettings(settings, appliedSettings)) return;
    setRebuilding(true);
    const timer = window.setTimeout(() => setAppliedSettings(settings), REBUILD_DEBOUNCE_MS);
    return () => window.clearTimeout(timer);
  }, [settings, appliedSettings]);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount || !objectUrl || objectUrl.blob !== blob) return;

    setError(null);
    setProgress(null);
    resetRef.current = () => {};
    orbitRef.current = () => {};
    zoomRef.current = () => {};
    captureRef.current = () => null;
    setCaptureReady(false);

    if (cloud.mode !== "gaussian") {
      setRebuilding(false);
      setError(
        "This file is a plain point cloud. The splat renderer only draws Gaussian-splat PLY exports (f_dc_*, opacity, scale_*, rot_*).",
      );
      return;
    }

    const frame = framing(cloud);
    const sceneUrl = objectUrl.url;
    let disposed = false;
    let viewer: Viewer | null = null;

    const setup = async () => {
      await disposeChainRef.current.catch(() => undefined);
      if (disposed) return;

      try {
        viewer = new Viewer({
          rootElement: mount,
          cameraUp: [0, 1, 0],
          initialCameraPosition: frame.position,
          initialCameraLookAt: frame.target,
          // SharedArrayBuffer needs cross-origin isolation (COOP/COEP); without it
          // the sorter falls back to copying memory through postMessage.
          sharedMemoryForWorkers: window.crossOriginIsolated,
          antialiased: appliedSettings.antialiased,
          focalAdjustment: appliedSettings.focalAdjustment,
          kernel2DSize: shaderSafeKernel2DSize(appliedSettings.kernel2DSize),
          maxScreenSpaceSplatSize: appliedSettings.maxScreenSpaceSplatSize,
          sphericalHarmonicsDegree: appliedSettings.sphericalHarmonicsDegree,
          selfDrivenMode: true,
          useBuiltInControls: true,
          logLevel: LogLevel.None,
        });
      } catch (err) {
        setRebuilding(false);
        setError(
          `The splat renderer could not start (WebGL2 is required): ${errorText(err)}`,
        );
        return;
      }

      const active = viewer;
      active.camera.near = frame.near;
      active.camera.far = frame.far;
      active.camera.updateProjectionMatrix();
      resetRef.current = () => {
        active.camera.position.set(...frame.position);
        active.controls?.target.set(...frame.target);
        active.controls?.update();
      };
      // The pad and keyboard drive the same camera + orbit target as the mouse.
      orbitRef.current = (deltaTheta, deltaPhi) => {
        const controls = active.controls;
        if (!controls) return;
        orbitCamera(active.camera.position, controls.target, deltaTheta, deltaPhi);
        controls.update();
      };
      zoomRef.current = (factor) => {
        const controls = active.controls;
        if (!controls) return;
        zoomCamera(active.camera.position, controls.target, factor);
        controls.update();
      };

      setProgress({ fraction: 0, message: "Loading splats…" });
      try {
        await active.addSplatScene(sceneUrl, {
          format: SceneFormat.Ply,
          showLoadingUI: false,
          splatAlphaRemovalThreshold: appliedSettings.splatAlphaRemovalThreshold,
          onProgress: (percent) => {
            if (!disposed) {
              setProgress({
                fraction: Math.max(0, Math.min(1, percent / 100)),
                message: `Loading splats… ${Math.round(percent)}%`,
              });
            }
          },
        });
      } catch (err) {
        if (!disposed) {
          setProgress(null);
          setRebuilding(false);
          setError(`Could not load the splat file: ${errorText(err)}`);
        }
        return;
      }
      if (disposed) return;
      setProgress(null);
      active.start();
      setRebuilding(false);

      // Draw one frame and read the canvas in the same task: the default
      // WebGLRenderer has preserveDrawingBuffer=false, so the pixels are only
      // guaranteed to exist before the browser composites. The viewer is the
      // one on screen, so the capture inherits every applied setting.
      captureRef.current = (backgroundColor) => {
        if (disposed) return null;
        active.render();
        const source = active.renderer.domElement;
        const canvas = document.createElement("canvas");
        canvas.width = source.width;
        canvas.height = source.height;
        const context = canvas.getContext("2d");
        if (!context) return null;
        // The WebGL canvas is transparent; composite over what the user sees.
        context.fillStyle = backgroundColor;
        context.fillRect(0, 0, canvas.width, canvas.height);
        context.drawImage(source, 0, 0);
        const pose = readPose(active.camera, active.controls, canvas.width, canvas.height);
        return {
          id: Date.now(),
          filename: `novel-view-${new Date().toISOString().replace(/[:.]/g, "-")}.png`,
          dataUrl: canvas.toDataURL("image/png"),
          pose,
          poseJson: JSON.stringify(pose, null, 2),
        };
      };
      setCaptureReady(true);
    };
    void setup();

    return () => {
      disposed = true;
      resetRef.current = () => {};
      orbitRef.current = () => {};
      zoomRef.current = () => {};
      captureRef.current = () => null;
      setCaptureReady(false);
      const current = viewer;
      disposeChainRef.current = disposeChainRef.current
        .catch(() => undefined)
        .then(async () => {
          if (!current) return;
          current.stop();
          await current.dispose();
        });
    };
  }, [blob, cloud, objectUrl, appliedSettings]);

  function updateSetting<K extends keyof RendererSettings>(key: K, value: RendererSettings[K]) {
    setSettings((current) => ({ ...current, [key]: value }));
  }

  function captureCurrentView() {
    const capture = captureRef.current(BACKGROUNDS[background]);
    if (!capture) return;
    setCaptures((current) => [capture, ...current].slice(0, MAX_CAPTURES));
  }

  function handleKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    handleViewerKey(event, {
      orbit: (deltaTheta, deltaPhi) => orbitRef.current(deltaTheta, deltaPhi),
      zoom: (factor) => zoomRef.current(factor),
      reset: () => resetRef.current(),
    });
  }

  return (
    <div
      ref={mountRef}
      tabIndex={0}
      aria-label="3D viewport: arrow keys orbit, plus and minus zoom, R resets. Drag to orbit, scroll to zoom."
      onKeyDown={handleKeyDown}
      onPointerDown={(event) => {
        const target = event.target as HTMLElement;
        if (target.closest("button, input, select, textarea, a")) return;
        event.currentTarget.focus({ preventScroll: true });
      }}
      className={`absolute inset-0 overflow-hidden ${VIEWER_FOCUS_RING} focus-visible:ring-inset`}
      style={{ backgroundColor: BACKGROUNDS[background] }}
    >
      {rebuilding && !error && (
        <div className={`${VIEWER_PANEL} absolute left-2 top-2 z-10 flex items-center gap-2 px-2 py-1 text-xs`}>
          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-300" />
          Re-rendering…
        </div>
      )}
      {progress && (
        <div className={`${VIEWER_PANEL} absolute inset-x-0 bottom-0 z-10 rounded-none p-2 text-xs`}>
          <p>{progress.message}</p>
          <div className="mt-1 h-1 w-full overflow-hidden rounded bg-white/30">
            <div className="h-full bg-blue-400" style={{ width: `${Math.round(progress.fraction * 100)}%` }} />
          </div>
        </div>
      )}
      {error ? (
        <div
          role="alert"
          className="absolute inset-0 z-10 flex items-center justify-center bg-gray-900/90 p-6 text-center text-sm text-red-200"
        >
          {error}
        </div>
      ) : (
        <>
          <div className="absolute right-2 top-2 z-10 flex gap-2">
            <button type="button" onClick={() => resetRef.current()} className={VIEWER_BUTTON.ghost}>
              Reset view
            </button>
            <button
              type="button"
              onClick={captureCurrentView}
              disabled={!captureReady || rebuilding}
              className={VIEWER_BUTTON.primary}
            >
              Capture view
            </button>
            <button
              type="button"
              onClick={() => setBackground((current) => (current === "dark" ? "light" : "dark"))}
              className={VIEWER_BUTTON.ghost}
            >
              {background === "dark" ? "Light background" : "Dark background"}
            </button>
          </div>
          <div className="absolute right-2 top-10 z-20 w-72 max-w-[calc(100%-1rem)] text-xs">
            <button
              type="button"
              aria-expanded={panelOpen}
              onClick={() => setPanelOpen((open) => !open)}
              className={`${VIEWER_BUTTON.ghost} w-full text-left`}
            >
              {panelOpen ? "▾ Renderer settings" : "▸ Renderer settings"}
            </button>
            {panelOpen && (
              <div className={`${VIEWER_PANEL} mt-1 max-h-[45vh] space-y-2 overflow-y-auto p-2 text-xs`}>
                <RangeRow
                  label="focalAdjustment"
                  display={settings.focalAdjustment.toFixed(1)}
                  value={settings.focalAdjustment}
                  {...RENDERER_SETTING_RANGES.focalAdjustment}
                  note="Focal-length tweak; raise it for small, detailed splats."
                  onChange={(value) => updateSetting("focalAdjustment", value)}
                />
                <RangeRow
                  label="splatAlphaRemovalThreshold"
                  display={String(settings.splatAlphaRemovalThreshold)}
                  value={settings.splatAlphaRemovalThreshold}
                  {...RENDERER_SETTING_RANGES.splatAlphaRemovalThreshold}
                  note="Higher values remove more translucent floaters (and faint detail)."
                  onChange={(value) => updateSetting("splatAlphaRemovalThreshold", value)}
                />
                <label className="flex items-center justify-between gap-2">
                  <span className="font-medium text-gray-200">antialiased</span>
                  <input
                    type="checkbox"
                    checked={settings.antialiased}
                    onChange={(event) => updateSetting("antialiased", event.target.checked)}
                    className="accent-blue-400"
                  />
                </label>
                <RangeRow
                  label="kernel2DSize"
                  display={settings.kernel2DSize.toFixed(2)}
                  value={settings.kernel2DSize}
                  {...RENDERER_SETTING_RANGES.kernel2DSize}
                  note="Added to projected 2D splat size; 0 removes the softening kernel (the library shader needs a non-integer, so 0/1 are nudged slightly)."
                  onChange={(value) => updateSetting("kernel2DSize", value)}
                />
                <RangeRow
                  label="maxScreenSpaceSplatSize"
                  display={String(settings.maxScreenSpaceSplatSize)}
                  value={settings.maxScreenSpaceSplatSize}
                  {...RENDERER_SETTING_RANGES.maxScreenSpaceSplatSize}
                  note="Caps splats that would otherwise cover the whole screen."
                  onChange={(value) => updateSetting("maxScreenSpaceSplatSize", value)}
                />
                <label className="block">
                  <span className="font-medium text-gray-200">sphericalHarmonicsDegree</span>
                  <select
                    value={settings.sphericalHarmonicsDegree}
                    onChange={(event) =>
                      updateSetting("sphericalHarmonicsDegree", Number(event.target.value))
                    }
                    className={`${VIEWER_INPUT} mt-1 w-full`}
                  >
                    {SPHERICAL_HARMONICS_DEGREES.map((degree) => (
                      <option key={degree} value={degree}>
                        {degree}
                        {degree === 0 ? " (DC only)" : degree === 3 ? " (all f_rest)" : ""}
                      </option>
                    ))}
                  </select>
                  <span className="block text-[11px] leading-tight text-gray-400">
                    Our PLY export contains f_rest SH data; higher degrees use more of it and cost
                    more per splat.
                  </span>
                </label>
                <button
                  type="button"
                  onClick={() => setSettings(DEFAULT_RENDERER_SETTINGS)}
                  className={`${VIEWER_BUTTON.ghost} w-full`}
                >
                  Reset defaults
                </button>
              </div>
            )}
          </div>
          <div className="absolute bottom-2 left-2 z-20 w-80 max-w-[calc(100%-1rem)] text-xs">
            <button
              type="button"
              aria-expanded={capturesOpen}
              onClick={() => setCapturesOpen((open) => !open)}
              className={VIEWER_BUTTON.ghost}
            >
              {capturesOpen ? "▾" : "▸"} Captured views ({captures.length}/{MAX_CAPTURES})
            </button>
            {capturesOpen && (
              <section className={`${VIEWER_PANEL} mt-1 max-h-[45vh] overflow-y-auto p-2 text-xs`}>
                <h2 className="mb-1 text-xs font-semibold">Captured views (last {MAX_CAPTURES})</h2>
                <p className="mb-2 text-gray-400">
                  Each capture is drawn by the WebGL splat renderer from the loaded artifact at the
                  current camera pose, so it is a real novel view of the same Gaussians. Unobserved
                  sides of the object may be extrapolated poorly. Poses are in viewer space
                  (three.js, Y-up) and are not verified against the model&apos;s training frame.
                </p>
                {captures.length === 0 ? (
                  <p className="text-gray-400">
                    No captures yet. Orbit to a novel view, then press &ldquo;Capture view&rdquo;.
                  </p>
                ) : (
                  <ul className="space-y-2">
                    {captures.map((capture, index) => (
                      <li
                        key={capture.id}
                        className="flex items-start gap-2 rounded-md border border-white/10 p-2"
                      >
                        <img
                          src={capture.dataUrl}
                          alt={`Captured view ${capture.filename}`}
                          className={`shrink-0 rounded border border-white/20 ${index === 0 ? "w-56" : "w-24"}`}
                        />
                        <div className="min-w-0 flex-1">
                          <p className="truncate font-mono">{capture.filename}</p>
                          <p className="font-mono text-[11px] text-gray-400">
                            pos [{formatVector(capture.pose.camera_position)}] · look-at [
                            {formatVector(capture.pose.look_at)}] · fov{" "}
                            {capture.pose.fov === null ? "n/a (orthographic)" : `${capture.pose.fov}°`}
                          </p>
                          <p className="text-[11px] text-gray-400">
                            viewer-space pose · {capture.pose.render_width}×
                            {capture.pose.render_height}
                          </p>
                          <a
                            href={capture.dataUrl}
                            download={capture.filename}
                            className="mt-1 inline-block text-blue-300 underline hover:text-blue-200"
                          >
                            Download PNG
                          </a>
                          <details className="mt-1">
                            <summary className="cursor-pointer">Pose JSON</summary>
                            <pre className="mt-1 max-h-40 overflow-auto rounded bg-black/40 p-1 text-gray-200">
                              {capture.poseJson}
                            </pre>
                            <CopyButton text={capture.poseJson} />
                          </details>
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </section>
            )}
          </div>

          <section
            aria-label="Camera controls"
            onMouseDown={(event) => event.preventDefault()}
            className={`${VIEWER_PANEL} absolute bottom-2 right-2 z-20 p-2`}
          >
            <div className="flex items-center gap-2">
              <div className="grid grid-cols-3 gap-1">
                <span aria-hidden="true" />
                <button
                  type="button"
                  aria-label="Orbit up"
                  title="Orbit up (↑)"
                  onClick={() => orbitRef.current(0, -ORBIT_STEP)}
                  className={VIEWER_BUTTON.icon}
                >
                  ↑
                </button>
                <span aria-hidden="true" />
                <button
                  type="button"
                  aria-label="Orbit left"
                  title="Orbit left (←)"
                  onClick={() => orbitRef.current(-ORBIT_STEP, 0)}
                  className={VIEWER_BUTTON.icon}
                >
                  ←
                </button>
                <button
                  type="button"
                  aria-label="Reset view"
                  title="Reset view (R)"
                  onClick={() => resetRef.current()}
                  className={VIEWER_BUTTON.icon}
                >
                  ⟲
                </button>
                <button
                  type="button"
                  aria-label="Orbit right"
                  title="Orbit right (→)"
                  onClick={() => orbitRef.current(ORBIT_STEP, 0)}
                  className={VIEWER_BUTTON.icon}
                >
                  →
                </button>
                <span aria-hidden="true" />
                <button
                  type="button"
                  aria-label="Orbit down"
                  title="Orbit down (↓)"
                  onClick={() => orbitRef.current(0, ORBIT_STEP)}
                  className={VIEWER_BUTTON.icon}
                >
                  ↓
                </button>
                <span aria-hidden="true" />
              </div>
              <div className="grid gap-1">
                <button
                  type="button"
                  aria-label="Zoom in"
                  title="Zoom in (+)"
                  onClick={() => zoomRef.current(1 / ZOOM_FACTOR)}
                  className={VIEWER_BUTTON.icon}
                >
                  +
                </button>
                <button
                  type="button"
                  aria-label="Zoom out"
                  title="Zoom out (−)"
                  onClick={() => zoomRef.current(ZOOM_FACTOR)}
                  className={VIEWER_BUTTON.icon}
                >
                  −
                </button>
              </div>
            </div>
            <p className="mt-1.5 text-center text-[11px] leading-none text-gray-400">
              Arrows orbit · +/− zoom · R reset
            </p>
          </section>
        </>
      )}
    </div>
  );
}
