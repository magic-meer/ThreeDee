import { useEffect, useRef, useState } from "react";
import { LogLevel, SceneFormat, Viewer } from "@mkkellogg/gaussian-splats-3d";
import type { ViewerCamera, ViewerControls } from "@mkkellogg/gaussian-splats-3d";
import type { SplatCloud } from "../lib/ply";
import {
  DEFAULT_RENDERER_SETTINGS,
  RENDERER_SETTINGS_STORAGE_KEY,
  RENDERER_SETTING_RANGES,
  SPHERICAL_HARMONICS_DEGREES,
  parseRendererSettings,
  sameRendererSettings,
  serializeRendererSettings,
  shaderSafeKernel2DSize,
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
        <span className="font-medium">{label}</span>
        <span className="font-mono text-gray-600">{display}</span>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="mt-1 w-full"
      />
      {note && <span className="block text-[11px] leading-tight text-gray-500">{note}</span>}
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
      className="rounded border border-gray-300 px-1.5 py-0.5 hover:bg-gray-100"
    >
      {copied ? "Copied" : "Copy JSON"}
    </button>
  );
}

export default function SplatViewer({ blob, cloud }: { blob: Blob; cloud: SplatCloud }) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const resetRef = useRef<() => void>(() => {});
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

  return (
    <div
      ref={mountRef}
      className="absolute inset-0 overflow-hidden"
      style={{ backgroundColor: BACKGROUNDS[background] }}
    >
      {rebuilding && !error && (
        <div className="absolute left-2 top-2 z-10 flex items-center gap-2 rounded bg-black/60 px-2 py-1 text-xs text-white backdrop-blur">
          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-300" />
          Re-rendering…
        </div>
      )}
      {progress && (
        <div className="absolute inset-x-0 bottom-0 z-10 bg-black/40 p-2 text-xs text-white backdrop-blur">
          <p>{progress.message}</p>
          <div className="mt-1 h-1 w-full overflow-hidden rounded bg-white/30">
            <div className="h-full bg-white" style={{ width: `${Math.round(progress.fraction * 100)}%` }} />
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
            <button
              type="button"
              onClick={() => resetRef.current()}
              className="rounded border border-gray-300 bg-white/90 px-2 py-1 text-xs text-gray-900 backdrop-blur hover:bg-white"
            >
              Reset view
            </button>
            <button
              type="button"
              onClick={captureCurrentView}
              disabled={!captureReady || rebuilding}
              className="rounded border border-gray-300 bg-white/90 px-2 py-1 text-xs text-gray-900 backdrop-blur hover:bg-white disabled:opacity-50"
            >
              Capture view
            </button>
            <button
              type="button"
              onClick={() => setBackground((current) => (current === "dark" ? "light" : "dark"))}
              className="rounded border border-gray-300 bg-white/90 px-2 py-1 text-xs text-gray-900 backdrop-blur hover:bg-white"
            >
              {background === "dark" ? "Light background" : "Dark background"}
            </button>
          </div>
          <div className="absolute right-2 top-10 z-20 w-72 max-w-[calc(100%-1rem)] text-xs">
            <button
              type="button"
              aria-expanded={panelOpen}
              onClick={() => setPanelOpen((open) => !open)}
              className="w-full rounded border border-gray-300 bg-white/90 px-2 py-1 text-left text-gray-900 backdrop-blur hover:bg-white"
            >
              {panelOpen ? "▾ Renderer settings" : "▸ Renderer settings"}
            </button>
            {panelOpen && (
              <div className="mt-1 max-h-[45vh] space-y-2 overflow-y-auto rounded border border-gray-300 bg-white/95 p-2 text-gray-900 shadow">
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
                  <span className="font-medium">antialiased</span>
                  <input
                    type="checkbox"
                    checked={settings.antialiased}
                    onChange={(event) => updateSetting("antialiased", event.target.checked)}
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
                  <span className="font-medium">sphericalHarmonicsDegree</span>
                  <select
                    value={settings.sphericalHarmonicsDegree}
                    onChange={(event) =>
                      updateSetting("sphericalHarmonicsDegree", Number(event.target.value))
                    }
                    className="mt-1 w-full rounded border border-gray-300 px-1 py-0.5"
                  >
                    {SPHERICAL_HARMONICS_DEGREES.map((degree) => (
                      <option key={degree} value={degree}>
                        {degree}
                        {degree === 0 ? " (DC only)" : degree === 3 ? " (all f_rest)" : ""}
                      </option>
                    ))}
                  </select>
                  <span className="block text-[11px] leading-tight text-gray-500">
                    Our PLY export contains f_rest SH data; higher degrees use more of it and cost
                    more per splat.
                  </span>
                </label>
                <button
                  type="button"
                  onClick={() => setSettings(DEFAULT_RENDERER_SETTINGS)}
                  className="w-full rounded border border-gray-300 px-2 py-1 hover:bg-gray-100"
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
              className="rounded border border-gray-300 bg-white/90 px-2 py-1 text-gray-900 backdrop-blur hover:bg-white"
            >
              {capturesOpen ? "▾" : "▸"} Captured views ({captures.length}/{MAX_CAPTURES})
            </button>
            {capturesOpen && (
              <section className="mt-1 max-h-[45vh] overflow-y-auto rounded border border-gray-300 bg-white/95 p-2 text-gray-900 shadow">
                <h2 className="mb-1 text-sm font-semibold">Captured views (last {MAX_CAPTURES})</h2>
                <p className="mb-2 text-gray-500">
                  Each capture is drawn by the WebGL splat renderer from the loaded artifact at the
                  current camera pose, so it is a real novel view of the same Gaussians. Unobserved
                  sides of the object may be extrapolated poorly. Poses are in viewer space
                  (three.js, Y-up) and are not verified against the model&apos;s training frame.
                </p>
                {captures.length === 0 ? (
                  <p className="text-gray-600">
                    No captures yet. Orbit to a novel view, then press &ldquo;Capture view&rdquo;.
                  </p>
                ) : (
                  <ul className="space-y-2">
                    {captures.map((capture, index) => (
                      <li
                        key={capture.id}
                        className="flex items-start gap-2 rounded border border-gray-200 p-2"
                      >
                        <img
                          src={capture.dataUrl}
                          alt={`Captured view ${capture.filename}`}
                          className={`shrink-0 rounded border border-gray-300 ${index === 0 ? "w-56" : "w-24"}`}
                        />
                        <div className="min-w-0 flex-1">
                          <p className="truncate font-mono">{capture.filename}</p>
                          <p className="font-mono text-[11px] text-gray-600">
                            pos [{formatVector(capture.pose.camera_position)}] · look-at [
                            {formatVector(capture.pose.look_at)}] · fov{" "}
                            {capture.pose.fov === null ? "n/a (orthographic)" : `${capture.pose.fov}°`}
                          </p>
                          <p className="text-[11px] text-gray-500">
                            viewer-space pose · {capture.pose.render_width}×
                            {capture.pose.render_height}
                          </p>
                          <a
                            href={capture.dataUrl}
                            download={capture.filename}
                            className="mt-1 inline-block underline"
                          >
                            Download PNG
                          </a>
                          <details className="mt-1">
                            <summary className="cursor-pointer">Pose JSON</summary>
                            <pre className="mt-1 max-h-40 overflow-auto rounded bg-gray-50 p-1">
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
        </>
      )}
    </div>
  );
}
