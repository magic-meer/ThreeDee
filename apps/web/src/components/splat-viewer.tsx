import { useEffect, useRef, useState } from "react";
import { LogLevel, SceneFormat, Viewer } from "@mkkellogg/gaussian-splats-3d";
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

export default function SplatViewer({ blob, cloud }: { blob: Blob; cloud: SplatCloud }) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const resetRef = useRef<() => void>(() => {});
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
    };
    void setup();

    return () => {
      disposed = true;
      resetRef.current = () => {};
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

  return (
    <div
      ref={mountRef}
      className="relative h-[65vh] min-h-[320px] w-full overflow-hidden rounded border border-gray-300"
      style={{ backgroundColor: BACKGROUNDS[background] }}
    >
      {rebuilding && !error && (
        <div className="absolute left-2 top-2 z-10 flex items-center gap-2 rounded bg-black/60 px-2 py-1 text-xs text-white">
          <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-300" />
          Re-rendering…
        </div>
      )}
      {progress && (
        <div className="absolute inset-x-0 bottom-0 z-10 bg-black/40 p-2 text-xs text-white">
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
              className="rounded border border-gray-300 bg-white/90 px-2 py-1 text-xs hover:bg-white"
            >
              Reset view
            </button>
            <button
              type="button"
              onClick={() => setBackground((current) => (current === "dark" ? "light" : "dark"))}
              className="rounded border border-gray-300 bg-white/90 px-2 py-1 text-xs hover:bg-white"
            >
              {background === "dark" ? "Light background" : "Dark background"}
            </button>
          </div>
          <div className="absolute right-2 top-10 z-20 w-72 max-w-[calc(100%-1rem)] text-xs">
            <button
              type="button"
              onClick={() => setPanelOpen((open) => !open)}
              className="w-full rounded border border-gray-300 bg-white/90 px-2 py-1 text-left hover:bg-white"
            >
              {panelOpen ? "▾ Renderer settings" : "▸ Renderer settings"}
            </button>
            {panelOpen && (
              <div className="mt-1 max-h-[45vh] space-y-2 overflow-y-auto rounded border border-gray-300 bg-white/95 p-2 shadow">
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
        </>
      )}
    </div>
  );
}
