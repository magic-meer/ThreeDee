import { useEffect, useRef, useState } from "react";
import { LogLevel, SceneFormat, Viewer } from "@mkkellogg/gaussian-splats-3d";
import type { SplatCloud } from "../lib/ply";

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

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    setError(null);
    setProgress(null);
    resetRef.current = () => {};

    if (cloud.mode !== "gaussian") {
      setError(
        "This file is a plain point cloud. The splat renderer only draws Gaussian-splat PLY exports (f_dc_*, opacity, scale_*, rot_*).",
      );
      return;
    }

    const frame = framing(cloud);
    const objectUrl = URL.createObjectURL(blob);
    let disposed = false;
    let viewer: Viewer | null = null;

    const setup = async () => {
      await disposeChainRef.current.catch(() => undefined);
      if (disposed) {
        URL.revokeObjectURL(objectUrl);
        return;
      }

      try {
        viewer = new Viewer({
          rootElement: mount,
          cameraUp: [0, 1, 0],
          initialCameraPosition: frame.position,
          initialCameraLookAt: frame.target,
          // SharedArrayBuffer needs cross-origin isolation (COOP/COEP); without it
          // the sorter falls back to copying memory through postMessage.
          sharedMemoryForWorkers: window.crossOriginIsolated,
          antialiased: true,
          focalAdjustment: 2.0,
          selfDrivenMode: true,
          useBuiltInControls: true,
          logLevel: LogLevel.None,
        });
      } catch (err) {
        URL.revokeObjectURL(objectUrl);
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
        await active.addSplatScene(objectUrl, {
          format: SceneFormat.Ply,
          showLoadingUI: false,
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
          setError(`Could not load the splat file: ${errorText(err)}`);
        }
        return;
      }
      if (disposed) return;
      setProgress(null);
      active.start();
    };
    void setup();

    return () => {
      disposed = true;
      URL.revokeObjectURL(objectUrl);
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
  }, [blob, cloud]);

  return (
    <div
      ref={mountRef}
      className="relative h-[65vh] min-h-[320px] w-full overflow-hidden rounded border border-gray-300"
      style={{ backgroundColor: BACKGROUNDS[background] }}
    >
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
      )}
    </div>
  );
}
