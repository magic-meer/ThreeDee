/**
 * Renderer tuning for the splat viewer: the live panel's controls, their
 * defaults, and the (de)serialization used to persist them in localStorage.
 *
 * Stored settings are user-editable, so parsing treats them as untrusted:
 * every field is validated and clamped, and anything unrecognized falls back
 * to its default.
 */

export interface RendererSettings {
  focalAdjustment: number;
  splatAlphaRemovalThreshold: number;
  antialiased: boolean;
  kernel2DSize: number;
  maxScreenSpaceSplatSize: number;
  sphericalHarmonicsDegree: number;
}

/**
 * Which component draws a Gaussian-splat cloud:
 * - "library": @mkkellogg/gaussian-splats-3d, exact splats sorted every frame.
 * - "custom": the in-repo three.js point-sprite renderer, approximate.
 */
export type RendererKind = "library" | "custom";

export const RENDERER_KIND_LABELS: Record<RendererKind, string> = {
  library: "Gaussian Splats 3D (accurate)",
  custom: "Custom (approx.)",
};

/** Versioned key: bump the suffix if the settings shape ever changes. */
export const RENDERER_SETTINGS_STORAGE_KEY = "threedee.splat-viewer.settings.v1";

/** Separate key: the renderer choice is not part of the library's tuning. */
export const RENDERER_KIND_STORAGE_KEY = "threedee.splat-viewer.renderer.v1";

/** The library renderer stays the default: it is the accurate one. */
export const DEFAULT_RENDERER_KIND: RendererKind = "library";

/** Stored values are user-editable; anything unrecognized falls back to the default. */
export function parseRendererKind(raw: string | null | undefined): RendererKind {
  return raw === "custom" ? "custom" : DEFAULT_RENDERER_KIND;
}

export const DEFAULT_RENDERER_SETTINGS: RendererSettings = {
  focalAdjustment: 2.0,
  splatAlphaRemovalThreshold: 1,
  antialiased: true,
  kernel2DSize: 0.3,
  maxScreenSpaceSplatSize: 1024,
  sphericalHarmonicsDegree: 0,
};

export const RENDERER_SETTING_RANGES = {
  focalAdjustment: { min: 0.5, max: 4, step: 0.1 },
  splatAlphaRemovalThreshold: { min: 0, max: 255, step: 1 },
  kernel2DSize: { min: 0, max: 1, step: 0.05 },
  maxScreenSpaceSplatSize: { min: 32, max: 1024, step: 32 },
} as const;

export const SPHERICAL_HARMONICS_DEGREES = [0, 1, 2, 3] as const;

function boundedNumber(value: unknown, fallback: number, min: number, max: number): number {
  if (typeof value !== "number" || !Number.isFinite(value)) return fallback;
  return Math.min(max, Math.max(min, value));
}

export function parseRendererSettings(raw: string | null | undefined): RendererSettings {
  if (!raw) return DEFAULT_RENDERER_SETTINGS;
  let data: unknown;
  try {
    data = JSON.parse(raw);
  } catch {
    return DEFAULT_RENDERER_SETTINGS;
  }
  if (typeof data !== "object" || data === null) return DEFAULT_RENDERER_SETTINGS;
  const record = data as Record<string, unknown>;
  const degree = record.sphericalHarmonicsDegree;
  return {
    focalAdjustment: boundedNumber(
      record.focalAdjustment,
      DEFAULT_RENDERER_SETTINGS.focalAdjustment,
      RENDERER_SETTING_RANGES.focalAdjustment.min,
      RENDERER_SETTING_RANGES.focalAdjustment.max,
    ),
    splatAlphaRemovalThreshold: boundedNumber(
      record.splatAlphaRemovalThreshold,
      DEFAULT_RENDERER_SETTINGS.splatAlphaRemovalThreshold,
      RENDERER_SETTING_RANGES.splatAlphaRemovalThreshold.min,
      RENDERER_SETTING_RANGES.splatAlphaRemovalThreshold.max,
    ),
    antialiased:
      typeof record.antialiased === "boolean"
        ? record.antialiased
        : DEFAULT_RENDERER_SETTINGS.antialiased,
    kernel2DSize: boundedNumber(
      record.kernel2DSize,
      DEFAULT_RENDERER_SETTINGS.kernel2DSize,
      RENDERER_SETTING_RANGES.kernel2DSize.min,
      RENDERER_SETTING_RANGES.kernel2DSize.max,
    ),
    maxScreenSpaceSplatSize: boundedNumber(
      record.maxScreenSpaceSplatSize,
      DEFAULT_RENDERER_SETTINGS.maxScreenSpaceSplatSize,
      RENDERER_SETTING_RANGES.maxScreenSpaceSplatSize.min,
      RENDERER_SETTING_RANGES.maxScreenSpaceSplatSize.max,
    ),
    sphericalHarmonicsDegree:
      typeof degree === "number" && (SPHERICAL_HARMONICS_DEGREES as readonly number[]).includes(degree)
        ? degree
        : DEFAULT_RENDERER_SETTINGS.sphericalHarmonicsDegree,
  };
}

/**
 * The library writes this value into its GLSL source as a raw literal, so an
 * integer (the slider's 0 or 1) becomes `+= 0;` and the vertex shader fails to
 * compile. Nudge the two endpoints by a hair - visually identical.
 */
export function shaderSafeKernel2DSize(value: number): number {
  if (value === 0) return 0.0001;
  if (value === 1) return 0.9999;
  return value;
}

export function serializeRendererSettings(settings: RendererSettings): string {
  return JSON.stringify(settings);
}

export function sameRendererSettings(a: RendererSettings, b: RendererSettings): boolean {
  return (
    a.focalAdjustment === b.focalAdjustment &&
    a.splatAlphaRemovalThreshold === b.splatAlphaRemovalThreshold &&
    a.antialiased === b.antialiased &&
    a.kernel2DSize === b.kernel2DSize &&
    a.maxScreenSpaceSplatSize === b.maxScreenSpaceSplatSize &&
    a.sphericalHarmonicsDegree === b.sphericalHarmonicsDegree
  );
}

/* ------------------------------------------------------------------------- */
/* Shared viewer UI: one look for every floating panel and button, and the    */
/* camera actions that the on-screen pad, the keyboard and the mouse share.   */
/* ------------------------------------------------------------------------- */

// Panels are dark and translucent, so they stay readable over both the dark
// and the light canvas background; every button lives inside a panel.
export const VIEWER_PANEL =
  "rounded-lg border border-white/15 bg-gray-900/85 text-gray-100 shadow-lg backdrop-blur";

export const VIEWER_BUTTON = {
  primary:
    "rounded-md bg-gray-100 px-2.5 py-1 text-xs font-medium text-gray-900 hover:bg-white disabled:cursor-not-allowed disabled:opacity-50",
  ghost:
    "rounded-md border border-white/20 bg-white/10 px-2.5 py-1 text-xs text-gray-100 hover:bg-white/20 disabled:cursor-not-allowed disabled:opacity-50",
  icon: "flex h-7 w-7 items-center justify-center rounded-md border border-white/20 bg-white/10 p-0 text-xs leading-none text-gray-100 hover:bg-white/20 disabled:cursor-not-allowed disabled:opacity-50",
} as const;

export const VIEWER_INPUT =
  "rounded-md border border-white/20 bg-gray-800 px-2 py-1 text-xs text-gray-100 placeholder:text-gray-500 focus-visible:outline focus-visible:outline-2 focus-visible:outline-blue-400";

export const VIEWER_FOCUS_RING =
  "focus:outline-none focus-visible:ring-2 focus-visible:ring-blue-400";

/** One key press worth of orbit, in radians. */
export const ORBIT_STEP = 0.15;
/** One key press worth of zoom; distance is divided/multiplied by it. */
export const ZOOM_FACTOR = 1.15;

export interface Vector3Like {
  x: number;
  y: number;
  z: number;
  set(x: number, y: number, z: number): void;
}

export interface Point3Like {
  x: number;
  y: number;
  z: number;
}

const MIN_POLAR_ANGLE = 0.05;

/** Rotates `position` around `target` on the sphere both renderers orbit on. */
export function orbitCamera(
  position: Vector3Like,
  target: Point3Like,
  deltaTheta: number,
  deltaPhi: number,
): void {
  const ox = position.x - target.x;
  const oy = position.y - target.y;
  const oz = position.z - target.z;
  const radius = Math.hypot(ox, oy, oz);
  if (radius < 1e-6) return;
  const theta = Math.atan2(ox, oz) + deltaTheta;
  const phi = Math.min(
    Math.PI - MIN_POLAR_ANGLE,
    Math.max(MIN_POLAR_ANGLE, Math.acos(Math.min(1, Math.max(-1, oy / radius))) + deltaPhi),
  );
  const sinPhi = Math.sin(phi);
  position.set(
    target.x + radius * sinPhi * Math.sin(theta),
    target.y + radius * Math.cos(phi),
    target.z + radius * sinPhi * Math.cos(theta),
  );
}

/** Moves `position` toward/away from `target`; factor < 1 zooms in. */
export function zoomCamera(position: Vector3Like, target: Point3Like, factor: number): void {
  position.set(
    target.x + (position.x - target.x) * factor,
    target.y + (position.y - target.y) * factor,
    target.z + (position.z - target.z) * factor,
  );
}

/** True for focus targets whose keys belong to the widget, not the camera. */
export function isTypingTarget(target: EventTarget | null): boolean {
  if (!target || typeof HTMLElement === "undefined" || !(target instanceof HTMLElement)) return false;
  return target.closest("input, select, textarea, button, a, [contenteditable='true']") !== null;
}

export interface ViewerControlActions {
  orbit(deltaTheta: number, deltaPhi: number): void;
  zoom(factor: number): void;
  reset(): void;
}

/**
 * Maps one key press onto the camera actions. Returns false (and leaves the
 * event alone) for keys the viewer does not own, so callers can preventDefault
 * only for handled keys.
 */
export function handleViewerKey(
  event: { key: string; target: EventTarget | null; preventDefault(): void },
  actions: ViewerControlActions,
): boolean {
  if (isTypingTarget(event.target)) return false;
  switch (event.key) {
    case "ArrowLeft":
      actions.orbit(-ORBIT_STEP, 0);
      break;
    case "ArrowRight":
      actions.orbit(ORBIT_STEP, 0);
      break;
    case "ArrowUp":
      actions.orbit(0, -ORBIT_STEP);
      break;
    case "ArrowDown":
      actions.orbit(0, ORBIT_STEP);
      break;
    case "+":
    case "=":
      actions.zoom(1 / ZOOM_FACTOR);
      break;
    case "-":
    case "_":
      actions.zoom(ZOOM_FACTOR);
      break;
    case "r":
    case "R":
      actions.reset();
      break;
    default:
      return false;
  }
  event.preventDefault();
  return true;
}
