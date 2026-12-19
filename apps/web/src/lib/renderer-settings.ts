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
