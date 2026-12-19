/**
 * Check for src/lib/renderer-settings.ts: persistence parsing, clamping and
 * the renderer-kind fallback. Pure data, no DOM needed.
 *
 *   bun fixtures/check-renderer-settings.ts
 */
import {
  DEFAULT_RENDERER_KIND,
  DEFAULT_RENDERER_SETTINGS,
  RENDERER_SETTING_RANGES,
  parseRendererKind,
  parseRendererSettings,
  sameRendererSettings,
  serializeRendererSettings,
  shaderSafeKernel2DSize,
} from "../src/lib/renderer-settings";

let checks = 0;
function check(condition: boolean, message: string): void {
  checks += 1;
  if (!condition) throw new Error(`FAILED: ${message}`);
}

// --- Renderer kind ----------------------------------------------------------
check(DEFAULT_RENDERER_KIND === "library", "the library renderer is the default");
check(parseRendererKind(null) === "library", "missing kind falls back to library");
check(parseRendererKind("garbage") === "library", "unknown kind falls back to library");
check(parseRendererKind("custom") === "custom", "custom is preserved");
check(parseRendererKind("library") === "library", "library is preserved");

// --- Settings round-trip ----------------------------------------------------
const roundTrip = parseRendererSettings(serializeRendererSettings(DEFAULT_RENDERER_SETTINGS));
check(sameRendererSettings(roundTrip, DEFAULT_RENDERER_SETTINGS), "defaults survive a round-trip");

// --- Untrusted stored values are clamped, never trusted ---------------------
const clamped = parseRendererSettings(
  JSON.stringify({
    focalAdjustment: 99,
    splatAlphaRemovalThreshold: -5,
    antialiased: "yes",
    kernel2DSize: Number.NaN,
    maxScreenSpaceSplatSize: 1e9,
    sphericalHarmonicsDegree: 7,
  }),
);
check(
  clamped.focalAdjustment === RENDERER_SETTING_RANGES.focalAdjustment.max,
  `focalAdjustment clamps to max (got ${clamped.focalAdjustment})`,
);
check(
  clamped.splatAlphaRemovalThreshold === RENDERER_SETTING_RANGES.splatAlphaRemovalThreshold.min,
  `splatAlphaRemovalThreshold clamps to min (got ${clamped.splatAlphaRemovalThreshold})`,
);
check(clamped.antialiased === DEFAULT_RENDERER_SETTINGS.antialiased, "bad boolean falls back");
check(clamped.kernel2DSize === DEFAULT_RENDERER_SETTINGS.kernel2DSize, "NaN falls back");
check(
  clamped.maxScreenSpaceSplatSize === RENDERER_SETTING_RANGES.maxScreenSpaceSplatSize.max,
  `maxScreenSpaceSplatSize clamps to max (got ${clamped.maxScreenSpaceSplatSize})`,
);
check(
  clamped.sphericalHarmonicsDegree === DEFAULT_RENDERER_SETTINGS.sphericalHarmonicsDegree,
  "unsupported SH degree falls back",
);

// --- Bad JSON and shader-safe kernel endpoints ------------------------------
check(
  sameRendererSettings(parseRendererSettings("{not json"), DEFAULT_RENDERER_SETTINGS),
  "invalid JSON falls back to defaults",
);
check(shaderSafeKernel2DSize(0) > 0 && shaderSafeKernel2DSize(0) < 0.001, "0 is nudged off zero");
check(shaderSafeKernel2DSize(1) < 1 && shaderSafeKernel2DSize(1) > 0.999, "1 is nudged below one");
check(shaderSafeKernel2DSize(0.3) === 0.3, "interior values pass through");

console.log(`PASS ${checks} checks`);
console.log(
  `  default renderer: ${DEFAULT_RENDERER_KIND}; defaults: ${serializeRendererSettings(DEFAULT_RENDERER_SETTINGS)}`,
);
