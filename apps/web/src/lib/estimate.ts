// Run-time estimate from the measured phase 1.5 Kaggle runs
// (kaggle/phase1_5_ledger.json). Every constant below is a measured cost, not a
// guess; queue wait is EXCLUDED on purpose because it varied 0-30 min between
// kernels and is not under our control.

/** COLMAP: 78 room images took ~10 min on a Kaggle T4 → 600 s / 78 ≈ 7.7 s/image. */
export const COLMAP_SECONDS_PER_IMAGE = 600 / 78;
/**
 * Splatfacto: 1271 s at 20k iterations
 * (phase1_5-mipnerf360_room-splatfacto-full-86d6a6b3) minus the ~31 s startup of a
 * 500-iteration run (phase1_5-mipnerf360_room-splatfacto-full-e13ed207),
 * spread over the 19,500 extra iterations → (1271 - 31) / 19500 ≈ 0.064 s/it.
 */
export const SPLATFACTO_SECONDS_PER_ITERATION = (1271 - 31) / 19500;
/** Nerfacto: 7456.5 s at 20k iterations (phase1_5-mipnerf360_room-nerfacto-full-100671c2) → ≈0.38 s/it. */
export const NERFACTO_SECONDS_PER_ITERATION = 7456.531708 / 20000;
/** Eval + render pass: ~5 min (phase 1.5 render stage). */
export const EVAL_RENDER_SECONDS = 5 * 60;
/**
 * Kaggle overhead: ~12 min for environment setup plus the dataset upload
 * (phase 1.5 Kaggle runs; the ledger does not itemize it).
 */
export const KAGGLE_SETUP_SECONDS = 12 * 60;
/**
 * Splatfacto on Kaggle pays a one-time gsplat JIT compile of ~18 min per pushed
 * kernel (phase 1.5 Kaggle runs; not itemized in the ledger).
 */
export const GSPLAT_COMPILE_SECONDS = 18 * 60;

export interface EstimateOptions {
  imageCount: number;
  executionTarget: "local" | "kaggle";
}

export interface EstimateBreakdown {
  colmap: number;
  training: number;
  overhead: number;
  evalRender: number;
}

export interface RunEstimate {
  totalSeconds: number;
  breakdown: EstimateBreakdown;
  confidence: "low" | "medium";
  basis: string[];
}

function positiveNumber(value: unknown): number | null {
  const number = typeof value === "number" ? value : Number(value);
  return Number.isFinite(number) && number > 0 ? number : null;
}

/**
 * Estimate a run's wall-clock cost from its config. Returns null when an input
 * the model needs is unknown (no images, no iteration count, unknown method):
 * an unavailable estimate is better than an invented one.
 */
export function estimateRun(
  config: Record<string, unknown>,
  { imageCount, executionTarget }: EstimateOptions,
): RunEstimate | null {
  const images = Math.floor(imageCount);
  if (!Number.isFinite(images) || images <= 0) return null;

  const method = typeof config.method === "string" ? config.method.toLowerCase() : "";
  const iterations = positiveNumber(config.iterations ?? config.max_num_iterations);
  if (iterations === null) return null;

  const perIteration =
    method === "splatfacto"
      ? SPLATFACTO_SECONDS_PER_ITERATION
      : method === "nerfacto"
        ? NERFACTO_SECONDS_PER_ITERATION
        : null;
  if (perIteration === null) return null;

  const stride = positiveNumber(config.stride) ?? 1;
  // The 78-image COLMAP measurement was taken after the stride-4 subsample, so
  // the per-image rate applies to the images COLMAP actually sees.
  const colmapImages = Math.ceil(images / stride);
  const colmap = colmapImages * COLMAP_SECONDS_PER_IMAGE;

  const kaggle = executionTarget === "kaggle";
  const compile = kaggle && method === "splatfacto" ? GSPLAT_COMPILE_SECONDS : 0;
  const training = iterations * perIteration + compile;
  const overhead = kaggle ? KAGGLE_SETUP_SECONDS : 0;
  const evalRender = EVAL_RENDER_SECONDS;

  const breakdown = { colmap, training, overhead, evalRender };
  const basis = [
    `COLMAP: ${colmapImages} image(s) after stride ${stride} × ${COLMAP_SECONDS_PER_IMAGE.toFixed(1)} s/image (78 images ≈ 10 min on a Kaggle T4; mipnerf360_room, ledger colmap.registered_images=78).`,
    `Training: ${Math.round(iterations)} iteration(s) × ${perIteration.toFixed(3)} s/it (${method}).`,
  ];
  if (method === "splatfacto") {
    basis.push(
      "Splatfacto rate from phase1_5-mipnerf360_room-splatfacto-full-86d6a6b3 (1271 s, 20k it) minus phase1_5-mipnerf360_room-splatfacto-full-e13ed207 startup (31 s, 500 it).",
    );
  } else {
    basis.push(
      "Nerfacto rate from phase1_5-mipnerf360_room-nerfacto-full-100671c2 (7456.5 s, 20k it).",
    );
  }
  basis.push(`Eval + render: ~${Math.round(EVAL_RENDER_SECONDS / 60)} min (phase 1.5 render stage).`);
  if (kaggle) {
    basis.push(
      `Kaggle setup: ~${Math.round(KAGGLE_SETUP_SECONDS / 60)} min environment setup + dataset upload.`,
    );
    if (compile > 0) {
      basis.push(
        `Kaggle splatfacto: ~${Math.round(GSPLAT_COMPILE_SECONDS / 60)} min one-time gsplat compile per pushed kernel.`,
      );
    }
  }
  basis.push("Queue wait excluded: it varied 0-30 min between kernels.");

  return {
    totalSeconds: colmap + training + overhead + evalRender,
    breakdown,
    // Kaggle adds queueing, kernel compile and shared-GPU variance on top of the
    // measured rates; local runs only vary with the machine.
    confidence: kaggle ? "low" : "medium",
    basis,
  };
}

/** Compact human duration: "45s", "21m", "1h 05m". */
export function formatEstimateSpan(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  if (hours > 0) return `${hours}h ${String(minutes).padStart(2, "0")}m`;
  if (minutes > 0) return `${minutes}m`;
  return `${total}s`;
}

/** One-line estimate with its breakdown, e.g. for the run creation forms. */
export function describeEstimate(estimate: RunEstimate): string {
  const { breakdown } = estimate;
  const parts = [
    `COLMAP ${formatEstimateSpan(breakdown.colmap)}`,
    `train ${formatEstimateSpan(breakdown.training)}`,
  ];
  if (breakdown.overhead > 0) parts.push(`setup ${formatEstimateSpan(breakdown.overhead)}`);
  parts.push(`eval ${formatEstimateSpan(breakdown.evalRender)}`);
  const queue = breakdown.overhead > 0 ? " · queue wait not included" : "";
  const confidence = estimate.confidence === "low" ? " · low confidence" : "";
  return `Estimated: ~${formatEstimateSpan(estimate.totalSeconds)} (${parts.join(" · ")})${queue}${confidence}`;
}
