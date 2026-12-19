// Self-check for the run-time estimator.
// Run with: bun fixtures/check-estimate.ts
import { describeEstimate, estimateRun } from "../src/lib/estimate";

let checks = 0;
function assert(condition: boolean, label: string) {
  checks += 1;
  if (!condition) {
    console.error("FAIL:", label);
    process.exit(1);
  }
}

const options = (imageCount: number, executionTarget: "local" | "kaggle" = "local") => ({
  imageCount,
  executionTarget,
});

function must(config: Record<string, unknown>, imageCount: number, target: "local" | "kaggle" = "local") {
  const estimate = estimateRun(config, options(imageCount, target));
  assert(estimate !== null, `estimate exists for ${JSON.stringify(config)}`);
  if (estimate === null) throw new Error("unreachable");
  return estimate;
}

const splat = (iterations: number) => ({ method: "splatfacto", iterations });
const nerf = (iterations: number) => ({ method: "nerfacto", iterations });

// The breakdown always sums to the total.
for (const [config, target] of [
  [splat(500), "local"],
  [splat(20000), "kaggle"],
  [nerf(20000), "local"],
] as const) {
  const estimate = must(config, 78, target);
  const { colmap, training, overhead, evalRender } = estimate.breakdown;
  assert(
    Math.abs(colmap + training + overhead + evalRender - estimate.totalSeconds) < 1e-9,
    `breakdown sums to total for ${JSON.stringify(config)} on ${target}`,
  );
}

// More iterations never estimates less.
for (const make of [splat, nerf]) {
  const small = must(make(500), 78);
  const large = must(make(20000), 78);
  assert(large.totalSeconds > small.totalSeconds, `${make.name} 20k > 500 it`);
  assert(
    large.breakdown.training > small.breakdown.training,
    `${make.name} training grows with iterations`,
  );
  assert(
    Math.abs(large.breakdown.colmap - small.breakdown.colmap) < 1e-9,
    `${make.name} COLMAP does not depend on iterations`,
  );
}

// Nerfacto is the slower trainer at the same iteration count.
assert(
  must(nerf(20000), 78).breakdown.training > must(splat(20000), 78).breakdown.training,
  "nerfacto trains slower than splatfacto",
);

// Kaggle adds setup and, for splatfacto, the gsplat compile.
const local = must(splat(20000), 78, "local");
const kaggle = must(splat(20000), 78, "kaggle");
assert(kaggle.totalSeconds > local.totalSeconds, "kaggle estimates more than local");
assert(kaggle.breakdown.overhead > 0 && local.breakdown.overhead === 0, "kaggle pays setup overhead");
assert(
  kaggle.breakdown.training > local.breakdown.training,
  "kaggle splatfacto pays the gsplat compile",
);
assert(kaggle.confidence === "low" && local.confidence === "medium", "kaggle is low confidence");
assert(
  describeEstimate(kaggle).includes("queue wait not included"),
  "kaggle description says queue wait is excluded",
);
assert(
  !describeEstimate(local).includes("queue wait not included"),
  "local description has no queue wait note",
);

// Stride subsamples what COLMAP sees.
assert(
  must({ ...splat(3000), stride: 4 }, 80).breakdown.colmap <
    must({ ...splat(3000), stride: 1 }, 80).breakdown.colmap,
  "stride 4 is cheaper for COLMAP than stride 1",
);

// Unknown inputs produce no estimate instead of an invented one.
assert(estimateRun(splat(3000), options(0)) === null, "zero images is unavailable");
assert(estimateRun(splat(0), options(10)) === null, "zero iterations is unavailable");
assert(estimateRun({ method: "mystery", iterations: 100 }, options(10)) === null, "unknown method is unavailable");
assert(estimateRun({ iterations: 100 }, options(10)) === null, "missing method is unavailable");

console.log(`PASS ${checks} checks`);
