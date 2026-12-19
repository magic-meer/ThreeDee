// Self-check for the run stage ladder: a reported stage must win over the
// claim-level run status. Run with: bun fixtures/check-stage-ladder.ts
import { deriveStages, displayStatus } from "../src/pages/run-detail";

function makeRun(overrides: Record<string, unknown>) {
  return { status: "TRAINING", progress: {}, started_at: "2026-01-01T00:00:00Z", ...overrides } as never;
}

let checks = 0;
function assert(condition: boolean, label: string) {
  checks += 1;
  if (!condition) {
    console.error("FAIL:", label);
    process.exit(1);
  }
}

// The kernel is queued: the ladder must show Queued, not Training, even though
// the run status is TRAINING (set when the worker claims it).
let current = deriveStages(makeRun({ progress: { stage: "kernel_queued", kernel_status: "QUEUED" } })).findIndex(
  (stage) => stage.state === "current",
);
assert(current === 1, `kernel_queued shows Queued as current (got ${current})`);

// The kernel is running: Training.
current = deriveStages(makeRun({ progress: { stage: "kernel_running", kernel_status: "RUNNING" } })).findIndex(
  (stage) => stage.state === "current",
);
assert(current === 3, `kernel_running shows Training (got ${current})`);

// No stage reported: fall back to the status.
current = deriveStages(makeRun({ progress: {} })).findIndex((stage) => stage.state === "current");
assert(current === 3, `no stage falls back to Training from status (got ${current})`);

// A completed run marks every stage done.
assert(
  deriveStages(makeRun({ status: "COMPLETED" })).every((stage) => stage.state === "done"),
  "COMPLETED marks every stage done",
);

// Pushing the kernel stays at the Queued rung: once the kernel queues, the
// ladder must not move backwards.
let pushed = deriveStages(makeRun({ progress: { stage: "pushing_kernel" } })).findIndex(
  (stage) => stage.state === "current",
);
let queued = deriveStages(makeRun({ progress: { stage: "kernel_queued", kernel_status: "QUEUED" } })).findIndex(
  (stage) => stage.state === "current",
);
assert(pushed === 1, `pushing_kernel shows Queued as current (got ${pushed})`);
assert(queued >= pushed, `kernel_queued does not move backwards (${pushed} -> ${queued})`);

// A failure while pushing the kernel points at Queued.
const failed = deriveStages(makeRun({ status: "FAILED", progress: { stage: "pushing_kernel" } })).findIndex(
  (stage) => stage.state === "failed",
);
assert(failed === 1, `failed at pushing_kernel shows Queued failed (got ${failed})`);

// The badge next to Cancel must show the real stage, not the claim status.
assert(
  displayStatus(makeRun({ progress: { stage: "kernel_queued", kernel_status: "QUEUED" } })) === "QUEUED",
  "badge shows QUEUED while the kernel is queued",
);
assert(
  displayStatus(makeRun({ progress: { stage: "kernel_running", kernel_status: "RUNNING" } })) === "TRAINING",
  "badge shows TRAINING while the kernel runs",
);
assert(
  displayStatus(makeRun({ status: "COMPLETED", progress: { stage: "importing" } })) === "COMPLETED",
  "terminal status wins over a stale stage",
);

console.log(`PASS ${checks} checks`);
