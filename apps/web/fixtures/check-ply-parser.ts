/**
 * Parser check for src/lib/ply.ts, run against the synthetic fixtures.
 *
 *   bun fixtures/check-ply-parser.ts
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { parsePly, PlyParseError } from "../src/lib/ply";

const here = dirname(fileURLToPath(import.meta.url));
const GAUSSIAN_FIXTURE_POINTS = 1024;
const POINTS_FIXTURE_POINTS = 125;

let checks = 0;
function check(condition: boolean, message: string): void {
  checks += 1;
  if (!condition) throw new Error(`FAILED: ${message}`);
}

async function expectError(promise: Promise<unknown>, fragment: string): Promise<void> {
  try {
    await promise;
  } catch (error) {
    check(error instanceof PlyParseError, `expected PlyParseError, got ${String(error)}`);
    check(
      (error as Error).message.includes(fragment),
      `expected message to include "${fragment}", got "${(error as Error).message}"`,
    );
    return;
  }
  throw new Error(`expected an error containing "${fragment}"`);
}

function bufferOf(path: string): ArrayBuffer {
  const bytes = readFileSync(path);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}

// --- Gaussian fixture (binary little-endian, full splat property set) -------
const gaussian = await parsePly(bufferOf(join(here, "synthetic-gaussians.ply")));
check(gaussian.mode === "gaussian", `gaussian fixture parsed as mode "${gaussian.mode}"`);
check(gaussian.format === "binary_little_endian", `gaussian fixture format is "${gaussian.format}"`);
check(gaussian.count === GAUSSIAN_FIXTURE_POINTS, `gaussian fixture has ${gaussian.count} points`);
check(gaussian.totalCount === GAUSSIAN_FIXTURE_POINTS, `gaussian fixture declares ${gaussian.totalCount} vertices`);
check(!gaussian.truncated, "gaussian fixture is not truncated");
check(gaussian.positions.length === GAUSSIAN_FIXTURE_POINTS * 3, "position buffer size");
check(gaussian.colors.length === GAUSSIAN_FIXTURE_POINTS * 3, "color buffer size");
check(gaussian.rotations.length === GAUSSIAN_FIXTURE_POINTS * 4, "rotation buffer size");
check(
  Math.abs(gaussian.radius - Math.sqrt(3)) < 0.05,
  `bounding radius is the bbox half-diagonal ~sqrt(3) (got ${gaussian.radius.toFixed(3)})`,
);
check(Math.abs(gaussian.center[0]) < 0.1 && Math.abs(gaussian.center[1]) < 0.1, "sphere centered near origin");

let minOpacity = Infinity;
let maxOpacity = -Infinity;
for (let i = 0; i < gaussian.count; i += 1) {
  for (let c = 0; c < 3; c += 1) {
    const color = gaussian.colors[i * 3 + c];
    check(color >= 0 && color <= 1, `color ${i}:${c} in 0..1 (got ${color})`);
    check(gaussian.scales[i * 3 + c] > 0, `scale ${i}:${c} positive`);
  }
  minOpacity = Math.min(minOpacity, gaussian.opacities[i]);
  maxOpacity = Math.max(maxOpacity, gaussian.opacities[i]);
  const qx = gaussian.rotations[i * 4];
  const qy = gaussian.rotations[i * 4 + 1];
  const qz = gaussian.rotations[i * 4 + 2];
  const qw = gaussian.rotations[i * 4 + 3];
  const length = Math.hypot(qx, qy, qz, qw);
  check(Math.abs(length - 1) < 1e-4, `rotation ${i} normalized (got ${length})`);
}
check(minOpacity > 0 && maxOpacity < 1, `opacities in (0,1) (got ${minOpacity}..${maxOpacity})`);

// --- Point cap --------------------------------------------------------------
const capped = await parsePly(bufferOf(join(here, "synthetic-gaussians.ply")), { maxPoints: 100 });
check(capped.count === 100, `maxPoints cap keeps 100 (got ${capped.count})`);
check(capped.truncated, "capped parse is marked truncated");
check(capped.totalCount === GAUSSIAN_FIXTURE_POINTS, "capped parse still reports the declared count");

// --- ASCII xyz point-cloud fallback -----------------------------------------
const points = await parsePly(bufferOf(join(here, "synthetic-points.ply")));
check(points.mode === "points", `points fixture parsed as mode "${points.mode}"`);
check(points.format === "ascii", `points fixture format is "${points.format}"`);
check(points.count === POINTS_FIXTURE_POINTS, `points fixture has ${points.count} points`);
const firstColor = [points.colors[0], points.colors[1], points.colors[2]];
check(
  firstColor.every((value) => value >= 0 && value <= 1),
  "point cloud got height-ramp colors in 0..1",
);
check(points.scales[0] > 0, "point cloud got a positive point size");

// --- Error paths ------------------------------------------------------------
await expectError(parsePly(new ArrayBuffer(0)), "empty");
await expectError(parsePly(new TextEncoder().encode("hello world").buffer as ArrayBuffer), "no end_header");
await expectError(
  parsePly(
    new TextEncoder().encode(
      "ply\nformat ascii 1.0\nelement vertex 1\nproperty float a\nend_header\n1\n",
    ).buffer as ArrayBuffer,
  ),
  "no x/y/z",
);
const gaussianBytes = new Uint8Array(bufferOf(join(here, "synthetic-gaussians.ply")));
await expectError(parsePly(gaussianBytes.slice(0, gaussianBytes.length - 64).buffer as ArrayBuffer), "Truncated");
const asciiText = readFileSync(join(here, "synthetic-points.ply"), "utf8").replace(
  `element vertex ${POINTS_FIXTURE_POINTS}`,
  "element vertex 500",
);
await expectError(parsePly(new TextEncoder().encode(asciiText).buffer as ArrayBuffer), "Truncated");

console.log(`PASS ${checks} checks`);
console.log(
  `  gaussian fixture: ${gaussian.count} points, mode=${gaussian.mode}, radius=${gaussian.radius.toFixed(3)}`,
);
console.log(`  points fixture:   ${points.count} points, mode=${points.mode}`);
console.log(`  point cap:        ${capped.count}/${capped.totalCount} kept, truncated=${capped.truncated}`);
