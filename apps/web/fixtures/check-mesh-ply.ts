/**
 * Check for the synthetic mesh fixture: the viewer's header detector must
 * classify it as a triangle mesh and three's PLYLoader must parse it into
 * 8 vertices / 12 triangles.
 *
 *   bun fixtures/check-mesh-ply.ts
 */
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import { readMeshHeader } from "../src/components/mesh-viewer";
import { parsePly } from "../src/lib/ply";

const here = dirname(fileURLToPath(import.meta.url));

let checks = 0;
function check(condition: boolean, message: string): void {
  checks += 1;
  if (!condition) throw new Error(`FAILED: ${message}`);
}

function bufferOf(path: string): ArrayBuffer {
  const bytes = readFileSync(path);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}

// --- Header detection --------------------------------------------------------
const meshBuffer = bufferOf(join(here, "synthetic-mesh.ply"));
const header = readMeshHeader(meshBuffer);
if (!header) throw new Error("FAILED: mesh fixture is not detected as a mesh");
checks += 1;
check(header.format === "binary_little_endian", `format is "${header.format}"`);
check(header.vertexCount === 8, `header declares ${header.vertexCount} vertices`);
check(header.faceCount === 12, `header declares ${header.faceCount} faces`);
check(header.hasVertexColors, "header reports vertex colors");
check(!header.hasNormals, "header reports no vertex normals");
for (const name of ["x", "y", "z", "red", "green", "blue"]) {
  check(header.properties.includes(name), `vertex property "${name}" present`);
}

// Splat and point-cloud fixtures must not be classified as meshes.
check(readMeshHeader(bufferOf(join(here, "synthetic-gaussians.ply"))) === null, "gaussian fixture is not a mesh");
check(readMeshHeader(bufferOf(join(here, "synthetic-points.ply"))) === null, "points fixture is not a mesh");

// --- three.js PLYLoader ------------------------------------------------------
const geometry = new PLYLoader().parse(meshBuffer);
const position = geometry.getAttribute("position");
check(position !== undefined && position.count === 8, "PLYLoader produced 8 vertices");
const color = geometry.getAttribute("color");
check(color !== undefined && color.count === 8, "PLYLoader produced 8 vertex colors");
check(geometry.index !== null && geometry.index.count === 36, "PLYLoader produced 36 indices (12 triangles)");
geometry.computeBoundingSphere();
const radius = geometry.boundingSphere?.radius ?? NaN;
check(Math.abs(radius - Math.sqrt(3)) < 1e-4, `bounding sphere radius is sqrt(3) (got ${radius})`);
geometry.dispose();

// --- Why the header check exists: parsePly alone sees a point cloud ---------
const cloud = await parsePly(meshBuffer);
check(cloud.mode === "points", `parsePly alone reports the mesh as mode "${cloud.mode}"`);
check(cloud.count === 8, `parsePly alone reads ${cloud.count} vertices`);

console.log(`PASS ${checks} checks`);
console.log(
  `  mesh fixture: ${header.vertexCount} vertices, ${header.faceCount} faces, colors=${header.hasVertexColors}, normals=${header.hasNormals}`,
);
