/**
 * PLY parser for Gaussian-splat exports (`ns-export gaussian-splat`) and plain
 * point clouds.
 *
 * The header is parsed first and every vertex property is resolved by name, so
 * the order of properties in the file never matters. The body is read in
 * chunks so multi-million-point files keep the tab responsive, and progress is
 * reported through `onProgress`.
 */

export type PlyFormat = "ascii" | "binary_little_endian" | "binary_big_endian";
export type CloudMode = "gaussian" | "points";

export interface SplatCloud {
  mode: CloudMode;
  format: PlyFormat;
  /** Number of points actually parsed (capped at `maxPoints`). */
  count: number;
  /** Number of vertices declared by the PLY header. */
  totalCount: number;
  truncated: boolean;
  properties: string[];
  comments: string[];
  /** xyz, 3 floats per point. */
  positions: Float32Array;
  /** rgb in 0..1, 3 floats per point. */
  colors: Float32Array;
  /** 0..1 per point. */
  opacities: Float32Array;
  /** World-space Gaussian scales (already exponentiated), 3 per point. */
  scales: Float32Array;
  /** Quaternion (x, y, z, w), 4 per point. */
  rotations: Float32Array;
  center: [number, number, number];
  radius: number;
}

export interface ParsePlyOptions {
  /** Point cap; extra vertices are dropped and `truncated` is set. Default 2M. */
  maxPoints?: number;
  onProgress?: (fraction: number, message: string) => void;
  isCancelled?: () => boolean;
}

export const DEFAULT_MAX_POINTS = 2_000_000;

/** Spherical-harmonics DC constant used by 3D Gaussian Splatting. */
export const SH_C0 = 0.28209479177387814;

export class PlyParseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "PlyParseError";
  }
}

const FORMATS: Record<string, PlyFormat> = {
  ascii: "ascii",
  binary_little_endian: "binary_little_endian",
  binary_big_endian: "binary_big_endian",
};

const TYPE_CODES: Record<string, number> = {
  char: 0,
  int8: 0,
  uchar: 1,
  uint8: 1,
  short: 2,
  int16: 2,
  ushort: 3,
  uint16: 3,
  int: 4,
  int32: 4,
  uint: 5,
  uint32: 5,
  float: 6,
  float32: 6,
  double: 7,
  float64: 7,
};

const TYPE_SIZES = [1, 1, 2, 2, 4, 4, 4, 8];
const CHUNK_BINARY = 50_000;
const CHUNK_ASCII = 10_000;

interface PlyProperty {
  name: string;
  typeCode: number | null;
  countCode: number | null;
  itemCode: number | null;
}

interface PlyElement {
  name: string;
  count: number;
  properties: PlyProperty[];
}

interface PlyHeader {
  format: PlyFormat;
  comments: string[];
  elements: PlyElement[];
  bodyOffset: number;
}

function readScalar(data: DataView, code: number, offset: number, littleEndian: boolean): number {
  switch (code) {
    case 0:
      return data.getInt8(offset);
    case 1:
      return data.getUint8(offset);
    case 2:
      return data.getInt16(offset, littleEndian);
    case 3:
      return data.getUint16(offset, littleEndian);
    case 4:
      return data.getInt32(offset, littleEndian);
    case 5:
      return data.getUint32(offset, littleEndian);
    case 6:
      return data.getFloat32(offset, littleEndian);
    default:
      return data.getFloat64(offset, littleEndian);
  }
}

function clamp01(value: number): number {
  return value < 0 ? 0 : value > 1 ? 1 : value;
}

function normalizeChannel(value: number, code: number): number {
  // 8-bit channels are the PLY norm; floats are usually 0..1 but some writers use 0..255.
  if (code === 6 || code === 7) return clamp01(value > 1 ? value / 255 : value);
  return clamp01(value / 255);
}

function sigmoid(value: number): number {
  return 1 / (1 + Math.exp(-value));
}

function yieldToUi(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function findEndHeader(bytes: Uint8Array): number {
  // Line-based: a comment that mentions end_header must not end the header.
  const decoder = new TextDecoder();
  let lineStart = 0;
  for (let i = 0; i <= bytes.length; i += 1) {
    if (i < bytes.length && bytes[i] !== 10) continue;
    let lineEnd = i;
    if (lineEnd > lineStart && bytes[lineEnd - 1] === 13) lineEnd -= 1;
    const line = decoder.decode(bytes.subarray(lineStart, lineEnd)).trim();
    if (line === "end_header") {
      if (i >= bytes.length) {
        throw new PlyParseError("Corrupt PLY header: end_header is not followed by a newline.");
      }
      return i + 1;
    }
    lineStart = i + 1;
  }
  throw new PlyParseError("Corrupt PLY header: no end_header line found.");
}

function parseHeader(bytes: Uint8Array): PlyHeader {
  const bodyOffset = findEndHeader(bytes);
  const text = new TextDecoder().decode(bytes.subarray(0, bodyOffset));
  const comments: string[] = [];
  const elements: PlyElement[] = [];
  let format: PlyFormat | null = null;
  let sawMagic = false;
  let current: PlyElement | null = null;

  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    const parts = line.split(/\s+/);
    switch (parts[0]) {
      case "ply":
        sawMagic = true;
        break;
      case "format": {
        const value = FORMATS[parts[1] ?? ""];
        if (!value) throw new PlyParseError(`Unsupported PLY format "${parts[1] ?? ""}".`);
        format = value;
        break;
      }
      case "comment":
      case "obj_info":
        comments.push(line.slice(parts[0].length).trim());
        break;
      case "element": {
        const count = Number(parts[2]);
        if (!Number.isSafeInteger(count) || count < 0) {
          throw new PlyParseError(
            `Corrupt PLY header: bad element count "${parts[2] ?? ""}" for "${parts[1] ?? ""}".`,
          );
        }
        current = { name: parts[1] ?? "", count, properties: [] };
        elements.push(current);
        break;
      }
      case "property": {
        if (!current) throw new PlyParseError("Corrupt PLY header: property declared before any element.");
        if (parts[1] === "list") {
          const countCode = TYPE_CODES[parts[2] ?? ""];
          const itemCode = TYPE_CODES[parts[3] ?? ""];
          if (countCode === undefined || itemCode === undefined) {
            throw new PlyParseError(
              `Corrupt PLY header: unknown list property type "${parts[2] ?? ""} ${parts[3] ?? ""}".`,
            );
          }
          current.properties.push({ name: parts[4] ?? "", typeCode: null, countCode, itemCode });
        } else {
          const typeCode = TYPE_CODES[parts[1] ?? ""];
          if (typeCode === undefined) {
            throw new PlyParseError(`Corrupt PLY header: unknown property type "${parts[1] ?? ""}".`);
          }
          current.properties.push({ name: parts[2] ?? "", typeCode, countCode: null, itemCode: null });
        }
        break;
      }
      default:
        // Unknown header keywords are ignored, as the PLY spec allows.
        break;
    }
  }

  if (!sawMagic) throw new PlyParseError('Not a PLY file: missing the "ply" magic line.');
  if (!format) throw new PlyParseError("Corrupt PLY header: no format line.");
  return { format, comments, elements, bodyOffset };
}

const HEIGHT_STOPS: Array<[number, number, number]> = [
  [0.16, 0.28, 0.85],
  [0.1, 0.8, 0.58],
  [0.95, 0.76, 0.22],
];

function heightColor(t: number): [number, number, number] {
  const scaled = clamp01(t) * (HEIGHT_STOPS.length - 1);
  const index = Math.min(Math.floor(scaled), HEIGHT_STOPS.length - 2);
  const local = scaled - index;
  const a = HEIGHT_STOPS[index];
  const b = HEIGHT_STOPS[index + 1];
  return [a[0] + (b[0] - a[0]) * local, a[1] + (b[1] - a[1]) * local, a[2] + (b[2] - a[2]) * local];
}

export async function parsePly(buffer: ArrayBuffer, options: ParsePlyOptions = {}): Promise<SplatCloud> {
  const { maxPoints = DEFAULT_MAX_POINTS, onProgress, isCancelled } = options;
  if (typeof maxPoints !== "number" || Number.isNaN(maxPoints) || maxPoints <= 0) {
    throw new PlyParseError(`maxPoints must be a positive number, got ${String(maxPoints)}.`);
  }
  if (buffer.byteLength === 0) throw new PlyParseError("The file is empty.");
  const bytes = new Uint8Array(buffer);
  const header = parseHeader(bytes);

  const vertexElement = header.elements.find((element) => element.name === "vertex");
  if (!vertexElement) throw new PlyParseError("PLY header declares no vertex element; nothing to render.");
  if (vertexElement.count === 0) throw new PlyParseError("PLY contains no vertices.");
  if (vertexElement.properties.some((property) => property.typeCode === null)) {
    throw new PlyParseError("Unsupported PLY: the vertex element contains list properties.");
  }

  const properties = vertexElement.properties;
  const propertyCount = properties.length;
  const codes = properties.map((property) => property.typeCode as number);
  const offsets: number[] = [];
  let stride = 0;
  for (const code of codes) {
    offsets.push(stride);
    stride += TYPE_SIZES[code];
  }

  const indexOf = (...names: string[]): number => {
    for (const name of names) {
      const index = properties.findIndex((property) => property.name === name);
      if (index !== -1) return index;
    }
    return -1;
  };

  const xIndex = indexOf("x");
  const yIndex = indexOf("y");
  const zIndex = indexOf("z");
  if (xIndex < 0 || yIndex < 0 || zIndex < 0) {
    throw new PlyParseError("Unsupported PLY: the vertex element has no x/y/z properties.");
  }

  const fdcIndices = [indexOf("f_dc_0"), indexOf("f_dc_1"), indexOf("f_dc_2")];
  const scaleIndices = [indexOf("scale_0"), indexOf("scale_1"), indexOf("scale_2")];
  const rotIndices = [indexOf("rot_0"), indexOf("rot_1"), indexOf("rot_2"), indexOf("rot_3")];
  const opacityIndex = indexOf("opacity");
  const redIndex = indexOf("red", "diffuse_red");
  const greenIndex = indexOf("green", "diffuse_green");
  const blueIndex = indexOf("blue", "diffuse_blue");

  const hasRgb = redIndex >= 0 && greenIndex >= 0 && blueIndex >= 0;
  const hasRotation = rotIndices.every((index) => index >= 0);
  // A Gaussian splat needs SH color and scale; opacity and rotation degrade to defaults.
  const isGaussian = fdcIndices.every((index) => index >= 0) && scaleIndices.every((index) => index >= 0);

  const take = Math.max(1, Math.min(vertexElement.count, Math.floor(maxPoints)));

  const positions = new Float32Array(take * 3);
  const colors = new Float32Array(take * 3);
  const opacities = new Float32Array(take);
  const scales = new Float32Array(take * 3);
  const rotations = new Float32Array(take * 4);
  const slot = new Float64Array(propertyCount);

  let readVertex: (index: number) => void;

  if (header.format === "ascii") {
    const text = new TextDecoder().decode(bytes.subarray(header.bodyOffset));
    let cursor = 0;
    const nextToken = (): string | null => {
      while (cursor < text.length && text.charCodeAt(cursor) <= 32) cursor += 1;
      if (cursor >= text.length) return null;
      const start = cursor;
      while (cursor < text.length && text.charCodeAt(cursor) > 32) cursor += 1;
      return text.slice(start, cursor);
    };
    let skip = 0;
    for (const element of header.elements) {
      if (element.name === "vertex") break;
      if (element.properties.some((property) => property.typeCode === null)) {
        throw new PlyParseError("Unsupported PLY layout: list property before the vertex element.");
      }
      skip += element.count * element.properties.length;
    }
    while (skip > 0) {
      if (nextToken() === null) throw new PlyParseError("Truncated PLY: the file ends before the vertex data.");
      skip -= 1;
    }
    readVertex = (index) => {
      for (let j = 0; j < propertyCount; j += 1) {
        const token = nextToken();
        if (token === null) {
          throw new PlyParseError(
            `Truncated PLY: ran out of data at vertex ${index.toLocaleString()} of ${take.toLocaleString()}.`,
          );
        }
        slot[j] = Number(token);
      }
    };
  } else {
    const data = new DataView(buffer);
    const littleEndian = header.format === "binary_little_endian";
    let vertexOffset = header.bodyOffset;
    for (const element of header.elements) {
      if (element.name === "vertex") break;
      let size = 0;
      for (const property of element.properties) {
        if (property.typeCode === null) {
          throw new PlyParseError("Unsupported PLY layout: list property before the vertex element.");
        }
        size += TYPE_SIZES[property.typeCode];
      }
      vertexOffset += size * element.count;
    }
    // Check the full declared vertex data, not only the capped slice: a short
    // file is corruption, and must not masquerade as a deliberate point cap.
    const fullNeeded = vertexOffset + vertexElement.count * stride;
    if (fullNeeded > buffer.byteLength) {
      throw new PlyParseError(
        `Truncated PLY: the header declares ${vertexElement.count.toLocaleString()} vertices needing ${fullNeeded.toLocaleString()} bytes but the file has ${buffer.byteLength.toLocaleString()}.`,
      );
    }
    readVertex = (index) => {
      const base = vertexOffset + index * stride;
      for (let j = 0; j < propertyCount; j += 1) {
        slot[j] = readScalar(data, codes[j], base + offsets[j], littleEndian);
      }
    };
  }

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;
  const chunk = header.format === "ascii" ? CHUNK_ASCII : CHUNK_BINARY;

  for (let start = 0; start < take; start += chunk) {
    const end = Math.min(start + chunk, take);
    for (let i = start; i < end; i += 1) {
      readVertex(i);
      const px = slot[xIndex];
      const py = slot[yIndex];
      const pz = slot[zIndex];
      positions[i * 3] = px;
      positions[i * 3 + 1] = py;
      positions[i * 3 + 2] = pz;
      if (px < minX) minX = px;
      if (py < minY) minY = py;
      if (pz < minZ) minZ = pz;
      if (px > maxX) maxX = px;
      if (py > maxY) maxY = py;
      if (pz > maxZ) maxZ = pz;

      if (isGaussian) {
        for (let c = 0; c < 3; c += 1) {
          colors[i * 3 + c] = clamp01(0.5 + SH_C0 * slot[fdcIndices[c]]);
        }
        opacities[i] = opacityIndex >= 0 ? sigmoid(slot[opacityIndex]) : 1;
        for (let c = 0; c < 3; c += 1) {
          scales[i * 3 + c] = Math.exp(slot[scaleIndices[c]]);
        }
        if (hasRotation) {
          const qw = slot[rotIndices[0]];
          const qx = slot[rotIndices[1]];
          const qy = slot[rotIndices[2]];
          const qz = slot[rotIndices[3]];
          const length = Math.hypot(qx, qy, qz, qw) || 1;
          rotations[i * 4] = qx / length;
          rotations[i * 4 + 1] = qy / length;
          rotations[i * 4 + 2] = qz / length;
          rotations[i * 4 + 3] = qw / length;
        } else {
          rotations[i * 4 + 3] = 1;
        }
      } else {
        opacities[i] = 1;
        if (hasRgb) {
          colors[i * 3] = normalizeChannel(slot[redIndex], codes[redIndex]);
          colors[i * 3 + 1] = normalizeChannel(slot[greenIndex], codes[greenIndex]);
          colors[i * 3 + 2] = normalizeChannel(slot[blueIndex], codes[blueIndex]);
        }
      }
    }
    onProgress?.(end / take, `Parsed ${end.toLocaleString()} of ${take.toLocaleString()} vertices`);
    if (isCancelled?.()) throw new PlyParseError("Parse cancelled.");
    if (end < take) await yieldToUi();
  }

  const center: [number, number, number] = [(minX + maxX) / 2, (minY + maxY) / 2, (minZ + maxZ) / 2];
  const radius = Math.max(Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) / 2, 1e-3);

  if (!isGaussian) {
    // Plain point clouds get a world-space point size derived from their extent.
    const pointSize = Math.max(radius * 0.004, 1e-5);
    scales.fill(pointSize);
    for (let i = 0; i < take; i += 1) rotations[i * 4 + 3] = 1;
    if (!hasRgb) {
      const extents = [maxX - minX, maxY - minY, maxZ - minZ];
      const axis = extents[0] >= extents[1] && extents[0] >= extents[2] ? 0 : extents[1] >= extents[2] ? 1 : 2;
      const axisMin = [minX, minY, minZ][axis];
      const span = Math.max(extents[axis], 1e-6);
      for (let i = 0; i < take; i += 1) {
        const [r, g, b] = heightColor((positions[i * 3 + axis] - axisMin) / span);
        colors[i * 3] = r;
        colors[i * 3 + 1] = g;
        colors[i * 3 + 2] = b;
      }
    }
  }

  onProgress?.(1, "Parsing complete");

  return {
    mode: isGaussian ? "gaussian" : "points",
    format: header.format,
    count: take,
    totalCount: vertexElement.count,
    truncated: take < vertexElement.count,
    properties: properties.map((property) => property.name),
    comments: header.comments,
    positions,
    colors,
    opacities,
    scales,
    rotations,
    center,
    radius,
  };
}
