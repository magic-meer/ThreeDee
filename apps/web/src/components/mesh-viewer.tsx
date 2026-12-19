import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { PLYLoader } from "three/examples/jsm/loaders/PLYLoader.js";
import type { PlyFormat } from "../lib/ply";

const BACKGROUNDS = { dark: "#111318", light: "#eef1f5" } as const;
type BackgroundName = keyof typeof BACKGROUNDS;

// Camera direction used to frame the initial view (same as the splat viewer).
const VIEW_DIRECTION = (() => {
  const [x, y, z] = [0.55, 0.35, 0.75];
  const length = Math.hypot(x, y, z);
  return [x / length, y / length, z / length] as const;
})();

const CAMERA_FOV = 50;

// PLY headers are a few hundred bytes; this bound keeps detection cheap on huge files.
const MAX_HEADER_BYTES = 64 * 1024;

export interface MeshHeaderInfo {
  format: PlyFormat;
  vertexCount: number;
  faceCount: number;
  /** Vertex property names, in header order. */
  properties: string[];
  hasVertexColors: boolean;
  hasNormals: boolean;
}

/**
 * Light header check that tells a triangle-mesh PLY (e.g. nerfacto's
 * `tsdf_mesh.ply`) from a splat/point cloud. `parsePly` reads only vertices, so
 * a mesh would otherwise look like a plain point cloud. Returns null when the
 * file is not a mesh (no face indices, or no x/y/z vertices).
 */
export function readMeshHeader(buffer: ArrayBuffer): MeshHeaderInfo | null {
  const window = new Uint8Array(buffer, 0, Math.min(buffer.byteLength, MAX_HEADER_BYTES));
  const lines = new TextDecoder().decode(window).split(/\r?\n/);

  let format: PlyFormat | null = null;
  let vertexCount = 0;
  let faceCount = 0;
  let element = "";
  let faceHasIndices = false;
  const vertexProperties: string[] = [];

  for (const raw of lines) {
    const line = raw.trim();
    if (!line) continue;
    if (line === "end_header") break;
    const parts = line.split(/\s+/);
    if (parts[0] === "format") {
      if (parts[1] === "ascii") format = "ascii";
      else if (parts[1] === "binary_little_endian") format = "binary_little_endian";
      else if (parts[1] === "binary_big_endian") format = "binary_big_endian";
    } else if (parts[0] === "element") {
      element = parts[1] ?? "";
      const count = Number(parts[2]);
      if (element === "vertex") vertexCount = count;
      if (element === "face") faceCount = count;
    } else if (parts[0] === "property" && element === "vertex" && parts[1] !== "list") {
      if (parts[2]) vertexProperties.push(parts[2]);
    } else if (parts[0] === "property" && element === "face" && parts[1] === "list") {
      const name = parts[4] ?? "";
      if (name === "vertex_indices" || name === "vertex_index") faceHasIndices = true;
    }
  }

  const has = (name: string) => vertexProperties.includes(name);
  if (!format || vertexCount <= 0 || faceCount <= 0 || !faceHasIndices) return null;
  if (!has("x") || !has("y") || !has("z")) return null;
  return {
    format,
    vertexCount,
    faceCount,
    properties: vertexProperties,
    hasVertexColors: has("red") && has("green") && has("blue"),
    hasNormals: has("nx") && has("ny") && has("nz"),
  };
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export default function MeshViewer({ buffer }: { buffer: ArrayBuffer }) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const resetRef = useRef<() => void>(() => {});
  const [background, setBackground] = useState<BackgroundName>("dark");
  const [error, setError] = useState<string | null>(null);

  // The scene outlives background toggles; keep the latest choice for rebuilds.
  const backgroundRef = useRef<BackgroundName>(background);
  useEffect(() => {
    backgroundRef.current = background;
    if (sceneRef.current) sceneRef.current.background = new THREE.Color(BACKGROUNDS[background]);
  }, [background]);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    setError(null);
    resetRef.current = () => {};
    sceneRef.current = null;

    let geometry: THREE.BufferGeometry | null = null;
    let material: THREE.MeshStandardMaterial | null = null;
    let renderer: THREE.WebGLRenderer | null = null;
    let controls: OrbitControls | null = null;
    let observer: ResizeObserver | null = null;

    try {
      geometry = new PLYLoader().parse(buffer);
      // PLYLoader keeps nx/ny/nz when the file has them; otherwise shade smoothly.
      if (!geometry.hasAttribute("normal")) geometry.computeVertexNormals();
      geometry.computeBoundingSphere();

      const sphere = geometry.boundingSphere;
      const center = new THREE.Vector3();
      if (sphere) center.copy(sphere.center);
      const radius = Math.max(sphere ? sphere.radius : 1, 1e-3);

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(BACKGROUNDS[backgroundRef.current]);
      sceneRef.current = scene;

      const hemisphere = new THREE.HemisphereLight(0xffffff, 0x333333, 1.5);
      hemisphere.position.set(0, 1, 0);
      const directional = new THREE.DirectionalLight(0xffffff, 2.5);
      directional.position.set(1, 2, 1);
      scene.add(hemisphere, directional);

      material = new THREE.MeshStandardMaterial({
        // Poisson meshes have no vertex colors; keep the neutral material color.
        vertexColors: geometry.hasAttribute("color"),
        side: THREE.DoubleSide,
        roughness: 0.9,
        metalness: 0,
      });
      scene.add(new THREE.Mesh(geometry, material));

      const camera = new THREE.PerspectiveCamera(
        CAMERA_FOV,
        Math.max(mount.clientWidth, 1) / Math.max(mount.clientHeight, 1),
        Math.max(radius / 1000, 1e-5),
        radius * 1000,
      );
      const distance = (radius / Math.sin((CAMERA_FOV * Math.PI) / 360)) * 1.05;
      const [dx, dy, dz] = VIEW_DIRECTION;
      const home = new THREE.Vector3(
        center.x + dx * distance,
        center.y + dy * distance,
        center.z + dz * distance,
      );
      camera.position.copy(home);
      camera.updateProjectionMatrix();

      renderer = new THREE.WebGLRenderer({ antialias: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.setSize(Math.max(mount.clientWidth, 1), Math.max(mount.clientHeight, 1));
      mount.appendChild(renderer.domElement);

      controls = new OrbitControls(camera, renderer.domElement);
      controls.target.copy(center);
      controls.enableDamping = true;
      controls.dampingFactor = 0.08;
      controls.update();

      resetRef.current = () => {
        camera.position.copy(home);
        controls?.target.copy(center);
        controls?.update();
      };

      const activeRenderer = renderer;
      const activeControls = controls;
      activeRenderer.setAnimationLoop(() => {
        activeControls.update();
        activeRenderer.render(scene, camera);
      });

      observer = new ResizeObserver(() => {
        const width = mount.clientWidth;
        const height = mount.clientHeight;
        if (width === 0 || height === 0) return;
        activeRenderer.setSize(width, height);
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
      });
      observer.observe(mount);
    } catch (err) {
      setError(`Could not build the mesh view: ${errorText(err)}`);
    }

    return () => {
      observer?.disconnect();
      controls?.dispose();
      renderer?.setAnimationLoop(null);
      renderer?.dispose();
      renderer?.domElement.remove();
      geometry?.dispose();
      material?.dispose();
      sceneRef.current = null;
      resetRef.current = () => {};
    };
  }, [buffer]);

  return (
    <div
      ref={mountRef}
      className="relative h-[65vh] min-h-[320px] w-full overflow-hidden rounded border border-gray-300"
      style={{ backgroundColor: BACKGROUNDS[background] }}
    >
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
