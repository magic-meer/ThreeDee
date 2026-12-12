import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import type { SplatCloud } from "../lib/ply";

const BACKGROUNDS = { dark: "#111318", light: "#eef1f5" } as const;
type BackgroundName = keyof typeof BACKGROUNDS;
// Camera direction used for the initial framing and the one-time depth sort.
const VIEW_DIRECTION = new THREE.Vector3(0.55, 0.35, 0.75).normalize();

const VERTEX_SHADER = /* glsl */ `
  attribute vec3 aColor;
  attribute float aOpacity;
  attribute vec3 aScale;
  attribute vec4 aRotation;

  uniform float uViewportWidth;
  uniform float uViewportHeight;
  uniform float uSigma;

  varying vec3 vColor;
  varying float vOpacity;
  varying vec3 vEllipse;

  vec3 rotateByQuat(vec4 q, vec3 v) {
    vec3 u = q.xyz;
    float w = q.w;
    return 2.0 * dot(u, v) * u + (w * w - dot(u, u)) * v + 2.0 * w * cross(u, v);
  }

  void main() {
    vec4 viewPosition = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * viewPosition;

    vColor = aColor;
    vOpacity = aOpacity;
    vEllipse = vec3(1.0, 0.0, 1.0);

    float depth = -viewPosition.z;
    if (depth <= 0.001) {
      gl_PointSize = 0.0;
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }

    mat3 view = mat3(modelViewMatrix[0].xyz, modelViewMatrix[1].xyz, modelViewMatrix[2].xyz);
    vec3 axis0 = view * (rotateByQuat(aRotation, vec3(1.0, 0.0, 0.0)) * aScale.x);
    vec3 axis1 = view * (rotateByQuat(aRotation, vec3(0.0, 1.0, 0.0)) * aScale.y);
    vec3 axis2 = view * (rotateByQuat(aRotation, vec3(0.0, 0.0, 1.0)) * aScale.z);

    float focalX = projectionMatrix[0][0] * 0.5 * uViewportWidth;
    float focalY = projectionMatrix[1][1] * 0.5 * uViewportHeight;

    // Jacobian of the perspective projection applied to each scaled axis.
    vec2 j0 = vec2(focalX * axis0.x, focalY * axis0.y) / depth;
    vec2 j1 = vec2(focalX * axis1.x, focalY * axis1.y) / depth;
    vec2 j2 = vec2(focalX * axis2.x, focalY * axis2.y) / depth;

    float cxx = j0.x * j0.x + j1.x * j1.x + j2.x * j2.x;
    float cxy = j0.x * j0.y + j1.x * j1.y + j2.x * j2.y;
    float cyy = j0.y * j0.y + j1.y * j1.y + j2.y * j2.y;

    // 2x2 covariance -> major/minor axes of the screen-space ellipse.
    float mid = 0.5 * (cxx + cyy);
    float diff = 0.5 * (cxx - cyy);
    float rad = sqrt(diff * diff + cxy * cxy);
    float major = sqrt(max(mid + rad, 1e-8));
    float minor = sqrt(max(mid - rad, 0.0));
    float angle = 0.5 * atan(2.0 * cxy, cxx - cyy);

    gl_PointSize = clamp(2.0 * uSigma * major, 1.0, 256.0);
    vEllipse = vec3(cos(angle), sin(angle), clamp(minor / max(major, 1e-8), 0.05, 1.0));
  }
`;

const FRAGMENT_SHADER = /* glsl */ `
  varying vec3 vColor;
  varying float vOpacity;
  varying vec3 vEllipse;

  void main() {
    vec2 uv = gl_PointCoord * 2.0 - 1.0;
    float c = vEllipse.x;
    float s = vEllipse.y;
    float ratio = max(vEllipse.z, 0.05);
    vec2 p = vec2(c * uv.x + s * uv.y, -s * uv.x + c * uv.y);
    float r2 = p.x * p.x + (p.y * p.y) / (ratio * ratio);
    if (r2 > 1.0) discard;
    float alpha = vOpacity * exp(-4.5 * r2);
    if (alpha < 0.004) discard;
    gl_FragColor = vec4(vColor, alpha);
  }
`;

export default function SplatViewer({ cloud }: { cloud: SplatCloud }) {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const materialRef = useRef<THREE.ShaderMaterial | null>(null);
  const pointsRef = useRef<THREE.Points | null>(null);
  const frameRef = useRef<() => void>(() => {});
  const [background, setBackground] = useState<BackgroundName>("dark");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(BACKGROUNDS.dark);
    const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000);
    camera.position.set(2, 1.5, 2);

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true });
    } catch (err) {
      setError(
        `WebGL is not available in this browser, so the scene cannot be drawn: ${
          err instanceof Error ? err.message : String(err)
        }`,
      );
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.domElement.style.display = "block";
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    mount.appendChild(renderer.domElement);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;

    sceneRef.current = scene;
    cameraRef.current = camera;
    controlsRef.current = controls;
    rendererRef.current = renderer;

    const resize = () => {
      const width = mount.clientWidth;
      const height = mount.clientHeight;
      if (!width || !height) return;
      renderer.setSize(width, height);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      const material = materialRef.current;
      if (material) {
        material.uniforms.uViewportWidth.value = renderer.domElement.width;
        material.uniforms.uViewportHeight.value = renderer.domElement.height;
      }
    };
    const observer = new ResizeObserver(resize);
    observer.observe(mount);
    resize();

    renderer.setAnimationLoop(() => {
      controls.update();
      try {
        renderer.render(scene, camera);
      } catch (err) {
        renderer.setAnimationLoop(null);
        setError(
          `Rendering failed: ${err instanceof Error ? err.message : String(err)}`,
        );
      }
    });

    return () => {
      renderer.setAnimationLoop(null);
      observer.disconnect();
      controls.dispose();
      if (pointsRef.current) {
        scene.remove(pointsRef.current);
        pointsRef.current.geometry.dispose();
        (pointsRef.current.material as THREE.Material).dispose();
        pointsRef.current = null;
      }
      materialRef.current = null;
      renderer.dispose();
      if (renderer.domElement.parentElement === mount) mount.removeChild(renderer.domElement);
      sceneRef.current = null;
      cameraRef.current = null;
      controlsRef.current = null;
      rendererRef.current = null;
    };
  }, []);

  useEffect(() => {
    const scene = sceneRef.current;
    if (scene) scene.background = new THREE.Color(BACKGROUNDS[background]);
  }, [background]);

  useEffect(() => {
    const scene = sceneRef.current;
    const renderer = rendererRef.current;
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!scene || !renderer || !camera || !controls) return;

    if (pointsRef.current) {
      scene.remove(pointsRef.current);
      pointsRef.current.geometry.dispose();
      (pointsRef.current.material as THREE.Material).dispose();
      pointsRef.current = null;
      materialRef.current = null;
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(cloud.positions, 3));
    geometry.setAttribute("aColor", new THREE.BufferAttribute(cloud.colors, 3));
    geometry.setAttribute("aOpacity", new THREE.BufferAttribute(cloud.opacities, 1));
    geometry.setAttribute("aScale", new THREE.BufferAttribute(cloud.scales, 3));
    geometry.setAttribute("aRotation", new THREE.BufferAttribute(cloud.rotations, 4));
    geometry.boundingSphere = new THREE.Sphere(
      new THREE.Vector3(cloud.center[0], cloud.center[1], cloud.center[2]),
      cloud.radius,
    );
    // Draw far-to-near for the initial camera so alpha blending looks right;
    // an index keeps the order without copying the attribute arrays.
    const order = new Uint32Array(cloud.count);
    const keys = new Float32Array(cloud.count);
    for (let i = 0; i < cloud.count; i += 1) {
      order[i] = i;
      keys[i] =
        cloud.positions[i * 3] * VIEW_DIRECTION.x +
        cloud.positions[i * 3 + 1] * VIEW_DIRECTION.y +
        cloud.positions[i * 3 + 2] * VIEW_DIRECTION.z;
    }
    order.sort((a, b) => keys[a] - keys[b]);
    geometry.setIndex(new THREE.BufferAttribute(order, 1));

    const material = new THREE.ShaderMaterial({
      vertexShader: VERTEX_SHADER,
      fragmentShader: FRAGMENT_SHADER,
      uniforms: {
        uViewportWidth: { value: renderer.domElement.width },
        uViewportHeight: { value: renderer.domElement.height },
        uSigma: { value: 3.0 },
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.NormalBlending,
    });

    const points = new THREE.Points(geometry, material);
    scene.add(points);
    pointsRef.current = points;
    materialRef.current = material;

    const frame = () => {
      const radius = Math.max(cloud.radius, 1e-3);
      const target = new THREE.Vector3(cloud.center[0], cloud.center[1], cloud.center[2]);
      const distance = (radius / Math.sin((camera.fov * Math.PI) / 360)) * 1.05;
      controls.target.copy(target);
      camera.position.copy(target).addScaledVector(VIEW_DIRECTION, distance);
      camera.near = Math.max(radius / 1000, 1e-5);
      camera.far = radius * 1000;
      camera.updateProjectionMatrix();
      controls.update();
    };
    frameRef.current = frame;
    frame();
  }, [cloud]);

  return (
    <div
      ref={mountRef}
      className="relative h-[65vh] min-h-[320px] w-full overflow-hidden rounded border border-gray-300 bg-gray-900"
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
            onClick={() => frameRef.current()}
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
