// three ships no type declarations of its own and @types/three is not installed.
// This covers only the API the mesh viewer and the custom splat viewer use
// (same approach as gaussian-splats-3d.d.ts).
declare module "three" {
  export class Vector3 {
    constructor(x?: number, y?: number, z?: number);
    x: number;
    y: number;
    z: number;
    set(x: number, y: number, z: number): this;
    copy(vector: Vector3): this;
    add(vector: Vector3): this;
    addScaledVector(vector: Vector3, scalar: number): this;
    multiplyScalar(scalar: number): this;
    normalize(): this;
    length(): number;
    clone(): Vector3;
  }

  export class Sphere {
    constructor(center?: Vector3, radius?: number);
    readonly center: Vector3;
    radius: number;
  }

  export class Color {
    constructor(color?: number | string);
  }

  export class BufferAttribute {
    constructor(array: Float32Array | Uint32Array, itemSize: number);
    readonly count: number;
    readonly itemSize: number;
  }

  export class BufferGeometry {
    index: BufferAttribute | null;
    boundingSphere: { center: Vector3; radius: number } | null;
    setAttribute(name: string, attribute: BufferAttribute): this;
    setIndex(index: BufferAttribute | null): this;
    getAttribute(name: string): BufferAttribute | undefined;
    hasAttribute(name: string): boolean;
    computeBoundingSphere(): void;
    computeVertexNormals(): void;
    dispose(): void;
  }

  export interface MeshStandardMaterialParameters {
    vertexColors?: boolean;
    side?: number;
    roughness?: number;
    metalness?: number;
  }

  export class MeshStandardMaterial {
    constructor(parameters?: MeshStandardMaterialParameters);
    dispose(): void;
  }

  export class Mesh {
    constructor(geometry?: BufferGeometry, material?: MeshStandardMaterial);
  }

  export class Scene {
    background: Color | null;
    add(...objects: unknown[]): this;
    remove(...objects: unknown[]): this;
  }

  export interface ShaderMaterialParameters {
    vertexShader?: string;
    fragmentShader?: string;
    uniforms?: Record<string, { value: number }>;
    transparent?: boolean;
    depthWrite?: boolean;
    depthTest?: boolean;
    blending?: number;
  }

  export class ShaderMaterial {
    constructor(parameters?: ShaderMaterialParameters);
    readonly uniforms: Record<string, { value: number }>;
    dispose(): void;
  }

  export class Points {
    constructor(geometry?: BufferGeometry, material?: ShaderMaterial);
    readonly geometry: BufferGeometry;
    readonly material: ShaderMaterial;
  }

  export class PerspectiveCamera {
    constructor(fov?: number, aspect?: number, near?: number, far?: number);
    aspect: number;
    fov: number;
    near: number;
    far: number;
    readonly position: Vector3;
    updateProjectionMatrix(): void;
  }

  export class HemisphereLight {
    constructor(skyColor?: number | string, groundColor?: number | string, intensity?: number);
    readonly position: Vector3;
  }

  export class DirectionalLight {
    constructor(color?: number | string, intensity?: number);
    readonly position: Vector3;
  }

  export const DoubleSide: number;
  export const NormalBlending: number;

  export class WebGLRenderer {
    constructor(parameters?: { antialias?: boolean });
    readonly domElement: HTMLCanvasElement;
    setPixelRatio(value: number): void;
    setSize(width: number, height: number, updateStyle?: boolean): void;
    setAnimationLoop(callback: (() => void) | null): void;
    render(scene: Scene, camera: PerspectiveCamera): void;
    dispose(): void;
  }
}

declare module "three/examples/jsm/loaders/PLYLoader.js" {
  export class PLYLoader {
    parse(data: ArrayBuffer | string): import("three").BufferGeometry;
  }
}

declare module "three/examples/jsm/controls/OrbitControls.js" {
  export class OrbitControls {
    constructor(object: import("three").PerspectiveCamera, domElement?: HTMLElement);
    readonly target: import("three").Vector3;
    enableDamping: boolean;
    dampingFactor: number;
    update(): void;
    dispose(): void;
  }
}
