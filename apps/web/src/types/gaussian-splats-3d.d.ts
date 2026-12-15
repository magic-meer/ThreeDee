// @mkkellogg/gaussian-splats-3d ships no type declarations; this covers only the API we use.
declare module "@mkkellogg/gaussian-splats-3d" {
  export const SceneFormat: {
    Splat: number;
    Ksplat: number;
    Ply: number;
    Spz: number;
  };

  export const LogLevel: {
    None: number;
    Error: number;
    Warning: number;
    Info: number;
    Debug: number;
  };

  export interface ViewerOptions {
    rootElement?: HTMLElement;
    cameraUp?: [number, number, number];
    initialCameraPosition?: [number, number, number];
    initialCameraLookAt?: [number, number, number];
    selfDrivenMode?: boolean;
    useBuiltInControls?: boolean;
    sharedMemoryForWorkers?: boolean;
    gpuAcceleratedSort?: boolean;
    ignoreDevicePixelRatio?: boolean;
    antialiased?: boolean;
    focalAdjustment?: number;
    kernel2DSize?: number;
    maxScreenSpaceSplatSize?: number;
    sphericalHarmonicsDegree?: number;
    logLevel?: number;
  }

  export interface SplatSceneOptions {
    format?: number;
    showLoadingUI?: boolean;
    progressiveLoad?: boolean;
    splatAlphaRemovalThreshold?: number;
    onProgress?: (
      percentComplete: number,
      percentCompleteLabel: string,
      loaderStatus: number,
    ) => void;
  }

  export interface ViewerCamera {
    position: { set(x: number, y: number, z: number): void };
    near: number;
    far: number;
    updateProjectionMatrix(): void;
  }

  export interface ViewerControls {
    target: { set(x: number, y: number, z: number): void };
    update(): void;
  }

  export class Viewer {
    constructor(options?: ViewerOptions);
    addSplatScene(path: string, options?: SplatSceneOptions): Promise<void>;
    start(): void;
    stop(): void;
    dispose(): Promise<void>;
    readonly camera: ViewerCamera;
    readonly controls: ViewerControls | null;
    readonly rootElement: HTMLElement;
  }
}
