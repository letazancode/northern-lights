import type { Object3D, PerspectiveCamera, Scene, Vector3, WebGLRenderer } from 'three';

export type SurfaceType = 'black-sand' | 'wet-sand' | 'gravel' | 'rock' | 'snow' | 'ice' | 'water';

/** Ground queries. Units are metres, +Y is up and the lagoon surface is y = 0. */
export interface TerrainSampler {
  /** Height of solid ground, including the lagoon bed. */
  getHeight(x: number, z: number): number;
  /** Unit ground normal. Writes into `target` when given, to avoid per-frame garbage. */
  getNormal(x: number, z: number, target?: Vector3): Vector3;
  getSurfaceType(x: number, z: number): SurfaceType;
  /** Depth of water above the ground, 0 on dry land. Slows wading and drives footsteps. */
  getWaterDepth(x: number, z: number): number;
  /**
   * False outside the basin, in deep water or inside an obstacle.
   * The player motor applies its own slope limit on top of this.
   */
  isWalkable(x: number, z: number): boolean;
}

export type LookMode = 'free' | 'locked' | 'drag' | 'touch';

/** Read-only view of the player given to the world each frame. */
export interface PlayerState {
  /** Eye position, including head bob. */
  readonly eye: Vector3;
  /** Point of ground contact. */
  readonly feet: Vector3;
  readonly velocity: Vector3;
  readonly yaw: number;
  readonly pitch: number;
  readonly speed: number;
  readonly surface: SurfaceType;
  readonly waterDepth: number;
  readonly exploring: boolean;
}

export interface Footstep {
  readonly foot: 'left' | 'right';
  readonly surface: SurfaceType;
  readonly waterDepth: number;
  readonly speed: number;
  readonly position: Vector3;
}

/** Yaw 0 looks along -Z and grows to the left. Pitch grows upward. Both are radians. */
export interface VantagePoint {
  readonly name: string;
  readonly x: number;
  readonly z: number;
  readonly yaw: number;
  readonly pitch: number;
}

export type AuroraStage = 'quiet' | 'arc' | 'curtains' | 'rays' | 'corona' | 'fading';

export interface AuroraPhase {
  readonly stage: AuroraStage;
  /** 0 to 1 through the current stage. */
  readonly progress: number;
  /** 0 to 1 overall brightness, for matching scene light, reflection and sound. */
  readonly intensity: number;
}

export interface IcelandWorld {
  /** Added to the engine scene by the app. */
  readonly root: Object3D;
  /**
   * `elapsed` is simulation time in seconds. Derive slow motion from it, not from summed `dt`,
   * so that a time seek (`dt` = 0) gives the same picture every time.
   */
  update(dt: number, elapsed: number, player: PlayerState): void;
  /** Draws what the main view needs first, such as the lagoon mirror. Runs once in every draw. */
  onBeforeRender?(renderer: WebGLRenderer, scene: Scene, camera: PerspectiveCamera): void;
  getTerrainSampler(): TerrainSampler;
  /** The first entry is the starting point. */
  getVantagePoints(): readonly [VantagePoint, ...VantagePoint[]];
  getAuroraPhase(): AuroraPhase;
  onFootstep?(step: Footstep): void;
  /** True inside the entry gesture, so audio may start. False on pause. */
  setActive?(active: boolean): void;
  setMuted?(muted: boolean): void;
  /** False hides the aurora and its light, so that a test can judge the land alone. */
  setAuroraEnabled?(enabled: boolean): void;
  isAuroraEnabled?(): boolean;
  dispose(): void;
}
