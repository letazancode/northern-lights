import { isTimePace, type TimePace } from './config';
import type { AwakeningController, AwakeningFrameName, AwakeningOverlayState } from './engine/AwakeningIntro';
import type { Engine, EngineMetrics, GpuPassObjects } from './engine/Engine';
import type { ExploreState } from './engine/ExploreSession';
import type { PlayerController } from './engine/PlayerController';
import type { MoveIntent } from './engine/PlayerInput';
import type { QualityMode } from './engine/quality';
import type { IcelandWorldImpl } from './world/IcelandWorld';
import type { AuroraPhase, IcelandWorld, LookMode, SurfaceType, VantagePoint } from './world/types';

export interface DebugPose {
  /** Eye position in metres. */
  eye: [x: number, y: number, z: number];
  feet: [x: number, y: number, z: number];
  yaw: number;
  pitch: number;
  speed: number;
}

export interface DebugIntro extends AwakeningOverlayState {
  /** Seconds since the start of the opening. */
  time: number;
  duration: number;
  active: boolean;
  finished: boolean;
  /** The camera now, with the opening in it. Without the opening it is the pose of the player. */
  camera: { position: [x: number, y: number, z: number]; yaw: number; pitch: number; roll: number };
}

/** The opening, as `main.ts` runs it. */
export interface IntroControl {
  readonly controller: AwakeningController;
  /** Brings camera, eyelids and sound to the present state of the controller. */
  sync(): void;
}

/** The speed of the night, as `main.ts` runs it. */
export interface PaceControl {
  get(): TimePace;
  /** Returns the pace that is then in use. */
  set(pace: TimePace): TimePace;
}

/**
 * Test and capture hook. It draws nothing, and play is unchanged until a test calls it.
 * Angles are radians. Yaw 0 looks along -Z and grows to the left.
 */
export interface ElsewhereDebug {
  readonly scene: 'iceland';
  getState(): { state: ExploreState; lookMode: LookMode; manual: boolean; muted: boolean; time: number };
  getPose(): DebugPose;
  setPose(pose: Partial<Omit<VantagePoint, 'name'>>): DebugPose;
  listVantagePoints(): readonly VantagePoint[];
  teleport(name: string): DebugPose;
  /** Turns the head only. The walk, its speed and its head bob go on, which `setPose` would stop. */
  setLook(yaw: number, pitch: number): DebugPose;
  /**
   * Holds one moment of the opening: a time in seconds, or a named picture. Use it with `setManualTime(true)`, or
   * the live clock plays on from there. `setPose`, `teleport` and `setLook` end the opening.
   */
  seekIntro(target: number | AwakeningFrameName): DebugIntro;
  /** Null in a game without the opening. */
  getIntroState(): DebugIntro | null;
  /** Enters without asking for pointer lock. */
  enter(): void;
  pause(): void;
  /** `speed` is an exact pace in m/s for captures. Without it, `brisk` picks the walk or the run of the player. */
  setMove(move: Partial<MoveIntent> | null): void;
  /** The player's own choice of walk or run. `setMove` does not read it. */
  isRunning(): boolean;
  setRunning(on: boolean): boolean;
  /** Missing in a game without pace control. */
  setTimePace?(pace: TimePace): TimePace;
  getTimePace?(): TimePace;
  /** Stops the live clock, so that only `step` and `seek` move time. */
  setManualTime(manual: boolean): void;
  step(seconds: number, fixedDt?: number): DebugPose;
  seek(time: number): void;
  sampleTerrain(
    x: number,
    z: number,
  ): { height: number; slopeDeg: number; surface: SurfaceType; waterDepth: number; walkable: boolean };
  getAuroraPhase(): AuroraPhase;
  getMetrics(): EngineMetrics;
  /** 1 holds full quality for captures. `null` returns to the quality mode. */
  setRenderScale(scale: number | null): void;
  /** The same setting as the entry screen, and saved like it. A held render scale stays held. */
  setQualityMode(mode: QualityMode): QualityMode;
  getQualityMode(): QualityMode;
  setMuted(muted: boolean): void;
  /** Returns what the world then reports. A world without this switch gives back `enabled`. */
  setAuroraEnabled(enabled: boolean): boolean;
  /** Always true in a world without the switch, so this is the proof that it is off. */
  isAuroraEnabled(): boolean;
  /** PNG data URL of a fresh frame. */
  capture(): string;
  /**
   * Time on the graphics card for this view and each part of it, in ms. See `Engine.profileGpuPasses`. It takes some
   * seconds and holds the live clock. Do not step, seek or resize until it is done.
   */
  profileGpuPasses?(): Promise<Record<string, number>>;
}

declare global {
  interface Window {
    __ELSEWHERE_DEBUG__?: ElsewhereDebug;
  }
}

/** What each part of a measurement hides. The parts of the world are private, and the brackets keep their types checked. */
function gpuPassObjects(world: IcelandWorldImpl): GpuPassObjects {
  const massifs = world['massifs'];
  const aretes = world['aretes'];
  return {
    sky: [world['sky'].root],
    ground: [world['ground'].group],
    massifs: [...(massifs ? [massifs.group] : []), ...(aretes ? [aretes] : [])],
    water: [world['water'].mesh],
    propsIce: [world['props'].root, world['ridge'].group, world['southwest'].group],
  };
}

export function installDebug(
  engine: Engine,
  player: PlayerController,
  world: IcelandWorld,
  intro?: IntroControl,
  pace?: PaceControl,
): void {
  let muted = false;

  const getPose = (): DebugPose => {
    const { eye, feet, yaw, pitch, speed } = player.getPlayerState();
    return { eye: eye.toArray(), feet: feet.toArray(), yaw, pitch, speed };
  };
  /** A fixed view shows the scene, never eyelids or a tilted head. */
  const endIntro = () => {
    if (!intro) return;
    intro.controller.skip();
    intro.sync();
  };
  const getIntroState = (): DebugIntro | null => {
    if (!intro) return null;
    const { controller } = intro;
    const { position, rotation } = engine.camera;
    return {
      time: controller.time,
      duration: controller.duration,
      active: controller.isActive(),
      finished: controller.isFinished(),
      ...controller.getOverlayState(),
      camera: { position: position.toArray(), yaw: rotation.y, pitch: rotation.x, roll: rotation.z },
    };
  };
  const setPose: ElsewhereDebug['setPose'] = (pose) => {
    endIntro();
    const { feet, yaw, pitch } = player.getPlayerState();
    player.moveTo({ x: feet.x, z: feet.z, yaw, pitch, ...pose });
    engine.requestFrame(true);
    return getPose();
  };

  window.__ELSEWHERE_DEBUG__ = {
    scene: 'iceland',
    getState: () => ({
      state: player.state,
      lookMode: player.lookMode,
      manual: engine.isManual,
      muted,
      time: engine.time,
    }),
    getPose,
    setPose,
    listVantagePoints: () => world.getVantagePoints(),
    teleport(name) {
      const points = world.getVantagePoints();
      const point = points.find((candidate) => candidate.name === name);
      if (!point) throw new Error(`Unknown point "${name}". Use ${points.map((p) => p.name).join(', ')}`);
      return setPose(point);
    },
    setLook(yaw, pitch) {
      endIntro();
      player.lookAt(yaw, pitch);
      engine.requestFrame();
      return getPose();
    },
    seekIntro(target) {
      if (!intro) throw new Error('This game has no opening');
      if (!engine.canAwaken) throw new Error('This device cannot draw the opening');
      intro.controller.seek(target);
      intro.sync();
      engine.requestFrame();
      return getIntroState()!;
    },
    getIntroState,
    enter: () => player.enter('script'),
    pause: () => player.pause(),
    setMove: (move) => player.setScriptedMove(move && { forward: 0, strafe: 0, brisk: false, ...move }),
    isRunning: () => player.isRunning,
    setRunning: (on) => player.setRunning(on),
    ...(pace && {
      setTimePace(next: TimePace) {
        if (!isTimePace(next)) throw new RangeError(`Unknown pace ${String(next)}`);
        return pace.set(next);
      },
      getTimePace: () => pace.get(),
    }),
    setManualTime: (manual) => engine.setManual(manual),
    step(seconds, fixedDt) {
      engine.step(seconds, fixedDt);
      return getPose();
    },
    seek: (time) => engine.seek(time),
    sampleTerrain(x, z) {
      const terrain = world.getTerrainSampler();
      return {
        height: terrain.getHeight(x, z),
        slopeDeg: (Math.acos(Math.min(1, terrain.getNormal(x, z).y)) * 180) / Math.PI,
        surface: terrain.getSurfaceType(x, z),
        waterDepth: terrain.getWaterDepth(x, z),
        walkable: terrain.isWalkable(x, z),
      };
    },
    getAuroraPhase: () => world.getAuroraPhase(),
    getMetrics: () => engine.metrics(),
    setRenderScale: (scale) => engine.pinRenderScale(scale),
    setQualityMode: (mode) => engine.setQualityMode(mode),
    getQualityMode: () => engine.qualityMode,
    setMuted(next) {
      muted = next;
      world.setMuted?.(next);
    },
    setAuroraEnabled(enabled) {
      world.setAuroraEnabled?.(enabled);
      engine.requestFrame();
      return world.isAuroraEnabled?.() ?? enabled;
    },
    isAuroraEnabled: () => world.isAuroraEnabled?.() ?? true,
    capture: () => engine.capture(),
    profileGpuPasses: async () => engine.profileGpuPasses(gpuPassObjects(world as IcelandWorldImpl)),
  };
}
