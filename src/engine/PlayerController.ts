import { type PerspectiveCamera, Vector3 } from 'three';
import type { Footstep, LookMode, PlayerState, TerrainSampler, VantagePoint } from '../world/types';
import { type EntrySource, ExploreSession, type ExploreState } from './ExploreSession';
import { type MoveIntent, PlayerInput } from './PlayerInput';
import { PlayerMotor } from './PlayerMotor';

const MAX_PITCH = (89 * Math.PI) / 180; // the corona is straight overhead
// Look smoothing per second. A mouse needs less than a finger.
const LOCKED_LOOK_RATE = 42;
const DRAG_LOOK_RATE = 22;

export interface PlayerControllerOptions {
  canvas: HTMLCanvasElement;
  pad: HTMLElement;
  camera: PerspectiveCamera;
  terrain: TerrainSampler;
  start: VantagePoint;
}

/** Joins input, session and motor, and places the camera. */
export class PlayerController {
  onStateChange: (state: ExploreState) => void = () => {};
  onPointerType: (type: 'mouse' | 'touch') => void = () => {};
  /** Called when running turns on or off, by the Shift key or by `setRunning`. */
  onRunningChange: (running: boolean) => void = () => {};

  /** False while the scene loads, so that Enter and Space cannot start the walk before the button can. */
  keysEnter = true;

  private readonly camera: PerspectiveCamera;
  private readonly motor: PlayerMotor;
  private readonly input: PlayerInput;
  private readonly session: ExploreSession;
  private readonly abort = new AbortController();
  private readonly eye = new Vector3();
  private yaw = 0;
  private pitch = 0;
  private targetYaw = 0;
  private targetPitch = 0;
  private scriptedMove: MoveIntent | null = null;

  constructor({ canvas, pad, camera, terrain, start }: PlayerControllerOptions) {
    this.camera = camera;
    this.motor = new PlayerMotor(terrain);
    this.input = new PlayerInput(canvas, pad);
    this.session = new ExploreSession({
      // Older Safari returns nothing here, and iOS has no such method.
      request: async () => {
        if (!canvas.requestPointerLock) throw new Error('Pointer lock is not available');
        await canvas.requestPointerLock();
      },
      release: () => document.exitPointerLock?.(),
    });
    this.session.onChange = (state) => {
      this.input.setEnabled(state === 'exploring');
      if (state !== 'exploring') this.motor.halt();
      this.onStateChange(state);
    };
    this.input.onClick = () => this.session.recapture();
    this.input.onPointerType = (type) => this.onPointerType(type);
    this.input.onRunningChange = (running) => this.onRunningChange(running);

    const options = { signal: this.abort.signal };
    document.addEventListener(
      'pointerlockchange',
      () => this.session.lockChanged(document.pointerLockElement === canvas),
      options,
    );
    window.addEventListener('blur', () => this.pause(), options);
    document.addEventListener('visibilitychange', () => document.hidden && this.pause(), options);
    window.addEventListener('keydown', this.sessionKey, options);

    this.moveTo(start);
  }

  get state(): ExploreState {
    return this.session.state;
  }

  get lookMode(): LookMode {
    return this.session.lookMode;
  }

  /** What the player chose. It stays through a pause. */
  get isRunning(): boolean {
    return this.input.isRunning;
  }

  setRunning(on: boolean): boolean {
    return this.input.setRunning(on);
  }

  toggleRunning(): boolean {
    return this.input.toggleRunning();
  }

  set headBob(amount: number) {
    this.motor.headBob = Math.min(1, Math.max(0, amount));
  }

  set onFootstep(listener: (step: Footstep) => void) {
    this.motor.onFootstep = listener;
  }

  enter(source: EntrySource): void {
    this.session.enter(source);
  }

  pause(): void {
    this.session.pause();
  }

  /** Places the player at once. A blocked point moves to the nearest walkable ground. */
  moveTo({ x, z, yaw, pitch }: Omit<VantagePoint, 'name'>): void {
    this.motor.place(x, z);
    this.lookAt(yaw, pitch);
  }

  lookAt(yaw: number, pitch: number): void {
    this.yaw = this.targetYaw = yaw;
    this.pitch = this.targetPitch = clampPitch(pitch);
    this.applyCamera();
  }

  /** Test input that replaces keys and touch. `null` returns to the player. */
  setScriptedMove(move: MoveIntent | null): void {
    this.scriptedMove = move;
  }

  update(dt: number): void {
    if (this.session.state === 'exploring') {
      const look = this.input.takeLook();
      this.targetYaw += look.yaw;
      this.targetPitch = clampPitch(this.targetPitch + look.pitch);
      const rate = this.session.lookMode === 'locked' ? LOCKED_LOOK_RATE : DRAG_LOOK_RATE;
      const blend = 1 - Math.exp(-rate * dt);
      this.yaw += (this.targetYaw - this.yaw) * blend;
      this.pitch += (this.targetPitch - this.pitch) * blend;

      const { forward, strafe, brisk, speed } = this.scriptedMove ?? this.input.getMove();
      const sin = Math.sin(this.yaw);
      const cos = Math.cos(this.yaw);
      this.motor.update(dt, strafe * cos - forward * sin, -strafe * sin - forward * cos, brisk, speed);
    }
    this.applyCamera();
  }

  getPlayerState(): PlayerState {
    return {
      eye: this.eye,
      feet: this.motor.feet,
      velocity: this.motor.velocity,
      yaw: this.yaw,
      pitch: this.pitch,
      speed: this.motor.speed,
      surface: this.motor.surface,
      waterDepth: this.motor.waterDepth,
      exploring: this.session.state === 'exploring',
    };
  }

  dispose(): void {
    this.pause();
    this.abort.abort();
    this.input.dispose();
  }

  private applyCamera(): void {
    this.motor.getEye(this.yaw, this.eye);
    this.camera.position.copy(this.eye);
    this.camera.rotation.set(this.pitch, this.yaw, 0, 'YXZ');
  }

  private readonly sessionKey = (event: KeyboardEvent): void => {
    if (event.repeat || event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.code === 'Escape') {
      this.pause(); // With a lock, the browser handles Escape and `lockChanged` pauses.
      return;
    }
    const isEnter = event.code === 'Enter' || event.code === 'NumpadEnter';
    if (!isEnter && event.code !== 'Space') return;
    if (!this.keysEnter) return;
    // A focused button makes its own click from these keys.
    if (event.target instanceof HTMLButtonElement) return;
    event.preventDefault();
    if (this.session.state !== 'exploring') this.session.enter('keyboard');
    else if (isEnter) this.session.recapture();
  };
}

const clampPitch = (pitch: number) => Math.min(MAX_PITCH, Math.max(-MAX_PITCH, pitch));
