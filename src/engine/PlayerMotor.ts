import { Vector3 } from 'three';
import { MOVEMENT } from '../config';
import { MAX_WADE_DEPTH } from '../world/IcelandTerrain';
import { lerp, smoothstep } from '../world/noise';
import type { Footstep, SurfaceType, TerrainSampler } from '../world/types';

export const EYE_HEIGHT = MOVEMENT.eyeHeight;
export const WALK_SPEED = MOVEMENT.walkSpeed;
export const RUN_SPEED = MOVEMENT.runSpeed;
/** The same as `RUN_SPEED`. `brisk` is the older word for a run. */
export const BRISK_SPEED = RUN_SPEED;
export const MAX_SLOPE_DEG = MOVEMENT.maxSlopeDeg;

const MIN_NORMAL_Y = Math.cos((MAX_SLOPE_DEG * Math.PI) / 180);
const MAX_GRADE = Math.tan((MAX_SLOPE_DEG * Math.PI) / 180);
const SUBSTEP = 1 / 60;
const ACCELERATE = 6.5;
const SETTLE = 8.5;
const GROUND_FOLLOW = 16;
const MAX_GROUND_LAG = 0.12;
const BOB_HEIGHT = 0.018;
const BOB_SWAY = 0.011;
const MAX_BOB = 1.25;
// Length of a step in metres: 2.6 steps per second at a walk and 3.3 at a run.
const STEP_LENGTH = 0.5;
const STEP_LENGTH_PER_SPEED = 0.236;
// Water slows every pace to this speed by the depth where the lagoon stops the player, so that the stop is soft.
const WADE_SPEED = 0.7;
const WADE_BRAKE_DEPTH = 0.08;
// Directions tried when the way ahead is blocked, in radians from the wanted heading.
const SLIDE_ANGLES = [10, 20, 30, 40, 50, 60, 70, 80].map((deg) => (deg * Math.PI) / 180);

const approach = (rate: number, dt: number) => 1 - Math.exp(-rate * dt);

/** What is left of a speed in water. It never adds speed, and it never holds the player, who can always walk out. */
function wadeSpeed(speed: number, depth: number): number {
  const dragged = speed / (1 + 6 * depth);
  if (dragged <= WADE_SPEED) return dragged;
  return lerp(dragged, WADE_SPEED, smoothstep(WADE_BRAKE_DEPTH, MAX_WADE_DEPTH, depth));
}

/** Walks a body over terrain. No DOM and no camera, so it runs the same in tests. */
export class PlayerMotor {
  readonly feet = new Vector3();
  readonly velocity = new Vector3();
  /** Scales head bob, 0 to 1. */
  headBob = 1;
  onFootstep: (step: Footstep) => void = () => {};

  private readonly normal = new Vector3();
  private groundY = 0;
  private stride = 0;
  private bobWeight = 0;
  private grade = 0;
  private slideSide = 1;

  constructor(private terrain: TerrainSampler) {}

  get speed(): number {
    return Math.hypot(this.velocity.x, this.velocity.z);
  }

  get surface(): SurfaceType {
    return this.terrain.getSurfaceType(this.feet.x, this.feet.z);
  }

  get waterDepth(): number {
    return this.terrain.getWaterDepth(this.feet.x, this.feet.z);
  }

  canStand(x: number, z: number): boolean {
    return this.terrain.isWalkable(x, z) && this.terrain.getNormal(x, z, this.normal).y >= MIN_NORMAL_Y;
  }

  /** Stands the player at the nearest valid ground to a point and stops all motion. */
  place(x: number, z: number): void {
    if (!Number.isFinite(x) || !Number.isFinite(z)) throw new RangeError(`Invalid position ${x}, ${z}`);
    const spot = this.nearestStandable(x, z);
    this.feet.set(spot.x, this.terrain.getHeight(spot.x, spot.z), spot.z);
    this.groundY = this.feet.y;
    this.stride = 0;
    this.slideSide = 1;
    this.halt();
  }

  halt(): void {
    this.velocity.set(0, 0, 0);
    this.bobWeight = 0;
  }

  /**
   * `wishX` and `wishZ` are a world direction. A length below 1 walks slower. `speedOverride` is a pace in m/s that
   * replaces the walk and the run, for scripted walks. Slopes and water still slow it.
   */
  update(dt: number, wishX: number, wishZ: number, brisk: boolean, speedOverride?: number): void {
    if (dt <= 0) return;
    const pace = speedOverride ?? (brisk ? RUN_SPEED : WALK_SPEED);
    if (!Number.isFinite(pace) || pace < 0) throw new RangeError(`Invalid speed ${pace}`);
    const steps = Math.ceil(dt / SUBSTEP - 1e-6);
    for (let i = 0; i < steps; i++) this.substep(dt / steps, wishX, wishZ, pace);
  }

  /** Writes the eye point. `yaw` gives the sway its sideways direction. */
  getEye(yaw: number, target: Vector3): Vector3 {
    const size = this.headBob * this.bobWeight * (1 - 0.35 * Math.min(1, Math.abs(this.grade)));
    const sway = BOB_SWAY * size * Math.sin(Math.PI * this.stride);
    // Lowest at footfall, one rise per step.
    const rise = -BOB_HEIGHT * size * Math.cos(2 * Math.PI * this.stride);
    return target.set(
      this.feet.x + Math.cos(yaw) * sway,
      this.groundY + EYE_HEIGHT + rise,
      this.feet.z - Math.sin(yaw) * sway,
    );
  }

  private substep(dt: number, wishX: number, wishZ: number, pace: number): void {
    const { feet, velocity } = this;
    const length = Math.hypot(wishX, wishZ);
    const amount = Math.min(1, length);
    const dirX = length > 0 ? wishX / length : 0;
    const dirZ = length > 0 ? wishZ / length : 0;

    const normal = this.terrain.getNormal(feet.x, feet.z, this.normal);
    this.grade = -(normal.x * dirX + normal.z * dirZ) / Math.max(0.1, normal.y);
    const climb = Math.min(1, Math.abs(this.grade) / MAX_GRADE) * (this.grade > 0 ? 0.65 : 0.25);
    const speed = wadeSpeed(pace * amount * (1 - climb), this.waterDepth);

    const blend = approach(amount > 0 ? ACCELERATE : SETTLE, dt);
    velocity.x += (dirX * speed - velocity.x) * blend;
    velocity.z += (dirZ * speed - velocity.z) * blend;
    if (amount === 0 && this.speed < 0.02) velocity.set(0, 0, 0);

    this.move(dt);

    feet.y = this.terrain.getHeight(feet.x, feet.z);
    this.groundY += (feet.y - this.groundY) * approach(GROUND_FOLLOW, dt);
    this.groundY = Math.min(feet.y + MAX_GROUND_LAG, Math.max(feet.y - MAX_GROUND_LAG, this.groundY));

    this.walkStride(dt);
  }

  private move(dt: number): void {
    const { feet, velocity } = this;
    if (velocity.x === 0 && velocity.z === 0) return;
    if (this.tryStep(velocity.x, velocity.z, dt)) return;

    // Follow the obstacle. Try the last side first, so that corners do not cause jitter.
    for (const angle of SLIDE_ANGLES) {
      for (const side of [this.slideSide, -this.slideSide]) {
        const cos = Math.cos(angle);
        const sin = Math.sin(angle) * side;
        const vx = (velocity.x * cos - velocity.z * sin) * cos;
        const vz = (velocity.x * sin + velocity.z * cos) * cos;
        if (!this.tryStep(vx, vz, dt)) continue;
        this.slideSide = side;
        velocity.set(vx, 0, vz);
        return;
      }
    }
    velocity.set(0, 0, 0);
    feet.y = this.terrain.getHeight(feet.x, feet.z);
  }

  private tryStep(vx: number, vz: number, dt: number): boolean {
    const x = this.feet.x + vx * dt;
    const z = this.feet.z + vz * dt;
    if (!this.canStand(x, z)) return false;
    this.feet.x = x;
    this.feet.z = z;
    return true;
  }

  private walkStride(dt: number): void {
    const speed = this.speed;
    this.bobWeight += (Math.min(MAX_BOB, speed / MOVEMENT.bobReferenceSpeed) - this.bobWeight) * approach(6, dt);
    const before = Math.floor(this.stride);
    this.stride += (speed * dt) / (STEP_LENGTH + STEP_LENGTH_PER_SPEED * speed);
    if (Math.floor(this.stride) === before) return;
    this.onFootstep({
      foot: before % 2 === 0 ? 'right' : 'left',
      surface: this.surface,
      waterDepth: this.waterDepth,
      speed,
      position: this.feet.clone(),
    });
  }

  private nearestStandable(x: number, z: number): { x: number; z: number } {
    if (this.canStand(x, z)) return { x, z };
    for (let radius = 0.5; radius <= 120; radius += 0.5) {
      const count = Math.ceil(radius * 6);
      for (let i = 0; i < count; i++) {
        const angle = (i / count) * Math.PI * 2;
        const px = x + Math.cos(angle) * radius;
        const pz = z + Math.sin(angle) * radius;
        if (this.canStand(px, pz)) return { x: px, z: pz };
      }
    }
    throw new RangeError(`No walkable ground near ${x}, ${z}`);
  }
}
