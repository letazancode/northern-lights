import {
  GLSL3,
  HalfFloatType,
  type IUniform,
  NoBlending,
  type PerspectiveCamera,
  RawShaderMaterial,
  type Texture,
  Vector2,
  Vector4,
  type WebGLRenderer,
  WebGLRenderTarget,
} from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { EYE_HEIGHT } from './PlayerMotor';

/*
 * The opening of an Elsewhere scene. The player wakes on the ground, blinks twice, looks around and stands up.
 *
 * `evaluateAwakening` is a pure function of time, so a frame is the same live, stepped or sought.
 * `AwakeningController` adds the clock and the early release. `AwakeningOverlayPass` draws eyelids and focus.
 * Angles are radians. Yaw 0 looks along -Z and grows to the left, as in `PlayerController`.
 */

/* ---------- time line ---------- */

export const AWAKENING_DURATION = 4.85;
export const REDUCED_MOTION_DURATION = 1.2;
/** Time in which an early move or look gets the camera back. */
export const TAKE_OVER_SECONDS = 0.35;

export const WAKE_EYE_HEIGHT = 0.34;
export const WAKE_ROLL = (14 * Math.PI) / 180;
export const WAKE_PITCH = 0.72;
const HEAD_LIFT_HEIGHT = 0.62;
const SIT_HEIGHT = 1.15;
/** The head lies this far behind the feet, in metres. */
const WAKE_LEAN = 0.42;

/** Below this the picture is sharp and no blur is drawn. */
export const BLUR_EPSILON = 0.001;
const OPEN_EPSILON = 0.0005;

/** Where the player stands and looks once awake. `eyeHeight` is above the ground. */
export interface StandPose {
  readonly eyeHeight: number;
  readonly yaw: number;
  readonly pitch: number;
}

export interface AwakeningPose {
  /** Metres above the ground. */
  eyeHeight: number;
  yaw: number;
  pitch: number;
  /** Positive tips the head to the left shoulder. */
  roll: number;
  /** Metres to the right of the standing eye. The weight moves from one side to the other. */
  sway: number;
  /** Metres behind the standing eye. */
  lean: number;
}

export interface AwakeningOverlayState {
  /** 0 is shut, 1 is out of sight. */
  eyelidOpen: number;
  /** 0 is sharp, 1 is the softest focus. */
  blurStrength: number;
  /** 0 is muffled, 1 is the full sound of the scene. */
  audioClarity: number;
}

export interface AwakeningFrame extends AwakeningPose, AwakeningOverlayState {}

export interface AwakeningOptions {
  /** Keeps the head still at standing height and only opens the eyes. */
  reducedMotion?: boolean;
}

const CLEAR: Readonly<AwakeningOverlayState> = { eyelidOpen: 1, blurStrength: 0, audioClarity: 1 };

const clamp01 = (value: number) => Math.min(1, Math.max(0, value));
const mix = (from: number, to: number, amount: number) => from + (to - from) * amount;
/** 0 to 1 with no speed and no acceleration at both ends. */
const smoother = (u: number) => {
  const x = clamp01(u);
  return x * x * x * (x * (x * 6 - 15) + 10);
};
const ease = (t: number, start: number, end: number) => smoother((t - start) / (end - start));
/** Up to 1 and back to 0, also with soft ends. */
const swell = (t: number, start: number, end: number) => {
  const u = clamp01((t - start) / (end - start));
  return 64 * (u * (1 - u)) ** 3;
};

export function awakeningDuration({ reducedMotion = false }: AwakeningOptions = {}): number {
  return reducedMotion ? REDUCED_MOTION_DURATION : AWAKENING_DURATION;
}

const standing = ({ eyeHeight, yaw, pitch }: StandPose): AwakeningPose => ({
  eyeHeight,
  yaw,
  pitch,
  roll: 0,
  sway: 0,
  lean: 0,
});

/** The whole opening at one time. From the last moment on it is exactly the standing pose. */
export function evaluateAwakening(t: number, stand: StandPose, options: AwakeningOptions = {}): AwakeningFrame {
  if (t >= awakeningDuration(options)) return { ...standing(stand), ...CLEAR };
  const time = Math.max(0, t);
  if (options.reducedMotion) {
    const open = ease(time, 0, REDUCED_MOTION_DURATION);
    return { ...standing(stand), eyelidOpen: open, blurStrength: 0, audioClarity: mix(0.18, 1, open) };
  }

  // Each part starts before the last one ends, so the body never stops on the way up.
  const eyeHeight =
    WAKE_EYE_HEIGHT +
    (HEAD_LIFT_HEIGHT - WAKE_EYE_HEIGHT) * ease(time, 2.35, 3.15) +
    (SIT_HEIGHT - HEAD_LIFT_HEIGHT) * ease(time, 2.85, 3.85) +
    (stand.eyeHeight - SIT_HEIGHT) * ease(time, 3.55, 4.75);
  const breath = Math.sin((2 * Math.PI * time) / 3.4) * (1 - ease(time, 2.6, 4.7));
  // The head sinks a little while the eyes fall shut again.
  const drift = swell(time, 1.1, 2.3);

  // The glance: left over the lagoon, right to the headland, then home.
  const glance = 0.38 * ease(time, 2.4, 3.3) - 0.64 * ease(time, 3.2, 4.1) + 0.26 * ease(time, 4, AWAKENING_DURATION);

  // The second time, the lids go up fast and settle slowly, and the eye finds its focus before they rest.
  const second = smoother(clamp01((time - 1.85) / 1) ** 0.8);
  return {
    eyeHeight: eyeHeight + 0.004 * breath,
    yaw: stand.yaw + glance + 0.02 * drift,
    pitch: mix(WAKE_PITCH, stand.pitch, ease(time, 2.4, 4.3)) + 0.006 * breath - 0.03 * drift,
    roll: (WAKE_ROLL + 0.012 * drift) * (1 - ease(time, 2.4, 3.95)),
    sway: 0.035 * swell(time, 2.5, 3.9) - 0.025 * swell(time, 3.6, AWAKENING_DURATION),
    lean: WAKE_LEAN * (1 - ease(time, 2.5, 4.2)),
    eyelidOpen: 0.46 * ease(time, 0, 1.25) - 0.39 * ease(time, 1.25, 1.85) + 0.93 * second,
    blurStrength: 0.85 - 0.3 * ease(time, 0, 1.25) - 0.55 * ease(time, 1.85, 2.6),
    audioClarity: 0.18 + 0.24 * ease(time, 0, 1.25) + 0.58 * ease(time, 1.85, 2.85),
  };
}

export type AwakeningFrameName = 'blink_half' | 'wakeup_aurora' | 'standup_orient';

export interface AwakeningLookdevFrame {
  readonly name: AwakeningFrameName;
  /** Seconds after the start. */
  readonly t: number;
  readonly title: string;
  readonly shows: string;
}

/** Fixed moments for picture reviews. */
export const AWAKENING_LOOKDEV_FRAMES: Readonly<Record<AwakeningFrameName, AwakeningLookdevFrame>> = {
  blink_half: {
    name: 'blink_half',
    t: 1.05,
    title: 'First blink',
    shows: 'Tilted view from the ground, eyelids half open, soft focus, aurora and Milky Way overhead.',
  },
  wakeup_aurora: {
    name: 'wakeup_aurora',
    t: 2.65,
    title: 'Eyes open',
    shows: 'Still low, eyelids out of sight, sharp focus, the full aurora and Milky Way.',
  },
  standup_orient: {
    name: 'standup_orient',
    t: 4.05,
    title: 'Where am I?',
    shows: 'On the way up, level head, the glance to the right across shore, lagoon and aurora.',
  },
};

/** True for `?skipIntro=1` and `?skipIntro=true`. */
export function shouldSkipIntro(search: string = globalThis.location?.search ?? ''): boolean {
  const value = new URLSearchParams(search).get('skipIntro')?.toLowerCase();
  return value === '1' || value === 'true';
}

/** Low-pass edge and level for a clarity. At 1 both leave the sound as it is. */
export function awakeningAudio(clarity: number): { lowpassHz: number; gain: number } {
  const c = clamp01(clarity);
  return { lowpassHz: 260 * (20_000 / 260) ** c, gain: mix(0.4, 1, c) };
}

/* ---------- controller ---------- */

export interface AwakeningControllerOptions extends AwakeningOptions {
  /** Used until the first `getPose`. */
  standPose?: StandPose;
}

const POSE_KEYS = ['eyeHeight', 'yaw', 'pitch', 'roll', 'sway', 'lean'] as const;
/** A look, in radians, or a speed, in m/s, that counts as the player's own. */
const NOTICED_LOOK = 0.012;
const NOTICED_SPEED = 0.05;

/** Runs the opening once. Before `start` and after the end it changes nothing. */
export class AwakeningController {
  /** Read at the start of the opening, not in the middle of it. */
  reducedMotion: boolean;

  private phase: 'idle' | 'playing' | 'releasing' | 'finished' = 'idle';
  private options: AwakeningOptions = {};
  private stand: StandPose;
  private t = 0;
  private released = 0;
  private releaseSeconds = TAKE_OVER_SECONDS;
  private firstLook: { yaw: number; pitch: number } | null = null;

  constructor({ standPose, reducedMotion = false }: AwakeningControllerOptions = {}) {
    this.stand = standPose ?? { eyeHeight: EYE_HEIGHT, yaw: 0, pitch: 0 };
    this.reducedMotion = reducedMotion;
  }

  /** Seconds since the start. It stands still during an early release. */
  get time(): number {
    return this.t;
  }

  get duration(): number {
    return awakeningDuration(this.phase === 'idle' ? this : this.options);
  }

  /** True while the opening has any hold on the camera, the eyes or the sound. */
  isActive(): boolean {
    return this.phase === 'playing' || this.phase === 'releasing';
  }

  isFinished(): boolean {
    return this.phase === 'finished';
  }

  start(): void {
    this.options = { reducedMotion: this.reducedMotion };
    this.phase = 'playing';
    this.t = 0;
    this.released = 0;
    this.firstLook = null;
  }

  update(dt: number): void {
    if (!(dt > 0)) return;
    if (this.phase === 'playing') {
      this.t += dt;
      if (this.t >= this.duration) this.skip();
    } else if (this.phase === 'releasing') {
      this.released += dt;
      if (this.released >= this.releaseSeconds) this.skip();
    }
  }

  /** Goes to a time or to a named picture, from any state. */
  seek(to: number | AwakeningFrameName): void {
    const t = typeof to === 'number' ? to : AWAKENING_LOOKDEV_FRAMES[to].t;
    this.start();
    this.t = Math.max(0, t);
    if (this.t >= this.duration) this.skip();
  }

  /** Ends at once in the standing pose. */
  skip(): void {
    this.phase = 'finished';
    this.t = this.duration;
  }

  /** Gives the camera back softly. More calls during the release do not slow it down. */
  takeOver(blendSec = TAKE_OVER_SECONDS): void {
    if (this.phase === 'releasing' || this.phase === 'finished') return;
    if (this.phase === 'idle' || !(blendSec > 0)) {
      this.skip();
      return;
    }
    this.phase = 'releasing';
    this.released = 0;
    this.releaseSeconds = blendSec;
  }

  interrupt(): void {
    this.takeOver();
  }

  /** Call every frame with the player. The first own step or look takes over. */
  noticePlayer({ yaw, pitch, speed }: { yaw: number; pitch: number; speed: number }): void {
    if (this.phase !== 'playing') return;
    this.firstLook ??= { yaw, pitch };
    const look = Math.hypot(yaw - this.firstLook.yaw, pitch - this.firstLook.pitch);
    if (look > NOTICED_LOOK || speed > NOTICED_SPEED) this.takeOver();
  }

  /** `stand` is where the player looks now. It may move: the release ends on the live view. */
  getPose(stand: StandPose = this.stand): AwakeningPose {
    this.stand = stand;
    const target = standing(stand);
    if (!this.isActive()) return target;
    const from = evaluateAwakening(this.t, stand, this.options);
    if (this.phase === 'playing') {
      const { eyeHeight, yaw, pitch, roll, sway, lean } = from;
      return { eyeHeight, yaw, pitch, roll, sway, lean };
    }
    // A cubic that starts at the pose and the speed of the opening and ends at rest, so the head does not jerk.
    const h = 1e-3;
    const before = evaluateAwakening(this.t - h, stand, this.options);
    const u = clamp01(this.released / this.releaseSeconds);
    const place = (1 + 2 * u) * (1 - u) ** 2;
    const carry = u * (1 - u) ** 2 * this.releaseSeconds;
    for (const key of POSE_KEYS) {
      const speed = this.t > h ? (from[key] - before[key]) / h : 0;
      target[key] += (from[key] - target[key]) * place + speed * carry;
    }
    return target;
  }

  getOverlayState(): AwakeningOverlayState {
    if (!this.isActive()) return { ...CLEAR };
    const { eyelidOpen, blurStrength, audioClarity } = evaluateAwakening(this.t, this.stand, this.options);
    const k = this.phase === 'releasing' ? smoother(this.released / this.releaseSeconds) : 0;
    return {
      eyelidOpen: mix(eyelidOpen, 1, k),
      blurStrength: mix(blurStrength, 0, k),
      audioClarity: mix(audioClarity, 1, k),
    };
  }
}

/** Moves a camera that `PlayerController` has just put at the standing eye. */
export function applyAwakeningPose(
  camera: Pick<PerspectiveCamera, 'position' | 'rotation'>,
  pose: AwakeningPose,
  stand: StandPose,
): void {
  const sin = Math.sin(stand.yaw);
  const cos = Math.cos(stand.yaw);
  camera.position.x += cos * pose.sway + sin * pose.lean;
  camera.position.y += pose.eyeHeight - stand.eyeHeight;
  camera.position.z += cos * pose.lean - sin * pose.sway;
  camera.rotation.set(pose.pitch, pose.yaw, pose.roll, 'YXZ');
}

/* ---------- eyelids ---------- */

/*
 * Lengths are in half screen heights, and x is stretched by the aspect. A curve therefore has the same shape
 * on every screen. The closed lids meet on a line a little below the middle, because the upper lid moves more.
 */
const LID = {
  /** Height of the closed line in the middle, and how far it rises to the corners of the eye. */
  line: -0.2,
  lineRise: 0.1,
  /** Half width of the eye, as a share of the half screen width, and the least width for narrow phones. */
  width: 1.25,
  narrowest: 1.125,
  /** The eye grows past the screen as it opens, so that the corners clear too. */
  widen: 1.2,
  /** Width of the soft edge of the upper and of the lower lid. */
  upper: 0.4,
  lower: 0.3,
} as const;

/**
 * The upper lid is not an even arc: it bends by this much in two long waves, wider than half the screen each. A lid is
 * a few millimetres from the pupil, so nothing finer than this can be seen on it. Lashes drawn one by one looked like
 * the teeth of a comb. All that is left of them is a wide veil, `fringe` deep and `veil` dark.
 */
const BEND = [{ turns: 1.31, from: 0.6, by: 0.018 }, { turns: 2.17, from: 2.4, by: 0.011 }] as const;
const LASHES = { fringe: 0.46, veil: 0.34 } as const;

export interface EyelidShape {
  aspect: number;
  halfWidth: number;
  /** How far the upper lid is above the closed line in the middle, and the lower lid below it. */
  up: number;
  down: number;
}

export function eyelidShape(open: number, aspect: number): EyelidShape {
  const o = clamp01(open);
  return {
    aspect,
    halfWidth: Math.max(LID.width * aspect, LID.narrowest) * (1 + LID.widen * o ** 4),
    up: 1.2 * o + 1.2 * o ** 5,
    down: 0.7 * o + 1.3 * o ** 5,
  };
}

/** Distance inside the opening from the edge of the upper and of the lower lid. Below 0 is on that lid. The shader has the same sum. */
export function lidDistances(x: number, y: number, { halfWidth, up, down }: EyelidShape): [upper: number, lower: number] {
  const s = x / halfWidth;
  const line = LID.line + LID.lineRise * s * s;
  const arch = 1 - s * s;
  const slope = (2 * s) / halfWidth;
  const bend = BEND.reduce((sum, { turns, from, by }) => sum + by * Math.sin(x * turns + from), 0) * Math.min(1, 2 * up) * Math.max(0, arch);
  return [
    (line + up * arch + bend - y) / Math.hypot(1, slope * (LID.lineRise - up)),
    (y - line + down * arch) / Math.hypot(1, slope * (LID.lineRise + down)),
  ];
}

/** Distance inside the opening from the nearest lid edge. */
export const eyelidDistance = (x: number, y: number, shape: EyelidShape): number => Math.min(...lidDistances(x, y, shape));

/** Share of the view that passes the lids at a point of the screen, 0 to 1. `u` and `v` are 0 to 1. */
export function eyelidVisibility(u: number, v: number, open: number, aspect: number): number {
  const [upper, lower] = lidDistances((u * 2 - 1) * aspect, v * 2 - 1, eyelidShape(open, aspect));
  const soft = (d: number) => d * d * (3 - 2 * d);
  return soft(clamp01(upper / LID.upper)) * soft(clamp01(lower / LID.lower));
}

/* ---------- shader ---------- */

const TAPS = 9;
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
/** Points of a Vogel disc: even over the circle, with no rows. The middle of all points is the middle of the disc. */
export const VOGEL_DISC: readonly (readonly [number, number])[] = (() => {
  const points = Array.from({ length: TAPS }, (_, i): [number, number] => {
    const radius = Math.sqrt((i + 0.5) / TAPS);
    return [radius * Math.cos(i * GOLDEN_ANGLE), radius * Math.sin(i * GOLDEN_ANGLE)];
  });
  const mean = [0, 1].map((axis) => points.reduce((sum, point) => sum + point[axis]!, 0) / TAPS);
  return points.map(([x, y]) => [x - mean[0]!, y - mean[1]!] as const);
})();

const real = (value: number) => value.toFixed(6);

export const AWAKENING_VERTEX = /* glsl */ `
in vec3 position;
in vec2 uv;
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4( position.xy, 0.0, 1.0 );
}
`;

export const AWAKENING_FRAGMENT = /* glsl */ `
precision highp float;
precision highp int;
precision highp sampler2D;
in vec2 vUv;
uniform sampler2D tImage;
uniform vec4 uFocus; // radius of the blur in uv, turn of the disc as cosine and sine
uniform vec4 uEye; // aspect, half width, upper opening, lower opening
uniform vec2 uLids; // 1 when this round draws the lids, shadow of the lids and of the veil under the upper one
layout( location = 0 ) out vec4 outColor; // alpha: share of the view that passes the lids

const vec2 DISC[${TAPS}] = vec2[${TAPS}](
  ${VOGEL_DISC.map(([x, y]) => `vec2( ${real(x)}, ${real(y)} )`).join(',\n  ')}
);

vec3 imageAt( vec2 uv ) { return max( texture( tImage, uv ).rgb, 0.0 ); }

vec3 focusImage() {
  // One way out. Direct3D warns of an unset value when a function returns early.
  vec3 image;
  if ( uFocus.x > 0.0 ) {
    // An eye out of focus is worst at the rim.
    vec2 radius = uFocus.xy * ( 1.0 + 0.45 * smoothstep( 0.25, 1.0, length( vUv * 2.0 - 1.0 ) * 0.7071 ) );
    mat2 turn = mat2( uFocus.z, uFocus.w, -uFocus.w, uFocus.z );
    vec3 sum = vec3( 0.0 );
    for ( int i = 0; i < ${TAPS}; i ++ ) sum += imageAt( vUv + turn * DISC[ i ] * radius );
    image = sum / ${real(TAPS)};
  } else {
    image = imageAt( vUv );
  }
  return image;
}

/* Distance inside the opening from the edge of the upper and of the lower lid. Below 0 is on that lid. */
vec2 lidDistance( vec2 p ) {
  float s = p.x / uEye.y;
  float line = ${real(LID.line)} + ${real(LID.lineRise)} * s * s;
  float arch = 1.0 - s * s;
  float slope = 2.0 * s / uEye.y;
  float bend = ( ${BEND.map(({ turns, from, by }) => `${real(by)} * sin( p.x * ${real(turns)} + ${real(from)} )`).join(' + ')} ) * min( 1.0, 2.0 * uEye.z ) * max( 0.0, arch );
  float upper = ( line + uEye.z * arch + bend - p.y ) / length( vec2( 1.0, slope * ( ${real(LID.lineRise)} - uEye.z ) ) );
  float lower = ( p.y - line + uEye.w * arch ) / length( vec2( 1.0, slope * ( ${real(LID.lineRise)} + uEye.w ) ) );
  return vec2( upper, lower );
}

void main() {
  vec3 image = focusImage();
  float seen = 1.0;
  if ( uLids.x > 0.5 ) {
    vec2 p = ( vUv * 2.0 - 1.0 ) * vec2( uEye.x, 1.0 );
    vec2 lids = lidDistance( p );
    float d = min( lids.x, lids.y );
    // Two veils, one over the other. Where they meet there is no ridge.
    seen = smoothstep( 0.0, ${real(LID.upper)}, lids.x ) * smoothstep( 0.0, ${real(LID.lower)}, lids.y );
    // A little of the light outside comes red through the rim of a lid. Deeper in it is dark, also under a sky of 4 or
    // more: the light bends toward 0.5 before it goes through, and it is gone 0.1 inside the lid.
    float rim = exp( min( d, 0.0 ) * 7.0 ) * smoothstep( 0.0, 0.2, uEye.z );
    // The skin is uneven, so the warm edge (#1c1112 on the screen) comes and goes slowly along it.
    float skin = 0.80 + 0.12 * sin( p.x * 1.7 + 0.8 ) + 0.08 * sin( p.x * 2.6 + 2.0 );
    vec3 through = ( 0.5 - 0.5 / ( 1.0 + 2.0 * image ) ) * vec3( 0.050, 0.014, 0.009 );
    vec3 lid = vec3( 0.0004, 0.0002, 0.0002 ) + rim * rim * ( vec3( 0.0172, 0.0112, 0.0120 ) * skin + through * rim );
    float shadow = 1.0 - uLids.y * ( 1.0 - smoothstep( 0.0, 0.85, d ) );
    // As the lid rises, the veil under it leaves the view with its shadow.
    shadow *= 1.0 - 1.5 * uLids.y * ${real(LASHES.veil)} * ( 1.0 - smoothstep( 0.0, ${real(LASHES.fringe)}, lids.x ) );
    image = mix( lid, image * shadow, seen );
  }
  outColor = vec4( image, seen );
}
`;

/* ---------- pass ---------- */

/** Blur radius at full strength, as a share of the shorter screen edge. */
const BLUR_RADIUS = 0.018;
/**
 * Nine taps leave gaps between them, and every star would show as nine stars. Each further round fills the gaps
 * of the one before with the same nine taps, so a star becomes one smooth disc.
 */
const ROUNDS = [
  { size: 1, turn: 0 },
  { size: 0.36, turn: 1.1 },
  { size: 0.13, turn: 2.3 },
] as const;

/**
 * Draws focus and eyelids on the linear HDR picture, before glow and tone mapping. Bright stars then open into
 * discs, and the glow fades behind the lids. It holds graphics memory only while the eyes are not fully open.
 */
export class AwakeningOverlayPass {
  private readonly quad = new FullScreenQuad();
  private readonly uniforms = {
    tImage: { value: null } as IUniform<Texture | null>,
    uFocus: { value: new Vector4(0, 0, 1, 0) },
    uEye: { value: new Vector4(1, 1, 0, 0) },
    uLids: { value: new Vector2() },
  };
  private readonly material = new RawShaderMaterial({
    name: 'awakening',
    glslVersion: GLSL3,
    vertexShader: AWAKENING_VERTEX,
    fragmentShader: AWAKENING_FRAGMENT,
    uniforms: this.uniforms,
    blending: NoBlending,
    depthTest: false,
    depthWrite: false,
  });
  private readonly targets = [0, 1].map((i) => {
    const target = new WebGLRenderTarget(1, 1, { type: HalfFloatType, depthBuffer: false });
    target.texture.name = `awakening-${i}`;
    return target;
  }) as [WebGLRenderTarget, WebGLRenderTarget];
  private open = 1;
  private blur = 0;

  /** False when the eyes are open and sharp. Then the pipeline must leave this pass out. */
  isActive(): boolean {
    return this.open < 1 - OPEN_EPSILON || this.blur > BLUR_EPSILON;
  }

  setState({ eyelidOpen, blurStrength }: Pick<AwakeningOverlayState, 'eyelidOpen' | 'blurStrength'>): void {
    const before = this.isActive();
    this.open = clamp01(eyelidOpen);
    this.blur = clamp01(blurStrength);
    if (before && !this.isActive()) this.release();
  }

  /** Returns the picture through the player's eyes, or `image` itself when there is nothing to draw. */
  apply(renderer: WebGLRenderer, image: WebGLRenderTarget): WebGLRenderTarget {
    if (!this.isActive()) return image;
    const { width, height } = image;
    for (const target of this.targets) target.setSize(width, height);

    const { tImage, uFocus, uEye, uLids } = this.uniforms;
    const shape = eyelidShape(this.open, width / height);
    uEye.value.set(shape.aspect, shape.halfWidth, shape.up, shape.down);
    const radius = this.blur > BLUR_EPSILON ? this.blur * BLUR_RADIUS * Math.min(width, height) : 0;
    const rounds = radius > 0 ? ROUNDS : ROUNDS.slice(0, 1);

    const autoClear = renderer.autoClear;
    renderer.autoClear = false; // every pass writes every pixel
    this.quad.material = this.material;
    let source = image;
    rounds.forEach(({ size, turn }, i) => {
      const last = i === rounds.length - 1;
      tImage.value = source.texture;
      uFocus.value.set((radius * size) / width, (radius * size) / height, Math.cos(turn), Math.sin(turn));
      uLids.value.set(last ? 1 : 0, 0.45 * (1 - ease(this.open, 0.5, 0.95)));
      source = this.targets[i % 2]!;
      renderer.setRenderTarget(source);
      this.quad.render(renderer);
    });
    tImage.value = null;
    renderer.autoClear = autoClear;
    return source;
  }

  /** Builds the shader on a tiny picture while the scene loads, so that the first blink does not stall. */
  prewarm(renderer: WebGLRenderer): void {
    const { open, blur } = this;
    const before = renderer.getRenderTarget();
    const tiny = new WebGLRenderTarget(2, 2, { type: HalfFloatType, depthBuffer: false });
    this.open = 0.5;
    this.blur = 0.5;
    this.apply(renderer, tiny);
    this.open = open;
    this.blur = blur;
    this.release();
    tiny.dispose();
    renderer.setRenderTarget(before);
  }

  dispose(): void {
    this.release();
    this.material.dispose();
    this.quad.dispose();
  }

  /** Frees the pictures. Three.js makes them again if they are drawn to. */
  private release(): void {
    for (const target of this.targets) target.dispose();
  }
}
