import { lerp, smoothstep } from './noise';
import type { AuroraPhase, AuroraStage } from './types';

/*
 * The aurora as a pure function of time. One cycle is 210 seconds and ends where it began.
 * Lengths are kilometres in the real sky. +Z is south, as on the ground.
 */

export const CYCLE = 210;
/** Iceland's field lines lean 13.6 degrees off vertical, up toward the south. */
export const MAGNETIC_DIP = (76.4 * Math.PI) / 180;
export const CURTAINS = 8;

const STAGES: readonly (readonly [AuroraStage, number])[] = [
  ['arc', 0],
  ['curtains', 45],
  ['rays', 100],
  ['corona', 150],
  ['fading', 190],
];

type Track = readonly (readonly [time: number, value: number])[];

/** Eased value between keys. The last key must equal the first, so that the cycle closes. */
function sample(track: Track, t: number): number {
  let i = 0;
  while (i < track.length - 2 && t >= track[i + 1]![0]) i++;
  const [t0, a] = track[i]!;
  const [t1, b] = track[i + 1]!;
  return lerp(a, b, smoothstep(t0, t1, t));
}

const ENERGY: Track = [[0, 0.34], [22, 0.4], [44, 0.42], [66, 0.62], [98, 0.7], [122, 0.88], [146, 0.86], [164, 1], [182, 0.9], [200, 0.45], [210, 0.34]];
const FOLD: Track = [[0, 0.16], [40, 0.2], [64, 0.62], [100, 0.78], [126, 1], [165, 1], [186, 0.8], [204, 0.24], [210, 0.16]];
const RAY: Track = [[0, 0.16], [40, 0.22], [62, 0.7], [100, 0.82], [124, 1], [184, 1], [203, 0.34], [210, 0.16]];
const MAGENTA: Track = [[0, 0], [96, 0], [112, 0.8], [132, 0.9], [150, 0.85], [166, 1], [184, 0.55], [194, 0], [210, 0]];
const CRIMSON: Track = [[0, 0.12], [45, 0.16], [80, 0.55], [120, 0.7], [165, 1], [190, 0.75], [210, 0.12]];
const CORONA: Track = [[0, 0], [128, 0], [152, 0.5], [166, 1], [182, 0.85], [197, 0], [210, 0]];

type Four = readonly [number, number, number, number];

/** One sheet. No two sheets share a path, a height, a speed or a brightness curve. */
export interface CurtainPlan {
  /** Kilometres south of the viewer at the base of the sheet. A sheet at -24 stands overhead. */
  readonly z: Track;
  /** Brightness before the pulse. */
  readonly gain: Track;
  /** Slow swell of the brightness: whole swells in each cycle, depth, phase. */
  readonly pulse: readonly [turns: number, depth: number, phase: number];
  readonly tilt: number;
  readonly bow: number;
  /** Middle and half length of the lit part. The mesh itself goes on past the horizon. */
  readonly centre: number;
  readonly span: number;
  /** Folds: wavelength and height in km, and whole turns in each cycle (minus drifts east). */
  readonly wave: Four;
  readonly size: Four;
  readonly turns: Four;
  readonly fold: number;
  /** Height of the lower edge, softness of that edge, height of the rays, width of the rays. */
  readonly hem: number;
  readonly soft: number;
  readonly tall: number;
  readonly grain: number;
  /** Cells that broad, middle, fine and hair rays cross in each cycle (minus runs east). */
  readonly rays: Four;
  /** Share of the ray contrast and of the magenta fringe. */
  readonly contrast: number;
  readonly fringe: number;
  /** Slow turn of the whole sheet across the compass: whole swings in each cycle, slope, phase. */
  readonly swing: readonly [turns: number, slope: number, phase: number];
  /** Bright knots and dark breaks: km for each radian, whole turns of the two waves in each cycle, phase. */
  readonly knot: Four;
  /** Ripples that race along the sheet: launches in each cycle, phase (0 to 1), km each second (minus runs west), strength. */
  readonly surge: Four;
  /** Spiral curls: spacing in km, spacings that they drift in each cycle, times that they tighten, greatest turn in radians. */
  readonly curl: Four;
}

export const PLANS: readonly CurtainPlan[] = [
  // The arc that is there from the first frame. It never leaves, and drifts slowly east.
  {
    z: [[0, -226], [45, -216], [80, -196], [140, -164], [186, -186], [210, -226]],
    gain: [[0, 0.36], [30, 0.42], [52, 0.6], [84, 0.46], [118, 0.62], [150, 0.34], [176, 0.26], [196, 0.34], [210, 0.36]],
    pulse: [3, 0.12, 0.4], tilt: 0.05, bow: 84, centre: -30, span: 900, fold: 0.9,
    wave: [410, 173, 67, 23], size: [28, 13, 3.6, 0.5], turns: [-1, -2, 3, -6],
    hem: 100, soft: 1, tall: 1, grain: 1, rays: [-31, -67, -127, -211], contrast: 0.85, fringe: 0.2,
    swing: [1, 0.05, 1.1], knot: [27, 4, -7, 0.6], surge: [23, 0.7, 11, 0.8], curl: [158, -5, 13, 2.4],
  },
  // Far, high and soft, mostly over the north-west.
  {
    z: [[0, -470], [100, -420], [210, -470]],
    gain: [[0, 0.09], [38, 0.2], [74, 0.34], [108, 0.2], [140, 0.36], [180, 0.2], [210, 0.09]],
    pulse: [2, 0.15, 2.1], tilt: -0.09, bow: 40, centre: -260, span: 700, fold: 0.8,
    wave: [620, 260, 97, 41], size: [34, 16, 4, 0.5], turns: [1, -1, -2, 4],
    hem: 117, soft: 3, tall: 1.5, grain: 2.1, rays: [17, -37, 71, 131], contrast: 0.35, fringe: 0,
    swing: [2, 0.04, 4.0], knot: [44, -3, 5, 2.9], surge: [17, 0.35, -13, 0.5], curl: [240, 3, 9, 1.6],
  },
  // Low and crisp in the west.
  {
    z: [[0, -158], [46, -158], [100, -118], [150, -80], [210, -158]],
    gain: [[0, 0], [42, 0], [62, 0.62], [92, 0.78], [120, 0.42], [146, 0.6], [172, 0.3], [194, 0], [210, 0]],
    pulse: [5, 0.14, 1.2], tilt: 0.24, bow: 30, centre: -190, span: 420, fold: 1.1,
    wave: [212, 104, 44, 17], size: [17, 8, 2.6, 0.6], turns: [2, -3, -4, 7],
    hem: 95, soft: 0.8, tall: 0.85, grain: 0.9, rays: [47, 103, -173, 241], contrast: 1, fringe: 0.5,
    swing: [2, 0.09, 0.2], knot: [21, -5, 8, 4.1], surge: [26, 0.75, 10, 1], curl: [118, 7, 15, 2.5],
  },
  // High middle of the sky: wide, gentle folds that move slowly west.
  {
    z: [[0, -112], [58, -112], [104, -72], [152, -40], [210, -112]],
    gain: [[0, 0], [58, 0], [88, 0.5], [116, 0.74], [142, 0.5], [166, 0.66], [196, 0], [210, 0]],
    pulse: [4, 0.18, 3.3], tilt: -0.2, bow: 20, centre: 210, span: 460, fold: 1,
    wave: [480, 205, 81, 33], size: [34, 10, 2, 0.3], turns: [1, 2, -1, -5],
    hem: 109, soft: 2, tall: 1.3, grain: 1.6, rays: [23, 53, 97, -149], contrast: 0.6, fringe: 0.1,
    swing: [3, 0.07, 2.4], knot: [31, 3, 7, 1.7], surge: [19, 0.1, -12, 0.8], curl: [152, -6, 13, 2.2],
  },
  // The surge: near, low, tightly folded, with quick rays and most of the magenta.
  {
    z: [[0, -76], [82, -76], [122, -26], [160, 4], [210, -76]],
    gain: [[0, 0], [80, 0], [102, 0.7], [118, 0.95], [136, 0.6], [158, 0.8], [180, 0.35], [193, 0], [210, 0]],
    pulse: [11, 0.18, 0], tilt: 0.14, bow: 18, centre: 40, span: 330, fold: 1.15,
    wave: [190, 83, 36, 14.5], size: [14, 7, 3.4, 0.8], turns: [-2, -5, 8, -11],
    hem: 92.5, soft: 0.7, tall: 1.1, grain: 0.75, rays: [-83, -149, -251, -331], contrast: 1, fringe: 1,
    swing: [2, 0.12, 5.1], knot: [17, 7, -11, 5.3], surge: [31, 0.5, 13, 1.2], curl: [92, 11, 19, 2.8],
  },
  {
    z: [[0, 24], [104, 24], [150, 70], [170, 84], [210, 24]],
    gain: [[0, 0], [104, 0], [130, 0.5], [154, 0.7], [174, 0.48], [198, 0], [210, 0]],
    pulse: [6, 0.16, 4.4], tilt: -0.3, bow: 10, centre: -150, span: 340, fold: 1,
    wave: [350, 142, 58, 27], size: [28, 8, 2.2, 0.5], turns: [1, -4, 2, 5],
    hem: 113, soft: 2.4, tall: 1.2, grain: 1.35, rays: [29, -61, 109, 163], contrast: 0.5, fringe: 0.1,
    swing: [3, 0.08, 0.9], knot: [25, -6, 5, 3.4], surge: [22, 0.8, -10, 0.9], curl: [131, 8, 14, 2.4],
  },
  {
    z: [[0, 92], [132, 90], [165, 146], [210, 92]],
    gain: [[0, 0], [132, 0], [152, 0.42], [170, 0.62], [185, 0.4], [199, 0], [210, 0]],
    pulse: [8, 0.15, 5.2], tilt: 0.18, bow: -20, centre: 160, span: 380, fold: 0.95,
    wave: [290, 121, 52, 19.5], size: [21, 8.5, 2.5, 0.6], turns: [-1, 3, -5, 9],
    hem: 104, soft: 1.4, tall: 0.9, grain: 1.1, rays: [-53, 89, -157, 227], contrast: 0.8, fringe: 0.25,
    swing: [2, 0.1, 3.6], knot: [23, 5, -9, 0.2], surge: [25, 0.25, 9, 0.9], curl: [109, -9, 16, 2.7],
  },
  // Crosses the magnetic zenith at a steep angle to the rest.
  {
    z: [[0, 2], [140, 2], [168, 32], [210, 2]],
    gain: [[0, 0], [140, 0], [160, 0.72], [172, 0.8], [186, 0.4], [197, 0], [210, 0]],
    pulse: [9, 0.14, 2.7], tilt: 0.55, bow: 0, centre: 10, span: 240, fold: 1.2,
    wave: [225, 92, 39, 16], size: [16, 7.5, 2.8, 0.7], turns: [2, 4, -7, -10],
    hem: 97.5, soft: 1.1, tall: 1.05, grain: 0.85, rays: [71, -113, 193, -269], contrast: 0.9, fringe: 0.6,
    swing: [3, 0.1, 1.9], knot: [19, -8, 9, 2.2], surge: [28, 0.6, -12, 1], curl: [101, 10, 17, 1.8],
  },
];

export interface AuroraState {
  /** Seconds into the cycle. */
  time: number;
  energy: number;
  magenta: number;
  crimson: number;
  corona: number;
  /** Eight sheets of [z, tilt, bow, lit half length], [centre, fold, gain, ray contrast]. */
  readonly shape: Float32Array;
  readonly look: Float32Array;
}

export const createAuroraState = (): AuroraState => ({
  time: 0,
  energy: 0,
  magenta: 0,
  crimson: 0,
  corona: 0,
  shape: new Float32Array(CURTAINS * 4),
  look: new Float32Array(CURTAINS * 4),
});

export function evaluateAurora(elapsed: number, state: AuroraState): AuroraState {
  const t = ((elapsed % CYCLE) + CYCLE) % CYCLE;
  state.time = t;
  // A slow breath, 7 whole swells in each cycle.
  const breath = 1 + 0.06 * Math.sin((2 * Math.PI * 7 * t) / CYCLE);
  state.energy = sample(ENERGY, t) * breath;
  state.magenta = sample(MAGENTA, t);
  state.crimson = sample(CRIMSON, t);
  state.corona = sample(CORONA, t);
  const fold = sample(FOLD, t);
  const ray = sample(RAY, t);
  PLANS.forEach((plan, i) => {
    const [turns, depth, phase] = plan.pulse;
    const swell = 1 + depth * Math.sin((2 * Math.PI * turns * t) / CYCLE + phase);
    const [swings, slope, start] = plan.swing;
    const tilt = plan.tilt + slope * fold * Math.sin((2 * Math.PI * swings * t) / CYCLE + start);
    state.shape.set([sample(plan.z, t), tilt, plan.bow, plan.span], i * 4);
    state.look.set([plan.centre, plan.fold * fold, sample(plan.gain, t) * swell, plan.contrast * ray], i * 4);
  });
  return state;
}

export function auroraPhase(elapsed: number): AuroraPhase {
  const t = ((elapsed % CYCLE) + CYCLE) % CYCLE;
  let i = STAGES.length - 1;
  while (t < STAGES[i]![1]) i--;
  const [stage, start] = STAGES[i]!;
  const end = STAGES[i + 1]?.[1] ?? CYCLE;
  return { stage, progress: (t - start) / (end - start), intensity: Math.min(1, sample(ENERGY, t)) };
}
