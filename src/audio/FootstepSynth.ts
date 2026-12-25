import { MOVEMENT } from '../config';
import type { Footstep, SurfaceType } from '../world/types';
import type { Random, Samples } from './ReverbIR';

/** Every step changes pitch, level and timing by up to this part, so that no two are the same. */
export const STEP_JITTER = 0.12;
export const STEP_PAN = 0.12;
export const STEP_PEAK = 0.8;
const SPLASH_DEPTH = 0.02;

export const clamp = (v: number, min: number, max: number) => Math.min(max, Math.max(min, v));
export const between = (random: Random, min: number, max: number) => min + (max - min) * random();

/** Band-pass filter with 0 dB at its centre. It uses the same formula as `BiquadFilterNode`. */
export function bandpass(samples: Samples, hz: number, q: number, sampleRate: number): Samples {
  const w = (2 * Math.PI * Math.min(hz, sampleRate * 0.45)) / sampleRate;
  const alpha = Math.sin(w) / (2 * q);
  const b = alpha / (1 + alpha);
  const a1 = (-2 * Math.cos(w)) / (1 + alpha);
  const a2 = (1 - alpha) / (1 + alpha);
  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i]!;
    const y = b * (x - x2) - a1 * y1 - a2 * y2;
    x2 = x1;
    x1 = x;
    y2 = y1;
    y1 = y;
    samples[i] = y;
  }
  return samples;
}

export interface Hit {
  /** Start and length in seconds. */
  at: number;
  length: number;
  /** Peak level. */
  level: number;
  /** Part of the length that the sound takes to rise. */
  attack: number;
}

/** 0 at both ends, so a hit never clicks. It falls by 40 dB along the way. */
function envelope(part: number, attack: number): number {
  if (part < attack) return Math.sin((part / attack) * Math.PI * 0.5);
  const fall = (part - attack) / (1 - attack);
  return Math.exp(-4.6 * fall) * Math.min(1, (1 - fall) * 10);
}

/** Adds a burst of noise that keeps to the band from `low` to `high` hertz. */
export function addBurst(
  out: Samples,
  sampleRate: number,
  random: Random,
  hit: Hit,
  low: number,
  high: number,
): void {
  const burst = new Float32Array(Math.max(8, Math.round(hit.length * sampleRate)));
  for (let i = 0; i < burst.length; i++) burst[i] = random() * 2 - 1;
  const centre = Math.sqrt(low * high);
  const q = centre / (high - low);
  bandpass(bandpass(burst, centre, q, sampleRate), centre, q, sampleRate);
  let peak = 1e-9;
  for (let i = 0; i < burst.length; i++) {
    burst[i]! *= envelope(i / (burst.length - 1), hit.attack);
    peak = Math.max(peak, Math.abs(burst[i]!));
  }
  const start = Math.round(hit.at * sampleRate);
  const end = Math.min(burst.length, out.length - start);
  for (let i = 0; i < end; i++) out[start + i]! += (burst[i]! / peak) * hit.level;
}

/** Adds a low, falling tone: the weight of a heel. */
export function addThump(out: Samples, sampleRate: number, hit: Hit, hz: number): void {
  const length = Math.round(hit.length * sampleRate);
  const start = Math.round(hit.at * sampleRate);
  let phase = 0;
  for (let i = 0; i < length && start + i < out.length; i++) {
    const part = i / (length - 1);
    out[start + i]! += Math.sin(phase) * envelope(part, hit.attack) * hit.level;
    phase += (2 * Math.PI * hz * (1 - 0.25 * part)) / sampleRate;
  }
}

/** Scales the samples down, only when they pass `limit`. */
export function limitPeak(samples: Samples, limit: number): Samples {
  let peak = 0;
  for (const v of samples) peak = Math.max(peak, Math.abs(v));
  if (peak > limit) for (let i = 0; i < samples.length; i++) samples[i]! *= limit / peak;
  return samples;
}

interface Layer {
  kind: 'thump' | 'burst' | 'grains';
  /** Hertz. A thump and each grain take one pitch from this range. A burst fills it. */
  low: number;
  high: number;
  /** Milliseconds. Grains start at random times inside `spread`. */
  at: number;
  length: number;
  spread?: number;
  count?: readonly [number, number];
  level: number;
  attack: number;
}

/** What each ground sounds like under a boot. Heel first, then what the sole moves. */
export const STEP_LAYERS: Readonly<Record<SurfaceType, readonly Layer[]>> = {
  'wet-sand': [
    { kind: 'thump', low: 75, high: 135, at: 0, length: 95, level: 0.42, attack: 0.08 },
    { kind: 'burst', low: 1200, high: 3100, at: 18, length: 110, level: 0.13, attack: 0.3 },
  ],
  'black-sand': [
    { kind: 'thump', low: 98, high: 122, at: 0, length: 70, level: 0.26, attack: 0.08 },
    { kind: 'burst', low: 1400, high: 3400, at: 8, length: 100, level: 0.09, attack: 0.25 },
    { kind: 'grains', low: 1880, high: 3700, at: 4, length: 16, spread: 85, count: [4, 7], level: 0.17, attack: 0.08 },
  ],
  gravel: [
    { kind: 'thump', low: 98, high: 122, at: 0, length: 60, level: 0.22, attack: 0.08 },
    { kind: 'grains', low: 1900, high: 4200, at: 2, length: 24, spread: 85, count: [5, 7], level: 0.36, attack: 0.03 },
  ],
  snow: [
    { kind: 'burst', low: 2200, high: 6200, at: 0, length: 25, level: 0.3, attack: 0.05 },
    { kind: 'burst', low: 650, high: 1550, at: 16, length: 90, level: 0.32, attack: 0.22 },
  ],
  rock: [
    { kind: 'burst', low: 280, high: 620, at: 0, length: 35, level: 0.42, attack: 0.05 },
    { kind: 'burst', low: 3000, high: 5000, at: 22, length: 60, level: 0.06, attack: 0.3 },
  ],
  ice: [
    { kind: 'thump', low: 720, high: 860, at: 0, length: 35, level: 0.24, attack: 0.04 },
    { kind: 'burst', low: 480, high: 950, at: 0, length: 35, level: 0.24, attack: 0.05 },
    { kind: 'burst', low: 3400, high: 5000, at: 14, length: 45, level: 0.09, attack: 0.15 },
  ],
  water: [
    { kind: 'burst', low: 350, high: 1600, at: 0, length: 140, level: 0.3, attack: 0.35 },
  ],
};

const SPLASH: Layer = {
  kind: 'burst', low: 700, high: 2400, at: 25, length: 120, level: 0.12, attack: 0.25,
};

export type StepInput = Pick<Footstep, 'foot' | 'surface' | 'waterDepth' | 'speed'>;

export interface FootstepSound {
  samples: Samples;
  /** -1 is left and 1 is right. */
  pan: number;
}

/** Makes one new footstep. Loudness follows the walking speed and the water depth. */
export function renderFootstep(step: StepInput, sampleRate: number, random: Random): FootstepSound {
  const vary = () => 1 + between(random, -STEP_JITTER, STEP_JITTER);
  const pitch = vary();
  const wade = clamp(step.waterDepth / 0.28, 0, 1);
  // Full at a run. The root keeps a walk close to that, and a run never gets louder than the peak limit allows.
  const effort = 0.6 + 0.4 * Math.sqrt(clamp(step.speed / MOVEMENT.runSpeed, 0, 1));
  const gain = vary() * effort * (step.surface === 'water' ? 0.7 + 0.5 * wade : 1);

  const layers = [...STEP_LAYERS[step.surface]];
  if (step.surface === 'wet-sand' && step.waterDepth > SPLASH_DEPTH) layers.push(SPLASH);

  const out = new Float32Array(Math.round(sampleRate * 0.24));
  for (const layer of layers) {
    const low = layer.low * pitch;
    const high = layer.high * pitch;
    const count = layer.count ? Math.floor(between(random, layer.count[0], layer.count[1] + 1)) : 1;
    for (let i = 0; i < count; i++) {
      // Grains stay in order but fall at uneven times.
      const spread = ((layer.spread ?? 0) * (i + 0.85 * random())) / count;
      const hit: Hit = {
        at: (layer.at * vary() + spread) / 1000,
        length: (layer.length * vary()) / 1000,
        level: layer.level * gain * (layer.kind === 'grains' ? between(random, 0.45, 1) : 1),
        attack: layer.attack,
      };
      if (layer.kind === 'thump') addThump(out, sampleRate, hit, between(random, low, high));
      else if (layer.kind === 'burst') addBurst(out, sampleRate, random, hit, low, high);
      else {
        const centre = between(random, low, high);
        addBurst(out, sampleRate, random, hit, centre * 0.85, centre * 1.18);
      }
    }
  }
  return {
    samples: limitPeak(out, STEP_PEAK),
    pan: step.foot === 'left' ? -STEP_PAN : STEP_PAN,
  };
}
