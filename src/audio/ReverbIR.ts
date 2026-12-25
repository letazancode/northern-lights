/** Mono samples from -1 to 1. Backed by a plain ArrayBuffer, as `copyToChannel` requires. */
export type Samples = Float32Array<ArrayBuffer>;
/** Returns 0 up to, but not including, 1. */
export type Random = () => number;

/** Repeatable random numbers (mulberry32), so that a seed always gives the same sound. */
export function createRandom(seed: number): Random {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const RT60 = 3;
const DURATION = 3.4;
const FADE_OUT = 0.3;
const TAIL_START = 0.06;
const TAIL_BUILD = 0.12;
const TAIL_LEVEL = 0.16;
const PEAK = 0.9;
/** Cold air and snow take the high frequencies first: the tail closes from 6500 to 700 Hz. */
const BRIGHT_HZ = 6500;
const DARK_HZ = 700;

/** [seconds, level] of the mountain walls. The basin is not symmetric, so the ears differ. */
export const EARLY_REFLECTIONS = {
  left: [[0.065, 1], [0.103, 0.62], [0.148, 0.5], [0.214, 0.34]],
  right: [[0.078, 0.86], [0.121, 0.7], [0.172, 0.42], [0.24, 0.32]],
} as const;

function renderEar(
  sampleRate: number,
  walls: readonly (readonly [number, number])[],
  random: Random,
): Samples {
  const out = new Float32Array(Math.round(sampleRate * DURATION));
  let low = 0;
  let pole = 1;
  let makeUp = 1;
  for (let i = Math.round(sampleRate * TAIL_START); i < out.length; i++) {
    const t = i / sampleRate;
    if (i % 64 === 0 || pole === 1) {
      const hz = BRIGHT_HZ * (DARK_HZ / BRIGHT_HZ) ** (t / DURATION);
      pole = 1 - Math.exp((-2 * Math.PI * hz) / sampleRate);
      // The closing filter removes power. This returns it, so the decay time stays RT60.
      makeUp = Math.sqrt((2 - pole) / pole);
    }
    low += pole * (random() * 2 - 1 - low);
    const build = Math.min(1, (t - TAIL_START) / TAIL_BUILD);
    const end = Math.min(1, (DURATION - t) / FADE_OUT);
    out[i] = low * makeUp * TAIL_LEVEL * build * end * 10 ** ((-3 * t) / RT60);
  }

  // A rock wall is rough: it returns a short burst, not one perfect click.
  const burst = Math.round(sampleRate * 0.005);
  for (const [time, level] of walls) {
    const start = Math.round(time * sampleRate);
    let smooth = 0;
    for (let i = 0; i < burst; i++) {
      smooth += 0.45 * (random() * 2 - 1 - smooth);
      const spike = i === 0 ? 0.9 : 0;
      out[start + i] = out[start + i]! + level * (spike + smooth * Math.exp((-5 * i) / burst));
    }
  }
  return out;
}

/** The echo of a cold mountain amphitheater: separate wall echoes, then a long, darkening tail. */
export function renderAmphitheaterIR(sampleRate: number, seed = 0x1ce): [Samples, Samples] {
  const random = createRandom(seed);
  const left = renderEar(sampleRate, EARLY_REFLECTIONS.left, random);
  const right = renderEar(sampleRate, EARLY_REFLECTIONS.right, random);
  let peak = 0;
  for (const ear of [left, right]) for (const v of ear) peak = Math.max(peak, Math.abs(v));
  // One scale for both ears keeps the left and right balance.
  for (const ear of [left, right]) for (let i = 0; i < ear.length; i++) ear[i]! *= PEAK / peak;
  return [left, right];
}

export function createReverbBuffer(context: BaseAudioContext): AudioBuffer {
  const ears = renderAmphitheaterIR(context.sampleRate);
  const buffer = context.createBuffer(2, ears[0].length, context.sampleRate);
  ears.forEach((ear, channel) => buffer.copyToChannel(ear, channel));
  return buffer;
}
