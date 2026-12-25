/** Seeded, allocation-free noise. The same input gives the same ground on every machine. */

export const clamp01 = (v: number) => (v < 0 ? 0 : v > 1 ? 1 : v);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const smoothstep = (a: number, b: number, v: number) => {
  const t = clamp01((v - a) / (b - a));
  return t * t * (3 - 2 * t);
};

/** Uniform random numbers in [0, 1). */
export function random(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const PERM = new Uint8Array(512);
const GRAD_X = new Float64Array(256);
const GRAD_Y = new Float64Array(256);
{
  const next = random(76_4);
  const order = Array.from({ length: 256 }, (_, i) => i);
  for (let i = 255; i > 0; i--) {
    const j = Math.floor(next() * (i + 1));
    [order[i], order[j]] = [order[j]!, order[i]!];
  }
  for (let i = 0; i < 512; i++) PERM[i] = order[i & 255]!;
  for (let i = 0; i < 256; i++) {
    const angle = (i / 256) * Math.PI * 2;
    GRAD_X[i] = Math.cos(angle);
    GRAD_Y[i] = Math.sin(angle);
  }
}

/** Gradient noise, about -1 to 1. */
export function noise2(x: number, y: number): number {
  const xf = Math.floor(x);
  const yf = Math.floor(y);
  const u = x - xf;
  const v = y - yf;
  const xi = xf & 255;
  const yi = yf & 255;
  const a = PERM[xi]! + yi;
  const b = PERM[xi + 1]! + yi;
  const g00 = PERM[a]!;
  const g10 = PERM[b]!;
  const g01 = PERM[a + 1]!;
  const g11 = PERM[b + 1]!;
  const n00 = GRAD_X[g00]! * u + GRAD_Y[g00]! * v;
  const n10 = GRAD_X[g10]! * (u - 1) + GRAD_Y[g10]! * v;
  const n01 = GRAD_X[g01]! * u + GRAD_Y[g01]! * (v - 1);
  const n11 = GRAD_X[g11]! * (u - 1) + GRAD_Y[g11]! * (v - 1);
  const su = u * u * u * (u * (u * 6 - 15) + 10);
  const sv = v * v * v * (v * (v * 6 - 15) + 10);
  const top = n00 + (n10 - n00) * su;
  return 1.5 * (top + (n01 + (n11 - n01) * su - top) * sv);
}

/** Cheap 3D-ish noise for sculpting closed shapes: three crossed planes. */
export function noise3(x: number, y: number, z: number): number {
  return (noise2(x + 0.37 * z, y - 0.21 * z) + noise2(y + 17.3, z + 0.31 * x) + noise2(z - 41.7, x + 0.27 * y)) / 1.8;
}
