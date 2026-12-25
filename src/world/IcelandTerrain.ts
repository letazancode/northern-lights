import { Vector3 } from 'three';
import type { ErodedTerrainData } from './ErodedTerrainData';
import { clamp01, noise2, smoothstep } from './noise';
import type { SurfaceType, TerrainSampler } from './types';

/*
 * One analytic height field for the whole 360-degree basin. North is -Z.
 * The lagoon fills the middle, the black beach lies on the south shore, and hand-placed ridge
 * lines form the peaks. Baked erosion and carved meltwater (ErodedTerrainData) come on top when they are attached.
 * Without them, TerrainErosion adds fine gullies on the graphics card, only where nobody walks. A low volcanic ridge climbs from the south-east
 * beach to an overlook on a cliff, and comes back down to the sand on its lagoon side. The way up runs in a
 * fractured cleft, and its walls hide the lagoon until the last steps to the overlook. Low wind dunes cover
 * the back of the beach. In the south-west a shallow tarn lies in a hollow between them, beside a broken
 * headland that carries one end of the sea-arch. In the south, two cusped storm berms cross the beach, braided
 * meltwater comes down between the dunes, and a wave-cut basalt bench stands far behind them, beside a low pass.
 */

export const LAGOON = { x: 0, z: -112, rx: 190, rz: 137 };
export const MAX_WADE_DEPTH = 0.28;
/** Top of the mirror-wet sand. */
export const WET_LINE = 0.28;
/**
 * Backstops of the walk. `BoundaryRocks`, the cliffs and the deep water stop a walker before them.
 * `WALK_INLAND` is in metres from the waterline. The ridge reaches farther.
 */
const WALK_INLAND = 108;
/** Steeper ground is a cliff. The same limit as the player motor. */
const WALK_NORMAL_Y = Math.cos((38 * Math.PI) / 180);
const WALK_NORTH = -38;
const DRY_INLAND = 26; // metres from the waterline where no hollow can hold water
const NORMAL_SPAN = 0.25; // half of the 0.5 m footprint
const KNOWN = 128; // normals to remember

/** Beach profile: metres inland from the waterline, then height. */
const PROFILE: readonly (readonly [number, number])[] = [
  [-170, -9],
  [-70, -5.2],
  [-26, -1.9],
  [-8, -0.36],
  [0, 0],
  [9, 0.24],
  [22, 0.95],
  [38, 1.75],
  [50, 2.95],
  [62, 3.4],
  [80, 5],
  [130, 9.5],
  [240, 19],
  [900, 40],
];

/**
 * How a mountain is built. `cap` is the half-width of a flat crest, `spread` the base half-width per
 * metre of crest, `rugged` the strength of crags and gullies, `layered` the strength of lava steps.
 */
interface Landform {
  readonly cap: number;
  readonly spread: number;
  readonly rugged: number;
  readonly layered: number;
  /** Height share at a share of the way from the foot (0) to the crest (1). */
  readonly face: (q: number) => number;
}

/** Gabbro: steep under the crest, easing into a scree apron. */
const gabbro = (spread: number, cap = 0): Landform => ({ cap, spread, rugged: 1, layered: 0, face: (q) => q * Math.sqrt(q) });
/** Lava pile: flat top, cliff bands, straight scree below. */
const lava = (spread: number, cap: number): Landform => ({ cap, spread, rugged: 0.38, layered: 1, face: (q) => q * (0.72 + 0.28 * q) });
/** Old, ice-worn hills. */
const worn = (spread: number, cap = 0): Landform => ({ cap, spread, rugged: 0.34, layered: 0, face: (q) => q * q * (3 - 2 * q) });

/** Crest lines as [x, z, crest height]. */
const RIDGES: readonly { readonly form: Landform; readonly points: readonly (readonly [number, number, number])[] }[] = [
  // North: the hero massif. A long shoulder climbs to a twin horn that breaks off steeply to the east.
  {
    form: gabbro(1.08, 5),
    points: [
      [-312, -424, 58],
      [-268, -458, 84],
      [-226, -478, 116],
      [-184, -486, 119],
      [-150, -492, 134],
      [-112, -498, 154],
      [-82, -496, 143],
      [-48, -492, 144],
      [-14, -492, 104],
      [28, -500, 62],
    ],
  },
  { form: gabbro(0.92), points: [[-112, -498, 151], [-92, -456, 116], [-60, -414, 70], [-44, -372, 32], [-46, -338, 10]] },
  { form: gabbro(0.86), points: [[-205, -482, 114], [-228, -432, 66], [-216, -384, 24]] },
  // A cirque and a wide glacial saddle, then a second, blunt massif that sinks slowly to the east.
  {
    form: gabbro(1.2, 13),
    points: [
      [28, -500, 62],
      [78, -508, 70],
      [116, -500, 108],
      [152, -494, 128],
      [196, -486, 121],
      [246, -468, 92],
      [300, -438, 66],
    ],
  },
  { form: gabbro(1.0, 4), points: [[162, -494, 124], [186, -444, 90], [224, -398, 46], [236, -362, 14]] },
  { form: gabbro(0.84), points: [[112, -500, 104], [96, -456, 62], [102, -412, 24]] },
  // West: one long lava tableland with a blunt prow at each end, then a valley, then a lone horn.
  {
    form: lava(0.98, 34),
    points: [
      [-312, -424, 58],
      [-392, -336, 92],
      [-436, -262, 108],
      [-458, -178, 112],
      [-452, -98, 106],
    ],
  },
  { form: lava(0.9, 12), points: [[-436, -256, 106], [-384, -238, 82], [-350, -232, 44]] },
  { form: worn(1.4), points: [[-452, -98, 74], [-486, -18, 50], [-470, 50, 62]] },
  { form: { ...lava(1.02, 3), rugged: 0.62, layered: 0.8 }, points: [[-452, 58, 84], [-432, 92, 117], [-440, 126, 88]] },
  // It sinks to a low sea pass in the south-west, so that sky stands in the opening of the arch.
  // These heights stand on the plain, which is itself about 24 m high there.
  { form: worn(1.45, 6), points: [[-440, 126, 86], [-438, 160, 40], [-424, 208, 9], [-372, 280, 3]] },
  // East: lava headlands that step back one behind the other, above low valleys.
  { form: worn(1.5), points: [[300, -438, 66], [408, -372, 74], [520, -250, 78], [548, -60, 76], [546, 120, 74], [470, 250, 58]] },
  { form: lava(0.94, 20), points: [[520, -262, 94], [452, -252, 96], [398, -238, 78]] },
  { form: lava(0.94, 32), points: [[560, -112, 100], [488, -92, 122], [422, -62, 110]] },
  { form: worn(1.2, 14), points: [[496, -80, 100], [522, 8, 88], [520, 92, 84]] },
  { form: lava(0.98, 18), points: [[548, 92, 80], [478, 118, 88], [424, 152, 62]] },
  // South: soft dark hills in two rows, and a wide pass toward the sea.
  { form: worn(1.75, 8), points: [[-372, 280, 3], [-292, 356, 5], [-196, 392, 25], [-92, 398, 27]] },
  { form: worn(1.6, 10), points: [[-250, 470, 66], [-150, 486, 76], [-58, 482, 52], [34, 480, 36], [120, 474, 40]] },
  { form: worn(1.8, 8), points: [[120, 474, 40], [196, 438, 62], [282, 398, 74], [372, 334, 60], [470, 250, 58]] },
];

interface Segment {
  x: number;
  z: number;
  dx: number;
  dz: number;
  inverse: number;
  from: number;
  rise: number;
  form: Landform;
}

const SEGMENTS: readonly Segment[] = RIDGES.flatMap(({ form, points }) =>
  points.slice(1).map((end, i) => {
    const start = points[i]!;
    const dx = end[0] - start[0];
    const dz = end[1] - start[1];
    return {
      x: start[0],
      z: start[1],
      dx,
      dz,
      inverse: 1 / (dx * dx + dz * dz),
      from: start[2],
      rise: end[2] - start[2],
      form,
    };
  }),
);

/** Cubic through the profile points that never overshoots, so the beach has no false pools. */
const TANGENTS = PROFILE.map((_, i) => {
  const slope = (a: number) => (PROFILE[a + 1]![1] - PROFILE[a]![1]) / (PROFILE[a + 1]![0] - PROFILE[a]![0]);
  if (i === 0) return slope(0);
  if (i === PROFILE.length - 1) return slope(i - 1);
  const left = slope(i - 1);
  const right = slope(i);
  return left * right <= 0 ? 0 : (2 * left * right) / (left + right);
});

function profile(shore: number): number {
  const last = PROFILE.length - 1;
  if (shore <= PROFILE[0]![0]) return PROFILE[0]![1];
  if (shore >= PROFILE[last]![0]) return PROFILE[last]![1];
  let i = 0;
  while (shore > PROFILE[i + 1]![0]) i++;
  const [x0, y0] = PROFILE[i]!;
  const [x1, y1] = PROFILE[i + 1]!;
  const h = x1 - x0;
  const t = (shore - x0) / h;
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    (2 * t3 - 3 * t2 + 1) * y0 +
    (t3 - 2 * t2 + t) * h * TANGENTS[i]! +
    (3 * t2 - 2 * t3) * y1 +
    (t3 - t2) * h * TANGENTS[i + 1]!
  );
}

/** Basalt headland at the east end of the beach. */
export const HEADLAND = { x: 101, z: 14, height: 4.7 };

/** Metres of bare basalt that the headland adds. */
export function headland(x: number, z: number): number {
  const dx = x - HEADLAND.x;
  const dz = z - HEADLAND.z;
  const d = Math.hypot(dx * 0.92, dz * 0.74) + 2.4 * noise2(x * 0.11, z * 0.11);
  return (HEADLAND.height + 0.35 * noise2(x * 0.3, z * 0.3)) * (1 - smoothstep(7, 21, d));
}

/** Metres inland from the waterline. Negative is in the lagoon. */
export function shoreDistance(x: number, z: number): number {
  const dx = x - LAGOON.x;
  const dz = z - LAGOON.z;
  const r = Math.hypot(dx, dz);
  const ring = Math.hypot(dx / LAGOON.rx, dz / LAGOON.rz);
  const base = ring < 1e-6 ? -LAGOON.rz : r - r / ring;
  const bay = 9 * Math.exp(-(((x + 5) / 17) ** 2) - ((z - 34) / 16) ** 2);
  return base - bay + 8 * noise2(x * 0.013 + 3.1, z * 0.013) + 2.6 * noise2(x * 0.047, z * 0.047 + 9.4);
}

export interface MountainForm {
  /** Metres that the peaks add. 0 on the basin floor. */
  height: number;
  /** Strength of crags and gullies, 0 to 1. */
  rugged: number;
  /** Strength of level lava steps, 0 to 1. */
  layered: number;
}

const LAVA_STEP = 17; // metres from one cliff band to the next

/** Writes into `target`, because the maps ask for a very large number of points. */
export function mountainForm(x: number, z: number, target: MountainForm): MountainForm {
  target.height = 0;
  target.rugged = 0;
  target.layered = 0;
  if (x * x + (z + 30) ** 2 < 225 * 225) return target; // no ridge reaches the basin floor
  const wx = x + 15 * noise2(x * 0.011 + 5, z * 0.011) + 4 * noise2(x * 0.034, z * 0.034 + 8);
  const wz = z + 15 * noise2(x * 0.011, z * 0.011 + 31) + 4 * noise2(x * 0.034 + 13, z * 0.034);
  let height = 0;
  let rugged = 0;
  let layered = 0;
  for (const s of SEGMENTS) {
    const px = wx - s.x;
    const pz = wz - s.z;
    const t = clamp01((px * s.dx + pz * s.dz) * s.inverse);
    const crest = s.from + s.rise * t;
    const d2 = (px - s.dx * t) ** 2 + (pz - s.dz * t) ** 2;
    const away = Math.max(0, Math.sqrt(d2 + 49) - 7 - s.form.cap); // worn, not needle-sharp
    const q = 1 - away / (crest * s.form.spread);
    if (q <= 0) continue;
    const h = crest * s.form.face(q);
    // Smooth union, so that faces meet in valleys and not in creases.
    const k = 7;
    const mix = clamp01(0.5 + (0.5 * (h - height)) / k);
    height = height + (h - height) * mix + k * mix * (1 - mix) * (height > 0 ? 1 : 0);
    rugged += (s.form.rugged - rugged) * mix;
    layered += (s.form.layered - layered) * mix;
  }
  if (height <= 0) return target;
  const crags = 9 * noise2(x * 0.021, z * 0.021) + 5 * (0.5 - Math.abs(noise2(x * 0.043, z * 0.043)));
  height += crags * smoothstep(12, 90, height) * (0.25 + 0.75 * rugged);
  if (layered > 0) {
    // Each lava flow ends in a cliff with a bench of scree on top. The flows are not quite level.
    const tilt = 0.9 * noise2(x * 0.0042 + 20, z * 0.0042);
    const flow = height / LAVA_STEP + tilt;
    const part = flow - Math.floor(flow);
    const stepped = (Math.floor(flow) + 0.42 * part + 0.58 * smoothstep(0.5, 0.92, part) - tilt) * LAVA_STEP;
    const whole = 0.55 + 0.45 * smoothstep(-0.25, 0.35, noise2(x * 0.012 + 40, z * 0.012));
    height += (stepped - height) * layered * whole * smoothstep(8, 30, height);
  }
  target.height = Math.max(0, height);
  target.rugged = rugged;
  target.layered = layered;
  return target;
}

const form: MountainForm = { height: 0, rugged: 0, layered: 0 };

/** Metres that the peaks add. 0 on the basin floor. */
export function mountainHeight(x: number, z: number): number {
  return mountainForm(x, z, form).height;
}

/**
 * The walkable ridge as a loop: beach, overlook, and back to the beach on the lagoon side.
 * [x, z, height of the path, half-width of the path, run for each metre of drop inside the loop, and outside].
 */
export const RIDGE_LOOP: readonly (readonly [number, number, number, number, number, number])[] = [
  [58, 56, 1.8, 9, 3, 3],
  [90, 93, 5.9, 9, 2.6, 3],
  [129, 103, 10.4, 9, 1.9, 2.8],
  [168, 106, 13.2, 9, 1.6, 2.5],
  [204, 90, 15.4, 9.5, 1.6, 2.3], // from here the cleft climbs steadily
  [214, 53, 23.2, 10, 1.6, 2.0],
  [176, 36, 33.0, 14, 1.7, 1.15], // the overlook
  [160, 56, 26.4, 9, 1.7, 0.95],
  [130, 57, 18.0, 8.5, 1.8, 1.0],
  [102, 53, 9.2, 8.5, 2.2, 1.3],
  [76, 47, 2.0, 9, 3, 3],
];
/** Index of the overlook in RIDGE_LOOP. */
export const RIDGE_TOP = 6;

const RIDGE_BLEND = 9; // metres over which values along the path melt together
const RIDGE_BOX = { x0: 20, x1: 300, z0: -40, z1: 200 };
const STEP_SIZE = 8; // x, z, crest, half, inside, outside, and the direction of the path
/** Points along the loop, about 7 m apart, in one flat list because every step of a walk reads it. */
const RIDGE_STEPS = Float64Array.from(
  RIDGE_LOOP.slice(1).flatMap((end, i) => {
    const start = RIDGE_LOOP[i]!;
    const length = Math.hypot(end[0] - start[0], end[1] - start[1]);
    const count = Math.ceil(length / 7);
    const last = i === RIDGE_LOOP.length - 2 ? 1 : 0;
    return Array.from({ length: count + last }, (_, k) => [
      ...start.map((v, axis) => v + ((end[axis]! - v) * k) / count),
      (end[0] - start[0]) / length,
      (end[1] - start[1]) / length,
    ]).flat();
  }),
);

/** Each straight part of the loop: x, z, dx, dz and 1 / length squared. */
const RIDGE_LINES = Float64Array.from(
  RIDGE_LOOP.slice(1).flatMap(([x, z], i) => {
    const [ax, az] = RIDGE_LOOP[i]!;
    return [ax, az, x - ax, z - az, 1 / ((x - ax) ** 2 + (z - az) ** 2)];
  }),
);

export interface RidgeForm {
  /** 1 on the path and the overlook, 0 off the ridge. */
  share: number;
  /** Height of the crest beside this point. */
  crest: number;
  /** Metres from the middle of the path. */
  away: number;
  /** Metres past the foot of the ridge. 0 or less where the ridge shapes the ground. */
  gap: number;
}

/** The ridge near a point. `floor` is the height of the ground without it. */
export function ridgeForm(x: number, z: number, floor: number, target: RidgeForm): RidgeForm {
  target.share = 0;
  target.crest = floor;
  target.away = target.gap = Infinity;
  if (x < RIDGE_BOX.x0 || x > RIDGE_BOX.x1 || z < RIDGE_BOX.z0 || z > RIDGE_BOX.z1) return target;
  let nearest = Infinity;
  for (let i = 0; i < RIDGE_LINES.length; i += 5) {
    const px = x - RIDGE_LINES[i]!;
    const pz = z - RIDGE_LINES[i + 1]!;
    const dx = RIDGE_LINES[i + 2]!;
    const dz = RIDGE_LINES[i + 3]!;
    const t = clamp01((px * dx + pz * dz) * RIDGE_LINES[i + 4]!);
    nearest = Math.min(nearest, (px - dx * t) ** 2 + (pz - dz * t) ** 2);
  }
  let total = 0;
  let crest = 0;
  let half = 0;
  let inside = 0;
  let outside = 0;
  let side = 0;
  for (let i = 0; i < RIDGE_STEPS.length; i += STEP_SIZE) {
    const px = x - RIDGE_STEPS[i]!;
    const pz = z - RIDGE_STEPS[i + 1]!;
    const fade = (nearest - px * px - pz * pz) / (2 * RIDGE_BLEND * RIDGE_BLEND);
    if (fade < -11) continue; // too far along the path to count
    const w = Math.exp(fade);
    total += w;
    crest += w * RIDGE_STEPS[i + 2]!;
    half += w * RIDGE_STEPS[i + 3]!;
    inside += w * RIDGE_STEPS[i + 4]!;
    outside += w * RIDGE_STEPS[i + 5]!;
    side += w * (RIDGE_STEPS[i + 6]! * pz - RIDGE_STEPS[i + 7]! * px);
  }
  crest /= total;
  const away = Math.sqrt(nearest);
  const outer = smoothstep(-6, 6, side / total);
  const run = (inside + (outside - inside) * outer) / total;
  const wander = 1 + 0.3 * noise2(x * 0.031 + 60, z * 0.031);
  const reach = 5 + run * Math.max(0, crest - floor) * wander;
  const edge = (half / total) * (1 + 0.12 * noise2(x * 0.045, z * 0.045 + 80));
  target.share = 1 - smoothstep(0, 1, (away - edge) / reach);
  target.crest = crest;
  target.away = away;
  target.gap = away - edge - reach;
  return target;
}

/** A place beside the way up. `at` counts waypoints, so 4.5 is halfway from the fourth to the fifth. */
function beside(at: number, offset: number): { x: number; z: number; path: number } {
  const direction = (leg: number) => {
    const [ax, az] = RIDGE_LOOP[leg]!;
    const [bx, bz] = RIDGE_LOOP[leg + 1]!;
    const length = Math.hypot(bx - ax, bz - az);
    return [(bx - ax) / length, (bz - az) / length] as const;
  };
  const leg = Math.floor(at);
  const [ax, az, from] = RIDGE_LOOP[leg]!;
  const [bx, bz, to] = RIDGE_LOOP[leg + 1]!;
  const [dx, dz] = direction(leg);
  let [nx, nz] = [-dz, dx]; // to the right of the way up
  if (at === leg && leg > 0) {
    // At a corner, the same distance from both legs.
    const [ex, ez] = direction(leg - 1);
    const share = 1 + dx * ex + dz * ez;
    [nx, nz] = [(nx - ez) / share, (nz + ex) / share];
  }
  const t = at - leg;
  return { x: ax + (bx - ax) * t + nx * offset, z: az + (bz - az) * t + nz * offset, path: from + (to - from) * t };
}

/**
 * The two basalt walls of the cleft, as [place on the way up, metres from the path, height above the path].
 * They swell and pinch out of step, so that one shoulder overlaps the next. Both break off a few metres
 * before the overlook, and there the lagoon opens at once.
 */
const CLEFT: readonly { readonly side: -1 | 1; readonly points: readonly (readonly [number, number, number])[] }[] = [
  {
    side: -1, // toward the lagoon
    points: [
      [0.8, 11.5, 5.2], [1.1, 11, 8.6], [1.4, 10.5, 8.8], [1.75, 9.6, 7], [2, 9.8, 7.4], [2.35, 9, 7.2], [2.7, 9.8, 7.8], [3, 9.4, 7.6],
      [3.4, 8.8, 7.4], [3.75, 9.8, 8], [4, 9.2, 8], [4.3, 9.2, 7.6], [4.6, 10.6, 8.2], [5, 11.4, 7.4], [5.3, 9.4, 7.6], [5.55, 9.6, 8], [5.82, 9.3, 7.4],
    ],
  },
  {
    side: 1,
    points: [
      [1.4, 11, 3.4], [1.7, 9.8, 6], [2, 9.4, 6.8], [2.4, 10, 7.4], [2.75, 9, 7], [3, 9.6, 7.4], [3.45, 9.8, 7.8], [3.8, 8.9, 7.4],
      [4, 9.4, 7.8], [4.35, 9.7, 8.4], [4.7, 9.6, 7.8], [5, 9.6, 8.2], [5.25, 10.3, 8.6], [5.5, 9.4, 7.8], [5.83, 9.6, 7.6],
    ],
  },
];

type CragPoint = readonly [x: number, z: number, crest: number, foot: number];

/**
 * The headland in the south-west: its crest and the ground at its foot. It grows out of the outer flank of the
 * western pier of the sea-arch and climbs west-north-west to a second, higher buttress. The steep face looks
 * north-east over the lagoon. The way through the arch passes east of it, and nothing stands behind the opening
 * as seen from the beach.
 */
const BUTTRESS: readonly CragPoint[] = [
  [-74.2, 76.2, 6.8, 2.3], [-81, 72.5, 8.6, 2.8], [-90.5, 67.5, 10.6, 3.6], [-101, 62, 11.4, 4.2], [-112, 56.5, 9.2, 4.4], [-121, 52, 6.8, 4.2],
];
const BUTTRESS_BOX = { x0: -142, x1: -62, z0: 36, z1: 96 };

const CRAG_SIZE = 10; // x, z, dx, dz, 1 / length squared, crest, its rise, foot, its rise, side of the steep face
const cragLines = (points: readonly CragPoint[], side: number) =>
  points.slice(1).flatMap(([x, z, crest, foot], i) => {
    const [ax, az, from, low] = points[i]!;
    return [ax, az, x - ax, z - az, 1 / ((x - ax) ** 2 + (z - az) ** 2), from, crest - from, low, foot - low, side];
  });
const CLEFT_LINES = Float64Array.from(
  CLEFT.flatMap(({ side, points }) =>
    cragLines(
      points.map(([at, offset, rise]): CragPoint => {
        const { x, z, path } = beside(at, offset * side);
        return [x, z, path + rise, path];
      }),
      -side,
    ),
  ),
);
const BUTTRESS_LINES = Float64Array.from(cragLines(BUTTRESS, 1));

const NO_CRAG = -100;
const TALUS = 0.8; // metres that the broken stone at the foot of a face stands above the ground
const BENCH = 1.7; // metres from one ledge to the next
let cragFoot = 0; // the ground beside the rock that `cragHeight` found last

/**
 * Height of fractured basalt along crest lines, far below the ground where there is none. One side of a line is
 * a steep face over a short talus, and the other side sinks away as an old flank. `cap` is the half-width of the crest.
 */
function cragHeight(lines: Float64Array, cap: number, x: number, z: number): number {
  let top = NO_CRAG;
  let foot = 0;
  for (let i = 0; i < lines.length; i += CRAG_SIZE) {
    const px = x - lines[i]!;
    const pz = z - lines[i + 1]!;
    const dx = lines[i + 2]!;
    const dz = lines[i + 3]!;
    const t = clamp01((px * dx + pz * dz) * lines[i + 4]!);
    const d2 = (px - dx * t) ** 2 + (pz - dz * t) ** 2;
    if (d2 > 400) continue;
    const d = Math.sqrt(d2);
    const crest = lines[i + 5]! + lines[i + 6]! * t;
    const low = lines[i + 7]! + lines[i + 8]! * t;
    const face = smoothstep(-0.6, 0.6, ((dx * pz - dz * px) * Math.sqrt(lines[i + 4]!) * lines[i + 9]!) / (d + 0.5));
    const fall = 1 + 1.8 * face;
    const off = Math.max(0, d - cap);
    const wall = crest - fall * off;
    const talus = TALUS - 0.72 * (off - (crest - low - TALUS) / fall);
    const here = Math.max(wall, low + talus * (talus < 0 ? 2.5 : 1)); // the stone ends where the path begins
    if (here > top) {
      top = here;
      foot = low;
    }
  }
  cragFoot = foot;
  if (top < foot - 4) return top;
  // Blocks of many sizes, open joints between them, and ledges that break off from block to block. The
  // foot stays plain, so that no block closes the way.
  const block = 1.05 * noise2(x * 0.16 + 12, z * 0.16) + 0.75 * noise2(x * 0.36, z * 0.36 + 27);
  const joint = smoothstep(0.17, 0.02, Math.abs(noise2(x * 0.23 + 40, z * 0.23 + 9) + 0.25 * noise2(x * 0.6, z * 0.6 + 70)));
  const rise = top - foot + (block - 1.1 * joint) * smoothstep(0.2, 2.6, top - foot);
  const shift = 0.9 * noise2(x * 0.19 + 61, z * 0.19) + 0.4 * noise2(x * 0.47, z * 0.47 + 33);
  const flow = rise / BENCH + shift;
  const part = flow - Math.floor(flow);
  const stepped = (Math.floor(flow) + 0.24 * part + 0.76 * smoothstep(0.3, 0.68, part) - shift) * BENCH;
  return foot + rise + (stepped - rise) * 0.85 * smoothstep(0.5, 2, rise);
}

const cleftHeight = (x: number, z: number) => cragHeight(CLEFT_LINES, 0.8, x, z);

/** Height of the south-western headland. Far below the ground away from it. */
function buttressHeight(x: number, z: number): number {
  if (x < BUTTRESS_BOX.x0 || x > BUTTRESS_BOX.x1 || z < BUTTRESS_BOX.z0 || z > BUTTRESS_BOX.z1) return NO_CRAG;
  return cragHeight(BUTTRESS_LINES, 1.8, x, z);
}

/** Rock that stands in the ground, with a short rounded foot. */
function standIn(height: number, crag: number): number {
  if (crag <= height - 1) return height;
  const mix = clamp01(0.5 + (crag - height) / 2);
  return height + (crag - height) * mix + mix * (1 - mix);
}

/**
 * The cliff under the overlook. `ahead` is the way to the bergs, the western tableland and the coast, and
 * `rim` is how far the rock juts out that way from the path.
 */
const YAW = 1.15;
export const OVERLOOK = {
  x: RIDGE_LOOP[RIDGE_TOP]![0],
  z: RIDGE_LOOP[RIDGE_TOP]![1],
  yaw: YAW,
  aheadX: -Math.sin(YAW),
  aheadZ: -Math.cos(YAW),
  rim: 9.4,
};
const NO_RIM = -1000;

/**
 * A sill of rock across the end of the cleft, `behind` metres before the overlook. The walker comes over it and
 * out from between the walls in the same steps, so the lagoon opens at once and not as a thin line that grows.
 */
const SILL = { behind: 5, rise: 0.55, half: 2.6 };

function sillHeight(x: number, z: number): number {
  const along = ((x - OVERLOOK.x) * OVERLOOK.aheadX + (z - OVERLOOK.z) * OVERLOOK.aheadZ + SILL.behind) / SILL.half;
  if (Math.abs(along) > 3.5) return 0;
  return SILL.rise * Math.exp(-along * along) * smoothstep(13, 7, Math.abs(acrossRim(x, z)));
}

/**
 * The outline of the spur: [metres across, metres ahead to the rim, metres that the rock stands above the
 * path]. Across is positive toward the way down. A long tooth of rock on the right, a bite in the middle
 * that opens on the headland, and a lower shoulder that runs beside the way down.
 */
const SPUR: readonly (readonly [number, number, number])[] = [
  [-44, -34, 0],
  [-30, -11, 0],
  [-21, 0, 0],
  [-15.5, 5.5, 0.4],
  [-12.5, 7, 0.9],
  [-10.5, 12.5, 0.9],
  [-7.6, 14.5, 0.5],
  [-6.2, 11.5, 0.6],
  [-3.6, 10.2, 0],
  [-2, 9.4, -0.1],
  [3, 9.4, -0.2],
  [4.6, 9.8, -0.3],
  [6.4, 13.4, -0.2],
  [10, 14.4, -0.1],
  [12.5, 14.2, -0.1],
  [16, 16.5, -0.1],
  [20, 15.5, 0],
  [24, 23, 0],
  [28, 35, 0],
  [34, 53, 0],
  [44, 95, 0],
];

function spur(across: number, column: 1 | 2): number {
  let i = 0;
  while (i < SPUR.length - 2 && across > SPUR[i + 1]![0]) i++;
  const a = SPUR[i]!;
  const b = SPUR[i + 1]!;
  return a[column] + (b[column] - a[column]) * clamp01((across - a[0]) / (b[0] - a[0]));
}

const acrossRim = (x: number, z: number) => (x - OVERLOOK.x) * OVERLOOK.aheadZ - (z - OVERLOOK.z) * OVERLOOK.aheadX;

/** Metres past the rim of the cliff. Negative is on top. */
export function pastRim(x: number, z: number): number {
  const dx = x - OVERLOOK.x;
  const dz = z - OVERLOOK.z;
  if (dx * dx + dz * dz > 75 * 75) return NO_RIM;
  const ahead = dx * OVERLOOK.aheadX + dz * OVERLOOK.aheadZ;
  const across = acrossRim(x, z);
  const broken = 0.9 * noise2(across * 0.21 + 5, 2.5) + 1.1 * noise2(across * 0.42, 8.5);
  // The bite in the middle keeps a plain edge, so that the walker can stand close to it.
  return ahead - spur(across, 1) - broken * (0.3 + 0.7 * smoothstep(1.5, 5, Math.abs(across - 0.5)));
}

const LIP = 4.5; // metres of rounded, broken rock before the rim

/** Metres that the ground falls from the crest to a point near the rim: a rounded lip, a cliff, then scree. */
function cliffDrop(past: number): number {
  if (past < -LIP) return 0;
  if (past < 0) return 1.1 * ((past + LIP) / LIP) ** 2;
  const face = 1.1 + 1.9 * past - 1.41 * 1.1 * (1 - Math.exp(-past / 1.1));
  const wall = face + 0.75 * Math.sin(0.95 * (face - 1.1)); // ledges where the lava flows meet
  const scree = 16.5 + 0.7 * (past - 8);
  const k = clamp01(0.5 + (wall - scree) / 6);
  return wall + (scree - wall) * k - 3 * k * (1 - k);
}

/**
 * The far headland in the south: old lava that the sea cut into level benches. It steps down from the south-east
 * and ends beside the low pass to the sea. [x, z, metres above the ground, half-width]. Nobody walks here.
 */
const SEA_BENCH: readonly (readonly [number, number, number, number])[] = [
  [27, 226, 8, 20], [50, 236, 12.5, 29], [80, 254, 16.5, 36], [116, 284, 20, 41], [146, 322, 22, 44],
];
const BENCH_STEP = 5.4; // metres from one wave-cut bench to the next

/** Metres that the far headland adds. 0 away from it. */
export function benchHeight(x: number, z: number): number {
  if (x < -5 || x > 215 || z < 175 || z > 390) return 0;
  // Coves and blunt points in the outline, then blocks that broke off along the joints.
  const wx = x + 13 * noise2(x * 0.023 + 11, z * 0.023) + 5 * noise2(x * 0.071, z * 0.071 + 17);
  const wz = z + 13 * noise2(x * 0.023, z * 0.023 + 23) + 5 * noise2(x * 0.071 + 29, z * 0.071);
  let height = 0;
  for (let i = 1; i < SEA_BENCH.length; i++) {
    const [ax, az, from, narrow] = SEA_BENCH[i - 1]!;
    const [bx, bz, to, wide] = SEA_BENCH[i]!;
    const [dx, dz] = [bx - ax, bz - az];
    const t = clamp01(((wx - ax) * dx + (wz - az) * dz) / (dx * dx + dz * dz));
    const q = 1 - Math.hypot(wx - ax - dx * t, wz - az - dz * t) / (narrow + (wide - narrow) * t);
    // The top is planed flat, and the foot stands almost upright.
    if (q > 0) height = Math.max(height, (from + (to - from) * t) * smoothstep(0, 0.14, q) * (0.42 + 0.58 * Math.min(1, q / 0.6)));
  }
  if (height <= 0) return 0;
  // The flows are not level or whole: a bench narrows, breaks off and starts again one step lower.
  const tilt = 0.6 * noise2(x * 0.019 + 7, z * 0.019) + 0.28 * noise2(x * 0.083, z * 0.083 + 37);
  const flow = height / BENCH_STEP + tilt;
  const part = flow - Math.floor(flow);
  const stepped = (Math.floor(flow) + 0.3 * part + 0.7 * smoothstep(0.42, 0.85, part) - tilt) * BENCH_STEP;
  const rubble = 0.7 * noise2(x * 0.17 + 5, z * 0.17);
  return Math.max(0, stepped + rubble) * smoothstep(0, 2.5, height);
}

/** Bare rock at the rim, on the cliff, on the walls of the cleft and on the two southern headlands, 0 to 1. */
export function rimRock(x: number, z: number): number {
  const buttress = buttressHeight(x, z);
  if (buttress > NO_CRAG) return smoothstep(0.4, 1.4, buttress - cragFoot + 0.8 * noise2(x * 0.3, z * 0.3));
  const bench = benchHeight(x, z);
  if (bench > 0) return smoothstep(0.5, 2.2, bench + 0.8 * noise2(x * 0.12, z * 0.12));
  if (x < RIDGE_BOX.x0 || x > RIDGE_BOX.x1 || z < RIDGE_BOX.z0 || z > RIDGE_BOX.z1) return 0;
  const patch = noise2(x * 0.3, z * 0.3);
  const crag = 0.95 * smoothstep(0.8, 2.6, cleftHeight(x, z) - ridgeForm(x, z, 0, ridge).crest + 1.1 * patch);
  const past = pastRim(x, z);
  if (past < -8) return crag;
  const rim = smoothstep(-4.5, -1, past + 1.2 * patch) * smoothstep(12, 5, past) * smoothstep(38, 22, Math.abs(acrossRim(x, z)));
  return Math.max(crag, rim);
}

export interface RidgeCover {
  /** Wind-packed snow, 0 to 1. */
  snow: number;
  /** Moss and tundra, 0 to 1. */
  moss: number;
}

/** What lies on the ridge. The ground shader and the footsteps both use it. */
export function ridgeCover(x: number, z: number, height: number, target: RidgeCover): RidgeCover {
  target.snow = 0;
  target.moss = 0;
  const bench = benchHeight(x, z);
  if (bench > 0) {
    // Old snow lies in patches on the level benches. The shader keeps it off the steps between them.
    target.snow = 0.72 * smoothstep(2, 4, bench) * smoothstep(-0.25, 0.3, noise2(x * 0.045 + 90, z * 0.045));
    return target;
  }
  const { share, away } = ridgeForm(x, z, 0, ridge);
  if (share <= 0) return target;
  const on = smoothstep(0, 0.3, share);
  const path = smoothstep(0.6, 2.4, away); // worn bare by feet
  const patch = noise2(x * 0.055 + 90, z * 0.055) + 0.4 * noise2(x * 0.16, z * 0.16 + 90);
  // The wind sweeps the top of the cliff clean. Snow stays on the ledges below.
  const past = pastRim(x, z);
  const swept = smoothstep(-16, -8, past) * smoothstep(3, 0, past);
  target.snow = on * smoothstep(12, 30, height) * smoothstep(-0.12, 0.42, patch + 0.12 * path - 0.08) * (1 - 0.9 * swept);
  target.moss = on * path * smoothstep(5, 10, height) * smoothstep(30, 21, height) * smoothstep(-0.3, 0.3, 0.12 - patch) * (1 - target.snow);
  return target;
}

/**
 * The meltwater tarn in the south-west: a shallow bowl in a hollow of the dunes. `rim` is the height of the
 * sand around it and `floor` the lowest sand. The landmark finds the level of the water from this ground.
 */
export const TARN = { x: -56, z: 78, radius: 13, floor: 1.35, rim: 1.9 };
/** Its rills run north-east through a gap in the dunes and end on the dry beach, well above the lagoon. */
const OUTLET = { dx: 0.8, dz: -0.6, length: 46 };
const TARN_REACH = 38;

export interface Tarn {
  /** 1 in the bowl, 0 outside the hollow. */
  share: number;
  /** Height of the sand in the hollow. */
  ground: number;
  /** Wet sand, 0 to 1. 1 in the bowl, on its margin and in the rills. */
  wet: number;
}

/** The tarn, the hollow around it and its rills. */
export function tarnForm(x: number, z: number, target: Tarn): Tarn {
  target.share = target.wet = 0;
  target.ground = TARN.rim;
  const dx = x - TARN.x;
  const dz = z - TARN.z;
  const along = dx * OUTLET.dx + dz * OUTLET.dz;
  const across = dz * OUTLET.dx - dx * OUTLET.dz;
  if (along < -TARN_REACH || along > OUTLET.length + 12 || Math.abs(across) > TARN_REACH) return target;
  const r = Math.hypot(dx, dz) * (1 + 0.1 * noise2(x * 0.09 + 15, z * 0.09) + 0.04 * noise2(x * 0.31, z * 0.31 + 15));
  // The hollow opens toward the lagoon. Its floor falls slowly along the rills.
  const down = clamp01((along - TARN.radius - 2) / (OUTLET.length - TARN.radius - 2));
  const gap = smoothstep(17, 6, Math.abs(across - 3 * noise2(along * 0.05, 71))) * smoothstep(0, 10, along) * smoothstep(OUTLET.length + 12, OUTLET.length - 14, along);
  target.share = Math.max(smoothstep(TARN_REACH - 2, TARN.radius + 1, r), gap);
  // Most of the depth lies under the water. Outside it, a wet margin rises very gently.
  const bowl = 0.9 * smoothstep(10.5, 1, r) + 0.1 * smoothstep(TARN.radius, 4, r);
  target.ground = TARN.rim - 0.5 * down + 0.05 * noise2(x * 0.21, z * 0.21 + 33) * (1 - bowl) - (TARN.rim - TARN.floor) * bowl;
  target.wet = smoothstep(TARN.radius + 1.8, TARN.radius - 2.6, r + 1.1 * noise2(x * 0.17 + 55, z * 0.17));
  // Three threads that part and meet again.
  if (along > 12 && down < 1) {
    const spread = 0.6 + 2.8 * Math.sin(Math.PI * Math.min(1, 1.15 * down)) ** 2;
    let thread = 0;
    for (let i = -1; i <= 1; i++) {
      const bed = 2.2 * noise2(along * 0.07, 71) + i * spread + 0.8 * noise2(along * 0.19 + 13 * i, 5);
      thread = Math.max(thread, smoothstep(1.3, 0.35, Math.abs(across - bed)));
    }
    thread *= smoothstep(12.5, 17, along) * smoothstep(1, 0.75, down);
    target.ground -= 0.07 * thread;
    target.wet = Math.max(target.wet, thread, 0.45 * smoothstep(7, 2, Math.abs(across)) * smoothstep(1, 0.6, down));
  }
  return target;
}

export interface Dune {
  /** Metres that the wind adds or takes away. */
  height: number;
  /** Snow that the wind packs behind a crest, 0 to 1. */
  snow: number;
  /** Seepage in the hollow between two dunes, 0 to 1. */
  wet: number;
  /** Dry, frosted sand on a crest, 0 to 1. */
  crest: number;
}

/** A shallow trough in the plain behind the arch, toward the sea in the south-west, 0 to 1. The arch opens on it. */
function seaPass(x: number, z: number): number {
  const along = -0.84 * (x + 65) + 0.543 * (z - 81);
  if (along <= 40) return 0;
  const across = 0.84 * (z - 81) + 0.543 * (x + 65);
  return smoothstep(40, 150, along) * Math.exp(-((across / 85) ** 2));
}

/** 1 on the ridge and at its foot, 0 from 14 m past it. The young relief of the beach stops there. */
const atRidge = (x: number, z: number) => smoothstep(14, 0, ridgeForm(x, z, 0, flankAt).gap);

/**
 * Braided meltwater that comes down the south beach from the pass: three shallow threads that part around low
 * bars and meet again, from the back of the dunes to the upper berm. They sink into the sand before the tidal flat.
 */
export interface Outflow {
  /** Metres inside the edge of the nearest thread. Negative on the bars and the banks. */
  edge: number;
  /** 1 in the bed of the whole stream, 0 where the dunes stand. */
  bed: number;
  /** Metres that the water cuts into the sand, less what it piles on the bars. */
  carve: number;
}

const OUTFLOW = { x0: -46, x1: 60, near: 41, far: 166 };
const NO_OUTFLOW = -20;

/**
 * Middle of each thread, metres east, at every 13 m from z = 31 to the south, and its half-width. Two of them wind
 * around the west end of the basalt outcrops at z = 97 to 113, and the third one goes around their east end.
 */
const THREADS = [
  { half: 1.5, east: [16, 13, 8.5, 6.5, -4, -18.5, -25, -20, -26, -16, -12, -10] },
  { half: 1, east: [16, 13, 9, 14, 3.5, -23, -19, -28, -18.5, -23, -18, -14] },
  { half: 1.05, east: [16, 13, 10.5, 22.5, 25, 34, 37.5, 33.5, 37.5, 31, 27, 25] },
] as const;

function threadAt(i: number, z: number): number {
  const { east } = THREADS[i]!;
  const at = (z - 31) / 13;
  const k = Math.max(1, Math.min(east.length - 3, Math.floor(at)));
  const t = at - k;
  const [a, b, c, d] = [east[k - 1]!, east[k]!, east[k + 1]!, east[k + 2]!];
  return b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
}

export function outflowForm(x: number, z: number, shore: number, target: Outflow): Outflow {
  target.edge = NO_OUTFLOW;
  target.bed = target.carve = 0;
  if (x < OUTFLOW.x0 || x > OUTFLOW.x1 || z < OUTFLOW.near || z > OUTFLOW.far) return target;
  // Thin at both ends: it wells up behind the dunes and sinks into the berm.
  const flow = smoothstep(16.5, 22, shore) * smoothstep(OUTFLOW.far, OUTFLOW.far - 34, z);
  if (flow <= 0) return target;
  const px = x + 0.9 * noise2(x * 0.11 + 19, z * 0.11);
  let edge = NO_OUTFLOW;
  for (let i = 0; i < THREADS.length; i++) {
    const middle = threadAt(i, z);
    const lean = (threadAt(i, z + 1) - threadAt(i, z - 1)) / 2;
    // Wider upstream, where the eye sees it from farther away.
    const half = THREADS[i]!.half * (0.8 + 0.0085 * (z - 44)) + 0.4 * noise2(z * 0.063 + 17 * i, 103);
    edge = Math.max(edge, half * flow - Math.abs(px - middle) / Math.sqrt(1 + lean * lean));
  }
  const dry = tarnForm(x, z, tarn).share + atRidge(x, z) + (1 - flow) ** 2;
  target.edge = edge - 12 * dry; // no trace is left where it is dry
  target.bed = smoothstep(-9, -1.5, target.edge);
  target.carve = 0.22 * smoothstep(-1.1, 0.7, target.edge) - 0.16 * smoothstep(-1.2, -2.6, target.edge) * smoothstep(-7, -3, target.edge);
  return target;
}

/** The two storm berms: metres inland, height, and how far the cusps push each one to and fro. */
const BERMS = [{ at: 27, rise: 0.3, swing: 1.7 }, { at: 42, rise: 0.4, swing: 2.3 }] as const;
const CUSP = 20; // metres along the shore from horn to horn

export interface Berm {
  height: number;
  /** Coarse shingle on the crest and the horns, 0 to 1. */
  shingle: number;
}

/** Stepped storm berms with crescent cusps. They cross the beach at a small angle, and fall gently inland. */
export function bermForm(x: number, z: number, shore: number, target: Berm): Berm {
  target.height = target.shingle = 0;
  if (shore <= 18 || shore >= 62) return target;
  const open = (1 - tarnForm(x, z, tarn).share) * (1 - outflowForm(x, z, shore, outflow).bed) * smoothstep(18, 22, shore);
  if (open <= 0) return target;
  const calm = atRidge(x, z);
  if (calm >= 1) return target;
  const along = 150 * Math.atan2(x - LAGOON.x, z - LAGOON.z);
  BERMS.forEach(({ at, rise, swing }, i) => {
    const cusp = Math.sin((along * Math.PI * 2) / CUSP + 2.4 * noise2(along * 0.035, 111 + 9 * i));
    const d = shore - at - 0.035 * along + swing * cusp;
    const step = smoothstep(-3.2, 1.2, d) * smoothstep(15, 2.5, d);
    // A horn stands 0.3 to 0.6 m over the bay beside it.
    const horn = 0.5 + 0.5 * cusp;
    target.height += (1 - calm) * open * step * rise * (0.55 + 0.9 * horn);
    target.shingle = Math.max(target.shingle, (1 - calm) * open * smoothstep(-3.4, -0.5, d) * smoothstep(5, 1.5, d) * (0.3 + 0.7 * horn));
  });
  return target;
}

const DUNE_LENGTH = 40; // metres from crest to crest
const DUNE_CREST = 0.58; // share of that length on the long side, which faces the wind
const BLOWOUT = 17; // metres between the bowls that the wind digs

/** How deep a point lies in the nearest wind-dug bowl: 1 in the middle, 0 at the rim. Bowls are 5 to 12 m wide. */
function blowout(x: number, z: number): number {
  const u = x / BLOWOUT;
  const v = z / BLOWOUT;
  const [i0, j0] = [Math.floor(u), Math.floor(v)];
  let bowl = 0;
  for (let j = j0 - 1; j <= j0 + 1; j++) {
    for (let i = i0 - 1; i <= i0 + 1; i++) {
      let n = Math.imul(i + 4096, 0x5f356495) ^ Math.imul(j + 4096, 0x3c6ef372);
      n = Math.imul(n ^ (n >>> 15), 0x2c1b3c6d);
      n ^= n >>> 13;
      const dx = (u - i - 0.2 - 0.6 * ((n & 1023) / 1023)) * BLOWOUT;
      const dz = (v - j - 0.2 - 0.6 * (((n >>> 10) & 1023) / 1023)) * BLOWOUT;
      const radius = 2.6 + 3.4 * (((n >>> 20) & 1023) / 1023);
      // Longer down the wind than across it.
      const q = Math.hypot((0.8 * dx + 0.6 * dz) / 1.25, 0.8 * dz - 0.6 * dx) / radius;
      if (q < 1) bowl = Math.max(bowl, ((1 - q * q) ** 2 * radius) / 6);
    }
  }
  return bowl;
}

/**
 * Wind-carved dunes on the back of the beach: long hummocks, 1 to 2 m from hollow to crest, with bowls that the
 * wind dug between them. The wind blows to the east-south-east, the same as for the snow.
 */
export function duneForm(x: number, z: number, shore: number, target: Dune): Dune {
  target.height = target.snow = target.wet = target.crest = 0;
  // No dune stands in the hollow of the tarn or in the bed of the meltwater.
  const open = (1 - tarnForm(x, z, tarn).share) * (1 - outflowForm(x, z, shore, outflow).bed);
  // At the foot of the ridge and around the tarn the dunes stay low, so that both keep their shape.
  const calm = Math.max(atRidge(x, z), smoothstep(58, 43, Math.hypot(x - TARN.x, z - TARN.z)));
  const zone = smoothstep(23, 58, shore) * smoothstep(152 - 12 * calm, 116 - 32 * calm, shore) * open;
  if (zone <= 0) return target;
  const along = 0.8 * x + 0.6 * z;
  const across = 0.8 * z - 0.6 * x;
  const phase = along / DUNE_LENGTH + 0.55 * noise2(across * 0.021 + 3, along * 0.011) + 0.13 * noise2(across * 0.062, along * 0.04 + 9);
  const t = phase - Math.floor(phase);
  const wave = t < DUNE_CREST ? smoothstep(0, DUNE_CREST, t) : smoothstep(1, DUNE_CREST, t);
  // Crests rise, sink and break off along their length.
  const strength = zone * (0.4 + 0.6 * smoothstep(-0.4, 0.35, noise2(x * 0.017 + 31, z * 0.021)));
  const bowl = calm < 1 ? (1 - calm) * blowout(x + 1.6 * noise2(x * 0.09, z * 0.09 + 41), z + 1.6 * noise2(x * 0.09 + 41, z * 0.09)) : 0;
  const hollow = calm > 0 ? calm * smoothstep(0.1, 0.55, noise2(x * 0.029 + 77, z * 0.033)) : 0;
  const ruffle = 0.06 * calm * noise2(x * 0.17, z * 0.19 + 7) + 0.22 * (1 - calm) * noise2(x * 0.083, z * 0.089 + 7);
  target.height = (1.75 - 0.51 * calm) * strength * (wave - 0.25) - zone * (0.85 * bowl + 0.4 * hollow - ruffle);
  target.snow = strength * smoothstep(DUNE_CREST + 0.02, DUNE_CREST + 0.11, t) * smoothstep(0.92, 0.76, t);
  target.wet = strength * Math.max(smoothstep(0.86, 0.97, t), smoothstep(0.13, 0.03, t));
  target.crest = strength * smoothstep(0.45, 0.95, wave) * (1 - smoothstep(0, 0.35, bowl));
  return target;
}

/** The plain slope of the beach under all its relief. Meltwater lies parallel to it. */
export const beachSlope = (shore: number) => (profile(shore + 1.5) - profile(shore - 1.5)) / 3;

export interface Obstacle {
  readonly x: number;
  readonly z: number;
  readonly radius: number;
}

export class IcelandTerrain implements TerrainSampler {
  /** Large props that block the walker, in lists by map square. */
  private readonly obstacles = new Map<number, Obstacle[]>();
  /**
   * The last normals and their places: x, z and the normal. A walker asks for each one two or three times,
   * and a walker who pushes against a cliff asks for the same few in every step.
   */
  private readonly known = new Float64Array(KNOWN * 5).fill(NaN);
  private baked: ErodedTerrainData | null;

  constructor(eroded?: ErodedTerrainData) {
    this.baked = eroded ?? null;
  }

  /** The baked erosion that is part of every height here, or null. */
  get eroded(): ErodedTerrainData | null {
    return this.baked;
  }

  /** Attach it before anything asks for heights: props and meshes keep the ground that they were built on. */
  setErodedData(data: ErodedTerrainData | null): void {
    this.baked = data;
    this.known.fill(NaN);
  }

  /** Metres of running meltwater over the ground. 0 where it is dry, and without baked data. */
  sampleMeltwaterDepth(x: number, z: number): number {
    return this.baked?.sampleMeltwaterDepth(x, z) ?? 0;
  }

  /** Share of the sky that the land around a place leaves open. 1 without baked data. */
  sampleHorizonAO(x: number, z: number): number {
    return this.baked?.sampleHorizonAO(x, z) ?? 1;
  }

  setObstacles(obstacles: readonly Obstacle[]): void {
    this.obstacles.clear();
    for (const o of obstacles) {
      const [x0, x1] = [o.x - o.radius, o.x + o.radius].map(square) as [number, number];
      const [z0, z1] = [o.z - o.radius, o.z + o.radius].map(square) as [number, number];
      for (let i = x0; i <= x1; i++) {
        for (let j = z0; j <= z1; j++) {
          const key = squareKey(i, j);
          const list = this.obstacles.get(key);
          if (list) list.push(o);
          else this.obstacles.set(key, [o]);
        }
      }
    }
  }

  getHeight(x: number, z: number): number {
    const height = this.plainHeight(x, z);
    return this.baked ? height + this.baked.sampleDeltaHeight(x, z) : height;
  }

  /** The analytic ground, before erosion. */
  private plainHeight(x: number, z: number): number {
    const shore = shoreDistance(x, z);
    let height = profile(shore);
    // Tidal flat: centimetre swells that leave shallow pools.
    const flat = smoothstep(-9, 1, shore) * (1 - smoothstep(10, 22, shore));
    if (flat > 0) height += flat * (0.075 * noise2(x * 0.13, z * 0.17) + 0.03 * noise2(x * 0.41, z * 0.47));
    const beach = smoothstep(8, 26, shore);
    if (beach > 0) {
      const { bed, carve } = outflowForm(x, z, shore, outflow);
      height += beach * (0.2 * noise2(x * 0.052, z * 0.061) + 0.055 * noise2(x * 0.19 + 4, z * 0.21)) * (1 - 0.85 * bed) - carve;
      height += bermForm(x, z, shore, berm).height + duneForm(x, z, shore, dune).height;
      const foothill = smoothstep(105, 200, shore);
      if (foothill > 0) {
        const pass = seaPass(x, z);
        height += foothill * (5 * (1 - 0.8 * pass) * noise2(x * 0.017, z * 0.017 + 50) - 7 * pass);
      }
      const { share, ground } = tarnForm(x, z, tarn);
      if (share > 0) height += (Math.min(height, ground) - height) * share * smoothstep(14, 26, shore);
    }
    const rock = headland(x, z);
    if (rock > 0) height = Math.max(height, 0) + rock * (height < 0 ? 0.9 : 1);
    height = standIn(height, buttressHeight(x, z)) + benchHeight(x, z);
    const { share, crest } = ridgeForm(x, z, height, ridge);
    if (share > 0) {
      // Swells underfoot on the path, broken ledges on the flanks.
      const swell = 0.22 * noise2(x * 0.07 + 21, z * 0.07) + 0.05 * noise2(x * 0.23, z * 0.23 + 21);
      const ledges = 2.6 * noise2(x * 0.075, z * 0.075 + 44) + 1.1 * noise2(x * 0.19 + 44, z * 0.19);
      const flank = 4 * share * (1 - share) * clamp01((crest - height) / 14);
      const floor = height;
      height += (crest + swell - height) * share + ledges * flank;
      const past = pastRim(x, z);
      if (past > -12) {
        const across = acrossRim(x, z);
        // Broken steps of rock on the spur, highest beside the rim.
        const course = 3.4 * noise2(across * 0.34 + 3, past * 0.22 + 60);
        const block = (Math.floor(course) + smoothstep(0.32, 0.68, course - Math.floor(course))) / 3;
        const rise = spur(across, 2) * smoothstep(-7.5, -3.5, past) + 0.95 * block * smoothstep(-2.8, -1, past);
        let cliff = Math.max(floor, crest + swell + rise - cliffDrop(past));
        // The rim may stand out from the flank of the ridge. The scree below it only cuts the flank away.
        cliff += (Math.min(cliff, height) - cliff) * smoothstep(3, 12, past);
        // The cliff sinks into the plain flank of the ridge at both ends.
        height += (cliff - height) * smoothstep(40, 22, Math.abs(across)) * smoothstep(-12, -7, past);
      }
      height = standIn(height + share * sillHeight(x, z), cleftHeight(x, z));
    }
    return height + mountainHeight(x, z);
  }

  getNormal(x: number, z: number, target = new Vector3()): Vector3 {
    const { known } = this;
    const at = (Math.abs(Math.round(x * 7919 + z * 104729)) % KNOWN) * 5;
    if (x !== known[at] || z !== known[at + 1]) {
      const e = NORMAL_SPAN;
      target
        .set(
          this.getHeight(x - e, z) - this.getHeight(x + e, z),
          2 * e,
          this.getHeight(x, z - e) - this.getHeight(x, z + e),
        )
        .normalize()
        .toArray(known, at + 2);
      known[at] = x;
      known[at + 1] = z;
    }
    return target.fromArray(known, at + 2);
  }

  getWaterDepth(x: number, z: number): number {
    return Math.max(0, -this.getHeight(x, z));
  }

  getSurfaceType(x: number, z: number): SurfaceType {
    const height = this.getHeight(x, z);
    if (height < 0) return 'water';
    if (this.sampleMeltwaterDepth(x, z) > 0) return 'wet-sand';
    if (tarnForm(x, z, tarn).wet > 0.5 || outflowForm(x, z, shoreDistance(x, z), outflow).edge > 0) return 'wet-sand';
    if (headland(x, z) > 0.6 || rimRock(x, z) > 0.5) return 'rock';
    if (height < WET_LINE) return 'wet-sand';
    if (this.getNormal(x, z, scratch).y < 0.72) return 'rock';
    if (height < 2.1) return 'black-sand';
    if (height < 3.6) return 'gravel';
    if (ridgeForm(x, z, 0, ridge).share > 0.05) return ridgeCover(x, z, height, cover).snow > 0.5 ? 'snow' : 'gravel';
    if (height > 14) return 'snow';
    return 'black-sand';
  }

  /** True past the backstops, where nothing that a walker can see would stop him. */
  isPastBackstop(x: number, z: number): boolean {
    if (z < WALK_NORTH) return true;
    const shore = shoreDistance(x, z);
    return shore > WALK_INLAND && ridgeForm(x, z, profile(shore), ridge).share < 0.03;
  }

  isWalkable(x: number, z: number): boolean {
    if (this.isPastBackstop(x, z)) return false;
    const shore = shoreDistance(x, z);
    const { share } = ridgeForm(x, z, profile(shore), ridge);
    for (const o of this.obstacles.get(squareKey(square(x), square(z))) ?? []) {
      if ((x - o.x) ** 2 + (z - o.z) ** 2 < o.radius * o.radius) return false;
    }
    // The open beach is never steep. The ridge and the headlands have cliffs.
    const cliffs = share > 0 || headland(x, z) > 0 || buttressHeight(x, z) > NO_CRAG;
    if (cliffs && this.getNormal(x, z, scratch).y < WALK_NORMAL_Y) return false;
    return shore > DRY_INLAND || this.getWaterDepth(x, z) <= MAX_WADE_DEPTH;
  }
}

const scratch = new Vector3();
const ridge: RidgeForm = { share: 0, crest: 0, away: 0, gap: 0 };
const flankAt: RidgeForm = { share: 0, crest: 0, away: 0, gap: 0 };
const cover: RidgeCover = { snow: 0, moss: 0 };
const dune: Dune = { height: 0, snow: 0, wet: 0, crest: 0 };
const tarn: Tarn = { share: 0, ground: 0, wet: 0 };
const outflow: Outflow = { edge: 0, bed: 0, carve: 0 };
const berm: Berm = { height: 0, shingle: 0 };
const square = (v: number) => Math.floor(v / 4);
const squareKey = (i: number, j: number) => (i + 512) * 1024 + j + 512;
