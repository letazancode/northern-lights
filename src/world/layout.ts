import { boundaryZones } from './BoundaryRocks';
import {
  type Dune,
  duneForm,
  HEADLAND,
  headland,
  type IcelandTerrain,
  type Obstacle,
  type Outflow,
  outflowForm,
  OVERLOOK,
  RIDGE_LOOP,
  RIDGE_TOP,
  shoreDistance,
} from './IcelandTerrain';
import { clamp01, noise2, random, smoothstep } from './noise';
import type { Contact } from './TerrainMesh';
import type { VantagePoint } from './types';

/** Where every prop stands. Pure data from fixed seeds, so tests, physics and pictures agree. */

export interface Berg {
  readonly x: number;
  readonly z: number;
  readonly height: number;
  readonly width: number;
  readonly turn: number;
  readonly seed: number;
}

export interface Chunk {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly size: number;
  readonly turn: number;
  readonly seed: number;
}

export interface Column {
  readonly x: number;
  readonly z: number;
  readonly top: number;
  readonly ground: number;
  readonly radius: number;
  readonly turn: number;
  readonly lean: number;
}

export interface Stone {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly size: number;
  readonly turn: number;
  readonly squash: number;
  readonly kind: number;
  /** Share of its height that lies in the sand. */
  readonly sunk: number;
  /** A quality level that shows a share of the stones shows those with a lower rank, 0 to 1. */
  readonly rank: number;
}

/** A trunk that the sea left on the beach. `angle` is the way from the butt to the torn end, from +x to +z. */
export interface Spar {
  readonly x: number;
  readonly z: number;
  readonly angle: number;
  readonly length: number;
  /** Radius near the butt. */
  readonly girth: number;
}

/** A loose rock at the foot of a stack. `radius` is its reach on the ground. */
export interface ToeRock {
  readonly x: number;
  readonly z: number;
  readonly radius: number;
  readonly turn: number;
}

export interface Layout {
  readonly bergs: readonly Berg[];
  readonly chunks: readonly Chunk[];
  readonly columns: readonly Column[];
  /** Fallen rock around the stacks, so that they rise out of the sand and do not stand on it as boxes. */
  readonly toes: readonly ToeRock[];
  readonly stones: readonly Stone[];
  readonly grass: readonly Stone[];
  readonly spar: Spar;
  readonly contacts: readonly Contact[];
  readonly obstacles: readonly Obstacle[];
}

/** Where the water draws the dark collar of each berg. The same places as LAGOON_BERGS in IcelandProps. */
const BERGS: readonly Berg[] = [
  { x: 38, z: -83, height: 13.2, width: 19, turn: 0.5, seed: 37 },
  { x: 49.5, z: -75, height: 1.9, width: 4.6, turn: 2.2, seed: 83 },
  { x: -104, z: -78, height: 8.4, width: 15, turn: 0.2, seed: 59 },
  { x: -93, z: -97, height: 4.9, width: 10.5, turn: 2.1, seed: 23 },
  { x: -112, z: -59, height: 3.1, width: 7.4, turn: 5.3, seed: 73 },
  { x: 52, z: -30, height: 3.7, width: 6.6, turn: 3.6, seed: 11 },
];

const SCATTER = 1500; // loose stones over the whole beach

/** Hand-placed ice near the start: [x, metres inland, size]. */
const CHUNKS: readonly (readonly [number, number, number])[] = [
  [5.4, 3.2, 0.85],
  [6.9, 4.3, 0.46],
  [4.5, 4.6, 0.3],
  [10.6, 1.4, 0.7],
  [12.2, 3.4, 0.36],
  [1.2, 1.0, 0.55],
  [-3.4, 3.8, 0.62],
  [-4.6, 3.1, 0.28],
  [-9.4, 0.2, 0.78],
  [-12.8, 4.4, 0.4],
  [17.5, 2.2, 0.66],
  [19.1, 4.9, 0.24],
  [25.2, 0.8, 0.8],
  [-21.5, 2.6, 0.5],
  [-31.0, 1.2, 0.74],
  [33.4, 3.3, 0.42],
  [8.1, 6.6, 0.2],
  [-1.2, 6.1, 0.18],
];

/** Basalt stacks: centre, reach, height above the sand, and where the way up must stay clear. */
const STACKS = [
  { x: -22.5, z: 34.5, reach: 2.7, rise: 1.7 },
  { x: -17.6, z: 38.2, reach: 1.15, rise: 0.75 },
  { x: -96, z: 17, reach: 8.6, rise: 4.4 },
  { x: -83, z: 27, reach: 2.6, rise: 1.5 },
] as const;

/** The start of the walk. The same place as the first view in IcelandWorld. Nothing loose lies around it. */
const START = { x: 2, inland: 11.5, clear: 3.6 } as const;

/**
 * Aprons of shingle that the winter storms threw up: around the driftwood, on the shoulders of the meltwater and on the
 * horns of the lower berm. Each one is a blot of its own width and slant, never a line along the shore.
 * [metres east, metres inland, half of its length, half of its width, metres inland for each metre east, cover].
 */
const APRONS: readonly (readonly [number, number, number, number, number, number])[] = [
  // Around the driftwood.
  [3.1, 21.7, 3, 1.9, 0.3, 1],
  [5.6, 18, 2.1, 1.1, -0.35, 0.8],
  // The shoulders of the meltwater.
  [4.6, 25.6, 1.9, 1.6, 0.2, 0.9],
  [13.9, 20.9, 2.5, 1.7, 0.42, 1],
  [12.6, 26.4, 2, 1.3, -0.3, 0.7],
  // Horns and bays of the lower berm, west of the start.
  [-4.7, 23.2, 3.9, 2.1, 0.12, 1],
  [-10.4, 18.6, 3, 1.4, -0.3, 0.85],
  [-15, 25.1, 3.3, 2, 0.24, 0.95],
  [-25.6, 22.9, 3.6, 1.6, -0.2, 0.8],
  [-37.4, 25.8, 4.1, 2, 0.16, 0.85],
  // And east of it.
  [20.6, 18.2, 2.6, 1.2, -0.24, 0.75],
  [21.8, 25.3, 3.2, 1.8, 0.2, 0.9],
  [34.8, 22.4, 3.4, 1.6, -0.18, 0.75],
];
/** Tries for each square metre of an apron. Most of them fail in the gaps and on the edges. */
const APRON_TRIES = 105;
/** Length of a storm-thrown stone in metres. Its `size` is 0.45 of that. */
const SHINGLE_LENGTH = [0.05, 0.32] as const;
const SIZE_OF_LENGTH = 0.45;

/** The near beach between the aprons, where the wind keeps the sand clean: metres east, then metres inland. */
const STRANDLINE = { x0: -18, x1: 24, inland0: 13, inland1: 30 } as const;

/**
 * The sea-arch in the south-west: its middle, the direction of its span (+ to the tarn), and the part of the span where
 * its opening and its outline stand against the sky. Only bare volcanic ground shows behind that part.
 */
const ARCH_SKY = { x: -65.2, z: 80.6, spanX: 0.8988, spanZ: 0.4384, from: -12, to: 16 } as const;

/** Pockets of large cobbles on the dry shoulders of the meltwater: [x, z, radius, cobbles]. */
const POCKETS: readonly (readonly [number, number, number, number])[] = [
  [6.9, 51.6, 0.75, 6],
  [5.4, 55.9, 0.8, 7],
  [14.3, 57.6, 0.8, 6],
  [4.3, 58.9, 0.7, 5],
];

/** In the middle of the shingle. The butt points to the meltwater, and the long side meets the south-west wind. */
const SPAR: Spar = { x: 4, z: 52.5, angle: 2.27, length: 3.4, girth: 0.17 };

const onLoop = ([x, z]: (typeof RIDGE_LOOP)[number]) => ({ x, z });

/** The way up: from the beach, through the cleft that hides the lagoon, to the overlook. 38 to 50 m between points. */
export const RIDGE_WAYPOINTS: ReadonlyArray<{ x: number; z: number }> = RIDGE_LOOP.slice(0, RIDGE_TOP + 1).map(onLoop);

/** The way back: from the overlook down the lagoon side to the beach. */
export const RIDGE_RETURN_WAYPOINTS: ReadonlyArray<{ x: number; z: number }> = RIDGE_LOOP.slice(RIDGE_TOP).map(onLoop);

/** In the cleft on the way up. Looks along the climb between its two walls, with the lagoon out of sight. */
export const RIDGE_ASCENT_VANTAGE: VantagePoint = { name: 'ridge-ascent', x: 137, z: 104.5, yaw: -1.4, pitch: 0.09 };

const LAST_BEND = onLoop(RIDGE_LOOP[RIDGE_TOP - 1]!);

/**
 * At the last bend of the cleft, 42 m of climbing before the overlook. Looks up between the walls to the break
 * in the rock where the lagoon opens. A walk that starts here and goes straight ahead ends at the overlook.
 */
export const RIDGE_CLEFT_START_VANTAGE: VantagePoint = {
  name: 'ridge-cleft-start',
  ...LAST_BEND,
  yaw: Math.atan2(LAST_BEND.x - OVERLOOK.x, LAST_BEND.z - OVERLOOK.z),
  pitch: 0.12,
};

/**
 * Three steps from the path toward the rim. Looks west-north-west along the coast: the tarn and the lone horn on
 * the left, the headland and the lagoon below, the tableland in the middle and the twin horn at the right edge.
 */
export const RIDGE_OVERLOOK_VANTAGE: VantagePoint = {
  name: 'ridge-overlook',
  x: OVERLOOK.x + 3 * OVERLOOK.aheadX,
  z: OVERLOOK.z + 3 * OVERLOOK.aheadZ,
  yaw: OVERLOOK.yaw,
  pitch: -0.14,
};

/** Finds the point with a given distance from the waterline, on a north-south line. */
export function onShore(x: number, inland: number): number {
  let low = -60;
  let high = 130;
  for (let i = 0; i < 30; i++) {
    const middle = (low + high) / 2;
    if (shoreDistance(x, middle) < inland) low = middle;
    else high = middle;
  }
  return (low + high) / 2;
}

function placeColumns(terrain: IcelandTerrain): Column[] {
  const next = random(9107);
  const columns: Column[] = [];
  const lattice = 0.6;
  const fill = (cx: number, cz: number, reach: number, top: (x: number, z: number, ground: number) => number | null) => {
    const rows = Math.ceil(reach / (lattice * 0.866));
    for (let j = -rows; j <= rows; j++) {
      for (let i = -rows - 2; i <= rows + 2; i++) {
        const x = cx + (i + (j & 1) * 0.5) * lattice + (next() - 0.5) * 0.05;
        const z = cz + j * lattice * 0.866 + (next() - 0.5) * 0.05;
        const jitter = next();
        const turn = next();
        const lean = next();
        if (Math.hypot(x - cx, z - cz) > reach) continue;
        const ground = terrain.getHeight(x, z);
        const height = top(x, z, ground);
        if (height === null) continue;
        columns.push({ x, z, ground, top: height + (jitter - 0.5) * (height - ground < 0.1 ? 0.08 : 0.16), radius: 0.345, turn: (turn - 0.5) * 0.12, lean: (lean - 0.5) * 0.02 });
      }
    }
  };
  for (const stack of STACKS) {
    fill(stack.x, stack.z, stack.reach, (x, z, ground) => {
      const d = Math.hypot(x - stack.x, z - stack.z) / stack.reach + 0.28 * noise2(x * 0.7, z * 0.7);
      if (d > 0.98) return null;
      // High in the middle and low at the edge. Waves broke each column at a height of its own.
      const share = clamp01(1.06 - d) ** 0.9 * (0.86 + 0.46 * noise2(x * 0.9 + 9, z * 0.9));
      return share < 0.07 ? null : ground + Math.max(0.1, stack.rise * share);
    });
  }
  // The headland wears columns on its seaward side. The landward slope stays open to walk up.
  fill(HEADLAND.x, HEADLAND.z, 19, (x, z, ground) => {
    const dx = x - HEADLAND.x;
    const dz = z - HEADLAND.z;
    const seaward = -dz * 0.86 - dx * 0.5;
    const d = Math.hypot(dx, dz) + 1.6 * noise2(x * 0.35, z * 0.35);
    if (d < 9 && headland(x, z) > HEADLAND.height * 0.72) return ground + 0.09; // a worn pavement to stand on
    if (seaward < 3.5 || d < 8.5 || d > 17.5 || headland(x, z) < 0.05) return null;
    const step = Math.round((0.5 + 0.9 * noise2(x * 0.42 + 3, z * 0.42)) * 5) / 5;
    const crown = smoothstep(17.5, 9, d);
    return ground + 0.12 + Math.max(0, step) * (0.35 + 1.15 * crown);
  });
  return columns;
}

/** Rocks against the outermost high columns of each stack, large ones first, and scree that rolled a little farther. */
function placeToes(columns: readonly Column[]): ToeRock[] {
  const next = random(5519);
  const toes: ToeRock[] = [];
  for (const stack of STACKS) {
    const raised = columns.filter((c) => c.top - c.ground > 0.22 && Math.hypot(c.x - stack.x, c.z - stack.z) <= stack.reach + 0.5);
    const lay = (large: boolean) => {
      const a = next() * Math.PI * 2;
      const radius = large ? (0.3 + 0.2 * next()) * Math.sqrt(stack.rise) : 0.12 + 0.16 * next() ** 1.6;
      const roll = next();
      const turn = next() * Math.PI * 2;
      const [dx, dz] = [Math.cos(a), Math.sin(a)];
      // Walk in from outside until a column is near.
      let out = stack.reach + 1.4;
      const near = () => raised.some((c) => Math.hypot(c.x - stack.x - dx * out, c.z - stack.z - dz * out) < 0.55);
      while (out > 0 && !near()) out -= 0.1;
      if (out <= 0) return;
      const away = out + (large ? 0.45 * radius : radius + 0.9 * roll ** 1.6);
      const [x, z] = [stack.x + dx * away, stack.z + dz * away];
      if (toes.some((o) => Math.hypot(o.x - x, o.z - z) < 0.68 * (o.radius + radius))) return;
      toes.push({ x, z, radius, turn });
    };
    for (let i = 0; i < stack.reach * 9; i++) lay(true);
    for (let i = 0; i < stack.reach * 14; i++) lay(false);
  }
  return toes;
}

interface Spot {
  readonly x: number;
  readonly z: number;
}

/** Metres past the span of the sea-arch (- on the side of the lagoon), and metres along it. */
const acrossArch = ({ x, z }: Spot) => {
  const [dx, dz] = [x - ARCH_SKY.x, z - ARCH_SKY.z];
  return { past: dz * ARCH_SKY.spanX - dx * ARCH_SKY.spanZ, along: dx * ARCH_SKY.spanX + dz * ARCH_SKY.spanZ };
};

/** True where a thing would show in or beside the opening of the arch, to a walker at one of `eyes` on the shore side. */
export function behindArch(eyes: readonly Spot[], spot: Spot): boolean {
  const at = acrossArch(spot);
  if (at.past < 1) return false;
  return eyes.some((eye) => {
    const from = acrossArch(eye);
    if (from.past > -1) return false;
    const u = from.along + ((at.along - from.along) * from.past) / (from.past - at.past);
    return u > ARCH_SKY.from && u < ARCH_SKY.to;
  });
}

/** Where a walker sees the arch against the sky: the whole near shore, the way west, and the last steps to the opening. */
export const archEyes = (): Spot[] => [
  ...Array.from({ length: 17 }, (_, i) => -58 + i * 6).flatMap((x) => [4, 11.5, 22].map((inland) => ({ x, z: onShore(x, inland) }))),
  ...[10, 20, 32].flatMap((back) => [-4, 0, 4].map((aside) => ({
    x: ARCH_SKY.x + ARCH_SKY.spanZ * back + ARCH_SKY.spanX * aside,
    z: ARCH_SKY.z - ARCH_SKY.spanX * back + ARCH_SKY.spanZ * aside,
  }))),
];

/** Metres from a point to the middle line of the trunk. */
export function fromSpar(spar: Spar, { x, z }: Spot): number {
  const [cos, sin] = [Math.cos(spar.angle), Math.sin(spar.angle)];
  const along = (x - spar.x) * cos + (z - spar.z) * sin;
  const past = Math.max(0, Math.abs(along) - spar.length / 2);
  return Math.hypot(past, (z - spar.z) * cos - (x - spar.x) * sin);
}

/**
 * How thick the storm shingle lies at a place, 0 to 1. The outline of an apron is ragged, the wind sweeps slanting lanes of
 * black sand through it, and old runnels cut it from the land to the sea. `heart` is 1 in the middle of the apron.
 */
export function shingleCover(x: number, inland: number): { cover: number; heart: number } {
  let [cover, heart] = [0, 0];
  const [wx, wi] = [x + 1.1 * noise2(x * 0.42 + 7, inland * 0.42), inland + 0.8 * noise2(x * 0.42, inland * 0.42 + 31)];
  for (const [cx, middle, long, wide, slant, thick] of APRONS) {
    const [u, w] = [wx - cx, wi - middle - slant * (wx - cx)];
    if (Math.abs(u) > long * 2.4 || Math.abs(w) > wide * 2.4) continue;
    const q = Math.hypot(u / long, w / wide);
    // A full middle, a ragged edge, and a thin halo of stragglers.
    const here = thick * (0.93 * smoothstep(1.12, 0.45, q) + 0.07 * smoothstep(2.3, 0.9, q));
    if (here > cover) cover = here;
    heart = Math.max(heart, thick * smoothstep(1, 0.15, q));
  }
  if (cover === 0) return { cover, heart };
  const lane = smoothstep(-0.5, -0.2, noise2(0.34 * x + 0.62 * inland + 90, 0.12 * inland - 0.1 * x)); // wind
  const runnel = smoothstep(0.02, 0.12, Math.abs(noise2(x * 0.36 + 0.5 * noise2(x * 0.2, inland * 0.3), inland * 0.07 + 57))); // water
  const clump = 0.45 + 0.55 * smoothstep(-0.35, 0.3, noise2(x * 1.15 + 13, inland * 1.15) + 0.4 * noise2(x * 2.9, inland * 2.9 + 5));
  const left = lane * runnel * clump;
  return { cover: cover * left, heart: heart * left };
}

/**
 * What the winter storms left on the south beach: cobbles bedded beside the meltwater and against the driftwood, and
 * aprons of mixed shingle. Large stones come first, and no stone lies on another.
 */
function placeWrack(terrain: IcelandTerrain, solid: readonly (Spot & { readonly reach: number })[]): Stone[] {
  const next = random(7331);
  const wrack: Stone[] = [];
  const outflow: Outflow = { edge: 0, bed: 0, carve: 0 };
  const start = { x: START.x, z: onShore(START.x, START.inland) };
  /** `size` is about 0.45 of the length of a stone. `bank` is how far it stays from the water. */
  const lay = (x: number, z: number, size: number, sunk: number, rank: number, turn: number, bank: number, touch = 0.98) => {
    if (Math.hypot(x - start.x, z - start.z) < START.clear + size) return false;
    if (outflowForm(x, z, shoreDistance(x, z), outflow).edge > -bank - size) return false;
    if (solid.some((o) => Math.hypot(o.x - x, o.z - z) < o.reach + size)) return false;
    if (fromSpar(SPAR, { x, z }) < SPAR.girth * 0.8 + size * 0.7) return false;
    if (wrack.some((o) => Math.hypot(o.x - x, o.z - z) < (o.size + size) * touch)) return false;
    wrack.push({ x, z, y: terrain.getHeight(x, z), size, turn, squash: 0.44 + 0.2 * next(), kind: Math.floor(next() * 3), sunk, rank });
    return true;
  };
  const bedded = () => 0.42 + 0.12 * next();

  for (const [cx, cz, radius, count] of POCKETS) {
    let laid = 0;
    for (let tries = 0; laid < count && tries < 400; tries++) {
      const a = next() * Math.PI * 2;
      const away = laid === 0 ? 0 : radius * Math.sqrt(next());
      const size = laid === 0 ? 0.144 : 0.075 + 0.06 * next() ** 1.4;
      if (lay(cx + Math.cos(a) * away, cz + Math.sin(a) * away, size, bedded(), 0, next() * Math.PI * 2, 0.45, 0.9)) laid++;
    }
    // Small stones fill the gaps.
    for (let i = 0; i < 44; i++) {
      const a = next() * Math.PI * 2;
      const away = radius * 1.35 * Math.sqrt(next());
      lay(cx + Math.cos(a) * away, cz + Math.sin(a) * away, 0.03 + 0.045 * next() ** 2, bedded(), 0.1 + 0.9 * next(), next() * Math.PI * 2, 0.45, 0.9);
    }
  }

  // The south-west storms wedge cobbles against the long side that they meet.
  const [cos, sin] = [Math.cos(SPAR.angle), Math.sin(SPAR.angle)];
  const [windX, windZ] = [-sin, cos];
  const wedge = (along: number, gap: number, size: number, rank: number) => {
    const off = SPAR.girth * 0.82 + size * 0.75 + gap;
    return lay(SPAR.x + cos * along + windX * off, SPAR.z + sin * along + windZ * off, size, bedded(), rank, next() * Math.PI * 2, 0.6, 0.86);
  };
  for (let i = 0, laid = 0; laid < 7 && i < 200; i++) if (wedge(-0.35 + (next() - 0.5) * 1.7, 0.16 * next() ** 2, 0.075 + 0.05 * next(), 0)) laid++;
  for (let i = 0; i < 50; i++) wedge(-0.35 + (next() + next() - 1) * 1.35, 0.42 * next() ** 1.5, 0.026 + 0.03 * next(), 0.1 + 0.9 * next());

  const [shortest, longest] = SHINGLE_LENGTH;
  const steep = 1.5;
  const pieces = APRONS.flatMap(([cx, middle, long, wide, slant]) =>
    Array.from({ length: Math.round(APRON_TRIES * Math.PI * long * wide) }, () => {
      const [away, a] = [2.2 * next() ** 0.62, next() * Math.PI * 2];
      const x = cx + Math.cos(a) * away * long;
      const inland = middle + slant * (x - cx) + Math.sin(a) * away * wide;
      const { cover, heart } = shingleCover(x, inland);
      // Many small stones, few large ones, as surf breaks them. The large ones stay in the heart of an apron.
      const most = shortest + (longest - shortest) * (0.3 + 0.7 * heart);
      const length = shortest * (1 - next() * (1 - (shortest / most) ** steep)) ** (-1 / steep);
      return { x, inland, cover, size: length * SIZE_OF_LENGTH, turn: next(), chance: next(), rank: next() };
    }),
  )
    .filter(({ chance, cover }) => chance < cover)
    .sort((a, b) => b.size - a.size);
  for (const { x, inland, size, turn, rank } of pieces) {
    const z = onShore(x, inland);
    // Waves leave the long side of a stone along the shore, more or less.
    const way = Math.atan2(z - onShore(x + 0.5, inland), 0.5);
    lay(x, z, size, bedded() - 0.04, rank, way + (turn + next() - 1) * 1.7 + (turn < 0.5 ? Math.PI : 0), 0.35, 0.88);
  }
  return wrack;
}

/** Places where the scanned cover of the stacks has a gap. The sand is flat there, so nothing may stop a walker. */
const BARE_COLUMNS: readonly (readonly [x: number, z: number])[] = [
  [-100.48, 12.35], [-99.89, 12.32], [-99.3, 12.3], [97.41, -1.57], [96.49, 3.08], [93.8, 3.6], [94.12, 4.13], [109.38, 4.63],
  [91.38, 11.9], [91.12, 12.44], [92.32, 14.54], [91.39, 15.02], [92, 15.03],
];
const isBare = ({ x, z }: Spot) => BARE_COLUMNS.some(([bx, bz]) => Math.hypot(bx - x, bz - z) < 0.05);

/** The part of the ground that the map of the contact shadows covers, in metres. A shadow over its edge would smear outward. */
const inContactMap = ({ x, z, radius }: Obstacle) => {
  const reach = radius * 1.9 + 0.12;
  return Math.abs(x) + reach < 130 && z - reach > -50 && z + reach < 110;
};

export function createLayout(terrain: IcelandTerrain): Layout {
  const chunkNext = random(311);
  const chunks = CHUNKS.map(([x, inland, size], i): Chunk => {
    const z = onShore(x, inland);
    return { x, z, y: terrain.getHeight(x, z), size, turn: chunkNext() * Math.PI * 2, seed: 400 + i * 7 };
  });
  const columns = placeColumns(terrain);
  const toes = placeToes(columns);

  const next = random(2027);
  const scatter: Stone[] = [];
  const outflow: Outflow = { edge: 0, bed: 0, carve: 0 };
  for (let tries = 0; scatter.length < SCATTER && tries < 60000; tries++) {
    const near = next() < 0.62;
    const x = near ? (next() + next() - 1) * 34 : (next() * 2 - 1) * 112;
    const inland = 1 + next() * 62;
    const kind = next();
    const turn = next();
    const squash = next();
    const size = 0.035 * (1 - next() * 0.985) ** -0.52;
    const chance = next();
    const z = onShore(x, inland);
    // Stones gather in drifts, on the berm, and around the basalt.
    const drift = smoothstep(0.02, 0.42, noise2(x * 0.11 + 40, z * 0.13) + 0.5 * noise2(x * 0.37, z * 0.41));
    const berm = smoothstep(36, 46, inland) * smoothstep(64, 54, inland);
    let foot = 0;
    for (const stack of STACKS) foot = Math.max(foot, 1 - Math.abs(Math.hypot(x - stack.x, z - stack.z) / stack.reach - 1.25) * 1.6);
    if (chance > clamp01(0.012 + 0.6 * drift * drift + 0.5 * berm + 0.9 * foot)) continue;
    if (chunks.some((c) => Math.hypot(c.x - x, c.z - z) < c.size * 0.7 + size)) continue;
    if (outflowForm(x, z, shoreDistance(x, z), outflow).edge > -0.4) continue; // the meltwater runs clear
    scatter.push({
      x, z, y: terrain.getHeight(x, z), size: Math.min(0.34, size), turn: turn * 6.283, squash: 0.45 + 0.35 * squash, kind: Math.floor(kind * 3),
      sunk: 0.54, rank: scatter.length / SCATTER,
    });
  }

  // Lyme grass holds the crests of the dunes, in tight clumps. None grows on the flanks, in the hollows or on open sand,
  // and none where it would stand as a dark fringe on the skyline behind the arch.
  const eyes = archEyes();
  const grass: Stone[] = [];
  const dune: Dune = { height: 0, snow: 0, wet: 0, crest: 0 };
  for (let tries = 0; grass.length < 300 && tries < 40000; tries++) {
    const x = (next() * 2 - 1) * 100;
    const inland = 40 + next() * 66;
    const turn = next();
    const grow = next();
    const chance = next();
    const z = onShore(x, inland);
    const clump = smoothstep(0.02, 0.3, noise2(x * 0.09 + 70, z * 0.09) + 0.6 * noise2(x * 0.33, z * 0.33));
    duneForm(x, z, inland, dune);
    if (dune.crest <= 0.62 || dune.height <= 0.65 || chance > clump * dune.crest || headland(x, z) > 0.1 || behindArch(eyes, { x, z })) continue;
    grass.push({ x, z, y: terrain.getHeight(x, z), size: 0.55 + 0.6 * grow * (0.5 + 0.5 * clump), turn: turn * 6.283, squash: 1, kind: 0, sunk: 0, rank: 0 });
  }

  const wrack = placeWrack(terrain, [
    ...chunks.map((c) => ({ x: c.x, z: c.z, reach: c.size * 0.7 })),
    ...columns.map((c) => ({ x: c.x, z: c.z, reach: c.radius + 0.05 })),
    ...toes.map((t) => ({ x: t.x, z: t.z, reach: t.radius })),
  ]);
  const start = { x: START.x, z: onShore(START.x, START.inland) };
  const stones = [
    ...scatter.filter((s, i) => {
      if (Math.hypot(s.x - start.x, s.z - start.z) < START.clear + s.size) return false;
      const inland = shoreDistance(s.x, s.z);
      const { x0, x1, inland0, inland1 } = STRANDLINE;
      if (wrack.some((o) => Math.hypot(o.x - s.x, o.z - s.z) < o.size + s.size)) return false;
      if (s.x < x0 || s.x > x1 || inland < inland0 || inland > inland1) return true;
      // Clean sand sets off the aprons, so three of five loose stones between them go.
      return i % 5 < 2 && fromSpar(SPAR, s) > SPAR.girth + s.size;
    }),
    ...wrack,
  ];

  const boundary = boundaryZones();
  const contacts: Contact[] = [
    ...boundary.map((o) => ({ x: o.x, z: o.z, radius: o.radius * 0.85, strength: 0.5 })).filter(inContactMap),
    ...chunks.map((c) => ({ x: c.x, z: c.z, radius: c.size * 0.52, strength: 0.86 })),
    ...columns.map((c) => ({ x: c.x, z: c.z, radius: c.radius * 1.25, strength: 0.5 })),
    ...toes.map((t) => ({ x: t.x, z: t.z, radius: t.radius * 1.1, strength: 0.55 })),
    ...stones.filter((s) => s.size > 0.07).map((s) => ({ x: s.x, z: s.z, radius: s.size * 0.95, strength: 0.6 })),
    ...wrack.filter((s) => s.size > 0.04 && s.size <= 0.07).map((s) => ({ x: s.x, z: s.z, radius: s.size, strength: 0.3 })),
    ...Array.from({ length: 12 }, (_, i) => {
      const along = ((i + 0.5) / 12 - 0.5) * SPAR.length;
      return { x: SPAR.x + Math.cos(SPAR.angle) * along, z: SPAR.z + Math.sin(SPAR.angle) * along, radius: SPAR.girth * 1.1, strength: 0.5 };
    }),
    ...grass.map((g) => ({ x: g.x, z: g.z, radius: 0.22 * g.size, strength: 0.5 })),
  ];
  const obstacles: Obstacle[] = [
    ...chunks.filter((c) => c.size > 0.36).map((c) => ({ x: c.x, z: c.z, radius: c.size * 0.5 + 0.22 })),
    ...columns
      .filter((c) => c.top - c.ground > 0.22 && !isBare(c))
      .map((c) => ({ x: c.x, z: c.z, radius: c.radius + 0.24 })),
    ...toes.filter((t) => t.radius > 0.28).map((t) => ({ x: t.x, z: t.z, radius: t.radius + 0.24 })),
    // The trunk is too high to walk through. Its thin end lies as low as a step.
    ...[-0.42, -0.25, -0.08, 0.08, 0.23].map((share) => ({
      x: SPAR.x + Math.cos(SPAR.angle) * SPAR.length * share, z: SPAR.z + Math.sin(SPAR.angle) * SPAR.length * share, radius: 0.42,
    })),
    ...boundary,
  ];
  return { bergs: BERGS, chunks, columns, toes, stones, grass, spar: SPAR, contacts, obstacles };
}
