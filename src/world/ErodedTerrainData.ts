import {
  BufferAttribute,
  BufferGeometry,
  ClampToEdgeWrapping,
  DataTexture,
  DataUtils,
  HalfFloatType,
  type IUniform,
  LinearFilter,
  RedFormat,
  RGBAFormat,
  Vector2,
  Vector4,
} from 'three';
import { clamp01, noise2, random, smoothstep } from './noise';

/*
 * What erosion and meltwater add to the analytic ground of IcelandTerrain. tools/bake_terrain.py makes the file.
 *
 * Four nested grids hold it, fine to coarse. A sample takes the finest grid that holds the point, and each finer
 * grid fades into the coarser one, so no seam shows. The samplers here and terrainMasks() in the shader do the same
 * sums, so the walker, the meshes and the picture agree.
 */

export const TERRAIN_DATA_NAME = 'iceland-terrain-v2';

const CHANNELS = ['deltaHeight', 'meltwaterDepth', 'horizonAO', 'flowAccum', 'snowShelter'] as const;
export type TerrainChannel = (typeof CHANNELS)[number];

interface GridMeta {
  readonly name: string;
  readonly nx: number;
  readonly nz: number;
  readonly x0: number;
  readonly z0: number;
  readonly dx: number;
  readonly dz: number;
  /** Metres over which this grid fades into the coarser one. 0 for the coarsest. */
  readonly feather: number;
  readonly channels: Readonly<Record<TerrainChannel, { readonly offset: number; readonly scale: number; readonly type: string }>>;
}

/** One thread of meltwater from its head to its mouth: x, z, half-width of the bed, height of the bed and of the water. */
export interface MeltwaterStream {
  readonly name: string;
  readonly points: readonly (readonly [x: number, z: number, half: number, bed: number, level: number])[];
}

export interface TerrainDataMeta {
  readonly version: number;
  readonly bytes: number;
  readonly grids: readonly GridMeta[];
  readonly streams: readonly MeltwaterStream[];
  readonly erosion: Readonly<Record<string, Readonly<Record<string, number>>>>;
}

interface Grid extends GridMeta {
  readonly data: Readonly<Record<TerrainChannel, Int16Array | Uint8Array>>;
}

/** Metres of water that a full channel of the mask texture stands for. */
export const MELTWATER_RANGE = 0.6;
const GRIDS = 4;

export interface TerrainTextures {
  /** Red: metres to add to the ground, as half floats. */
  readonly delta: DataTexture;
  /** Red: depth of the meltwater over MELTWATER_RANGE. Green: open sky. Blue: drainage. Alpha: lee of the wind. */
  readonly masks: DataTexture;
}

/** Needs the uniforms of ErodedTerrainData.uniforms(). It takes one texture unit. */
export const TERRAIN_DATA_GLSL = /* glsl */ `
uniform sampler2D tTerrainMasks;
uniform vec4 uTerrainArea[ ${GRIDS} ]; // x and z of the first node, nodes for each metre
uniform vec4 uTerrainCell[ ${GRIDS} ]; // place in the atlas, number of nodes
uniform float uTerrainFeather[ ${GRIDS} ];
uniform vec2 uTerrainAtlas;
/* x: metres of meltwater, y: open sky, z: drainage, w: lee of the wind. */
vec4 terrainMasks( vec2 p ) {
  vec4 found = vec4( 0.0 );
  float left = 1.0;
  for ( int i = 0; i < ${GRIDS}; i ++ ) {
    vec2 last = uTerrainCell[ i ].zw - 1.0;
    vec2 at = ( p - uTerrainArea[ i ].xy ) * uTerrainArea[ i ].zw;
    vec2 rim = min( at, last - at ) / uTerrainArea[ i ].zw;
    float share = uTerrainFeather[ i ] > 0.0 ? smoothstep( 0.0, uTerrainFeather[ i ], min( rim.x, rim.y ) ) : 1.0;
    if ( share <= 0.0 ) continue;
    vec2 uv = ( uTerrainCell[ i ].xy + clamp( at, vec2( 0.0 ), last ) + 0.5 ) / uTerrainAtlas;
    found += left * share * textureLod( tTerrainMasks, uv, 0.0 );
    left *= 1.0 - share;
    if ( left <= 0.0 ) break;
  }
  return found * vec4( ${MELTWATER_RANGE.toFixed(2)}, 1.0, 1.0, 1.0 );
}
`;

export class ErodedTerrainData {
  readonly streams: readonly MeltwaterStream[];
  private readonly grids: readonly Grid[];
  private baked?: TerrainTextures;

  constructor(readonly meta: TerrainDataMeta, buffer: ArrayBuffer) {
    if (meta.version !== 2 || meta.grids.length !== GRIDS) throw new Error('Unknown terrain data');
    if (buffer.byteLength !== meta.bytes) throw new Error(`Terrain data has ${buffer.byteLength} bytes, not ${meta.bytes}`);
    this.streams = meta.streams;
    this.grids = meta.grids.map((grid) => {
      const view = (name: TerrainChannel) => {
        const { offset, type } = grid.channels[name];
        return new (type === 'int16' ? Int16Array : Uint8Array)(buffer, offset, grid.nx * grid.nz);
      };
      return { ...grid, data: Object.fromEntries(CHANNELS.map((name) => [name, view(name)])) as Record<TerrainChannel, Int16Array | Uint8Array> };
    });
  }

  /** `base` is the folder of the two files, relative to the page. */
  static async load(base = './terrain/'): Promise<ErodedTerrainData> {
    const get = async (kind: string) => {
      const response = await fetch(`${base}${TERRAIN_DATA_NAME}.${kind}`);
      if (!response.ok) throw new Error(`${TERRAIN_DATA_NAME}.${kind}: ${response.status}`);
      return response;
    };
    const [meta, data] = await Promise.all([get('json').then((r) => r.json() as Promise<TerrainDataMeta>), get('bin').then((r) => r.arrayBuffer())]);
    return new ErodedTerrainData(meta, data);
  }

  /** Metres that erosion, talus and meltwater add to IcelandTerrain.getHeight. */
  sampleDeltaHeight(x: number, z: number): number {
    return this.sample('deltaHeight', x, z);
  }

  /** Metres of running water over the carved ground. 0 on every bank and bar. */
  sampleMeltwaterDepth(x: number, z: number): number {
    return this.sample('meltwaterDepth', x, z);
  }

  /** Share of the sky dome that the ground within 290 m leaves open, 0 to 1. The far skyline is left to the sky light. */
  sampleHorizonAO(x: number, z: number): number {
    return this.sample('horizonAO', x, z);
  }

  /** How much ground drains through a place, on a log scale from 25 m² (0) to 4 ha (1). */
  sampleFlowAccum(x: number, z: number): number {
    return this.sample('flowAccum', x, z);
  }

  /** How well the ground keeps the west-north-west wind off, 0 on scoured ribs to 1 in deep lee. */
  sampleSnowShelter(x: number, z: number): number {
    return this.sample('snowShelter', x, z);
  }

  private sample(channel: TerrainChannel, x: number, z: number): number {
    let found = 0;
    let left = 1;
    for (const grid of this.grids) {
      const { nx, nz, dx, dz, feather } = grid;
      let u = (x - grid.x0) / dx;
      let v = (z - grid.z0) / dz;
      const share = feather > 0 ? smoothstep(0, feather, Math.min(Math.min(u, nx - 1 - u) * dx, Math.min(v, nz - 1 - v) * dz)) : 1;
      if (share <= 0) continue;
      u = Math.min(nx - 1, Math.max(0, u));
      v = Math.min(nz - 1, Math.max(0, v));
      const i = Math.min(nx - 2, Math.floor(u));
      const j = Math.min(nz - 2, Math.floor(v));
      u -= i;
      v -= j;
      const data = grid.data[channel];
      const at = j * nx + i;
      const near = data[at]! + (data[at + 1]! - data[at]!) * u;
      const far = data[at + nx]! + (data[at + nx + 1]! - data[at + nx]!) * u;
      found += left * share * (near + (far - near) * v) * grid.channels[channel].scale;
      left *= 1 - share;
      if (left <= 0) break;
    }
    return found;
  }

  /** Both maps hold all four grids side by side. Made on first use. */
  textures(): TerrainTextures {
    if (this.baked) return this.baked;
    const { width, height, places } = this.atlas();
    const delta = new Uint16Array(width * height);
    const masks = new Uint8Array(width * height * 4);
    this.grids.forEach(({ nx, nz, data, channels }, k) => {
      const { x, y } = places[k]!;
      for (let j = 0, i = 0; j < nz; j++) {
        for (let at = (y + j) * width + x, end = at + nx; at < end; at++, i++) {
          delta[at] = DataUtils.toHalfFloat(data.deltaHeight[i]! * channels.deltaHeight.scale);
          masks[at * 4] = data.meltwaterDepth[i]!;
          masks[at * 4 + 1] = data.horizonAO[i]!;
          masks[at * 4 + 2] = data.flowAccum[i]!;
          masks[at * 4 + 3] = data.snowShelter[i]!;
        }
      }
    });
    const finish = (texture: DataTexture, name: string) => {
      texture.name = name;
      texture.minFilter = texture.magFilter = LinearFilter;
      texture.wrapS = texture.wrapT = ClampToEdgeWrapping;
      texture.unpackAlignment = 1;
      texture.needsUpdate = true;
      return texture;
    };
    this.baked = {
      delta: finish(new DataTexture(delta, width, height, RedFormat, HalfFloatType), 'terrain-delta'),
      masks: finish(new DataTexture(masks, width, height, RGBAFormat), 'terrain-masks'),
    };
    return this.baked;
  }

  /** What TERRAIN_DATA_GLSL reads. */
  uniforms(): Record<string, IUniform> {
    const { width, height, places } = this.atlas();
    return {
      tTerrainMasks: { value: this.textures().masks },
      uTerrainArea: { value: this.grids.map((g) => new Vector4(g.x0, g.z0, 1 / g.dx, 1 / g.dz)) },
      uTerrainCell: { value: this.grids.map((g, k) => new Vector4(places[k]!.x, places[k]!.y, g.nx, g.nz)) },
      uTerrainFeather: { value: this.grids.map((g) => g.feather) },
      uTerrainAtlas: { value: new Vector2(width, height) },
    };
  }

  dispose(): void {
    this.baked?.delta.dispose();
    this.baked?.masks.dispose();
    this.baked = undefined;
  }

  /** Two shelves with two grids on each, the tallest first. */
  private atlas(): { width: number; height: number; places: { x: number; y: number }[] } {
    const order = this.grids.map((_, k) => k).sort((a, b) => this.grids[b]!.nz - this.grids[a]!.nz);
    const places: { x: number; y: number }[] = [];
    let width = 0;
    let height = 0;
    for (let shelf = 0; shelf < order.length; shelf += 2) {
      let x = 0;
      for (const k of order.slice(shelf, shelf + 2)) {
        places[k] = { x, y: height };
        x += this.grids[k]!.nx;
      }
      width = Math.max(width, x);
      height += this.grids[order[shelf]!]!.nz;
    }
    return { width, height, places };
  }
}

// ---------------------------------------------------------------------------------------------
// Carved summits
// ---------------------------------------------------------------------------------------------

/** One peak of a massif: a leaning pyramid whose arms sink along the crest over unequal distances. */
export interface Summit {
  /** Place on the crest line, 0 to 1. */
  readonly at: number;
  /** Share of `AreteLine.rise`. */
  readonly high: number;
  /** Metres of ridge before and after the summit. A short arm is a headwall, and a long one a shoulder. */
  readonly before: number;
  readonly after: number;
  /** Metres that the side buttresses move along the crest for each metre down the face. */
  readonly skew: number;
}

export interface AreteLine {
  readonly name: string;
  /** Rough line of the crest, x and z. The sheet finds the true crest of the ground beside it. */
  readonly points: readonly (readonly [x: number, z: number])[];
  /** Metres that the highest summit stands over the ground, before strata and fractures. */
  readonly rise: number;
  /** Half-width of the sheet. */
  readonly reach: number;
  /** One to three. More of them read as a saw. */
  readonly summits: readonly Summit[];
}

/**
 * The skyline in the north, west and east, after Vestrahorn: few, broad, unequal summits, placed by hand and never in a
 * row. Nothing stands south-west, where the arch opens on the low pass to the sea.
 */
export const ARETES: readonly AreteLine[] = [
  {
    name: 'north-horn', rise: 40, reach: 66,
    points: [[-290, -442], [-262, -460], [-226, -478], [-184, -486], [-150, -492], [-112, -498], [-82, -496], [-48, -492], [-10, -492], [22, -498]],
    summits: [{ at: 0.27, high: 0.42, before: 64, after: 78, skew: 0.35 }, { at: 0.56, high: 1, before: 128, after: 58, skew: -0.3 }, { at: 0.79, high: 0.55, before: 40, after: 66, skew: 0.25 }],
  },
  { name: 'north-spur', rise: 13, reach: 34, points: [[-108, -486], [-92, -456], [-72, -428]], summits: [{ at: 0.45, high: 1, before: 30, after: 34, skew: 0.2 }] },
  {
    name: 'north-east', rise: 34, reach: 64,
    points: [[52, -506], [74, -508], [116, -500], [152, -494], [196, -486], [246, -468], [296, -440]],
    summits: [{ at: 0.42, high: 1, before: 58, after: 122, skew: 0.35 }, { at: 0.76, high: 0.4, before: 46, after: 62, skew: -0.2 }],
  },
  // The tableland keeps its long flat top. Only its blunt northern prow stands a little higher.
  { name: 'west-prow', rise: 13, reach: 58, points: [[-400, -326], [-436, -262], [-458, -178], [-453, -104]], summits: [{ at: 0.4, high: 1, before: 92, after: 134, skew: 0.15 }] },
  { name: 'west-horn', rise: 24, reach: 40, points: [[-456, 26], [-446, 66], [-434, 92], [-436, 126]], summits: [{ at: 0.6, high: 1, before: 62, after: 38, skew: 0.3 }] },
  { name: 'east-north', rise: 20, reach: 48, points: [[522, -262], [452, -252], [402, -239]], summits: [{ at: 0.58, high: 1, before: 70, after: 46, skew: -0.25 }] },
  { name: 'east-middle', rise: 25, reach: 54, points: [[556, -110], [488, -92], [426, -64]], summits: [{ at: 0.5, high: 1, before: 66, after: 74, skew: 0.3 }] },
  { name: 'east-south', rise: 18, reach: 46, points: [[544, 94], [478, 118], [430, 148]], summits: [{ at: 0.48, high: 1, before: 58, after: 60, skew: -0.3 }] },
];

export interface AreteOptions {
  readonly lines?: readonly AreteLine[];
  /** Metres between the stations along a crest. */
  readonly spacing?: number;
  /** Rows on each side of the crest. */
  readonly rows?: number;
  /** Metres that the rim lies under the ground. More than the error of the coarse far mesh. */
  readonly sink?: number;
  readonly seed?: number;
}

export interface AreteStats {
  readonly sheets: number;
  readonly triangles: number;
  /** Highest rock over the ground, in metres. */
  readonly rise: number;
  /** Least metres of ground over the rim of any sheet, also between its points. */
  readonly buried: number;
  /** Triangles of the sheets that do not look up. 0 when no sheet folds over itself. */
  readonly folded: number;
}

export interface MountainAretes {
  /**
   * Position, normal, uv in tiles of 8 m along and down the face, and `exposure`: 0 where the ground shows, 1 on bare rock.
   * The skirt of each sheet goes on straight down, so that no edge can show.
   */
  readonly geometry: BufferGeometry;
  readonly stats: AreteStats;
}

interface HeightField {
  getHeight(x: number, z: number): number;
}

const AT_TILE = 8;

/** Points at even distances along a rounded line, with the way ahead at each. */
function stationsAlong(points: AreteLine['points'], spacing: number): { x: number; z: number; tx: number; tz: number }[] {
  let line = points.map(([x, z]) => ({ x, z }));
  for (let pass = 0; pass < 3; pass++) {
    line = line.flatMap((p, i) => {
      const q = line[i + 1];
      if (!q) return [p];
      const cut = (t: number) => ({ x: p.x + (q.x - p.x) * t, z: p.z + (q.z - p.z) * t });
      return i === 0 ? [p, cut(0.75)] : i === line.length - 2 ? [cut(0.25)] : [cut(0.25), cut(0.75)];
    });
  }
  const far = [0];
  for (let i = 1; i < line.length; i++) far.push(far[i - 1]! + Math.hypot(line[i]!.x - line[i - 1]!.x, line[i]!.z - line[i - 1]!.z));
  const count = Math.max(4, Math.round(far.at(-1)! / spacing));
  let k = 0;
  const even = Array.from({ length: count + 1 }, (_, n) => {
    const s = (far.at(-1)! * n) / count;
    while (k < line.length - 2 && far[k + 1]! < s) k++;
    const t = (s - far[k]!) / (far[k + 1]! - far[k]!);
    return { x: line[k]!.x + (line[k + 1]!.x - line[k]!.x) * t, z: line[k]!.z + (line[k + 1]!.z - line[k]!.z) * t };
  });
  return withDirections(even);
}

/** The direction comes from `span` stations to each side: the wide sheets must not fold at a small bend. */
function withDirections(line: readonly { x: number; z: number }[], span = 2): { x: number; z: number; tx: number; tz: number }[] {
  return line.map((p, i) => {
    const a = line[Math.max(0, i - span)]!;
    const b = line[Math.min(line.length - 1, i + span)]!;
    const long = Math.hypot(b.x - a.x, b.z - a.z);
    return { ...p, tx: (b.x - a.x) / long, tz: (b.z - a.z) / long };
  });
}

/** Moves the line onto the crest of the ground, as a smooth curve. */
function ontoCrest(terrain: HeightField, line: ReturnType<typeof stationsAlong>, search: number, span: number): ReturnType<typeof stationsAlong> {
  let offsets = line.map(({ x, z, tx, tz }) => {
    let [best, at] = [-Infinity, 0];
    for (let o = -search; o <= search; o += 3) {
      const y = terrain.getHeight(x - tz * o, z + tx * o) - 0.12 * Math.abs(o);
      if (y > best) [best, at] = [y, o];
    }
    return at;
  });
  for (let pass = 0; pass < span * 6; pass++) offsets = offsets.map((o, i) => (o * 2 + (offsets[i - 1] ?? o) + (offsets[i + 1] ?? o)) / 4);
  return withDirections(line.map(({ x, z, tx, tz }, i) => ({ x: x - tz * offsets[i]!, z: z + tx * offsets[i]! })), span);
}

const BED = 9.5; // metres from one lava bed to the next in the headwalls

/**
 * Metres of carved rock over the ground, `s` metres along a crest and `v` (-1 to 1) across it. Summits are leaning
 * pyramids with hollow faces, and a low spine joins them. Ice has scooped bowls out of the faces between the buttresses.
 */
function carvedForm({ rise, reach, summits }: AreteLine, length: number, shift: number): (s: number, v: number) => number {
  return (s, v) => {
    const down = Math.abs(v);
    let form = 0.10 * (1 - down) ** 1.6 * (1 + 0.5 * noise2(s * 0.017 + shift, 2.5));
    for (const { at, high, before, after, skew } of summits) {
      const off = s - at * length + skew * v * reach + 7 * noise2(s * 0.013 + shift, v * 1.1 + 6);
      const along = Math.abs(off) / (off < 0 ? before : after);
      // Nearly the sum of both distances, so that four arms stand out and the faces between them stay flat.
      const out = (along ** 1.18 + down ** 1.18) ** (1 / 1.18);
      if (out >= 1) continue;
      const peak = high * ((1 - out) ** 1.22 + 0.10 * Math.max(0, 1 - out / 0.2)); // the last rock under the top is steeper
      const k = 0.08; // peaks and spine flow into each other
      const mix = clamp01(0.5 + (0.5 * (peak - form)) / k);
      form = form + (peak - form) * mix + k * mix * (1 - mix) * Math.min(1, peak / k);
    }
    const face = 4 * down * (1 - down);
    const bowl = smoothstep(0.05, 0.6, noise2(s * 0.016 + shift + 20, v * 1.3)) * face;
    const buttress = 0.5 - Math.abs(noise2(s * 0.024 + shift + 40, v * 0.55));
    return rise * Math.max(0, form * (1 - 0.42 * bowl) + 0.15 * buttress * face * smoothstep(0.02, 0.2, form));
  };
}

/** Beds of old lava, a little out of level, break off in steps. Joints split the rock in blocks. Metres to add to `lift`. */
function fractured(x: number, z: number, ground: number, lift: number, dip: number): number {
  const out = smoothstep(1.5, 8, lift);
  if (out <= 0) return 0;
  const flow = (ground + lift + dip + 5 * noise2(x * 0.017 + 3, z * 0.017)) / BED;
  const part = flow - Math.floor(flow);
  const whole = 0.35 + 0.65 * smoothstep(-0.3, 0.4, noise2(x * 0.021, z * 0.021 + 60));
  const step = (0.3 * part + 0.7 * smoothstep(0.5, 0.88, part) - part) * BED;
  // Creases, not waves: blocks meet in sharp edges, and the open joints cut in.
  const block = 3.4 * (0.32 - Math.abs(noise2(x * 0.047 + 9, z * 0.047))) + 1.7 * (0.3 - Math.abs(noise2(x * 0.11, z * 0.11 + 9)));
  return out * (whole * step + block + 0.5 * noise2(x * 0.23, z * 0.23 + 9));
}

/**
 * Carved gabbro peaks for the skyline, as sheets that are fitted onto the ground.
 * Each sheet follows the crest of the ground, and its rim lies under the ground on all sides.
 */
export function buildMountainAretes(terrain: HeightField, options: AreteOptions = {}): MountainAretes {
  const { lines = ARETES, spacing = 2.5, rows = 14, sink = 10, seed = 4711 } = options;
  const position: number[] = [];
  const normal: number[] = [];
  const uv: number[] = [];
  const exposure: number[] = [];
  const index: number[] = [];
  let [rise, buried, folded] = [0, Infinity, 0];

  lines.forEach((line, n) => {
    const next = random(seed + 97 * n);
    const stations = ontoCrest(terrain, stationsAlong(line.points, spacing), Math.min(26, line.reach * 0.6), Math.round(line.reach / spacing));
    const far = [0];
    for (let i = 1; i < stations.length; i++) far.push(far[i - 1]! + Math.hypot(stations[i]!.x - stations[i - 1]!.x, stations[i]!.z - stations[i - 1]!.z));
    const length = far.at(-1)!;
    const form = carvedForm(line, length, 100 * next());
    const lean = (next() < 0.5 ? -1 : 1) * (0.07 + 0.08 * next()); // the beds dip along the crest
    const wide = rows * 2 + 1;
    const base = position.length / 3;
    const count = stations.length * wide;
    const at = (i: number, j: number) => base + i * wide + j;

    stations.forEach(({ x: cx, z: cz, tx, tz }, i) => {
      const s = far[i]!;
      const ends = smoothstep(0, 30, s) * smoothstep(0, 30, length - s);
      for (let j = 0; j < wide; j++) {
        const across = j / rows - 1;
        // Rows stand close together at the crest, where the shape is sharp.
        const v = Math.sign(across) * Math.abs(across) ** 1.35;
        const [x, z] = [cx - tz * v * line.reach, cz + tx * v * line.reach];
        const ground = terrain.getHeight(x, z);
        const down = Math.abs(v);
        let lift = ends * form(s, v);
        lift = Math.max(0, lift + fractured(x, z, ground, lift, lean * s));
        const rim = Math.max(1 - smoothstep(0, 14, Math.min(s, length - s)), smoothstep(0.72, 1, down));
        position.push(x, ground + lift - rim * sink, z);
        exposure.push(clamp01((lift - rim * sink) / Math.max(3, 0.16 * line.rise)));
        rise = Math.max(rise, lift - rim * sink);
      }
    });

    const sheet: number[] = [];
    for (let i = 0; i < stations.length - 1; i++) {
      for (let j = 0; j < wide - 1; j++) {
        const [a, b, c, d] = [at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1)];
        // The diagonal that lies higher keeps the crest and the ribs sharp.
        const y = (p: number) => position[p * 3 + 1]!;
        if (y(a) + y(d) > y(b) + y(c)) sheet.push(a, c, d, a, d, b);
        else sheet.push(a, c, b, b, c, d);
      }
    }
    folded += writeNormals(position, sheet, normal, base, count);

    stations.forEach((_, i) => {
      // Metres down the face, out from the crest.
      const slope = new Float64Array(wide);
      for (const way of [-1, 1]) {
        for (let j = rows + way; j >= 0 && j < wide; j += way) {
          const [p, q] = [at(i, j) * 3, at(i, j - way) * 3];
          slope[j] = slope[j - way]! + way * Math.hypot(position[p]! - position[q]!, position[p + 1]! - position[q + 1]!, position[p + 2]! - position[q + 2]!);
        }
      }
      for (const v of slope) uv.push(far[i]! / AT_TILE, v / AT_TILE);
    });
    index.push(...sheet);

    // The rim, once around, and a wall straight down from it.
    const last = stations.length - 1;
    const rimLine = [
      ...Array.from({ length: last }, (_, i) => at(i, 0)),
      ...Array.from({ length: wide - 1 }, (_, j) => at(last, j)),
      ...Array.from({ length: last }, (_, i) => at(last - i, wide - 1)),
      ...Array.from({ length: wide - 1 }, (_, j) => at(0, wide - 1 - j)),
    ];
    const foot = position.length / 3;
    for (const p of rimLine) {
      position.push(position[p * 3]!, position[p * 3 + 1]! - sink, position[p * 3 + 2]!);
      normal.push(normal[p * 3]!, normal[p * 3 + 1]!, normal[p * 3 + 2]!);
      uv.push(uv[p * 2]!, uv[p * 2 + 1]! + sink / AT_TILE);
      exposure.push(0);
    }
    rimLine.forEach((p, k) => {
      const m = (k + 1) % rimLine.length;
      const q = rimLine[m]!;
      index.push(p, q, foot + k, q, foot + m, foot + k);
      for (let t = 0; t < 1; t += 0.25) {
        const [x, y, z] = [0, 1, 2].map((axis) => position[p * 3 + axis]! + (position[q * 3 + axis]! - position[p * 3 + axis]!) * t) as [number, number, number];
        buried = Math.min(buried, terrain.getHeight(x, z) - y);
      }
    });
  });

  const geometry = new BufferGeometry();
  geometry.name = 'mountain-aretes';
  geometry.setAttribute('position', new BufferAttribute(Float32Array.from(position), 3));
  geometry.setAttribute('normal', new BufferAttribute(Float32Array.from(normal), 3));
  geometry.setAttribute('uv', new BufferAttribute(Float32Array.from(uv), 2));
  geometry.setAttribute('exposure', new BufferAttribute(Float32Array.from(exposure), 1));
  geometry.setIndex(new BufferAttribute(Uint32Array.from(index), 1));
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return { geometry, stats: { sheets: lines.length, triangles: index.length / 3, rise, buried, folded } };
}

/** Adds one soft normal for each point of a sheet. Returns the number of triangles that do not look up. */
function writeNormals(position: readonly number[], sheet: readonly number[], normal: number[], base: number, count: number): number {
  const sum = new Float64Array(count * 3);
  let folded = 0;
  for (let i = 0; i < sheet.length; i += 3) {
    const [a, b, c] = [sheet[i]! * 3, sheet[i + 1]! * 3, sheet[i + 2]! * 3];
    const [ux, uy, uz] = [0, 1, 2].map((k) => position[b + k]! - position[a + k]!) as [number, number, number];
    const [vx, vy, vz] = [0, 1, 2].map((k) => position[c + k]! - position[a + k]!) as [number, number, number];
    const face = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx] as const;
    if (face[1] <= 0) folded++;
    for (const p of [a, b, c]) for (let k = 0; k < 3; k++) sum[p - base * 3 + k]! += face[k]!;
  }
  for (let i = 0; i < sum.length; i += 3) {
    const long = Math.hypot(sum[i]!, sum[i + 1]!, sum[i + 2]!) || 1;
    normal.push(sum[i]! / long, sum[i + 1]! / long, sum[i + 2]! / long);
  }
  return folded;
}

/**
 * Highest angle of a mesh over the level of an eye, in degrees, for each heading (0 is north, 90 is east) and half a
 * degree to each side. It takes the highest corner of each triangle that touches the slice, so it is never too low.
 */
export function skylineOf(geometry: BufferGeometry, eye: { x: number; y: number; z: number }, headings: readonly number[]): number[] {
  const position = geometry.getAttribute('position');
  const index = geometry.getIndex()!;
  const top = headings.map(() => -90);
  const degrees = 180 / Math.PI;
  for (let i = 0; i < index.count; i += 3) {
    let [low, high, angle] = [Infinity, -Infinity, -90];
    let first = 0;
    for (let k = 0; k < 3; k++) {
      const p = index.getX(i + k);
      const [x, y, z] = [position.getX(p) - eye.x, position.getY(p) - eye.y, position.getZ(p) - eye.z];
      let heading = Math.atan2(x, -z) * degrees;
      if (k === 0) first = heading;
      heading = first + ((((heading - first + 180) % 360) + 360) % 360) - 180;
      low = Math.min(low, heading);
      high = Math.max(high, heading);
      angle = Math.max(angle, Math.atan2(y, Math.hypot(x, z)) * degrees);
    }
    headings.forEach((h, k) => {
      const at = low + ((((h - low) % 360) + 360) % 360);
      if ((at <= high + 0.5 || at - 360 >= low - 0.5) && angle > top[k]!) top[k] = angle;
    });
  }
  return top;
}
