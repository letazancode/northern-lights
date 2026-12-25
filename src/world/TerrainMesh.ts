import {
  BufferAttribute,
  BufferGeometry,
  DataTexture,
  Group,
  type InterleavedBufferAttribute,
  type IUniform,
  LinearFilter,
  MathUtils,
  Mesh,
  type MeshStandardMaterial,
  RedFormat,
  Sphere,
  Vector3,
} from 'three';
import type { ClimateUniforms } from '../engine/LightTransport';
import { buildMountainAretes, type ErodedTerrainData, TERRAIN_DATA_GLSL } from './ErodedTerrainData';
import {
  beachSlope,
  type Berm,
  bermForm,
  type Dune,
  duneForm,
  headland,
  type IcelandTerrain,
  LAGOON,
  mountainHeight,
  type Outflow,
  outflowForm,
  type RidgeCover,
  ridgeCover,
  type RidgeForm,
  ridgeForm,
  rimRock,
  shoreDistance,
  TARN,
  type Tarn,
  tarnForm,
  WET_LINE,
} from './IcelandTerrain';
import { MIRROR_GLSL, type MirrorUniforms } from './LagoonWater';
import type { MountainMassifsHandle } from './MountainMassifs';
import { AERIAL_GLSL, natureMaterial } from './natureMaterial';
import { noise2, smoothstep } from './noise';
import { MICRO_RELIEF_TILE_METRES, type PbrTextureSet, TERRAIN_LAYERS, TERRAIN_TILE_METRES } from './PbrTextures';
import { type ProceduralTextures, TILE } from './ProceduralTextures';
import { EROSION_AREA, type ErosionMaps } from './TerrainErosion';

const HALF = 720;
const CHUNK = 56; // cells along one side of a culling block

/** Grid lines, close together on the beach and wide apart on the far peaks. */
function gridLines(from: number, to: number, spacing: (at: number) => number): Float64Array {
  const lines = [from];
  let at = from;
  while (at < to) {
    at += spacing(at + 0.5 * spacing(at));
    lines.push(at);
  }
  return Float64Array.from(lines);
}

const ramp = (at: number, keys: readonly (readonly [number, number])[]) => {
  let i = 0;
  while (i < keys.length - 2 && at > keys[i + 1]![0]) i++;
  const [a, va] = keys[i]!;
  const [b, vb] = keys[i + 1]!;
  return va + (vb - va) * Math.min(1, Math.max(0, (at - a) / (b - a)));
};

/** Metres on each side of the edge of the meltwater that one byte of the grid can hold. */
const EDGE_REACH = 4;
const SLOPE_REACH = 0.25;

export interface GroundGrid {
  readonly ground: BufferGeometry[];
  /** The lagoon surface uses the same grid, so that the waterline has no gaps. */
  readonly water: { position: Float32Array; depth: Float32Array; index: Uint32Array };
}

/** Spacing of the grid lines in metres where the terrain has carved channels and walls: [place, spacing]. */
const FINE = {
  east: [[46, 0.5], [60, 0.62], [228, 0.62], [258, 1.8], [300, 3.4], [720, 5.2]],
  west: [[46, 0.5], [62, 0.75], [110, 1], [140, 1.6], [230, 3.4], [720, 5.2]],
  south: [[-720, 8], [-600, 3.6], [-300, 3], [-60, 2.6], [4, 0.6], [18, 0.42], [62, 0.42], [128, 0.6], [147, 0.62], [165, 1.1], [240, 3.4], [720, 6.5]],
} as const;

/**
 * Metres to the nearest edge of the baked meltwater, positive in the water. The shader needs it for the wet collar,
 * because the baked depth is 0 on all dry ground. Far from the water it is `-EDGE_REACH`.
 */
function waterline(eroded: ErodedTerrainData): (x: number, z: number) => number {
  const cell = 0.25;
  const points = eroded.streams.flatMap((stream) => stream.points);
  const margin = EDGE_REACH + 4;
  const x0 = Math.min(...points.map((p) => p[0])) - margin;
  const z0 = Math.min(...points.map((p) => p[1])) - margin;
  const nx = Math.ceil((Math.max(...points.map((p) => p[0])) + margin - x0) / cell) + 1;
  const nz = Math.ceil((Math.max(...points.map((p) => p[1])) + margin - z0) / cell) + 1;
  const wet = new Uint8Array(nx * nz);
  for (let j = 0, i = 0; j < nz; j++) for (let k = 0; k < nx; k++, i++) wet[i] = eroded.sampleMeltwaterDepth(x0 + k * cell, z0 + j * cell) > 0 ? 1 : 0;

  /** Cells to the nearest one of a kind, in two sweeps (Borgefors 1986). */
  const reach = (kind: number) => {
    const far = Float32Array.from(wet, (w) => (w === kind ? 0 : 1e6));
    const pull = (at: number, k: number, j: number, dk: number, dj: number) => {
      if (k + dk >= 0 && k + dk < nx && j + dj >= 0 && j + dj < nz) far[at] = Math.min(far[at]!, far[at + dj * nx + dk]! + Math.hypot(dk, dj));
    };
    for (let j = 0; j < nz; j++) for (let k = 0; k < nx; k++) for (const [dk, dj] of BEFORE) pull(j * nx + k, k, j, dk, dj);
    for (let j = nz - 1; j >= 0; j--) for (let k = nx - 1; k >= 0; k--) for (const [dk, dj] of BEFORE) pull(j * nx + k, k, j, -dk, -dj);
    return far;
  };
  const [toWet, toDry] = [reach(1), reach(0)];
  const at = (k: number, j: number) => (toDry[j * nx + k]! - toWet[j * nx + k]!) * cell;
  return (x, z) => {
    const [u, v] = [(x - x0) / cell, (z - z0) / cell];
    if (u < 0 || v < 0 || u >= nx - 1 || v >= nz - 1) return -EDGE_REACH;
    const [k, j] = [Math.floor(u), Math.floor(v)];
    const [a, b] = [u - k, v - j];
    return (at(k, j) * (1 - a) + at(k + 1, j) * a) * (1 - b) + (at(k, j + 1) * (1 - a) + at(k + 1, j + 1) * a) * b;
  };
}
const BEFORE = [[-1, 0], [0, -1], [-1, -1], [1, -1]] as const;

/**
 * Ground and water on one grid. With baked erosion on the terrain, the grid is finer in the channels and the cleft.
 * With `massifs`, the painted peaks go down under them, and their rock and snow leave the ground by the same share.
 */
export function buildGrid(terrain: IcelandTerrain, detail: number, massifs?: Pick<MountainMassifsHandle, 'groundHeight' | 'suppressMask'>): GroundGrid {
  const { eroded } = terrain;
  const inside = eroded && waterline(eroded);
  const xs = gridLines(-HALF, HALF, (x) =>
    eroded ? detail * ramp(Math.abs(x), x > 0 ? FINE.east : FINE.west) :
    // The ridge stands in the east, so the fine part of the grid reaches farther there, finest at the overlook and in the cleft.
    detail * ramp(Math.abs(x), x > 0 ? [[40, 0.5], [120, 1.05], [152, 0.75], [228, 0.75], [258, 1.9], [290, 3.6], [720, 5.6]] : [[40, 0.5], [120, 1.2], [230, 3.4], [720, 5.6]]),
  );
  const zs = gridLines(-HALF, HALF, (z) =>
    detail * ramp(z, eroded ? FINE.south : [[-720, 9], [-600, 4], [-300, 3], [-60, 2.6], [4, 0.6], [18, 0.42], [58, 0.42], [110, 1], [240, 3.6], [720, 7]]),
  );
  const columns = xs.length;
  const rows = zs.length;
  const count = columns * rows;
  const position = new Float32Array(count * 3);
  const zone = new Uint8Array(count * 4); // peak share, bare basalt share, ridge snow, ridge moss
  const wind = new Uint8Array(count * 4); // dune snow, seepage of the dunes and the rills of the tarn, dune crest, bare rock on the ridge and the headland
  const flow = new Uint8Array(count * 4); // metres inside the meltwater, slope of the beach, shingle on the berms, ridge share
  const cover: RidgeCover = { snow: 0, moss: 0 };
  const outflow: Outflow = { edge: 0, bed: 0, carve: 0 };
  const berm: Berm = { height: 0, shingle: 0 };
  const dune: Dune = { height: 0, snow: 0, wet: 0, crest: 0 };
  const ridge: RidgeForm = { share: 0, crest: 0, away: 0, gap: 0 };
  const tarn: Tarn = { share: 0, ground: 0, wet: 0 };
  for (let j = 0, i = 0; j < rows; j++) {
    for (let k = 0; k < columns; k++, i++) {
      const x = xs[k]!;
      const z = zs[j]!;
      position[i * 3] = x;
      position[i * 3 + 1] = massifs ? massifs.groundHeight(x, z) : terrain.getHeight(x, z);
      position[i * 3 + 2] = z;
      zone[i * 4] = 255 * smoothstep(1, 12, mountainHeight(x, z)) * (massifs ? 1 - massifs.suppressMask(x, z) : 1);
      zone[i * 4 + 1] = 255 * smoothstep(0.25, 1.1, headland(x, z));
      ridgeCover(x, z, position[i * 3 + 1]!, cover);
      zone[i * 4 + 2] = 255 * cover.snow;
      zone[i * 4 + 3] = 255 * cover.moss;
      const shore = shoreDistance(x, z);
      duneForm(x, z, shore, dune);
      const bare = rimRock(x, z);
      const { share } = ridgeForm(x, z, 0, ridge);
      const open = (1 - smoothstep(0, 0.25, share)) * (1 - bare); // the ridge and the headland cover the dunes
      wind[i * 4] = 255 * dune.snow * open;
      wind[i * 4 + 1] = 255 * Math.max(Math.min(0.9, dune.wet) * open, tarnForm(x, z, tarn).wet * smoothstep(13, 17, Math.hypot(x - TARN.x, z - TARN.z))); // the shader draws the shore itself
      wind[i * 4 + 2] = 255 * dune.crest * open;
      wind[i * 4 + 3] = 255 * bare;
      const edge = inside ? inside(x, z) : outflowForm(x, z, shore, outflow).edge;
      flow[i * 4] = 255 * Math.min(1, Math.max(0, 0.5 + (0.5 * edge) / EDGE_REACH));
      flow[i * 4 + 1] = 255 * Math.min(1, Math.max(0, beachSlope(shore) / SLOPE_REACH));
      flow[i * 4 + 2] = 255 * bermForm(x, z, shore, berm).shingle * open;
      flow[i * 4 + 3] = 255 * share;
    }
  }

  const heightAt = (k: number, j: number) => position[(j * columns + k) * 3 + 1]!;
  const normal = new Float32Array(count * 3);
  const n = new Vector3();
  for (let j = 0; j < rows; j++) {
    const j0 = Math.max(0, j - 1);
    const j1 = Math.min(rows - 1, j + 1);
    for (let k = 0; k < columns; k++) {
      const k0 = Math.max(0, k - 1);
      const k1 = Math.min(columns - 1, k + 1);
      n.set(
        (heightAt(k0, j) - heightAt(k1, j)) / (xs[k1]! - xs[k0]!),
        1,
        (heightAt(k, j0) - heightAt(k, j1)) / (zs[j1]! - zs[j0]!),
      )
        .normalize()
        .toArray(normal, (j * columns + k) * 3);
    }
  }

  /**
   * The two triangles of a cell. On eroded ground the cut goes between the corners that differ least in height, so it
   * runs along the banks and the walls and not across them, which would draw saw teeth.
   */
  const split = (a: number, b: number, c: number, d: number) => {
    const y = (v: number) => position[v * 3 + 1]!;
    return eroded && Math.abs(y(a) - y(d)) < Math.abs(y(b) - y(c)) ? ([a, b, d, a, d, c] as const) : ([a, b, c, c, b, d] as const);
  };

  // One set of vertices, many index lists: no seams, and hidden blocks are skipped.
  const shared = {
    position: new BufferAttribute(position, 3),
    normal: new BufferAttribute(normal, 3),
    zone: new BufferAttribute(zone, 4, true),
    wind: new BufferAttribute(wind, 4, true),
    flow: new BufferAttribute(flow, 4, true),
  };
  const ground: BufferGeometry[] = [];
  const corner = new Vector3();
  for (let j = 0; j < rows - 1; j += CHUNK) {
    for (let k = 0; k < columns - 1; k += CHUNK) {
      const index: number[] = [];
      const points: Vector3[] = [];
      for (let b = j; b < Math.min(rows - 1, j + CHUNK); b++) {
        for (let a = k; a < Math.min(columns - 1, k + CHUNK); a++) {
          const v = b * columns + a;
          index.push(...split(v, v + columns, v + 1, v + columns + 1));
          if ((a - k) % 8 === 0 && (b - j) % 8 === 0) points.push(corner.fromArray(position, v * 3).clone());
        }
        points.push(corner.fromArray(position, (b * columns + Math.min(columns - 1, k + CHUNK)) * 3).clone());
      }
      const geometry = new BufferGeometry();
      for (const [name, attribute] of Object.entries(shared)) geometry.setAttribute(name, attribute);
      geometry.setIndex(new BufferAttribute(Uint32Array.from(index), 1));
      geometry.boundingSphere = new Sphere().setFromPoints(points);
      geometry.boundingSphere.radius += 26; // erosion and unsampled points
      ground.push(geometry);
    }
  }

  const waterIndex: number[] = [];
  const waterPosition: number[] = [];
  const waterDepth: number[] = [];
  const remap = new Map<number, number>();
  const waterVertex = (v: number) => {
    let at = remap.get(v);
    if (at === undefined) {
      at = remap.size;
      remap.set(v, at);
      waterPosition.push(position[v * 3]!, 0, position[v * 3 + 2]!);
      waterDepth.push(-position[v * 3 + 1]!);
    }
    return at;
  };
  for (let j = 0; j < rows - 1; j++) {
    for (let k = 0; k < columns - 1; k++) {
      const v = j * columns + k;
      const corners = [v, v + columns, v + 1, v + columns + 1] as const;
      if (corners.every((c) => position[c * 3 + 1]! >= 0)) continue;
      for (const corner of split(...corners)) waterIndex.push(waterVertex(corner));
    }
  }
  return {
    ground,
    water: {
      position: Float32Array.from(waterPosition),
      depth: Float32Array.from(waterDepth),
      index: Uint32Array.from(waterIndex),
    },
  };
}

export const CONTACT_AREA = { x: 0, z: 30, width: 260, depth: 160 };
const CONTACT_WIDTH = 2048;
const CONTACT_HEIGHT = 1280;

export interface Contact {
  readonly x: number;
  readonly z: number;
  /** Radius of the footprint in metres. */
  readonly radius: number;
  /** 0 to 1. */
  readonly strength: number;
}

/** Soft darkening under and around props, seen from above. */
export function bakeContacts(contacts: Iterable<Contact>): DataTexture {
  const data = new Uint8Array(CONTACT_WIDTH * CONTACT_HEIGHT).fill(255);
  const perX = CONTACT_WIDTH / CONTACT_AREA.width;
  const perZ = CONTACT_HEIGHT / CONTACT_AREA.depth;
  for (const { x, z, radius, strength } of contacts) {
    const cx = (x - CONTACT_AREA.x + CONTACT_AREA.width / 2) * perX - 0.5;
    const cz = (z - CONTACT_AREA.z + CONTACT_AREA.depth / 2) * perZ - 0.5;
    const reach = radius * 1.9 + 0.12;
    for (let j = Math.ceil(cz - reach * perZ); j <= cz + reach * perZ; j++) {
      if (j < 0 || j >= CONTACT_HEIGHT) continue;
      for (let i = Math.ceil(cx - reach * perX); i <= cx + reach * perX; i++) {
        if (i < 0 || i >= CONTACT_WIDTH) continue;
        const d = Math.hypot((i - cx) / perX, (j - cz) / perZ);
        const shade = 1 - strength * (1 - smoothstep(radius * 0.55, reach, d));
        const at = j * CONTACT_WIDTH + i;
        data[at] = data[at]! * shade;
      }
    }
  }
  const texture = new DataTexture(data, CONTACT_WIDTH, CONTACT_HEIGHT, RedFormat);
  texture.minFilter = texture.magFilter = LinearFilter;
  texture.needsUpdate = true;
  return texture;
}

const L = TERRAIN_LAYERS;
/** Tiles of a layer in one metre, as shader text. */
const tiles = (layer: number, times = 1) => (times / TERRAIN_TILE_METRES[layer]!).toFixed(5);

/**
 * The scans were graded for a night picture, and each dark layer gets this gain, in the order of TERRAIN_LAYERS. Dry
 * black sand then reflects 1.9%, beach stones 2.8% and basalt 3 to 4%. With 3% the sand was as pale as the mud of a gravel
 * pit under the moon. Snow and moss are right as they are.
 */
export const LAYER_GAIN = [3.1, 2, 1.9, 1.9, 1, 1] as const;

/** Colour of dry black sand against its scan: 12% less blue, and no more light in all. Wet sand, stones and snow keep theirs. */
export const DRY_SAND_TINT = [1.035, 1, 0.88] as const;

/**
 * Most turn of one cell of a layer in radians, in the order of TERRAIN_LAYERS. Loose stones lie in any direction. Ripples
 * of sand and snow keep to the wind. The joints of a cliff run on for metres, so -1 leaves that scan whole.
 */
const LAYER_TURN = [0.14, Math.PI, -1, Math.PI, 0.2, Math.PI] as const;
/** Cells of that kind along one tile. */
const HEX = 1.6;

/** Texels of one layer: linear colour and height in `a`, slope east and south, roughness and AO in `n`. */
const SCANNED_LAYERS = /* glsl */ `
uniform highp sampler2DArray tAlbedoHeightArray;
uniform highp sampler2DArray tNormalRoughAoArray;
uniform sampler2D tMicroRelief;
const float LAYER_GAIN[ 6 ] = float[ 6 ]( ${LAYER_GAIN.map((gain) => gain.toFixed(2)).join(', ')} );
void layerTexel( int layer, vec2 uv, vec2 dx, vec2 dy, out vec4 a, out vec4 n ) {
  a = textureGrad( tAlbedoHeightArray, vec3( uv, float( layer ) ), dx, dy );
  n = textureGrad( tNormalRoughAoArray, vec3( uv, float( layer ) ), dx, dy );
  if ( LAYER_GAIN[ layer ] > 1.0 ) {
    // The pale grains and chips of the scan bend over before they turn gray.
    a.rgb *= LAYER_GAIN[ layer ];
    a.rgb /= 1.0 + max( 0.0, dot( a.rgb, vec3( 0.2126, 0.7152, 0.0722 ) ) - 0.050 ) / 0.080;
  }
  n.xy = n.xy * 2.0 - 1.0;
  float up = sqrt( max( 0.0, 1.0 - dot( n.xy, n.xy ) ) );
  n.xy /= max( up, 0.25 );
}
/* Grains of 1 to 3 mm: slope along both axes, tone about 0, and AO. A second copy, turned and three times wider, hides the tile. */
vec4 grainAt( vec2 p, vec2 dx, vec2 dy ) {
  const float PER = ${(1 / MICRO_RELIEF_TILE_METRES).toFixed(3)};
  const mat2 TWIST = mat2( 0.8, 0.6, -0.6, 0.8 );
  vec4 a = textureGrad( tMicroRelief, p * PER, dx * PER, dy * PER );
  vec4 b = textureGrad( tMicroRelief, TWIST * p * PER * 0.31 + 0.3, TWIST * dx * PER * 0.31, TWIST * dy * PER * 0.31 );
  return vec4( ( a.xy * 2.0 - 1.0 ) + 0.54 * ( ( b.xy * 2.0 - 1.0 ) * TWIST ), 2.0 * ( a.b - 0.5 ) + 1.3 * ( b.b - 0.5 ), a.a * mix( 1.0, b.a, 0.5 ) );
}`;

/** The same two functions from the five maps that are baked at the start, for a world without the scanned set. */
const BAKED_LAYERS = /* glsl */ `
uniform sampler2D tSandA; uniform sampler2D tSandD;
uniform sampler2D tShingleA; uniform sampler2D tShingleD;
uniform sampler2D tRockA; uniform sampler2D tRockD;
uniform sampler2D tSnowA; uniform sampler2D tSnowD;
void layerTexel( int layer, vec2 uv, vec2 dx, vec2 dy, out vec4 a, out vec4 n ) {
  if ( layer == ${L.BLACK_SAND} || layer == ${L.TUNDRA_MOSS} ) { a = textureGrad( tSandA, uv, dx, dy ); n = textureGrad( tSandD, uv, dx, dy ); a.a = n.a; }
  else if ( layer == ${L.BASALT_CLIFF} ) { a = textureGrad( tRockA, uv, dx, dy ); n = textureGrad( tRockD, uv, dx, dy ); }
  else if ( layer == ${L.ARCTIC_SNOW} ) { a = textureGrad( tSnowA, uv, dx, dy ); n = textureGrad( tSnowD, uv, dx, dy ); a.a = n.a; }
  else { a = textureGrad( tShingleA, uv, dx, dy ); n = textureGrad( tShingleD, uv, dx, dy ); }
  a.rgb *= a.rgb;
  if ( layer == ${L.TUNDRA_MOSS} ) a.rgb = vec3( 0.0185, 0.0245, 0.0150 ) * mix( 0.55, 1.25, n.a );
  n.xy = n.xy * 2.0 - 1.0;
}
vec4 grainAt( vec2 p, vec2 dx, vec2 dy ) {
  vec4 a = textureGrad( tSandD, p * ${(1.83 / TILE.sand).toFixed(4)}, dx * ${(1.83 / TILE.sand).toFixed(4)}, dy * ${(1.83 / TILE.sand).toFixed(4)} );
  return vec4( a.xy * 2.0 - 1.0, 0.0, a.a );
}`;

/** Ground without baked erosion: no meltwater, open sky, no drainage, a little shelter. */
const NO_TERRAIN_DATA = 'vec4 terrainMasks( vec2 p ) { return vec4( 0.0, 1.0, 0.0, 0.35 ); }';

/**
 * Layers of scanned ground, and the rock and snow of the mountains. The ground and the crest sheets both use it, so
 * a sheet goes over into the ground without a seam.
 */
const LAYERS_GLSL = (scanned: boolean) => /* glsl */ `
uniform vec3 uAuroraLight;
${AERIAL_GLSL}
${scanned ? SCANNED_LAYERS : BAKED_LAYERS}
/* tileNoise( p + 512.0, ivec2( 4096 ), seed ), the same value. The period is a power of two, so a mask does the work of four slow remainders. */
float field( vec2 p, int seed ) {
  p += 512.0;
  vec2 cell = floor( p );
  vec2 f = p - cell;
  vec2 u = f * f * f * ( f * ( f * 6.0 - 15.0 ) + 10.0 );
  uvec4 ends = uvec4( ( ( ivec2( cell ).xyxy + ivec4( 0, 0, 1, 1 ) ) & 4095 ) + seed * 131 ) * uvec4( 1597334673U, 3812015801U, 1597334673U, 3812015801U );
  uvec4 n = ends.xzxz ^ ends.yyww;
  n *= 1597334673U;
  n ^= n >> 15U;
  n *= 2246822519U;
  vec4 angle = vec4( n >> 8U ) * ( 6.2831853 / 16777216.0 );
  vec4 g = cos( angle ) * ( f.x - vec4( 0.0, 1.0, 0.0, 1.0 ) ) + sin( angle ) * ( f.y - vec4( 0.0, 0.0, 1.0, 1.0 ) );
  return 1.5 * mix( mix( g.x, g.y, u.x ), mix( g.z, g.w, u.x ), u.y );
}
/* Three sizes. A loop, because each copy of the noise makes Direct3D build this large shader longer. */
float field3( vec2 p, int seed ) {
  float sum = 0.0;
  float gain = 0.6;
  for ( int i = 0; i < 2 + uOne; i ++ ) {
    sum += gain * field( p * ( i == 0 ? 1.0 : i == 1 ? 2.13 : 4.7 ), seed + i );
    gain *= 0.5;
  }
  return sum;
}
/* The first 'count' of four noises, each at its own place. One copy of the code for all of them, for the same reason. */
vec4 fields( int count, vec4 x, vec4 y, ivec4 seed ) {
  vec4 all = vec4( 0.0 );
  for ( int i = 0; i < count; i ++ ) {
    all += field( vec2( x.x, y.x ), seed.x ) * vec4( equal( ivec4( i ), ivec4( 0, 1, 2, 3 ) ) );
    x = x.yzwx;
    y = y.yzwx;
    seed = seed.yzwx;
  }
  return all;
}
const vec2 LEE = vec2( 0.8, 0.6 ); // the way the wind blows, east and south

float keyShade = 1.0; // the share of the moonlight that gets here, set once at the start of a surface
/*
 * The soft shadow of the moon turns its samples in every pixel. On smooth snow that shows as a weave of light and dark
 * pixels. The pixels of a block of 2 x 2 turn them by even steps, so their mean is smooth. Each difference here is a sum of two neighbours,
 * because one of them has the other sign, and it is right for coarse and for fine derivatives, and for either way up.
 */
float steadyShade( float shade ) {
  vec2 sign2 = 2.0 * mod( floor( gl_FragCoord.xy ), 2.0 ) - 1.0;
  return 0.25 * ( abs( dFdx( shade * sign2.x ) ) + abs( dFdy( shade * sign2.y ) ) );
}
#ifdef CLIMATE_ATMO
  #if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS == 3
    #define icelandKeyShadow() keyShade // from here on, so the lamp of Three.js takes the smooth value too
    #define SET_KEY_SHADE icelandEvenTurn = true; keyShade = steadyShade( natureKeyShadow() );
  #else
    #define SET_KEY_SHADE keyShade = steadyShade( natureKeyShadow() );
  #endif
#else
  #define SET_KEY_SHADE
#endif

/* Colour, height 0 to 1, what the relief adds to the world normal, roughness and AO. */
struct Layer { vec3 c; float h; vec3 n; float r; float o; };

const float LAYER_TURN[ 6 ] = float[ 6 ]( ${LAYER_TURN.map((turn) => turn.toFixed(4)).join(', ')} );
/*
 * A layer without its tile (Heitz and Neyret, Mikkelsen). The plane is cut into triangles, and each corner lays its own copy of
 * the scan, turned and shifted at random. Where copies meet, the higher one shows, so stones stay whole and the contrast
 * stays that of the scan. A corner that cannot win is not read: most places need one or two of the three. The nearest comes
 * first, because its height tells how much the others can still get: under 1/512 is nothing.
 */
void hexTexel( int layer, vec2 uv, vec2 dx, vec2 dy, out vec4 a, out vec4 n ) {
  vec2 at = vec2( uv.x - 0.57735027 * uv.y, 1.15470054 * uv.y ) * ${HEX.toFixed(2)};
  ivec2 cell = ivec2( floor( at ) );
  vec2 f = fract( at );
  bool upper = f.x + f.y > 1.0;
  vec3 near = upper ? vec3( 1.0 - f.y, 1.0 - f.x, f.x + f.y - 1.0 ) : vec3( f.x, f.y, 1.0 - f.x - f.y );
  near *= near * near;
  near /= near.x + near.y + near.z;
  float most = max( near.x, max( near.y, near.z ) );
  float sum = 0.0;
  float reach = 1.0;
  a = vec4( 0.0 );
  n = vec4( 0.0 );
  int k = near.x >= most ? 0 : near.y >= most ? 1 : 2;
  for ( int turns = 0; turns < 2 + uOne; turns ++ ) { // three, but Direct3D must not unroll it at every call
    float behind = most - ( k == 0 ? near.x : k == 1 ? near.y : near.z );
    if ( ! ( behind > 0.45 ) && behind < reach ) {
      ivec2 corner = cell + ( k == 0 ? ivec2( 1, 0 ) : k == 1 ? ivec2( 0, 1 ) : ivec2( upper ) );
      float turn = ( 2.0 * hash12( corner + 157 * layer ) - 1.0 ) * LAYER_TURN[ layer ];
      vec2 shift = vec2( hash12( corner + 157 * layer + 7919 ), hash12( corner + 157 * layer + 104729 ) );
      mat2 lay = mat2( cos( turn ), sin( turn ), -sin( turn ), cos( turn ) );
      vec2 middle = vec2( float( corner.x ) + 0.5 * float( corner.y ), 0.8660254 * float( corner.y ) ) / ${HEX.toFixed(2)};
      vec4 ak;
      vec4 nk;
      layerTexel( layer, lay * ( uv - middle ) + shift, lay * dx, lay * dy, ak, nk );
      nk.xy = nk.xy * lay; // back to the axes of the plane
      float w = exp2( 40.0 * ( 0.30 * ( ak.a - 0.5 ) - behind ) ); // height moves the border, and the border is narrow
      a += w * ak;
      n += w * nk;
      sum += w;
      if ( turns == 0 ) reach = 0.225 + 0.30 * ( 1.0 - ak.a );
    }
    k = k == 2 ? 0 : k + 1;
  }
  a /= sum;
  n /= sum;
}
void scanTexel( int layer, vec2 uv, vec2 dx, vec2 dy, out vec4 a, out vec4 n ) {
  if ( LAYER_TURN[ layer ] < 0.0 ) layerTexel( layer, uv, dx, dy, a, n );
  else hexTexel( layer, uv, dx, dy, a, n );
}

/*
 * One layer on a plane. A second copy, three times wider and turned by 21 degrees, comes in with 'wide'. The higher of
 * the two shows, so the stones stay whole. Both are read at their own mipmap level and nothing is blurred.
 */
Layer layerAt( int layer, vec2 uv, vec2 dx, vec2 dy, float wide ) {
  const mat2 WIDE = mat2( 0.31, 0.12, -0.12, 0.31 );
  vec4 a = vec4( 0.0 );
  vec4 n = vec4( 0.0 );
  for ( int i = 0; i < 1 + uOne; i ++ ) {
    vec4 a2;
    vec4 n2;
    scanTexel( layer, uv, dx, dy, a2, n2 );
    if ( i == 0 ) {
      a = a2;
      n = n2;
      // Even a second copy of full height would not show here, so it is not read.
      if ( wide + 0.55 * ( 1.0 - a.a ) * min( 1.0, 3.0 * wide ) <= 0.30 ) break;
      uv = WIDE * uv + 0.37;
      dx = WIDE * dx;
      dy = WIDE * dy;
    } else {
      n2.xy = n2.xy * WIDE / 0.33242; // back to the axes of the first copy
      float k = smoothstep( 0.30, 0.70, wide + 0.55 * ( a2.a - a.a ) * min( 1.0, 3.0 * wide ) );
      a = mix( a, a2, k );
      n = mix( n, n2, k );
    }
  }
  return Layer( a.rgb, a.a, vec3( n.x, 0.0, n.y ), n.z, n.w );
}

/*
 * How much of a layer with height 'above' covers one with height 'below'. It fills the low places first, and the
 * tall ones stand out of it to the last. 0 at w = 0 and 1 at w = 1.
 */
float overShare( float below, float above, float w ) {
  float k = w + 0.55 * ( above - below ) * min( 1.0, 3.0 * w ) * min( 1.0, 3.0 * ( 1.0 - w ) + 0.15 );
  return smoothstep( 0.34, 0.66, clamp( k, 0.0, 1.0 ) );
}
void mixIn( inout Layer b, Layer t, float k ) {
  b.c = mix( b.c, t.c, k );
  b.h = mix( b.h, t.h, k );
  b.n = mix( b.n, t.n, k );
  b.r = mix( b.r, t.r, k );
  b.o = mix( b.o, t.o, k );
}
float layOver( inout Layer b, Layer t, float w ) {
  float k = overShare( b.h, t.h, w );
  mixIn( b, t, k );
  return k;
}
/* The slope east and south of a smooth value that is known only in this pixel and its neighbours. */
vec2 riseOf( float value, vec3 dx, vec3 dy ) {
  float det = dx.x * dy.z - dx.z * dy.x;
  float ex = dFdx( value );
  float ey = dFdy( value );
  if ( abs( det ) < 1e-9 ) return vec2( 0.0 );
  vec2 rise = vec2( ex * dy.z - ey * dx.z, ey * dx.x - ex * dy.x ) / det;
  return rise * min( 1.0, 3.0 / max( length( rise ), 0.001 ) );
}

/* Too steep to hold anything loose, 0 to 1. */
float bareRock( vec3 base, float n1 ) { return 1.0 - smoothstep( 0.66, 0.82, base.y + 0.07 * n1 ); }

/*
 * Beds of old lava, 5 to 25 m thick and a little out of level. beds.x: tone of the bed, beds.y: 1 on the shelf at its top, where
 * loose snow lies, beds.z: 1 in the shadow under its broken edge. Along the bed the edge breaks off and starts again.
 * Only the mountains have 'shelves', and without them y and z are 0.
 * Also what breaks up their snow. torn.x: patches in four sizes, torn.y: how the snow line wanders.
 * The 14 noises go in four steps, because each step needs the one before. One loop, for the same reason as in field3.
 */
void lavaBeds( vec3 p, bool shelves, out vec3 beds, out vec2 torn ) {
  const vec4 SIZE = vec4( 0.013, 0.041, 0.14, 0.41 );
  beds = vec3( 0.0 );
  torn = vec2( 0.0 );
  float dip = 0.0;
  float flow = 0.0;
  vec2 q = p.xz;
  for ( int i = 0; i < ( shelves ? 4 : 2 ); i ++ ) {
    // The breakup lies on the face and not on the map, so that it never runs out into streaks on steep rock.
    vec2 onFace = vec2( dot( q, vec2( 0.8, -0.6 ) ), 0.72 * dot( q, vec2( 0.6, 0.8 ) ) + 1.25 * p.y );
    vec4 n = fields( ! shelves || i == 2 ? 2 : 4,
      i == 0 ? p.x * vec4( 0.045, 0.21, 0.023, 0.023 ) + vec4( 0.0, 0.0, 0.0, 40.0 ) : i == 1 ? vec4( dip * vec3( 0.19, 0.52, 0.031 ), p.x * 0.012 ) : i == 2 ? vec4( dot( p.xz, vec2( 0.041, 0.037 ) ) + 5.3 * floor( flow ), q.x * 0.0061, 0.0, 0.0 ) : onFace.x * SIZE,
      i == 0 ? p.z * vec4( 0.045, 0.21, 0.023, 0.023 ) + vec4( 0.0, 0.0, 0.0, 40.0 ) : i == 1 ? vec4( 1.3, 4.7, 7.1, p.z * 0.012 ) : i == 2 ? vec4( dot( p.xz, vec2( -0.033, 0.045 ) ), q.y * 0.0061, 0.0, 0.0 ) : onFace.y * SIZE,
      i == 0 ? ivec4( 284, 288, 230, 231 ) : i == 1 ? ivec4( 285, 286, 289, 291 ) : i == 2 ? ivec4( 290, 221, 0, 0 ) : ivec4( 232, 233, 234, 235 ) );
    if ( i == 0 ) {
      dip = p.y + 0.09 * p.x - 0.06 * p.z + 3.2 * n.x + 1.1 * n.y;
      q = p.xz + 14.0 * n.zw;
    } else if ( i == 1 ) {
      beds.x = n.x + 0.35 * n.y;
      flow = dip / 11.0 + 1.10 * n.z + 0.55 * n.w;
    } else if ( i == 2 ) {
      float part = fract( flow );
      float whole = smoothstep( -0.08, 0.42, n.x );
      beds.y = whole * smoothstep( 0.0, 0.10, part ) * ( 1.0 - smoothstep( 0.16, 0.40, part ) );
      beds.z = whole * smoothstep( 0.72, 0.90, part ) * ( 1.0 - smoothstep( 0.96, 1.0, part ) );
      torn.y = n.y;
    } else torn.x = dot( n, vec4( 0.66, 0.40, 0.20, 0.10 ) );
  }
}

/*
 * Bare basalt. The scan has the joints and the chips. Each lava bed has its own tone, its shelf catches the sky and its
 * foot lies in shadow, and runoff stains fall straight down across them. 'peak' is 1 on the far mountains, where copies
 * 7 and 24 times wider carry the faces, so there is broken rock of every size from 40 m down to a pixel.
 */
Layer basaltAt( vec3 p, vec3 dx, vec3 dy, vec3 base, float wide, float peak, vec3 beds ) {
  Layer rock = Layer( vec3( 0.0 ), 0.5, vec3( 0.0 ), 0.85, 1.0 );
  Layer face = rock;
  Layer wall = rock;
  vec3 w = pow( abs( base ), vec3( 5.0 ) );
  w /= w.x + w.y + w.z;
  w = max( w - 0.02, 0.0 );
  w /= w.x + w.y + w.z;
  // The near rock and the two wide copies of the far one, each on the three world planes. One copy of the layer, see field3.
  for ( int k = peak < 1.0 ? 0 : 3; k < ( peak > 0.0 ? 9 : 3 ); k ++ ) {
    int size = k / 3;
    int plane = k - 3 * size;
    if ( plane == 0 ) wall = Layer( vec3( 0.0 ), 0.0, vec3( 0.0 ), 0.0, 0.0 );
    float share = plane == 0 ? w.x : plane == 1 ? w.y : w.z;
    if ( share > 0.0 ) {
      float scale = size == 0 ? ${tiles(L.BASALT_CLIFF)} : size == 1 ? ${tiles(L.BASALT_CLIFF, 1 / 7)} : ${tiles(L.BASALT_CLIFF, 1 / 24)};
      vec3 at = ( size == 2 ? p + 31.0 : p ) * scale;
      vec3 atx = dx * scale;
      vec3 aty = dy * scale;
      Layer l = layerAt( ${L.BASALT_CLIFF},
        plane == 0 ? at.zy : plane == 1 ? at.xz + 0.71 : at.xy + 0.43,
        plane == 0 ? atx.zy : plane == 1 ? atx.xz : atx.xy,
        plane == 0 ? aty.zy : plane == 1 ? aty.xz : aty.xy,
        size == 0 ? wide : size == 1 ? 0.40 : 0.0 );
      wall.c += share * l.c;
      wall.h += share * l.h;
      wall.n += share * ( plane == 0 ? vec3( 0.0, l.n.z, l.n.x ) : plane == 1 ? l.n : vec3( l.n.x, l.n.z, 0.0 ) );
      wall.r += share * l.r;
      wall.o += share * l.o;
    }
    if ( k == 2 ) rock = wall;
    if ( k == 5 ) face = wall;
  }
  if ( peak > 0.0 ) { // 'wall' is the widest copy now
    face.h = mix( face.h, wall.h, 0.55 );
    face.n = face.n + 0.90 * wall.n;
    face.c *= mix( 0.62, 1.30, smoothstep( 0.30, 0.80, wall.h ) );
    face.o *= mix( 0.55, 1.0, smoothstep( 0.22, 0.55, face.h ) );
    mixIn( rock, face, peak );
  }
  rock.c *= mix( vec3( 0.70, 0.73, 0.79 ), vec3( 1.24, 1.14, 1.02 ), smoothstep( -0.40, 0.45, beds.x ) );
  float upright = 1.0 - smoothstep( 0.55, 0.80, base.y );
  float cut = peak * ( 1.0 - smoothstep( 0.80, 0.94, base.y ) );
  rock.n.y += cut * ( 0.30 * beds.y - 0.38 * beds.z );
  rock.c *= 1.0 - 0.42 * cut * beds.z;
  rock.o *= 1.0 - 0.45 * cut * beds.z;
  if ( upright > 0.0 ) {
    float turned = smoothstep( 0.30, 0.70, abs( base.x ) / max( abs( base.x ) + abs( base.z ), 0.001 ) );
    float run = 0.0;
    for ( int i = 0; i < 1 + uOne; i ++ ) { // the two ways that a face can look, and most faces look one way
      float share = i == 0 ? 1.0 - turned : turned;
      if ( share > 0.0 ) run += share * field3( vec2( ( i == 0 ? p.x : p.z ) * 0.42, p.y * 0.06 ), 287 );
    }
    float drip = upright * smoothstep( 0.05, 0.50, run );
    rock.c *= 1.0 - 0.34 * drip;
    rock.r = mix( rock.r, 0.64, 0.6 * drip );
  }
  return rock;
}

/*
 * How much snow the mountains hold, -0.4 to 1.2. The rock decides: 'relief' is its slope (xyz, as in Layer) and height
 * (w). Snow lies where the broken rock looks up, on the shelves of the lava beds, in the low places and in hollows, and the
 * west-north-west wind packs the lee and scours the crests. Drainage only helps a little and never along its whole
 * length: a gully that is filled from top to foot reads as a painted stripe. 'land' is terrainMasks(), 'shelf' and 'torn' are from lavaBeds.
 */
float peakSnow( vec3 p, vec3 base, vec4 land, vec4 relief, float shelf, vec2 torn ) {
  float breakup = torn.x;
  float lee = dot( base.xz, LEE );
  float line = 62.0 + 26.0 * torn.y + 16.0 * breakup - 16.0 * lee - 26.0 * max( 0.0, - base.z );
  float high = smoothstep( line - 44.0, line + 40.0, p.y );
  float up = normalize( base + 1.15 * relief.xyz ).y;
  float hold = 0.66 * smoothstep( 0.42, 0.94, up ) + 0.44 * smoothstep( 0.52, 0.86, base.y ) - 0.36;
  hold += 0.26 * shelf * ( 1.0 - smoothstep( 0.82, 0.95, base.y ) );
  hold += 0.85 * ( 0.52 - relief.w );
  hold += 0.46 * smoothstep( 0.08, 0.40, land.z ) * smoothstep( -0.25, 0.25, breakup );
  hold += 0.16 * lee + 0.26 * ( land.w - 0.4 ) + 0.95 * breakup;
  // The highest rims stand in the wind.
  hold -= 0.30 * smoothstep( 105.0, 165.0, p.y ) * ( 1.0 - smoothstep( 0.62, 0.88, base.y ) );
  // Old avalanche snow lies in soft fans on the talus at the foot.
  float apron = smoothstep( 0.72, 0.90, base.y ) * smoothstep( 6.0, 22.0, p.y ) * ( 1.0 - smoothstep( 28.0, 54.0, p.y ) );
  float fans = apron * ( 0.30 + 0.62 * breakup + 0.30 * ( land.w - 0.4 ) + 0.35 * ( 0.5 - relief.w ) );
  return max( high * ( hold + 0.30 ) - 0.30 * ( 1.0 - high ), fans );
}
/* The share of the picture that 'peakSnow' covers: a crisp edge along the rock, and x: snow, y: wind-blown dust beside it. */
vec2 snowEdge( float hold ) { return vec2( smoothstep( 0.34, 0.50, hold ), smoothstep( 0.08, 0.40, hold ) ); }
/* Wind-packed snow, 'clean' and white inside. Ash and grit show only where it is thin and old, at its very edge. */
Layer snowAt( vec2 p, vec2 dx, vec2 dy, float wide, float clean ) {
  Layer snow = layerAt( ${L.ARCTIC_SNOW}, p * ${tiles(L.ARCTIC_SNOW)}, dx * ${tiles(L.ARCTIC_SNOW)}, dy * ${tiles(L.ARCTIC_SNOW)}, wide );
  const vec3 WHITE = vec3( 0.686, 0.775, 0.871 ); // #d8e4f0
  snow.c = mix( snow.c * vec3( 0.60, 0.63, 0.67 ), mix( WHITE, snow.c, 0.35 ), clean );
  snow.o = mix( snow.o, 1.0, 0.6 * clean ); // light goes round inside snow, so its pits are never dark
  return snow;
}
/* 'field' and its slope. x: the same value, bit for bit, y and z: how much it rises along each axis of p. */
vec3 fieldRise( vec2 p, int seed ) {
  p += 512.0;
  vec2 cell = floor( p );
  vec2 f = p - cell;
  uvec4 ends = uvec4( ( ( ivec2( cell ).xyxy + ivec4( 0, 0, 1, 1 ) ) & 4095 ) + seed * 131 ) * uvec4( 1597334673U, 3812015801U, 1597334673U, 3812015801U );
  uvec4 n = ends.xzxz ^ ends.yyww;
  n *= 1597334673U;
  n ^= n >> 15U;
  n *= 2246822519U;
  vec4 angle = vec4( n >> 8U ) * ( 6.2831853 / 16777216.0 );
  vec4 east = cos( angle );
  vec4 south = sin( angle );
  vec4 g = east * ( f.x - vec4( 0.0, 1.0, 0.0, 1.0 ) ) + south * ( f.y - vec4( 0.0, 0.0, 1.0, 1.0 ) );
  vec2 u = f * f * f * ( f * ( f * 6.0 - 15.0 ) + 10.0 );
  vec2 du = 30.0 * f * f * ( f * ( f - 2.0 ) + 1.0 );
  float top = mix( g.x, g.y, u.x );
  float low = mix( g.z, g.w, u.x );
  float riseX = mix( mix( east.x, east.y, u.x ), mix( east.z, east.w, u.x ), u.y ) + du.x * mix( g.y - g.x, g.w - g.z, u.y );
  float riseY = mix( mix( south.x, south.y, u.x ), mix( south.z, south.w, u.x ), u.y ) + du.y * ( low - top );
  return 1.5 * vec3( mix( top, low, u.y ), riseX, riseY );
}
/*
 * Height of wind-carved snow in metres. x runs down the wind and y across it. Noise bends both axes before anything else is read, so no line
 * is straight and nothing comes back. A dune is read a little up the wind of its own height: its crest leans over, with a long
 * slope to the wind and a short one in the lee. Sastrugi are sharp, curved ridges on its back. 'fine' is 0 where they are finer than a pixel.
 * Gives the height, and its slope along x and y by the chain rule. Reading the height again beside the place took 18 noises, this takes 6.
 */
vec3 driftHeight( float x, float y, float fine ) {
  float u = x;
  float v = y;
  float uAlong = 1.0;
  float uAcross = 0.0;
  float vAlong = 0.0;
  float vAcross = 1.0;
  float up = 0.0;
  float upU = 1.0;
  float upV = 0.0;
  float duneU = 0.0;
  float duneV = 0.0;
  float height = 0.0;
  float slopeU = 0.0;
  float slopeV = 0.0;
  float back = 0.0;
  float grow = 0.0;
  // Six noises, and most of them need the one before. One loop, for the same reason as in field3. The last two are the fine ones.
  for ( int i = 0; i < ( fine > 0.0 ? 6 : 4 ); i ++ ) {
    vec3 n = fieldRise(
      i == 0 ? vec2( 0.31 * x + 0.17 * y, 0.43 * y - 0.12 * x + 5.0 ) :
      i == 1 ? vec2( 0.47 * x - 0.21 * y + 9.0, 0.29 * y + 0.16 * x ) :
      i < 4 ? vec2( 0.66 * up + 0.15 * v, 0.41 * v - 0.18 * up ) :
      i == 4 ? vec2( 0.52 * u + 0.31 * v, 1.90 * v - 0.27 * u ) : vec2( 2.30 * u + 1.10 * v, 6.30 * v - 1.40 * u ),
      i == 0 ? 296 : i == 1 ? 310 : i < 4 ? 311 : 293 + i );
    if ( i == 0 ) {
      u = x + 0.62 * n.x;
      uAlong = 1.0 + 0.62 * ( 0.31 * n.y - 0.12 * n.z );
      uAcross = 0.62 * ( 0.17 * n.y + 0.43 * n.z );
      up = u;
    } else if ( i == 1 ) {
      v = y + 0.50 * n.x;
      vAlong = 0.50 * ( 0.47 * n.y + 0.16 * n.z );
      vAcross = 1.0 + 0.50 * ( 0.29 * n.z - 0.21 * n.y );
    } else if ( i == 2 ) { // the lean of the crest. From here on, every slope is along u and v.
      up = u - 0.40 * n.x;
      upU = 1.0 - 0.40 * ( 0.66 * n.y - 0.18 * n.z );
      upV = -0.40 * ( 0.15 * n.y + 0.41 * n.z );
    } else if ( i == 3 ) { // the dune
      duneU = ( 0.66 * n.y - 0.18 * n.z ) * upU;
      duneV = ( 0.66 * n.y - 0.18 * n.z ) * upV + 0.15 * n.y + 0.41 * n.z;
      height = 0.150 * n.x;
      slopeU = 0.150 * duneU;
      slopeV = 0.150 * duneV;
      back = clamp( ( n.x + 0.45 ) / 0.80, 0.0, 1.0 );
      grow = 6.0 * back * ( 1.0 - back ) / 0.80;
      back *= back * ( 3.0 - 2.0 * back );
    } else if ( i == 4 ) { // the sastrugi on its back
      float blunt = sqrt( n.x * n.x + 0.010 );
      float ridge = 1.0 - blunt;
      float fall = -n.x / blunt;
      height += fine * 0.080 * ridge * back;
      slopeU += fine * 0.080 * ( fall * ( 0.52 * n.y - 0.27 * n.z ) * back + ridge * grow * duneU );
      slopeV += fine * 0.080 * ( fall * ( 0.31 * n.y + 1.90 * n.z ) * back + ridge * grow * duneV );
    } else { // the crust
      height += fine * 0.0040 * n.x;
      slopeU += fine * 0.0040 * ( 2.30 * n.y - 1.40 * n.z );
      slopeV += fine * 0.0040 * ( 1.10 * n.y + 6.30 * n.z );
    }
  }
  return vec3( height, slopeU * uAlong + slopeV * vAlong, slopeU * uAcross + slopeV * vAcross );
}
/* The drifts of 0.4 to 1.8 m. xyz: what they add to the normal, w: 0 in a hollow and 1 on a crest. */
vec4 driftAt( vec2 p, float pixel ) {
  float seen = 1.0 - smoothstep( 0.12, 0.50, pixel );
  if ( seen <= 0.0 ) return vec4( 0.0, 0.0, 0.0, 0.5 );
  float fine = 1.0 - smoothstep( 0.05, 0.20, pixel );
  vec3 drift = driftHeight( dot( p, LEE ), dot( p, vec2( -LEE.y, LEE.x ) ), fine );
  vec2 rise = seen * drift.yz;
  return vec4( -( rise.x * LEE.x - rise.y * LEE.y ), 0.0, -( rise.x * LEE.y + rise.y * LEE.x ), mix( 0.5, smoothstep( -0.07, 0.13, drift.x ), seen ) );
}
/* Relief finer than a pixel spreads a highlight (Kaplanyan and Hill). */
float spreadRough( float rough, vec3 normal ) {
  vec3 turnX = dFdx( normal );
  vec3 turnY = dFdy( normal );
  return sqrt( rough * rough + min( 0.5 * ( dot( turnX, turnX ) + dot( turnY, turnY ) ), 0.22 ) );
}
/* The two night lights stand for a wide, soft sky, not for lamps: no highlight on the ground grows without end. */
vec3 softLamp( vec3 lamp, float wet ) {
  lamp *= mix( 1.0, 0.45, wet );
  return lamp / ( 1.0 + mix( 1.6, 3.2, wet ) * lamp );
}
/* Light that comes back out of snow, and moonlight along the edges of dark rock. */
vec3 coldLight( vec3 normal, vec3 toEye, float rough, vec3 snowColor, float snow, float rock ) {
  vec3 light = vec3( 0.0 );
  #ifdef CLIMATE_ATMO
    if ( snow > 0.01 || rock > 0.01 ) {
      light += snow * icelandSnowScatter( snowColor, normal, toEye, keyShade );
      light += rock * ( 1.0 - snow ) * icelandBasaltRim( normal, toEye, rough, keyShade );
    }
  #endif
  return light;
}
`;

/** Height of the water in the tarn. The landmark finds the same level for its sheet of water, and a test compares them. */
export const TARN_WATER = TARN.floor + 0.42;
/** Half of the square around the tarn in which the shader works out its shore, in metres. */
const TARN_BOX = 19;
/** The noises of `tarnForm` that shape the bowl and its margin: cells in one metre, and the shift of x and z. */
const TARN_NOISES = { broad: [0.09, 15, 0], fine: [0.31, 0, 15], sand: [0.21, 0, 33], margin: [0.17, 55, 0] } as const;

/**
 * The shore of the tarn for each pixel, from the same bowl and the same noise as `tarnForm`. A value at each vertex drew the
 * grid into the shore. `noise2` has its gradients in a table, so the few that lie around the tarn go into the shader: one
 * byte for each, as a share of a full turn.
 */
const [TARN_GLSL, TARN_TURNS] = (() => {
  const bytes: number[] = [];
  const calls = Object.fromEntries(
    Object.entries(TARN_NOISES).map(([name, [scale, dx, dz]]) => {
      const [left, right] = [-TARN_BOX, TARN_BOX].map((d) => Math.floor((TARN.x + d) * scale + dx)) as [number, number];
      const [top, bottom] = [-TARN_BOX, TARN_BOX].map((d) => Math.floor((TARN.z + d) * scale + dz)) as [number, number];
      const start = bytes.length;
      for (let j = top; j <= bottom + 1; j++) {
        for (let i = left; i <= right + 1; i++) bytes.push(Math.round((Math.atan2(noise2(i, j + 1e-4), noise2(i + 1e-4, j)) / (2 * Math.PI)) * 256) & 255);
      }
      return [name, [scale, dx.toFixed(1), dz.toFixed(1), left, top, right - left + 2, start]];
    }),
  );
  /** One value for each noise, in the order of TARN_NOISES. */
  const each = (k: number) => Object.values(calls).map((call) => call[k]!);
  const pick = (k: number) => each(k).slice(0, -1).map((v, i) => `i == ${i} ? ${v} : `).join('') + String(each(k).at(-1));
  const rows = Math.ceil(bytes.length / 16);
  const words = Uint32Array.from({ length: rows * 4 }, (_, i) => [0, 1, 2, 3].reduce((sum, k) => sum + (bytes[i * 4 + k] ?? 0) * 256 ** k, 0));
  const code = /* glsl */ `
uniform highp uvec4 uTarnTurns[ ${rows} ];
float tarnTurn( int k ) {
  uvec4 row = uTarnTurns[ k >> 4 ];
  int word = ( k >> 2 ) & 3;
  return float( ( ( word == 0 ? row.x : word == 1 ? row.y : word == 2 ? row.z : row.w ) >> uint( 8 * ( k & 3 ) ) ) & 255U ) * 0.02454369261;
}
float tarnNoise( float x, float y, int left, int top, int wide, int start ) {
  float u = x - floor( x );
  float v = y - floor( y );
  int k = start + ( int( floor( y ) ) - top ) * wide + int( floor( x ) ) - left;
  float a = tarnTurn( k );
  float b = tarnTurn( k + 1 );
  float c = tarnTurn( k + wide );
  float d = tarnTurn( k + wide + 1 );
  float su = u * u * u * ( u * ( u * 6.0 - 15.0 ) + 10.0 );
  float sv = v * v * v * ( v * ( v * 6.0 - 15.0 ) + 10.0 );
  float near = mix( cos( a ) * u + sin( a ) * v, cos( b ) * ( u - 1.0 ) + sin( b ) * v, su );
  float next = mix( cos( c ) * u + sin( c ) * ( v - 1.0 ), cos( d ) * ( u - 1.0 ) + sin( d ) * ( v - 1.0 ), su );
  return 1.5 * mix( near, next, sv );
}
/* x: metres of still water in the bowl, negative on its shore, y: the wide damp margin, 0 to 1. Only for places near the tarn. */
vec2 tarnAt( vec2 p ) {
  float broad = 0.0;
  float fine = 0.0;
  float grain = 0.0;
  float margin = 0.0;
  for ( int i = 0; i < 3 + uOne; i ++ ) { // one copy of the noise for all four, see field3
    float scale = ${pick(0)};
    broad = fine;
    fine = grain;
    grain = margin;
    margin = tarnNoise( p.x * scale + ( ${pick(1)} ), p.y * scale + ( ${pick(2)} ), ${pick(3)}, ${pick(4)}, ${pick(5)}, ${pick(6)} );
  }
  float r = length( p - vec2( ${TARN.x.toFixed(1)}, ${TARN.z.toFixed(1)} ) ) * ( 1.0 + 0.1 * broad + 0.04 * fine );
  float bowl = 0.9 * ( 1.0 - smoothstep( 1.0, 10.5, r ) ) + 0.1 * ( 1.0 - smoothstep( 4.0, ${TARN.radius.toFixed(1)}, r ) );
  float sand = ${TARN.rim.toFixed(2)} + 0.05 * grain * ( 1.0 - bowl ) - ${(TARN.rim - TARN.floor).toFixed(2)} * bowl;
  float wet = 1.0 - smoothstep( ${(TARN.radius - 2.6).toFixed(1)}, ${(TARN.radius + 1.8).toFixed(1)}, r + 1.1 * margin );
  return vec2( ${TARN_WATER.toFixed(2)} - sand, wet );
}
`;
  return [code, words] as const;
})();

/**
 * The mirror image has no mipmaps, so a read of level 0 gives the same value. A read that takes its level from the
 * neighbour pixels makes the compiler lift all nine reads out of their branch, and dry sand then pays for them too.
 */
const GROUND_MIRROR = MIRROR_GLSL.replace(/texture2D\( tMirror, (clamp\(.*\)) \)\.rgb/, 'textureLod( tMirror, $1, 0.0 ).rgb');

const GROUND_HEAD = /* glsl */ `
#ifdef GROUND_BANK
  const vec4 vZone = vec4( 0.0 );
#else
  varying vec4 vZone;
#endif
varying vec4 vWind;
varying vec4 vFlow;
uniform sampler2D tContact;
uniform float uClock;
uniform vec3 uAuroraDir;
${GROUND_MIRROR}
float film = 0.0; // standing water on sand, 0 to 1
float filmDry = 1.0; // 0 at the waterline and below it, 1 where the film ends
float filmRough = 0.05;
vec2 filmSlope = vec2( 0.0 );
float brook = 0.0; // meltwater, 0 to 1
float stream = 0.0; // the share of it that is deep and whole enough to mirror the sky, 0 to 1
float brookDepth = 0.0; // in metres
vec2 brookSlope = vec2( 0.0 ); // rise of its surface, east and south
float matt = 0.0; // dry loose sand, 0 to 1: light gets lost between the grains, so it has almost no shine
float seeping = 0.0; // thin water between the grains, 0 to 1: dark and satin, never a mirror
float sheen = 0.0; // ground under a thin film of water, 0 to 1
float snow = 0.0;
float rock = 0.0;
vec3 snowColor = vec3( 0.0 );
${TARN_GLSL}
/*
 * Thin threads of meltwater that braid over a flat toward the lagoon. x: wettest sand, y: damp sand beside it. Each thread
 * is a zero line of stretched noise, so threads part and meet, and 'gate' lets whole stretches run dry. 'a': across the flow, and up it.
 */
vec2 braids( vec2 p, vec2 a, float pixel ) {
  // Seven noises in four steps: the bend of the flow, its gate, the two threads and the stones that fray the banks. Each step
  // needs the one before. One loop, for the same reason as in field3, and it ends where no thread can be.
  float gate = 0.0;
  float thread = 0.0;
  for ( int i = 0; i < 3 + uOne; i ++ ) {
    vec4 n = fields( i == 1 ? 1 : 2,
      i == 0 ? vec4( a.x * vec2( 0.012, 0.045 ), 0.0, 0.0 ) : i == 1 ? vec4( a.x * 0.020 ) : i == 2 ? vec4( a.x * vec2( 0.070, 0.105 ) + vec2( 0.0, 17.0 ), 0.0, 0.0 ) : vec4( p.x * vec2( 0.83, 2.9 ), 0.0, 0.0 ),
      i == 0 ? vec4( a.y * vec2( 0.020, 0.060 ), 0.0, 0.0 ) : i == 1 ? vec4( a.y * 0.007 ) : i == 2 ? vec4( a.y * vec2( 0.011, 0.016 ) + vec2( 0.0, 17.0 ), 0.0, 0.0 ) : vec4( p.y * vec2( 0.83, 2.9 ), 0.0, 0.0 ),
      i == 0 ? ivec4( 271, 272, 0, 0 ) : i == 1 ? ivec4( 275 ) : i == 2 ? ivec4( 273, 274, 0, 0 ) : ivec4( 292, 293, 0, 0 ) );
    if ( i == 0 ) a.x += 9.0 * n.x + 2.6 * n.y;
    else if ( i == 1 ) {
      gate = smoothstep( -0.22, 0.28, n.x );
      if ( gate <= 0.0 ) return vec2( 0.0 );
    } else if ( i == 2 ) {
      thread = min( abs( n.x ), 1.25 * abs( n.y ) );
      if ( thread > 0.29 ) return vec2( 0.0 ); // no stone reaches this far
    } else thread += 0.028 * n.x + 0.016 * n.y;
  }
  float broad = min( pixel, 3.0 );
  return gate * vec2( ( 1.0 - smoothstep( 0.010, 0.032 + 0.043 * broad, thread ) ) / ( 1.0 + 0.18 * broad ), 1.0 - smoothstep( 0.06, 0.24, thread ) );
}
`;

/** The sand under and around the sea-arch, in the shade of its span: its middle, and metres to where it is whole and where it ends. */
export const COVE = { x: -62, z: 76, full: 16, end: 25 } as const;
/**
 * The piers of that arch, for the frost that the wind leaves at their feet: the middle between them, the way from it to the
 * eastern one, and metres to the middle of each. A test compares them with the landmark.
 */
export const ARCH_PIERS = { x: -65.2, z: 80.6, east: 0.8988, south: 0.4384, reach: 5.3 } as const;

/**
 * The head of the outlet of the tarn. The bake starts both threads there with one cut square to the flow, 3 m wide, and from the
 * way to the arch that cut and its banks look like a sheet of glass. Up to `full` metres round it the shader lays gravel bars
 * and cobbles into the water, and past `end` it changes nothing. They only take water away: no ground moves.
 * `east` and `south` point down the flow. A test compares the place with the streams of the bake.
 */
export const OUTLET_HEAD = { x: -42, z: 68.2, full: 5, end: 9, east: 0.8, south: -0.6 } as const;

/** Height where the mirror on the wet sand of the lagoon ends, and the least meltwater that mirrors the sky, in metres. */
const FILM_TOP = 0.26;
const MIRROR_DEPTH = 0.04;

/**
 * Where the shader starts to look for the bank of the meltwater, as `flow.x`: 2.4 m from its edge, and the damp ends 2.36 m from it at
 * most. Water itself is never more than `WATER_REACH` metres outside the edge that the vertices know. A test measures both.
 */
export const BANK_START = 0.2;
export const WATER_REACH = 1.2;

const EROSION_HEAD = 'uniform sampler2D tErosion;';
const EROSION_UV = (at: string) => `( ${at} - vec2( ${EROSION_AREA.x.toFixed(1)}, ${EROSION_AREA.z.toFixed(1)} ) ) / ${EROSION_AREA.size.toFixed(1)} + 0.5`;

const GROUND_SURFACE = (baked: boolean) => /* glsl */ `
SET_KEY_SHADE
vec3 dx = dFdx( vWorld );
vec3 dy = dFdy( vWorld );
vec2 p = vWorld.xz;
float y = vWorld.y;
float far = length( cameraPosition - vWorld );
float pixel = max( length( dx.xz ), length( dy.xz ) ); // metres of ground in one pixel
float peak = vZone.x;
vec3 base = normalize( vFacing );
vec4 land = terrainMasks( p );
${baked ? '' : /* glsl */ `if ( peak > 0.0 ) {
  vec4 e = texture2D( tErosion, ${EROSION_UV('p')} );
  base = normalize( mix( base, vec3( e.x, sqrt( max( 0.02, 1.0 - dot( e.xy, e.xy ) ) ), e.y ), peak ) );
  land = mix( land, vec4( 0.0, e.w, max( 0.0, 0.6 * e.z ), 0.4 ), peak );
}`}
float n1 = 0.0;
float n2 = 0.0;
float mid = 0.0;
for ( int i = 0; i < 2 + uOne; i ++ ) { // one copy of the noise, see field3
  n1 = n2;
  n2 = mid;
  mid = field3( p * ( i == 0 ? 0.31 : i == 1 ? 0.052 : 1.1 ) + ( i == 2 ? 4.0 : 0.0 ), 201 + 4 * i );
}
float wide = clamp( 0.60 * smoothstep( 5.0, 42.0, far ) + 0.30 * mid * smoothstep( 2.0, 9.0, far ), 0.0, 0.80 );

// 1. What lies where. Each share goes through layOver, which cuts it along the relief of the scans.
#ifdef GROUND_BANK
  const float ridge = 0.0;
#else
  float ridge = smoothstep( 0.25, 0.60, vFlow.w ) * ( 1.0 - peak );
#endif
float level = smoothstep( 0.80, 0.92, base.y + 0.04 * n1 );
#ifdef GROUND_DRY
  const float banks = 0.0;
#else
  float banks = smoothstep( ${BANK_START.toFixed(2)}, 0.35, vFlow.x ); // near the meltwater
#endif
float steep = bareRock( base, n1 ) * ( 1.0 - banks );
// The level parts of the ridge rock, such as the overlook, carry broken scree, with worn rock between.
float bare = max( steep, max( vZone.y, vWind.w ) * mix( 1.0, 0.34 + 0.30 * mid, level * ridge ) );
// Nearly all that follows lies above the swash. Below 0.2 m no noise can lift one of them far enough to lay its layer, so the shore skips them.
bool upland = y > 0.20 || max( peak, vZone.w ) > 0.0;
float flats = 0.0;
float trail = 0.0;
float cove = 0.0;
float strip = 0.0;
float ribs = 0.0;
float rill = 0.0;
float bars = 0.0;
float skirt = 0.0;
float shingle = 0.0;
vec2 threads = vec2( 0.0 );
vec2 course = vec2( 0.0 ); // across the way to the lagoon, and up it
if ( upland ) {
// On the mountains the rock comes out everywhere above the talus, with pockets of scree between the ribs.
bare = max( bare, peak * smoothstep( 16.0, 44.0, y + 16.0 * n2 ) * clamp( 0.74 + 0.50 * n1, 0.0, 1.0 ) );
// The wide flats in the west and behind the south beach, and the floor of the cleft where people walk.
flats = max( 1.0 - smoothstep( -92.0, -34.0, p.x ), 0.75 * smoothstep( 60.0, 88.0, p.y ) * ( 1.0 - smoothstep( 45.0, 80.0, p.x ) * ( 1.0 - smoothstep( 110.0, 140.0, p.y ) ) ) ) * smoothstep( 0.45, 0.95, y ) * ( 1.0 - smoothstep( 13.0, 19.0, y ) );
flats *= level * ( 1.0 - peak ) * ( 1.0 - ridge ) * ( 1.0 - max( vZone.y, vWind.w ) ) * ( 1.0 - banks );
trail = ridge * level * ( 1.0 - smoothstep( 0.15, 0.55, vWind.w ) ) * smoothstep( 4.5, 7.5, y ) * ( 1.0 - smoothstep( 21.0, 27.0, y ) );
// Floors that lie in the shade of the moon for most of their length: the trail between the walls, and the sand under the sea-arch.
cove = ( 1.0 - smoothstep( ${COVE.full.toFixed(1)}, ${COVE.end.toFixed(1)}, length( p - vec2( ${COVE.x.toFixed(1)}, ${COVE.z.toFixed(1)} ) ) ) ) * ( 1.0 - ridge ) * smoothstep( 0.9, 1.4, y ) * ( 1.0 - smoothstep( 32.0, 46.0, far ) );
// One stretched noise sorts them into strips. On the trail they run up the climb: ribs of worn lava above 0, tongues of rime below it
// and a rill of melt between the two. Around the tarn they are old tide lines: bars of shingle, hollows that stay damp, and
// a rill of seepage along each bar.
if ( max( trail, cove ) > 0.01 ) {
  vec2 run = cove > trail ? vec2( 0.17 * p.x + 0.09 * p.y, 0.62 * length( p - vec2( ${TARN.x.toFixed(1)}, ${TARN.z.toFixed(1)} ) ) ) : vec2( 0.20 * p.x - 0.03 * p.y, 0.10 * p.x + 0.56 * p.y );
  strip = field( run + vec2( 0.50, 0.35 ) * n1, 318 ) + 0.22 * mid;
}
ribs = trail * smoothstep( 0.10, 0.34, strip );
rill = max( trail, cove ) * ( 1.0 - smoothstep( 0.03, 0.13, abs( strip ) ) );
bare = max( bare, 0.66 * ribs ); // the lava itself, polished by feet and ice
bars = cove * smoothstep( 0.04, 0.30, strip );
skirt = trail * smoothstep( 0.20, 0.90, vZone.w + 0.35 * n1 ); // the sides of the trail, where nobody walks
if ( flats > 0.01 ) {
  vec2 q = p - vec2( ${LAGOON.x.toFixed(1)}, ${LAGOON.z.toFixed(1)} );
  course = vec2( 190.0 * atan( q.x, q.y ), length( q ) );
  threads = flats * braids( p, course, pixel );
}
// Shingle on the storm berms and a few loose stones on the sand. Storm waves sort it onto the crests and the horns.
shingle = 0.60 * smoothstep( 1.5, 2.5, y + 0.55 * n2 + 0.25 * n1 ) * ( 1.0 - smoothstep( 2.8, 4.2, y + 0.8 * n2 ) );
shingle = max( shingle, 0.52 * smoothstep( 0.12, 0.75, n1 + 0.5 * n2 ) * smoothstep( 1.1, 2.2, y ) );
shingle *= 1.0 - 0.8 * max( vWind.x, vWind.z );
}
shingle = max( shingle, 0.80 * smoothstep( 0.22, 0.80, vFlow.z + 0.30 * n1 ) );
// Each storm leaves its line of cobbles on the beach, in broken strings, and the wind lays bare the floor of the dune troughs.
float strand = y + 0.16 * n1 + 0.10 * n2;
vec4 lines = smoothstep( vec4( 0.50, 0.72, 1.05, 1.30 ), vec4( 0.62, 0.92, 1.20, 1.55 ), vec4( strand ) );
strand = lines.x * ( 1.0 - lines.y ) + lines.z * ( 1.0 - lines.w );
if ( strand > 0.0 ) shingle = max( shingle, 0.56 * strand * smoothstep( -0.10, 0.30, field( p * 0.13, 303 ) + 0.45 * mid ) * ( 1.0 - ridge ) );
shingle = max( shingle, 0.50 * smoothstep( 0.12, 0.45, vWind.y + 0.20 * mid ) );
shingle = max( shingle, 0.80 * max( bars, rill ) );
// The shore of the tarn: fine, dark sand, soaked for half a metre, then damp, then dry.
vec2 tarn = vec2( -1.0, 0.0 );
vec2 toTarn = abs( p - vec2( ${TARN.x.toFixed(1)}, ${TARN.z.toFixed(1)} ) );
if ( max( toTarn.x, toTarn.y ) < ${TARN_BOX.toFixed(1)} ) tarn = tarnAt( p );
// Metres from the water, up a slope of 7 cm in a metre. Ripples of the sand bend the line.
float ashore = -tarn.x / 0.07;
if ( ashore < 2.0 ) for ( int i = 0; i < 1 + uOne; i ++ ) ashore += ( i == 0 ? 0.11 : 0.05 ) * field( p * ( i == 0 ? 2.3 : 6.1 ), 294 + i ) * ( 1.0 - ( i == 0 ? smoothstep( 0.10, 0.25, pixel ) : smoothstep( 0.04, 0.10, pixel ) ) );
float soaked = 1.0 - smoothstep( 0.0, 0.50, ashore );
shingle *= 1.0 - 0.9 * soaked;
// The current keeps the beds free of sand: washed gravel, and a few stones up the bank.
#ifndef GROUND_DRY
  shingle = max( shingle, 0.78 * smoothstep( 0.40, 0.56, vFlow.x + 0.05 * mid ) * ( 1.0 - soaked ) );
#endif
// Angular scree on the ridge, under the peaks, at the foot of walls and down the gullies.
float scree = 0.0;
float moss = 0.0;
if ( upland ) {
scree = ridge * smoothstep( 4.5, 6.5, y + 0.6 * n1 ) * ( 0.74 + 0.40 * mid );
scree = max( scree, smoothstep( 6.5, 11.0, y + 4.0 * n2 ) * ( 0.80 + 0.30 * n1 ) );
scree = max( scree, smoothstep( 0.10, 0.40, land.z ) * smoothstep( 3.0, 6.0, y ) * ( 1.0 - banks ) );
scree = max( scree, 0.90 * smoothstep( 0.26, 0.46, 1.0 - land.y ) * smoothstep( 2.5, 5.0, y ) );
scree *= 1.0 - 0.75 * rill; // melt washes the grit out of its rill and leaves the round stones
// Fans of coarse stone run out from the mountains over the flats, and thin toward the lagoon.
if ( flats > 0.01 ) {
  float fan = field3( course * vec2( 0.034, 0.012 ), 282 );
  scree = max( scree, 0.86 * flats * smoothstep( 0.05, 0.75, fan + 0.30 * n1 + 0.13 * ( y - 4.5 ) ) );
  shingle = max( shingle, 0.66 * flats * smoothstep( 0.10, 0.55, threads.y - threads.x + 0.35 * mid - 0.25 ) );
}
// Moss likes level, sheltered ground and the damp of the gullies.
moss = 0.60 * smoothstep( 5.0, 13.0, y + 4.0 * n2 ) * ( 1.0 - smoothstep( 26.0, 52.0, y + 12.0 * n2 ) ) * smoothstep( -0.30, 0.25, n2 + 0.4 * n1 ) * ( 1.0 - ridge );
// On the ridge it keeps to the toes of the rocks and the slopes beside the trail. Feet and meltwater keep the floor bare.
float toe = max( smoothstep( 0.03, 0.30, vWind.w ) * ( 1.0 - smoothstep( 0.55, 0.90, vWind.w ) ), 1.0 - smoothstep( 0.86, 0.95, base.y ) );
moss = max( moss, 0.62 * smoothstep( 0.22, 0.75, vZone.w + 0.22 * n1 ) * toe * smoothstep( -0.25, 0.30, n1 + 0.5 * mid ) );
moss = max( moss, 0.56 * skirt * smoothstep( 0.02, 0.42, n1 + 0.4 * mid - 0.5 * strip ) ); // tufts along the shaded foot of the walls
moss *= smoothstep( 0.55, 0.82, base.y ) * ( 0.78 + 0.30 * smoothstep( 0.02, 0.25, land.z ) + 0.36 * mid );
}

// 2. Sand, then stones that stand out of it one by one, then the walls.
// The ripples of the scan lie across the dry west wind, which is also across the moonlight, and bend a little over the beach.
const mat2 WIND = mat2( -0.24, 0.97, -0.97, -0.24 );
Layer s = Layer( vec3( 0.0 ), 0.0, vec3( 0.0 ), 0.0, 0.0 );
// Ripples run in fields, and between them the sand is swept flat. Waves leave none below the wet line.
float swept = smoothstep( -0.30, 0.30, n2 + 0.55 * n1 + 0.25 * vWind.z ) * smoothstep( ${WET_LINE.toFixed(2)}, ${(WET_LINE + 0.5).toFixed(2)}, y + 0.1 * n1 );
float sandHeight = 0.0;
float stones = 0.0;
vec4 relief = vec4( 0.0 );
vec3 beds = vec3( 0.0 );
vec2 torn = vec2( 0.0 );
Layer tuft = s;
// Sand, shingle, scree and moss, from one copy of the layer, see field3.
for ( int i = 0; i < 3 + uOne; i ++ ) {
  float share = i == 0 ? 1.0 : i == 1 ? shingle : i == 2 ? scree : moss;
  if ( share > 0.02 ) {
    float tile = i == 0 ? ${tiles(L.BLACK_SAND)} : i == 1 ? ${tiles(L.BASALT_SHINGLE)} : i == 2 ? ${tiles(L.BASALT_SCREE)} : ${tiles(L.TUNDRA_MOSS)};
    Layer l = layerAt( i == 0 ? ${L.BLACK_SAND} : i == 1 ? ${L.BASALT_SHINGLE} : i == 2 ? ${L.BASALT_SCREE} : ${L.TUNDRA_MOSS},
      i == 0 ? WIND * ( p + 0.45 * vec2( n1, mid * 0.12 ) ) * tile : p * tile + ( i == 1 ? 0.17 : i == 2 ? 0.53 : 0.31 ),
      ( i == 0 ? WIND * dx.xz : dx.xz ) * tile, ( i == 0 ? WIND * dy.xz : dy.xz ) * tile, i == 0 ? 0.6 * wide : wide );
    if ( i == 0 ) {
      s = l;
      s.n.xz = s.n.xz * WIND;
      s.n *= mix( 0.38, 1.08, swept );
      s.h = mix( 0.45 + 0.4 * ( s.h - 0.45 ), s.h, swept );
      s.c *= 1.0 + 0.35 * n2 + 0.20 * n1;
      sandHeight = s.h;
    } else if ( i == 3 ) tuft = l; // it grows on the walls too, so it is laid after them
    else {
      if ( i == 1 ) l.c *= ( 1.0 + 0.30 * n2 ) * ( 1.0 + 1.60 * bars ); // the waves wash the cobbles of the bars clean and pale
      else {
        l.c *= 1.0 + 0.25 * n2 + 0.20 * n1;
        // Crushed scoria lies in the trail: rusty, dark and finer than the gravel.
        if ( trail > 0.0 ) l.c *= mix( vec3( 1.0 ), vec3( 1.10, 0.86, 0.76 ), 0.75 * trail * smoothstep( -0.05, 0.45, field3( p * 0.47, 283 ) ) );
      }
      float laid = layOver( s, l, clamp( i == 1 ? shingle + 0.18 * mid * min( 1.0, 4.0 * shingle ) : scree, 0.0, 1.0 ) );
      stones = max( stones, laid );
      if ( i == 1 ) s.o *= 1.0 - 1.4 * stones * ( 1.0 - stones ); // the shade in the joint between a stone and the sand
    }
  }
}
relief = vec4( s.n, s.h );
#ifndef GROUND_BANK
if ( bare > 0.02 || peak > 0.0 ) lavaBeds( vWorld, peak > 0.0, beds, torn );
if ( bare > 0.02 ) {
  Layer l = basaltAt( vWorld, dx, dy, base, wide, peak, beds );
  l.c *= mix( vec3( 1.0 ), vec3( 1.85, 1.46, 1.14 ), ribs ); // worn lava is paler than a cliff, and gray
  // Spray keeps the foot of the headland black and smooth.
  float splash = ( 1.0 - smoothstep( 0.15, 1.1, y + 0.5 * n1 ) ) * vZone.y;
  l.c *= 1.0 - 0.5 * splash;
  l.r = mix( l.r, 0.30, splash );
  rock = layOver( s, l, clamp( bare + 0.16 * mid * min( 1.0, 4.0 * bare ) * ( 1.0 - steep ), 0.0, 1.0 ) );
  relief = mix( vec4( s.n, s.h ), vec4( l.n, l.h ), peak );
}
#endif
if ( moss > 0.02 ) {
  // It starts in the pores and the joints, and swells to cushions over them.
  tuft.c *= 1.0 + 0.35 * n1 + 0.25 * n2;
  tuft.c = mix( vec3( dot( tuft.c, vec3( 0.2126, 0.7152, 0.0722 ) ) ) * vec3( 1.04, 1.0, 0.88 ), tuft.c, 0.55 ); // winter moss is olive brown
  moss = layOver( s, tuft, clamp( moss, 0.0, 1.0 ) );
  rock *= 1.0 - moss;
}

// 3. Water in the sand of the beach: dark and smooth below the wet line, drying upward.
float swash = 0.018 * sin( uClock * 0.52 + n2 * 9.0 );
float tide = y + 0.045 * n1 + 0.02 * n2 - swash;
float damp = ( 1.0 - smoothstep( ${(WET_LINE - 0.03).toFixed(2)}, ${(WET_LINE + 0.34).toFixed(2)}, tide ) ) * ( 1.0 - 0.6 * vZone.y );
float hollow = 1.0 - smoothstep( 0.26, 0.60, s.h + 0.10 * mid ); // the low places between the grains and ripples
// At the waterline the sand is as still and as whole as the lagoon. Patches and grain come with height.
filmDry = smoothstep( 0.0, ${(WET_LINE + 0.04).toFixed(2)}, y );
float rise = y + smoothstep( 0.03, 0.14, y ) * ( tide - y + 0.10 * n1 + 0.09 * ( sandHeight - 0.4 ) );
// Only the swash beside the lagoon is a mirror. It ends below the wet line, whatever the noise says.
film = ( 1.0 - smoothstep( 0.08, ${FILM_TOP.toFixed(2)}, rise ) ) * ( 1.0 - smoothstep( 0.16, ${FILM_TOP.toFixed(2)}, y ) ) * ( 1.0 - rock ) * ( 1.0 - 0.55 * stones );
filmRough = mix( mix( 0.05, 0.16, smoothstep( 0.05, ${(WET_LINE + 0.04).toFixed(2)}, rise ) ), 0.88, smoothstep( ${(WET_LINE + 0.04).toFixed(2)}, 0.55, rise ) );
filmSlope = -s.n.xz * mix( 0.0, 0.055, filmDry );
s.c *= mix( 1.0, 0.45, damp );
s.r = mix( s.r, mix( 0.46, 0.30, hollow ), 0.90 * damp );
s.r = mix( s.r, max( 0.06, filmRough ), film ); // black glass in the swash
s.n *= 1.0 - 0.45 * damp;
sheen = damp;
// Meltwater that seeps through the hollows of the dunes, and the wet margin of the tarn.
soaked = 1.0 - smoothstep( 0.0, 0.50, ashore + 0.30 * ( sandHeight - 0.45 ) ); // the water climbs between the grains
float seep = max( smoothstep( 0.30, 0.85, vWind.y + 0.25 * n1 ), max( soaked, 0.60 * tarn.y ) ) * ( 1.0 - rock );
if ( seep > 0.0 ) {
  s.c *= mix( 1.0, 0.45, seep );
  s.r = mix( s.r, mix( 0.48, 0.30, max( hollow, 0.6 * soaked ) ), seep );
  s.n *= 1.0 - 0.45 * seep * hollow;
  sheen = max( sheen, seep );
}

// Ice slicks the ribs and the rills, and water stands in the pores of the hollows under the arch. Both shine like satin at a low look.
float slick = max( max( 0.90 * ribs, rill ), 0.85 * cove * ( 1.0 - smoothstep( -0.34, -0.06, strip ) ) ) * ( 1.0 - moss );
if ( slick > 0.0 ) {
  s.c *= mix( 1.0, 0.88, slick );
  s.r = mix( s.r, mix( 0.38, 0.28, hollow ), slick );
  s.n *= 1.0 - 0.40 * slick;
  sheen = max( sheen, slick );
}
if ( threads.y > 0.01 ) {
  // A thread of seepage is a hair of water. It darkens the sand and takes off some of its roughness, and that is all.
  float soak = 0.85 * threads.y;
  s.c *= mix( 1.0, 0.60, soak );
  s.r = mix( s.r, mix( 0.52, 0.36, hollow ), 0.85 * soak );
  sheen = max( sheen, soak );
  // The wettest sand shows between the stones first.
  float wettest = threads.x * ( 1.0 - rock ) * smoothstep( 0.0, 0.35, threads.x + 0.55 * ( 0.45 - s.h ) );
  s.n *= 1.0 - 0.45 * wettest;
  s.r = mix( s.r, mix( 0.42, 0.30, hollow ), wettest );
  s.c *= mix( 1.0, 0.80, wettest );
  seeping = max( seeping, wettest );
}

// Dry volcanic sand is neutral charcoal. The night light is blue enough, so the grains give a little less blue back.
s.c *= mix( vec3( 1.0 ), vec3( ${DRY_SAND_TINT.map((v) => v.toFixed(3)).join(', ')} ), ( 1.0 - sheen ) * ( 1.0 - banks ) * ( 1.0 - max( stones, rock ) ) * ( 1.0 - moss ) );

// The wind leaves pale shell sand and salt on the dry crests of the ripples under the arch.
s.c = mix( s.c, vec3( 0.130, 0.132, 0.134 ), 0.80 * cove * ( 1.0 - sheen ) * ( 1.0 - stones ) * smoothstep( 0.26, 0.70, s.h + 0.20 * mid + 0.15 * n1 ) );

// 4. Snow has a depth. It fills the low places first, and stones stand out of it at its edge.
float depth = 0.0;
float rime = 0.0;
float wetted = max( max( damp, seep ), threads.y );
// The most that grains of frost can add here. Under these limits none of it shows, see 'thin' below.
float grains = 0.40 * smoothstep( 0.25, 0.95, vWind.z + 0.502 + 0.25 * n1 ) * ( 1.0 - 0.8 * wetted );
bool cold = max( vWind.x - 0.02, vZone.z - 0.004 ) > 0.0 || max( max( flats, cove ), trail ) > 0.0 || ( y > 2.6 && y < 16.0 );
if ( cold || grains > ( far > 45.0 ? 0.02 / ( 0.36 + 0.50 * ridge ) : mix( 0.25, 0.12, ridge ) ) ) {
float broad = field3( p * 0.16 + 0.2 * vec2( mid, n1 ), 256 );
// In the lee of the dune crests, with grains of frost on the crests, and thin old drifts on the back of the beach.
depth = max( depth, 0.90 * smoothstep( 0.20, 0.85, vWind.x + 0.30 * broad + 0.10 * n1 ) * smoothstep( 0.02, 0.20, vWind.x ) );
depth = max( depth, 0.40 * smoothstep( 0.25, 0.95, vWind.z + 0.45 * broad + 0.25 * n1 ) );
depth = max( depth, 0.60 * smoothstep( 0.18, 0.62, broad + 0.25 * n2 + 0.8 * land.w ) * smoothstep( 2.6, 4.4, y ) * ( 1.0 - smoothstep( 9.0, 16.0, y ) ) * ( 1.0 - ridge ) * ( 1.0 - vZone.y ) );
if ( max( flats, cove ) > 0.01 ) {
  // Feathers of drift behind every rise of the flats, drawn out along the wind.
  vec2 run = vec2( dot( p, LEE ), dot( p, vec2( -LEE.y, LEE.x ) ) + 3.0 * field( p * 0.041, 257 ) );
  // The three sizes of field3( run * vec2( 0.021, 0.088 ), 258 ), and the gusts.
  vec4 blows = fields( 3 + uOne, run.x * vec4( 0.021, 0.04473, 0.0987, 0.11 ), run.y * vec4( 0.088, 0.18744, 0.4136, 0.52 ), ivec4( 258, 259, 260, 259 ) );
  float gust = blows.w;
  float feather = dot( blows.xyz, vec3( 0.60, 0.30, 0.15 ) ) + 0.35 * gust;
  depth = max( depth, 0.74 * flats * smoothstep( 0.02, 0.62, feather + 0.5 * ( land.w - 0.35 ) ) );
  // The same gusts leave tongues of frost under the arch: most at the feet of its piers and between the bars, and none where the
  // tarn soaks the sand. Only smooth noise shapes them. The scan breaks their edge later, in overShare, as it does for all snow.
  vec2 pier = p - vec2( ${ARCH_PIERS.x.toFixed(1)}, ${ARCH_PIERS.z.toFixed(1)} );
  pier = vec2( abs( dot( pier, vec2( ${ARCH_PIERS.east}, ${ARCH_PIERS.south} ) ) ) - ${ARCH_PIERS.reach.toFixed(1)}, dot( pier, vec2( -${ARCH_PIERS.south}, ${ARCH_PIERS.east} ) ) );
  float lies = gust + 0.60 * broad + 0.75 * mid - 0.30 * strip + 0.20 * ( 1.0 - smoothstep( 2.6, 7.5, length( pier ) ) );
  rime = 0.76 * cove * smoothstep( -0.14, 0.91, lies ) * smoothstep( 0.30, 1.50, ashore );
}
// Rime creeps out from the foot of both walls over the trail, in tongues between the ribs. Stones stand out of it.
depth = max( depth, 0.54 * trail * smoothstep( -0.25, 0.95, 0.40 * skirt - 0.80 * strip + 0.85 * broad + 0.50 * mid - 0.06 ) );
if ( vZone.z > 0.004 ) {
  // On the ridge: in the lee, at the foot of the walls and in ragged tongues. On walls only broad ledges catch a little.
  float lies = vZone.z * 0.85 + 0.42 * ( land.w - 0.40 ) * smoothstep( 0.02, 0.25, vZone.z ) + 0.42 * broad * ( 1.0 - 0.55 * vZone.z * vZone.z ) + 0.10 * n1;
  // The wind tears the margin, never the middle: tongues of snow run out over the scree, and gusts
  // scour it to the stones in some places and leave scraps of it in others.
  float margin = smoothstep( 0.04, 0.30, vZone.z ) * ( 1.0 - smoothstep( 0.48, 0.76, vZone.z ) );
  if ( margin > 0.0 ) {
    vec2 bent = fields( 1 + uOne, vec4( p.x * vec2( 0.29, 0.33 ) + vec2( 0.0, 11.0 ), 0.0, 0.0 ), vec4( p.y * vec2( 0.29, 0.33 ) + vec2( 0.0, 11.0 ), 0.0, 0.0 ), ivec4( 312, 313, 0, 0 ) ).xy;
    vec2 torn = vec2( dot( p, LEE ), dot( p, vec2( -LEE.y, LEE.x ) ) ) + vec2( 1.1, 0.7 ) * bent;
    vec4 rips = fields( 2 + uOne, torn.x * vec4( 0.17, 0.55, 0.85, 0.0 ), torn.y * vec4( 0.62, 1.70, 1.70, 0.0 ), ivec4( 314, 315, 316, 0 ) );
    float tongues = 0.60 * rips.x + 0.36 * rips.y;
    float scour = 0.62 * rips.z + 0.50 * field( p * 2.9 + 0.4 * tongues, 317 );
    lies += margin * ( 0.80 * tongues + 0.62 * scour * ( 1.0 - smoothstep( 0.18, 0.60, pixel ) ) );
  }
  float shelf = smoothstep( 0.60, 0.80, base.y + 0.10 * broad );
  depth = max( depth, clamp( lies, 0.0, 1.0 ) * mix( 0.42 * smoothstep( 0.30, 0.60, base.y ), 1.0, shelf ) );
}
// The sharp rims of the cleft stand in the wind and stay dark. Far benches, off the ridge, keep their snow.
depth *= 1.0 - smoothstep( 0.30, 0.62, vWind.w ) * smoothstep( 0.02, 0.15, vFlow.w );
depth *= ( 1.0 - banks * smoothstep( 0.30, 0.50, vFlow.x ) ) * ( 1.0 - 0.8 * wetted ) * ( 1.0 - peak );
depth = max( depth, rime ); // it lies on the damp margin of the tarn too, because that sand is frozen
}
vec2 cover = vec2( 0.0 );
#ifndef GROUND_BANK
  if ( peak > 0.0 ) cover = peak * snowEdge( peakSnow( vWorld, base, land, relief, beds.y, torn ) );
#endif
vec2 driftRise = riseOf( depth, dx, dy );
// A drift is whole inside and ends in a short slope. Only the stones at its edge reach through, never a hole in deep snow.
// On the ridge and under the arch it thins out slowly, so the ground comes through it stone by stone.
float w = mix( depth, smoothstep( 0.24, 0.70, depth ), mix( 0.65, 0.15, max( ridge, rime ) ) );
// Far out on the plain the edge is finer than a pixel, and a sharp one looks cut from paper. There the wind draws the
// snow out into feathers and gravel stands through it, and it thins toward the foot of the mountains.
float plain = smoothstep( 45.0, 170.0, far ) * ( 1.0 - ridge ) * ( 1.0 - peak );
// Too thin to show: up to 0.12 the share of snow, its foot and its lip are all 0. Only the feathers of the plain start at 0.02.
float thin = plain > 0.0 ? 0.02 : 0.12;
if ( w > thin || cover.y > 0.02 ) {
  Layer l = snowAt( p, dx.xz, dy.xz, wide, max( smoothstep( 0.38, 0.54, w ), cover.x ) );
  snowColor = l.c;
  // Drifts carved by the wind. Most of the cleft lies in shade, where only the sky lights them: the hollows see less of it, and the
  // sides that face the bright sky around the moon see more.
  float packed = smoothstep( 0.30, 0.70, w ) * ( 1.0 - peak );
  vec4 carved = packed > 0.0 ? driftAt( p, pixel ) : vec4( 0.0, 0.0, 0.0, 0.5 );
  vec2 bright = vec2( -0.807, 0.591 );
  #ifdef CLIMATE_ATMO
    bright = uMoonDir.xz / max( length( uMoonDir.xz ), 0.001 );
  #endif
  l.n += packed * carved.xyz;
  l.c *= mix( 1.0, clamp( 1.0 + mix( 1.5, 0.45, keyShade ) * dot( carved.xz, bright ), 0.66, 1.12 ), packed );
  l.o *= 1.0 - 0.34 * packed * ( 1.0 - carved.w );
  // Past its edge the sheet is whole: no gravel shows through the low places of the snow and stains it.
  float drift = mix( overShare( s.h, l.h, w ), 1.0, smoothstep( 0.50, 0.66, w ) );
  if ( plain > 0.0 ) {
    vec2 blown = vec2( dot( p, LEE ), dot( p, vec2( -LEE.y, LEE.x ) ) );
    vec4 sizes = fields( 3 + uOne, vec4( blown.x * vec3( 0.013, 0.034, 0.100 ), p.x * 1.3 ), vec4( blown.y * vec3( 0.060, 0.170, 0.480 ), p.y * 1.3 ), ivec4( 299, 300, 301, 302 ) );
    float feathers = 0.55 * sizes.x + 0.40 * sizes.y * ( 1.0 - smoothstep( 1.5, 4.5, pixel ) ) + 0.28 * sizes.z * ( 1.0 - smoothstep( 0.5, 1.6, pixel ) );
    float gravel = 0.30 * sizes.w * ( 1.0 - smoothstep( 0.2, 0.6, pixel ) ) + 0.30 * ( 0.5 - s.h );
    float feathered = 0.62 * smoothstep( 0.12, 1.05, w + 0.55 * feathers + gravel ) * smoothstep( 0.02, 0.30, w );
    drift = mix( drift, feathered * ( 1.0 - 0.60 * smoothstep( 6.0, 14.0, y + 2.0 * n2 ) ), plain );
  }
  snow = max( drift, cover.x );
  // Its lip is a hand high and turns away from the snow. The stones at its foot are damp, a little shaded and dusted.
  // Frost under the arch is a film without a lip. riseOf is one value for 2 x 2 pixels, and a lip there shows as blocks.
  float lip = smoothstep( 0.30, 0.44, w ) * ( 1.0 - smoothstep( 0.56, 0.90, w ) ) * ( 1.0 - max( plain, cove ) );
  vec2 fall = 1.5 * driftRise * lip;
  l.n.xz -= fall / max( 1.0, length( fall ) / 0.70 );
  l.n += 0.28 * peak * relief.xyz; // snow on a face still shows the rock that it lies on
  float foot = smoothstep( 0.12, 0.34, w ) * ( 1.0 - drift );
  s.c *= 1.0 - 0.24 * foot;
  s.o *= 1.0 - 0.28 * foot;
  s.r = mix( s.r, 0.50, 0.6 * foot );
  float dust = max( mix( 0.16, 0.30, ridge ) * foot, 0.26 * cover.y ) * smoothstep( 0.30, 0.75, s.h + 0.25 * mid );
  s.c = mix( s.c, snowColor, dust );
  l.r = mix( max( l.r, 0.62 ), l.r, l.h ); // the wind polishes the crests, and the hollows stay matt
  l.r = mix( l.r, min( l.r, 0.40 ), packed * smoothstep( 0.55, 0.95, carved.w ) ); // hard crust, which glints under the moon
  mixIn( s, l, snow );
  rock *= 1.0 - snow;
  stones *= 1.0 - snow;
  seeping *= 1.0 - snow;
}

// 5. Chips and grains of 2 to 12 mm, on the plane that the surface faces most, for as long as a pixel is finer than they are.
float grainPixel = min( length( dx ), length( dy ) );
float close = 1.0 - smoothstep( 0.0045, 0.0130, grainPixel );
if ( close > 0.0 ) {
  bool upright = rock > 0.5 && base.y < 0.70;
  bool side = abs( base.x ) > abs( base.z );
  vec4 g = grainAt( upright ? ( side ? vWorld.zy : vWorld.xy ) : p, upright ? ( side ? dx.zy : dx.xy ) : dx.xz, upright ? ( side ? dy.zy : dy.xy ) : dy.xz );
  vec3 pits = upright ? ( side ? vec3( 0.0, g.y, g.x ) : vec3( g.x, g.y, 0.0 ) ) : vec3( g.x, 0.0, g.y );
  float bite = close * ( 1.0 - 0.60 * snow ) * ( 1.0 - 0.70 * moss ) * ( 1.0 - 0.55 * sheen );
  s.n += 0.55 * bite * pits;
  s.c *= max( 0.25, 1.0 + bite * ( 1.0 - 0.80 * snow ) * ( 0.75 * g.z - 0.55 * ( 1.0 - g.a ) ) );
  s.r = clamp( s.r - 0.18 * bite * g.z, 0.05, 1.0 );
  s.o *= mix( 1.0, g.a, 0.7 * bite );
}

vec3 nrm = normalize( base + s.n * mix( 1.30, mix( 0.80, 1.25, peak ), smoothstep( 8.0, 60.0, far ) ) );
float glint = ( 1.0 - max( rock, 0.6 * stones ) ) * ( 1.0 - moss );
matt = ( 1.0 - max( rock, 0.55 * stones ) ) * ( 1.0 - moss ) * ( 1.0 - snow );

// 6. Meltwater in the carved beds. The baked depth places it, and the grains at its edge stand out of it.
#ifndef GROUND_DRY
if ( vFlow.x > ${BANK_START.toFixed(2)} ) {
  float inside = ( vFlow.x - 0.5 ) * ${(2 * EDGE_REACH).toFixed(1)}; // metres to the edge, positive in the water
  vec2 wander = vec2( 0.0 );
  bool reached = inside > -${WATER_REACH.toFixed(1)}; // farther out there is no water to bend, only the damp of the bank
  // Two sizes. A loop, for the same reason as in field3.
  if ( reached ) for ( int i = 0; i < 1 + uOne; i ++ ) {
    vec2 at = p * ( i == 0 ? 1.7 : 5.3 );
    wander += ( i == 0 ? 0.075 : 0.030 ) * vec2( field( at, 261 + 2 * i ), field( at + 19.0, 262 + 2 * i ) );
  }
  float ragged = 0.16 * mid + 0.10 * field( p * 3.1, 266 );
  if ( reached ) brookDepth = ${baked ? 'terrainMasks( p + wander ).x' : '0.19 * smoothstep( 0.0, 1.3, inside + ragged )'};
  float shore = inside; // metres to the edge that the eye sees
${baked ? /* glsl */ `  vec2 below = p - vec2( ${OUTLET_HEAD.x.toFixed(1)}, ${OUTLET_HEAD.z.toFixed(1)} );
  float head = 1.0 - smoothstep( ${OUTLET_HEAD.full.toFixed(1)}, ${OUTLET_HEAD.end.toFixed(1)}, length( below ) );
  if ( head > 0.0 ) {
    // Gravel bars, highest at the head, so the water comes up in fingers between them. Cobbles stand 5 cm out of the bars.
    float bar = 0.03 + 0.30 * mid + 0.16 * n1 + 0.12 * ( 1.0 - smoothstep( -1.1, 1.7, dot( below, vec2( ${OUTLET_HEAD.east}, ${OUTLET_HEAD.south} ) ) + 2.4 * mid + n1 ) );
    bar = head * ( max( 0.0, bar ) + 0.09 * ( s.h - 0.40 ) * ( 1.0 - smoothstep( 0.08, 0.25, pixel ) ) );
    // The channel between them is cut a little deeper, so the thin water at its edge is narrow.
    brookDepth = max( 0.0, brookDepth - bar * smoothstep( 0.0, 0.010, brookDepth ) ) * ( 1.0 + 0.80 * head );
    shore -= max( 0.0, bar ) / 0.10; // the banks rise 10 cm in a metre
  }
` : ''}  float dry = 1.0 - rock;
  // The beds rise about 10 cm in a metre at the edge, so 12 mm of water are 12 cm of shore. It is never finer than a pixel.
  brook = smoothstep( 0.001, 0.013 + 0.07 * min( pixel, 0.6 ), brookDepth + 0.010 * ( 0.5 - s.h ) * smoothstep( 0.0, 0.008, brookDepth ) ) * dry;
  // A mirror needs water that is more than 4 cm deep and part of a whole channel. The cleft is frozen and has none.
  float flowing = smoothstep( ${MIRROR_DEPTH.toFixed(2)}, ${(MIRROR_DEPTH + 0.05).toFixed(2)}, brookDepth ) * smoothstep( 0.05, 0.55, shore + ragged );
  flowing *= 1.0 - smoothstep( 5.0, 6.0, y ) * smoothstep( 0.02, 0.25, vFlow.w );
  stream = brook * flowing;
  // Water climbs between the grains: a narrow, black, satin collar, and then damp sand that dries outward.
  float collar = smoothstep( -0.62, -0.20, shore + ragged ) * dry;
  float moist = smoothstep( -1.90, -0.45, inside + 1.6 * ragged ) * dry;
  float pooled = collar * ( 1.0 - smoothstep( 0.30, 0.56, s.h + 0.12 * mid ) );
  s.c *= mix( 1.0, 0.66, moist );
  s.c *= mix( vec3( 1.0 ), vec3( 0.40, 0.43, 0.48 ), collar ); // full pores: about a quarter of the dry tone
  s.r = mix( s.r, 0.55, 0.80 * moist );
  s.r = mix( s.r, 0.28 + 0.14 * smoothstep( 0.25, 0.65, s.h ), collar );
  vec3 stony = s.n; // the pebbles of the bed, for the light under the water
  nrm = normalize( mix( nrm, base, max( 0.20 * collar, 0.45 * pooled ) ) );
  seeping = max( seeping, max( pooled, brook ) * ( 1.0 - stream ) );
  sheen = max( sheen, max( 0.6 * moist, collar ) );
  if ( brook > 0.0 ) {
    // The eye meets the surface before the bed.
    vec2 top = p + toEye.xz / max( toEye.y, 0.15 ) * brookDepth;
    vec2 q = top - vec2( ${LAGOON.x.toFixed(1)}, ${LAGOON.z.toFixed(1)} );
    vec2 flow = vec2( 190.0 * atan( q.x, q.y ), length( q ) ); // across the stream, and up it
    float t = uClock;
    float shallow = 1.0 - smoothstep( 0.02, 0.11, brookDepth );
    // Fine, low ripples drawn out along the flow. Wide ones bend the aurora into blots, and the brook then looks like oil.
    vec4 waves = fields( 3 + uOne, flow.x * vec4( 3.1, 3.7, 12.0, 10.5 ) + vec4( 0.0, 7.0, 3.0, 0.0 ), flow.y * vec4( 0.7, 1.0, 2.9, 3.7 ) + t * vec4( 0.55, 0.80, 2.1, 2.6 ), ivec4( 267, 268, 269, 270 ) );
    vec2 ripple = 0.0070 * vec2( waves.x, 0.6 * waves.y );
    ripple += ( 0.0045 + 0.0115 * shallow ) * vec2( waves.z, 0.6 * waves.w );
    brookSlope = vFlow.y * ${SLOPE_REACH.toFixed(2)} * normalize( q ) + ripple * ( 1.0 - smoothstep( 0.05, 0.30, pixel ) );
    // Clear water over gravel (Beer and Lambert): light goes down to the bed and back up along the bent ray.
    float path = brookDepth * ( 1.0 + 1.0 / sqrt( 1.0 - ( 1.0 - toEye.y * toEye.y ) * 0.5653 ) );
    vec3 clear = exp( -path * vec3( 3.4, 1.7, 1.35 ) );
    vec3 lamp = vec3( -0.76, 0.34, 0.55 );
    #ifdef CLIMATE_ATMO
      lamp = uMoonDir;
    #endif
    // The flat surface hides the shape of the pebbles from the lamps, so their lit and shaded sides go into the colour.
    float side = clamp( 1.0 + 1.5 * dot( stony, lamp ), 0.45, 1.9 );
    // Wet stone under water is not as dark as the collar, where the film sends light back into the pores.
    vec3 gravel = s.c * mix( 1.0, 1.75, collar ) * side * mix( 0.60, 1.20, smoothstep( 0.20, 0.75, s.h ) );
    vec3 bed = gravel * clear + vec3( 0.0010, 0.0026, 0.0036 ) * ( 1.0 - clear );
    s.c = mix( s.c, bed, brook );
    s.r = mix( s.r, mix( 0.32, 0.08, flowing ), brook );
    nrm = normalize( mix( nrm, vec3( -brookSlope.x, 1.0, -brookSlope.y ), brook ) );
    s.o = mix( s.o, 1.0, brook );
  }
  // The wet grains of the collar flash like the dry sand. Nothing flashes under water or on the damp sand behind it.
  glint = max( glint * ( 1.0 - moist ), 0.9 * collar * ( 1.0 - pooled ) * ( 1.0 - brook ) );
}
#endif

vec2 contactAt = ( p - vec2( ${CONTACT_AREA.x.toFixed(1)}, ${CONTACT_AREA.z.toFixed(1)} ) ) / vec2( ${CONTACT_AREA.width.toFixed(1)}, ${CONTACT_AREA.depth.toFixed(1)} ) + 0.5;
float contact = texture2D( tContact, contactAt ).r;
film *= mix( 0.35, 1.0, contact );

sAlbedo = max( s.c, vec3( 0.0004 ) );
sNormal = nrm;
sAo = clamp( s.o, 0.0, 1.0 ) * contact;
// The baked sky knows the walls of the cleft as black. Their moonlit rock, rime and snow give the floor half of that light back.
// Under the arch the tarn, the ice and the frost throw the light of the sky onto the sand from the side.
sOpen = mix( land.y, 1.0, 0.50 * trail ) + 0.45 * cove;
// Only open water may be smoother than 0.28.
float mirrorLike = max( film, stream );
float spreadOut = spreadRough( s.r, nrm );
sRough = clamp( mix( spreadOut, s.r, mirrorLike ), mix( 0.28, 0.05, mirrorLike ), 1.0 );
matt *= 1.0 - max( sheen, mirrorLike );
sGloss = ( 1.0 - max( mirrorLike, 0.6 * seeping ) ) * ( 1.0 - 0.70 * matt ); // the grains break up the image of the sky in thin water
#ifndef CLIMATE_ATMO
  // Light that enters snow comes back out softly on the shaded side.
  sEmit = snow * sAlbedo * uAuroraLight * 0.03 * ( 0.5 + 0.5 * dot( nrm, uAuroraDir ) ) * land.y;
#endif
// Obsidian and ice crystals flash when they face the light, close to the eye only.
float sparkle = 1.0 - smoothstep( 5.0, 18.0, far );
if ( sparkle > 0.0 ) {
  // A facet is never finer than a pixel, so it does not flicker.
  vec2 facet = hash22( ivec2( floor( p * 420.0 / exp2( ceil( log2( max( 420.0 * grainPixel, 1.0 ) ) ) ) ) ) );
  if ( facet.y >= 0.94 && mirrorLike < 1.0 ) {
  vec3 turned = normalize( nrm + 0.9 * ( facet.xyx - 0.5 ) );
  float flash = pow( max( 0.0, dot( turned, normalize( toEye + uAuroraDir ) ) ), 60.0 );
  vec3 beam = uAuroraLight * mix( 0.12, 0.30, snow );
  #ifdef CLIMATE_ATMO
    // Without an aurora the moon does it.
    float moonFlash = pow( max( 0.0, dot( turned, normalize( toEye + uMoonDir ) ) ), 60.0 );
    beam = beam * flash + uMoonColor * mix( 0.07, 0.09, snow ) * moonFlash;
  #else
    beam *= flash;
  #endif
  sEmit += glint * beam * sparkle * ( 1.0 - mirrorLike );
  }
}
`;

const GROUND_FINISH = /* glsl */ `
outgoingLight += softLamp( reflectedLight.directSpecular, sheen ) * ( 1.0 - 0.55 * matt ) - reflectedLight.directSpecular;
outgoingLight += coldLight( sNormal, toEye, sRough, snowColor, snow, rock );
#ifdef CLIMATE_ATMO
  // Clean snow takes up the colour of the sky above it. Without an aurora both lobes are black, and moonlit snow stays silver.
  if ( snow > 0.0 ) {
  vec2 skyLobes = max( vec2( dot( sNormal, uAuroraLobeDir0 ), dot( sNormal, uAuroraLobeDir1 ) ), 0.0 );
  outgoingLight += snow * snowColor * sAo * sOpen * icelandSoftCap( 0.030 * ( uAuroraLobeColor0 * skyLobes.x + uAuroraLobeColor1 * skyLobes.y ), 0.04 );
  }
#endif
if ( film > 0.005 && vWorld.y > -0.08 ) {
  // The same sheet of water as the lagoon: same image, same slope, same strength at y = 0.
  vec2 lie = filmDry * ( -vFacing.xz / max( vFacing.y, 0.2 ) * 0.2 ) + filmSlope;
  float spread = max( CALM_SPREAD, 0.70 * filmRough * filmRough );
  float fresnel = waterFresnel( toEye, lie, spread, mix( CALM_F0, 0.035, filmDry ) );
  // Away from the waterline the film breaks up, and shines from the low places between the ripples.
  float shine = fresnel * film * mix( 1.0, 0.35 + 0.65 * hollow, filmDry ) * bedShare( -vWorld.y, fresnel );
  if ( shine > 0.0005 ) {
    vec3 image = mirrorView( vec3( vWorld.x, 0.0, vWorld.z ), -toEye, lie, spread );
    outgoingLight = mix( outgoingLight, image, shine );
  }
}
#ifndef GROUND_DRY
if ( stream > 0.005 ) {
  // Meltwater has the image of the lagoon mirror where that image holds the ray, and the live sky elsewhere.
  // Far away the ripples are finer than a pixel and spread the image. A thin brook is then a cold, dark sheen, not a painted line.
  float remote = smoothstep( 30.0, 120.0, far );
  float grazing = 1.0 - smoothstep( 0.08, 0.45, toEye.y );
  float spread = mix( 0.030, 0.016, stream ) + 0.030 * remote;
  float fresnel = waterFresnel( toEye, brookSlope, spread, CALM_F0 );
  // An eye that is used to the night sees the sky in a brook also from above. True Fresnel gives 8% at 25 degrees, and
  // this gives 12%. It still ends at 1 along the surface. Further off it is the true one, and less.
  fresnel = mix( fresnel, sqrt( fresnel ), 0.20 * ( 1.0 - remote ) );
  fresnel *= 1.0 - remote * mix( 0.35, 0.60, grazing );
  vec3 up = normalize( vec3( -brookSlope.x, 1.0, -brookSlope.y ) );
  vec3 ray = -toEye - dot( up, -2.0 * toEye ) * up; // reflect, in the terms that mirrorView has too
  ray.y = max( ray.y, 0.004 );
  vec3 at = vec3( vWorld.x, 0.0, vWorld.z );
  vec4 seen = uMirror * vec4( at + ray * 260.0, 1.0 );
  vec2 inset = min( seen.xy, seen.w - seen.xy ) / max( seen.w, 0.001 );
  float held = seen.w > 0.0 ? smoothstep( 0.01, 0.08, min( inset.x, inset.y ) ) : 0.0;
  // The live sky is the longest code here. Where the mirror holds the whole ray, none of it would show.
  vec3 image = vec3( 0.0 );
  if ( held < 1.0 ) image = skyToward( normalize( ray ), 0.05 );
  if ( held > 0.0 ) image = mix( image, mirrorView( at, -toEye, brookSlope, spread ), held );
  // Cold water a hand deep mirrors the light of the aurora more than its colour.
  float glow = dot( image, vec3( 0.2126, 0.7152, 0.0722 ) );
  image = mix( glow * vec3( 0.86, 1.02, 1.21 ), image, mix( 0.72, 0.14, remote ) );
  outgoingLight = mix( outgoingLight, image, fresnel * stream );
}
#endif
outgoingLight = aerial( outgoingLight, vWorld );
`;

export interface GroundOptions {
  /** Scanned maps. Without them the ground uses the maps of `textures`. */
  readonly pbr?: PbrTextureSet;
  /** The data that the terrain has too. It takes the place of the gullies from TerrainErosion. */
  readonly eroded?: ErodedTerrainData | null;
  /** `LightTransport.uniforms`: valley mist, light in snow and on rock edges. */
  readonly climate?: ClimateUniforms;
}

function layerUniforms(pbr: PbrTextureSet | undefined, textures: ProceduralTextures | null): Record<string, IUniform> {
  if (pbr) {
    return {
      tAlbedoHeightArray: { value: pbr.albedoHeightArray },
      tNormalRoughAoArray: { value: pbr.normalRoughAoArray },
      tMicroRelief: { value: pbr.microRelief },
    };
  }
  if (!textures) throw new Error('The ground needs scanned or baked textures');
  return {
    tSandA: { value: textures.sand.albedo },
    tSandD: { value: textures.sand.detail },
    tShingleA: { value: textures.shingle.albedo },
    tShingleD: { value: textures.shingle.detail },
    tRockA: { value: textures.rock.albedo },
    tRockD: { value: textures.rock.detail },
    tSnowA: { value: textures.snow.albedo },
    tSnowD: { value: textures.snow.detail },
  };
}

const TABLE = /^const vec4 (\w+)\[ (\d+) \] = vec4\[ \2 \]\( (.+) \);/gm;
/**
 * Makes a uniform of each table of the sky code in a material. To Direct3D a const table is a variable: ANGLE writes it as a static array,
 * and every pixel then copies all of its rows into scratch memory before it does anything else. With the turns of the tarn that
 * was 179 copies for each pixel of the ground, and hardly any pixel reads one of them. A uniform is read in place.
 */
function tablesToUniforms(material: MeshStandardMaterial): MeshStandardMaterial {
  const compile = material.onBeforeCompile;
  material.onBeforeCompile = (shader, renderer) => {
    compile.call(material, shader, renderer);
    shader.fragmentShader = shader.fragmentShader.replace(TABLE, (line, name: string, rows: string, body: string) => {
      const value = (body.replace(/vec4\(/g, '').match(/-?[\d.]+(?:e[-+]?\d+)?/g) ?? []).map(Number);
      if (value.length !== 4 * Number(rows)) return line;
      shader.uniforms[name] = { value };
      return `uniform vec4 ${name}[ ${rows} ];`;
    });
  };
  return material;
}

/**
 * The parts of the ground, each with its own program. The driver needs far more than twice the time for a program of twice the length, and
 * hardly any triangle can show everything. GROUND_HEAD and GROUND_SURFACE leave out what cannot show in a part, and all else is the same
 * text, so the parts meet without a seam. `dry` has no meltwater. `bank` has meltwater and nothing of the mountains. `whole` has it all.
 */
export type GroundPart = 'dry' | 'bank' | 'whole';
const PART_DEFINE = { dry: 'GROUND_DRY', bank: 'GROUND_BANK', whole: '' } as const;

/** The part that the triangle `corners` belongs to. No pixel of it can need more: a value inside lies between those at the corners. */
export function groundPartOf({ flow, zone, wind, normal }: Record<string, BufferAttribute | InterleavedBufferAttribute>, corners: readonly number[]): GroundPart {
  if (corners.every((c) => flow!.getX(c) <= BANK_START)) return 'dry';
  const flat = corners.every((c) => zone!.getX(c) + zone!.getY(c) + zone!.getZ(c) + zone!.getW(c) + wind!.getW(c) + flow!.getW(c) === 0);
  // The most bare rock that can stand here, see `bare` in GROUND_SURFACE, which draws none below 0.02.
  const upright = Math.min(...corners.map((c) => normal!.getY(c)));
  const nearest = Math.min(...corners.map((c) => flow!.getX(c)));
  const bare = (1 - MathUtils.smoothstep(upright - 0.078, 0.66, 0.82)) * (1 - MathUtils.smoothstep(nearest, BANK_START, 0.35));
  return flat && bare <= 0.02 ? 'bank' : 'whole';
}

/** Cuts a tile into its parts. They share its vertices, and each triangle keeps its place in the order. Most tiles are of one part, and stay whole. */
export function groundParts(tile: BufferGeometry): Map<GroundPart, BufferGeometry> {
  const { index } = tile;
  if (!index) return new Map([['whole', tile]]);
  const lists = new Map<GroundPart, number[]>();
  for (let i = 0; i < index.count; i += 3) {
    const corners = [index.getX(i), index.getX(i + 1), index.getX(i + 2)];
    const part = groundPartOf(tile.attributes, corners);
    const list = lists.get(part);
    if (list) list.push(...corners);
    else lists.set(part, corners);
  }
  if (lists.size === 1) return new Map([[[...lists.keys()][0]!, tile]]);
  return new Map([...lists].map(([part, list]) => {
    const geometry = new BufferGeometry();
    for (const [name, attribute] of Object.entries(tile.attributes)) geometry.setAttribute(name, attribute);
    geometry.setIndex(new BufferAttribute(Uint32Array.from(list), 1));
    geometry.boundingSphere = tile.boundingSphere?.clone() ?? null;
    return [part, geometry];
  }));
}

/**
 * The ground of the whole basin. `textures` may be null with `pbr`, and `erosion` may be null with `eroded`.
 * Both must fit the terrain that made the geometries. `material` draws nearly all of it, and `materials` are all that are in use.
 */
export function createGround(
  geometries: readonly BufferGeometry[],
  textures: ProceduralTextures | null,
  erosion: ErosionMaps | null,
  contacts: DataTexture,
  mirror: MirrorUniforms,
  shared: Record<string, IUniform>,
  { pbr, eroded, climate }: GroundOptions = {},
): { group: Group; material: MeshStandardMaterial; materials: readonly MeshStandardMaterial[] } {
  if (!eroded && !erosion) throw new Error('The ground needs baked terrain data or erosion maps');
  const surface = (part: GroundPart) => {
    const material = tablesToUniforms(natureMaterial({
      name: part === 'dry' ? 'iceland-ground' : `iceland-ground-${part}`,
      variant: `${pbr ? 'scanned' : 'baked'}-${eroded ? 'eroded' : 'plain'}`,
      climate,
      uniforms: {
        ...shared,
        ...mirror,
        ...layerUniforms(pbr, textures),
        ...(eroded ? eroded.uniforms() : { tErosion: { value: erosion!.surface }, tRelief: { value: erosion!.relief } }),
        tContact: { value: contacts },
        uTarnTurns: { value: TARN_TURNS },
      },
      vertexHead: `attribute vec4 zone;\nattribute vec4 wind;\nattribute vec4 flow;\nvarying vec4 vZone;\nvarying vec4 vWind;\nvarying vec4 vFlow;\n${eroded ? '' : 'uniform sampler2D tRelief;'}`,
      displace: /* glsl */ `
      vZone = zone;
      vWind = wind;
      vFlow = flow;
      ${eroded ? '' : `if ( zone.x > 0.0 ) transformed.y += textureLod( tRelief, ${EROSION_UV('position.xz')}, 0.0 ).r;`}`,
      head: `${LAYERS_GLSL(!!pbr)}\n${eroded ? TERRAIN_DATA_GLSL : `${NO_TERRAIN_DATA}\n${EROSION_HEAD}`}\n${GROUND_HEAD}`,
      surface: GROUND_SURFACE(!!eroded),
      finish: GROUND_FINISH,
    }));
    if (PART_DEFINE[part]) material.defines = { ...material.defines, [PART_DEFINE[part]]: '' };
    return material;
  };
  const materials = new Map<GroundPart, MeshStandardMaterial>([['dry', surface('dry')]]);
  const group = new Group();
  for (const tile of geometries) {
    for (const [part, geometry] of groundParts(tile)) {
      if (!materials.has(part)) materials.set(part, surface(part));
      const mesh = new Mesh(geometry, materials.get(part));
      mesh.matrixAutoUpdate = false;
      mesh.castShadow = mesh.receiveShadow = true;
      group.add(mesh);
    }
  }
  return { group, material: materials.get('dry')!, materials: [...materials.values()] };
}

const ARETE_SURFACE = /* glsl */ `
SET_KEY_SHADE
vec3 dx = dFdx( vWorld );
vec3 dy = dFdy( vWorld );
vec2 p = vWorld.xz;
float far = length( cameraPosition - vWorld );
vec3 base = normalize( vFacing );
vec4 land = terrainMasks( p );
float n1 = field3( p * 0.31, 201 );
float n2 = field3( p * 0.052, 205 );
float wide = clamp( 0.60 * smoothstep( 5.0, 42.0, far ), 0.0, 0.80 );
Layer s = layerAt( ${L.BASALT_SCREE}, p * ${tiles(L.BASALT_SCREE)} + 0.53, dx.xz * ${tiles(L.BASALT_SCREE)}, dy.xz * ${tiles(L.BASALT_SCREE)}, wide );
s.c *= 1.0 + 0.25 * n2 + 0.20 * n1;
vec3 beds;
vec2 torn;
lavaBeds( vWorld, true, beds, torn );
Layer cliff = basaltAt( vWorld, dx, dy, base, wide, 1.0, beds );
rock = layOver( s, cliff, clamp( max( max( bareRock( base, n1 ), vExposure ), 0.74 + 0.50 * n1 ), 0.0, 1.0 ) );
// The same snow as on the ground below, but the wind takes most of it off the steep faces of the summits.
vec2 cover = snowEdge( peakSnow( vWorld, base, land, vec4( cliff.n, cliff.h ), beds.y, torn ) - 0.16 * vExposure * ( 1.0 - smoothstep( 0.50, 0.80, base.y ) ) );
Layer l = snowAt( p, dx.xz, dy.xz, wide, clamp( 0.35 + 0.65 * cover.x, 0.0, 1.0 ) );
snowColor = l.c;
snow = cover.x;
s.c = mix( s.c, snowColor, 0.26 * cover.y * smoothstep( 0.30, 0.75, s.h ) );
l.n += 0.28 * cliff.n;
mixIn( s, l, snow );
rock *= 1.0 - snow;
sAlbedo = max( s.c, vec3( 0.0004 ) );
sNormal = normalize( base + 1.25 * s.n );
sAo = clamp( s.o, 0.0, 1.0 );
sOpen = mix( land.y, 1.0, 0.6 * vExposure ); // a summit stands clear of the ground that the sky was baked for
sRough = clamp( spreadRough( s.r, sNormal ), 0.30, 1.0 );
`;

const ARETE_FINISH = /* glsl */ `
outgoingLight += softLamp( reflectedLight.directSpecular, 0.0 ) - reflectedLight.directSpecular;
outgoingLight += coldLight( sNormal, toEye, sRough, snowColor, snow, rock );
outgoingLight = aerial( outgoingLight, vWorld );
`;

/**
 * The carved summits of the skyline, in the rock, snow and air of the ground below them. Attach the baked
 * erosion to the terrain first: the sheets are fitted onto the ground as it is now. `shared` needs what `createGround` gets.
 */
export function createMountainAretesMesh(
  terrain: IcelandTerrain,
  pbr: PbrTextureSet,
  climate: ClimateUniforms | undefined,
  shared: Record<string, IUniform>,
): Mesh<BufferGeometry, MeshStandardMaterial> {
  const { eroded } = terrain;
  const { geometry } = buildMountainAretes(terrain);
  const material = natureMaterial({
    name: 'iceland-aretes',
    variant: eroded ? 'eroded' : 'plain',
    climate,
    uniforms: { ...shared, ...layerUniforms(pbr, null), ...eroded?.uniforms() },
    vertexHead: 'attribute float exposure;\nvarying float vExposure;',
    displace: 'vExposure = exposure;',
    head: `${LAYERS_GLSL(true)}\n${eroded ? TERRAIN_DATA_GLSL : NO_TERRAIN_DATA}\nvarying float vExposure;\nfloat snow = 0.0;\nfloat rock = 0.0;\nvec3 snowColor = vec3( 0.0 );`,
    surface: ARETE_SURFACE,
    finish: ARETE_FINISH,
  });
  const mesh = new Mesh(geometry, material);
  mesh.name = 'mountain-aretes';
  mesh.matrixAutoUpdate = false;
  mesh.castShadow = mesh.receiveShadow = true;
  return mesh;
}
