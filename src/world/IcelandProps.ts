import {
  BufferAttribute,
  BufferGeometry,
  type Color,
  DataTexture,
  DoubleSide,
  Euler,
  Group,
  IcosahedronGeometry,
  InstancedBufferAttribute,
  InstancedMesh,
  type IUniform,
  type Material,
  Matrix4,
  Mesh,
  MeshBasicMaterial,
  type MeshStandardMaterial,
  Quaternion,
  ShaderMaterial,
  Vector3,
} from 'three';
import { mergeGeometries, mergeVertices, toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';
import type { ClimateUniforms } from '../engine/LightTransport';
import { type AssetKit, type Balls, ballsOfCopies, cullByCopy, DETAIL_TILE_WORTH, sphereOfCopies, tilesOfCopies, tilesOfMerged, trianglesOf } from './AssetKit';
import { HEADLAND, IcelandTerrain, type Outflow, outflowForm, shoreDistance } from './IcelandTerrain';
import { DETAIL_LAYER } from './LagoonWater';
import { type Berg, type Column, fromSpar, type Layout, onShore, type Spar, type Stone } from './layout';
import { natureMaterial, TRIPLANAR_GLSL } from './natureMaterial';
import { clamp01, noise2, noise3, random, smoothstep } from './noise';
import type { PbrPropTextures, PbrTextureSet } from './PbrTextures';
import { type ProceduralTextures, TILE } from './ProceduralTextures';
import { bedWood, brokenPipes, createBasaltMaterial, createScanMaterial, Dressing, dressingGround, type DressingInputs, type Form, settleRock, shownOf } from './RidgeAssets';
import { GLACIER_BLOCK_GLSL, GLACIER_BLOCK_SURFACE, GLACIER_FINISH, GLACIER_GLSL, GLACIER_ROUGH, MELT_EXIT_GLSL, meltBodies, meltedIce, meltScallop, type MeltForm, STORM_POCKETS } from './SouthwestLandmark';

/** 'spire' is the hero, the tallest one. It is a stepped table of calved slabs, no longer a spire. */
export interface LagoonBerg extends Berg {
  readonly form: 'spire' | 'block' | 'floe';
}

/**
 * The bergs of the layout, which also places their dark collars on the water. The first one is the hero.
 * Seen from the start, the open water between the calved group on the left and the hero on the right
 * third is the mirror for the northern peaks: keep it empty.
 */
export const lagoonBergs = ({ bergs }: Pick<Layout, 'bergs'>): LagoonBerg[] =>
  bergs.map((berg, i) => ({ ...berg, form: i === 0 ? 'spire' : 'block' }));

/** Low brash floes around the bergs: [x, z, height, width]. */
const FLOES: readonly LagoonBerg[] = (
  [
    [-88, -70, 0.95, 4.8],
    [-95.5, -61, 0.5, 3.2],
    [-80, -85, 0.7, 3.9],
    [-119, -79, 1.15, 5.2],
    [-101, -51, 0.4, 2.6],
    [-73, -77, 0.36, 2.2],
    [-85, -57, 0.32, 1.8],
    [-108, -98, 0.8, 4.2],
    [-78, -65, 0.45, 2.5],
    [-69, -89, 0.3, 1.7],
    [28, -74, 0.5, 2.7],
    [32.5, -69, 0.32, 1.7],
    [55, -86, 0.42, 2.3],
    [58, -25, 0.42, 2.1],
    [47, -35.5, 0.3, 1.5],
  ] as const
).map(([x, z, height, width], i) => ({ x, z, height, width, turn: i * 2.4, seed: 500 + i * 13, form: 'floe' }));

interface Cut {
  readonly n: Vector3;
  readonly d: number;
  /** Depth of the melt hollow in the face, as a share of `d`. */
  readonly dish?: number;
  /** 1 for a wall and 0 for a roof or a ramp, where nothing breaks off in tall flakes. */
  readonly wall?: number;
}

/** One convex block as a set of flat cuts. */
function block(next: () => number, cuts: number, stretch: Vector3): Cut[] {
  return Array.from({ length: cuts }, (_, i) => {
    // Spread the cuts evenly, then disturb them.
    const y = 1 - (2 * (i + 0.5)) / cuts;
    const a = i * 2.39996 + next() * 0.9;
    const r = Math.sqrt(Math.max(0, 1 - y * y));
    const n = new Vector3(Math.cos(a) * r, y + (next() - 0.5) * 0.5, Math.sin(a) * r).normalize();
    const d = (0.72 + 0.28 * next()) * Math.hypot(n.x * stretch.x, n.y * stretch.y, n.z * stretch.z);
    return { n, d };
  });
}

/** Distance from the centre to the surface of joined blocks, and how much of a wall it is there. Worn edges come from the soft minimum. */
function reach(blocks: readonly Cut[][], dir: Vector3, wear: number): { far: number; wall: number } {
  let [far, steep] = [0, 0];
  for (const cuts of blocks) {
    let [sum, walls] = [0, 0];
    for (const { n, d, dish = 0, wall = 1 } of cuts) {
      const facing = n.dot(dir);
      if (facing <= 1e-3) continue;
      const near = (facing / (d * (1 - dish * Math.max(0, 1 - (1 / (facing * facing) - 1) / 0.72)))) ** wear;
      sum += near;
      walls += wall * near;
    }
    const at = sum ** (-1 / wear);
    if (at > far) [far, steep] = [at, walls / sum];
  }
  return { far, wall: steep };
}

/** Moves the points of a ball. The number that `shape` returns is kept for each point as `mark`. */
function sculpt(detail: number, shape: (dir: Vector3, out: Vector3) => number): BufferGeometry {
  const source = new IcosahedronGeometry(1, detail);
  source.deleteAttribute('uv');
  source.deleteAttribute('normal');
  const geometry = mergeVertices(source, 1e-5);
  source.dispose();
  const position = geometry.getAttribute('position');
  const mark = new Float32Array(position.count);
  const dir = new Vector3();
  const out = new Vector3();
  for (let i = 0; i < position.count; i++) {
    mark[i] = shape(dir.fromBufferAttribute(position, i).normalize(), out);
    position.setXYZ(i, out.x, out.y, out.z);
  }
  geometry.setAttribute('mark', new BufferAttribute(mark, 1));
  geometry.computeVertexNormals();
  return geometry;
}

/** A slab of a berg. Lengths are shares of the half-width of the berg. */
interface Slab {
  /** Where its cliff looks: compass angle in the world (0 = east, 90° = south). */
  readonly face: number;
  /** How far the slab rolled over when it calved, in radians. The roof dips away from the cliff by this angle. */
  readonly roll: number;
  /** Height of its crest over the water, as a share of the height of the berg. */
  readonly top: number;
  /** Place of the crest: toward the cliff, and to its side. */
  readonly crest: readonly [number, number];
  /** Reach to the two sides at the waterline. */
  readonly sides: readonly [number, number];
  /** Length of the gentle part of the roof. Behind it the back slides down into the water. */
  readonly roof: number;
  /** Slope of the back behind it, in radians. */
  readonly back: number;
}

const off = (next: () => number, most: number) => (next() * 2 - 1) * most;
const degrees = (value: number) => (value * Math.PI) / 180;

/**
 * A slab of ice that calved and rolled over. Its roof dips to the back and to one side, then it breaks into a long slope that
 * runs into the water. The cliff leans back over the crest line, and no wall stands upright or square to another. The cuts are
 * made in metres, because a berg is wider than it is high and shares would bend the angles.
 */
function calved(next: () => number, berg: LagoonBerg, { face, roll, top, crest, sides, roof, back }: Slab): Cut[] {
  const half = berg.width / 2;
  const size = new Vector3(half, berg.height * 1.02, berg.width / 2.5);
  const a = face + berg.turn;
  const [ahead, aside] = [new Vector3(Math.cos(a), 0, Math.sin(a)), new Vector3(-Math.sin(a), 0, Math.cos(a))];
  const spot = (u: number, w: number, y: number) => ahead.clone().multiplyScalar(u * half).addScaledVector(aside, w * half).setY(y);
  /** A cut that looks `way` (0 = the way of the cliff) and up by `rise`, through a point. */
  const cut = (way: number, rise: number, at: Vector3, dish: number): Cut => {
    const flat = Math.cos(rise);
    const n = ahead.clone().multiplyScalar(Math.cos(way) * flat).addScaledVector(aside, Math.sin(way) * flat).setY(Math.sin(rise));
    const far = Math.max(0.12 * half, n.dot(at));
    n.multiply(size);
    const long = n.length();
    return { n: n.divideScalar(long), d: far / long, dish, wall: smoothstep(0.62, 0.34, Math.sin(rise)) };
  };
  const high = berg.height * top;
  const side = crest[1] < 0 ? -1 : 1;
  const peak = spot(crest[0], crest[1], high);
  // The roof also falls to the far side of the crest, so the crest line is a slope and has one highest point.
  const fall = Math.PI + side * (0.55 + 0.35 * next());
  const bend = spot(crest[0] - roof, crest[1] - 0.45 * side * roof, high - roof * half * Math.tan(roll) * 1.05);
  // A high slab leans its sides less, or they would meet in a point.
  const upright = Math.min(1, (0.85 * half) / high);
  const lean = (low: number, most: number) => degrees(Math.max(8, between(next, low, most) * upright));
  const [near, away] = side < 0 ? sides : [sides[1], sides[0]];
  return [
    cut(fall, Math.PI / 2 - roll, peak, 0.05),
    cut(Math.PI + off(next, 0.35), Math.PI / 2 - back, bend, 0.12),
    cut(off(next, 0.2), roll * between(next, 0.55, 0.85), peak, 0.08),
    cut(side * between(next, 1.35, 1.7), lean(10, 18), spot(0, side * near, 0), 0.06),
    cut(-side * between(next, 1.4, 1.75), lean(9, 16), spot(0, -side * away, 0), 0.07),
    cut(side * between(next, 0.6, 0.95), lean(14, 26), spot(0.72, side * near * 0.72, 0), 0.06),
    cut(-side * between(next, 0.6, 0.95), lean(9, 16), spot(0.76, -side * away * 0.76, 0), 0.05),
    cut(-side * between(next, 2.2, 2.6), lean(14, 28), spot(-0.76, -side * away * 0.76, 0), 0.08),
    cut(side * between(next, 2.2, 2.6), lean(20, 32), spot(-0.74, side * near * 0.74, 0), 0.06),
    { n: new Vector3(0, -1, 0), d: 0.42, dish: 0 },
  ];
}

/** The hero: a tall rolled fin with a long back, a lower one that leans the other way, and two ramps at their feet. */
const HERO_SLABS: readonly Slab[] = [
  { face: 0.3, roll: degrees(16), top: 0.99, crest: [0.56, 0.2], sides: [0.94, 0.96], roof: 0.62, back: degrees(66) },
  { face: 2.9, roll: degrees(22), top: 0.56, crest: [0.8, -0.3], sides: [0.95, 0.9], roof: 0.6, back: degrees(40) },
  { face: 1.5, roll: degrees(13), top: 0.27, crest: [0.62, 0.4], sides: [0.8, 0.7], roof: 0.6, back: degrees(38) },
  { face: -0.7, roll: degrees(23), top: 0.36, crest: [0.72, -0.15], sides: [0.7, 0.85], roof: 0.5, back: degrees(42) },
];

function bergBlocks(berg: LagoonBerg, next: () => number): Cut[][] {
  if (berg.form === 'spire') return HERO_SLABS.map((slab) => calved(next, berg, slab));
  if (berg.form === 'floe') {
    return [[...block(next, 11, new Vector3(1, 1.5, 0.82)), { n: new Vector3(next() * 0.1 - 0.05, 1, next() * 0.1 - 0.05).normalize(), d: 0.8 }]];
  }
  // The high fin looks east or west, a little toward the beach. A lower one leans away from it, with a scoop of melt between
  // them, and a ramp runs out at the feet of both.
  const east = next() < 0.5;
  const face = (east ? 0 : Math.PI) + (east ? 1 : -1) * between(next, 0.1, 0.7);
  const other = () => (next() < 0.5 ? -1 : 1);
  return [
    calved(next, berg, { face, roll: degrees(between(next, 15, 24)), top: 0.98, crest: [between(next, 0.2, 0.42), other() * between(next, 0.15, 0.3)], sides: [between(next, 0.72, 0.9), between(next, 0.72, 0.9)], roof: between(next, 0.4, 0.62), back: degrees(between(next, 44, 54)) }),
    calved(next, berg, { face: face + Math.PI + off(next, 0.7), roll: degrees(between(next, 12, 22)), top: between(next, 0.42, 0.62), crest: [between(next, 0.56, 0.7), other() * between(next, 0.2, 0.4)], sides: [between(next, 0.7, 0.9), between(next, 0.7, 0.9)], roof: between(next, 0.4, 0.6), back: degrees(between(next, 36, 46)) }),
    calved(next, berg, { face: face + Math.PI / 2 + off(next, 0.6), roll: degrees(between(next, 9, 16)), top: between(next, 0.2, 0.32), crest: [between(next, 0.5, 0.7), other() * 0.25], sides: [0.85, 0.8], roof: 0.6, back: degrees(38) }),
  ];
}

/** Melt caves at the waterline: compass angle (0 = east, 90 = south), half-width in radians, height, depth. */
const HERO_CAVES = [
  { angle: 1.78, wide: 0.4, high: 3.3, deep: 0.42 },
  { angle: 2.75, wide: 0.27, high: 1.9, deep: 0.34 },
  { angle: 0.35, wide: 0.34, high: 2.5, deep: 0.38 },
];

/**
 * A weathered berg as a rule that moves a direction to a surface point. It has melt flutes, caves, a
 * wave-cut notch, and a wide shelf under the water, where nine tenths of the ice is.
 */
function bergShape(berg: LagoonBerg): (dir: Vector3, out: Vector3, look?: { crest: number }) => number {
  const next = random(berg.seed);
  // Each broken face has melted hollow, some more than others.
  const blocks = bergBlocks(berg, next).map((cuts) => cuts.map(({ n, d, dish, wall }): Cut => ({ n, d, wall, dish: dish ?? 0.03 + 0.09 * Math.abs((n.x * 91.7 + n.z * 57.3) % 1) })));
  const lean = (next() - 0.5) * (berg.form === 'floe' ? 0.16 : 0.05);
  const { height, width, seed: s } = berg;
  const caves =
    berg.form === 'spire'
      ? HERO_CAVES
      : berg.form === 'block' && height > 3
        ? [{ angle: 1.1 + next() * 1.1, wide: 0.36, high: height * 0.24, deep: 0.3 }]
        : [];
  const scale = Math.min(1, width / 13);
  const slant = (s % 2 ? 1 : -1) * 0.75;
  const cup = 0.75 + 0.85 * scale;
  return (dir, out, look) => {
    const { far, wall } = reach(blocks, dir, 64);
    out.copy(dir).multiplyScalar(far);
    out.x += lean * Math.max(0, out.y);
    out.set((out.x * width) / 2, out.y * height * 1.02, (out.z * width) / 2.5);
    const { x, y, z } = out;
    const angle = Math.atan2(z, x);
    // Flutes and flakes ran straight down before the berg rolled over. Now they cross its walls at a slant.
    const sheared = angle + (y * slant) / width;
    // The loop in the noise closes where the angle jumps from -PI to PI.
    const flute = Math.abs(noise2(Math.cos(sheared) * 3.4 + s, Math.sin(sheared) * 3.4 + y * 0.12 + s));
    const rough = 0.05 * noise3(x * 0.5 + s, y * 0.5, z * 0.5) + 0.022 * noise3(x * 1.5, y * 1.5 + s, z * 1.5) + 0.009 * noise3(x * 4.1, y * 4.1, z * 4.1 + s);
    let cave = 0;
    for (const { angle: at, wide, high, deep } of caves) {
      const off = Math.atan2(Math.sin(angle - at - berg.turn), Math.cos(angle - at - berg.turn)) / wide;
      const arch = Math.hypot(off + 0.25 * noise2(y * 0.8 + s, off), Math.max(0, y) / high);
      cave = Math.max(cave, (deep / 0.42) * (1 - smoothstep(0.62, 1.06, arch)) * smoothstep(-1.6, -0.3, y));
    }
    // Metres, not shares, so that big and small ice meet the same waves.
    const from = Math.max(0.2, Math.hypot(x, z));
    const notch = 0.74 * scale * Math.exp(-(((y - 0.36 * scale) / (0.5 * scale)) ** 2));
    const shelf = (0.35 + 1.5 * scale) * smoothstep(-0.16, -0.75, y);
    // Warm air and rain cut scallops as wide as a man is tall. The snow stays on the ridges between them.
    const ridge = meltScallop(x / cup, y / cup, z / cup, s);
    if (look) look.crest = ridge;
    const scallop = (berg.form === 'floe' ? 0.17 : 0.07) * cup * (1 - ridge) * clamp01(y * 1.5);
    // Tall flakes broke off the walls and left panels that stand back by the width of a hand or two.
    const flake = noise2(Math.cos(sheared) * 2.3 + s * 1.7, Math.sin(sheared) * 2.3 + y * 0.05 - s) + 0.4 * noise2(Math.cos(sheared) * 6.1 - s, Math.sin(sheared) * 6.1 + y * 0.11);
    const panel = berg.form === 'floe' ? 0 : 0.42 * scale * (smoothstep(-0.06, 0.03, flake) + 0.6 * smoothstep(0.22, 0.31, flake)) * clamp01(y) * wall;
    const side = Math.max(0.25, (1 - 0.07 * flute * clamp01(y) * wall - 0.42 * cave) * (1 + (shelf - notch - scallop - panel) / from));
    const swell = 1 + rough * Math.min(1.4, 7 / width + 0.5);
    out.set(x * side * swell, y * (1 + rough * 0.8), z * side * swell);
    out.applyAxisAngle(UP, berg.turn);
    out.x += berg.x;
    out.z += berg.z;
    return cave;
  };
}

/** Metres under the lagoon where the drawn ice ends. */
const BERG_FLOOR = -0.6;

function bergGeometry(berg: LagoonBerg): BufferGeometry {
  const shape = bergShape(berg);
  const look = { crest: 0 };
  const [other, behind] = [new Vector3(), new Vector3()];
  const form: number[] = [];
  const geometry = sculpt(berg.form === 'spire' ? 48 : berg.form === 'floe' ? 7 : 28, (dir, out) => {
    // The lagoon hides what is under the water, so most of the points go to the ice over it.
    dir.y += 0.4 * (1 - dir.y * dir.y);
    dir.normalize();
    const cave = shape(dir, out, look);
    shape(behind.set(-dir.x, dir.y, -dir.z), other);
    form.push(look.crest, Math.hypot(out.x - other.x, out.z - other.z));
    return cave;
  });
  const mark = geometry.getAttribute('mark');
  const ice = new Float32Array(mark.count * 3);
  for (let i = 0; i < mark.count; i++) ice.set([berg.seed * 0.37, berg.width, mark.getX(i)], i * 3);
  geometry.deleteAttribute('mark');
  // The lagoon is opaque there, so nobody sees the ice deep under the water. Its faces are not drawn.
  const [position, index] = [geometry.getAttribute('position'), geometry.getIndex()!];
  const drawn: number[] = [];
  for (let f = 0; f < index.count; f += 3) {
    const face = [index.getX(f), index.getX(f + 1), index.getX(f + 2)];
    if (face.some((v) => position.getY(v) > BERG_FLOOR)) drawn.push(...face);
  }
  geometry.setIndex(drawn);
  geometry.setAttribute('form', new BufferAttribute(Float32Array.from(form), 2));
  return geometry.setAttribute('ice', new BufferAttribute(ice, 3));
}

const BERG_SURFACE = /* glsl */ `
vec3 dx = dFdx( vWorld );
vec3 dy = dFdy( vWorld );
vec3 n0 = normalize( vFacing );
float cave = clamp( vIce.z, 0.0, 1.0 );
Triplanar t = triplanar( tIceA, tIceD, vWorld, dx, dy, n0, ${(0.42 / TILE.ice).toFixed(4)}, 0.75 );
float frost = sqrt( t.albedo.r );
float crack = t.albedo.a;
vec3 n = t.normal;
// Old ice in tilted layers: blue where it is dense, white where it holds air, thin dark ash veins.
float bandAt = dot( vWorld, normalize( vec3( 0.34, 0.90, 0.22 ) ) ) * 0.62 + vIce.x + 0.35 * tileNoise( vWorld.xz * 0.21 + 60.0, ivec2( 4096 ), 301 );
float band = 0.5 + 0.5 * sin( bandAt * 4.1 + 1.7 * sin( bandAt * 1.3 ) );
float thread = smoothstep( 0.55, 1.0, 0.5 + 0.5 * sin( bandAt * 19.0 + 2.5 * sin( bandAt * 2.9 ) ) );
float ash = smoothstep( 0.955, 0.995, 0.5 + 0.5 * sin( bandAt * 2.3 + 1.0 ) ) * smoothstep( 0.35, 0.7, frost );
float crust = smoothstep( 0.18, 0.62, n0.y + 0.35 * ( frost - 0.5 ) + 0.12 * band ) * ( 1.0 - cave );
float washed = 1.0 - smoothstep( 0.25, 1.1, vWorld.y + 0.4 * ( frost - 0.5 ) );
float dense = clamp( 0.30 + 0.75 * band * ( 1.0 - frost * 0.55 ) + 0.22 * thread + 0.7 * max( washed, cave ), 0.0, 1.0 );
float path = mix( 0.55, 3.4, dense ) + 1.6 * cave;
vec3 body = vec3( 0.60, 0.68, 0.72 ) * exp( -path * vec3( 0.45, 0.12, 0.05 ) * 1.35 );
body = mix( body, vec3( 0.62, 0.72, 0.78 ), crack * 0.30 );
sAlbedo = mix( body, vec3( 0.70, 0.77, 0.84 ), crust );
sAlbedo = mix( sAlbedo, vec3( 0.045, 0.045, 0.048 ), ash * 0.75 * ( 1.0 - crust * 0.6 ) );
sNormal = normalize( mix( n, n0, 0.25 * crust ) );
sRough = mix( mix( 0.16, 0.36, frost ), 0.66, crust );
sRough = mix( sRough, 0.10, washed );
sAo = t.ao * mix( 0.55, 1.0, smoothstep( -0.1, 1.2, vWorld.y ) ) * mix( 1.0, 0.45, cave );
// Aurora light that sinks in, scatters, and comes out blue-green, most of all through thin edges.
float back = pow( clamp( dot( -toEye, uAuroraDir ) * 0.5 + 0.5, 0.0, 1.0 ), 2.0 );
float rimThin = pow( 1.0 - max( dot( n0, toEye ), 0.0 ), 2.0 );
vec3 glow = uAuroraLight * vec3( 0.30, 0.80, 0.95 ) * exp( -path * vec3( 0.45, 0.12, 0.05 ) );
sEmit = glow * ( 1.0 - 0.75 * crust ) * ( 0.030 + 0.075 * back * ( 0.4 + rimThin ) ) * sAo;
// The roof of a cave is thin enough to let the blue core shine.
sEmit += cave * smoothstep( 0.0, 1.4, vWorld.y ) * ( vec3( 0.0010, 0.0052, 0.0082 ) + uAuroraLight * vec3( 0.002, 0.012, 0.016 ) );
// The swell keeps a dark, glossy band wet around the foot. Under it the shelf fades into the lagoon.
float tide = 0.12 + 0.021 * vIce.y;
float collar = 1.0 - smoothstep( tide * 0.45, tide, vWorld.y + 0.30 * tide * ( frost - 0.5 ) );
sAlbedo *= mix( 1.0, 0.30, collar );
sEmit *= mix( 1.0, 0.45, collar );
sRough = max( mix( sRough, 0.07, collar ), ${GLACIER_ROUGH.toFixed(2)} );
sAo *= mix( 1.0, 0.65, collar );
sAlbedo = mix( sAlbedo, vec3( 0.13, 0.37, 0.41 ) * exp( min( vWorld.y, 0.0 ) * 0.9 ), smoothstep( 0.02, -0.10, vWorld.y ) );
`;

const ICE_HEAD = /* glsl */ `
uniform sampler2D tIceA;
uniform sampler2D tIceD;
uniform vec3 uAuroraLight;
uniform vec3 uAuroraDir;
${TRIPLANAR_GLSL}
`;

const iceUniforms = (textures: ProceduralTextures, shared: Record<string, IUniform>) => ({
  ...shared,
  tIceA: { value: textures.ice.albedo },
  tIceD: { value: textures.ice.detail },
});

/**
 * A berg of dense glacier ice. The eye looks a few metres into it: light comes through the thin spires, the heart is a deep
 * teal, and healed cracks and clouds of air hang inside. Snow lies on the ledges and ridges, and the waves polish the foot.
 */
const GLACIER_BERG_SURFACE = /* glsl */ `
vec3 dx = dFdx( vWorld );
vec3 dy = dFdy( vWorld );
vec3 n0 = normalize( vFacing );
float pixel = max( length( dx ), length( dy ) );
float cave = clamp( vIce.z, 0.0, 1.0 );
Triplanar t = triplanar( tIceA, tIceD, vWorld, dx, dy, n0, ${(0.42 / TILE.ice).toFixed(4)}, 0.55 );
float frost = sqrt( t.albedo.r );
// Old ice in tilted layers: blue where it is dense, pale where it holds air, thin dark ash veins.
float bandAt = dot( vWorld, normalize( vec3( 0.34, 0.90, 0.22 ) ) ) * 0.62 + vIce.x + 0.35 * tileNoise( vWorld.xz * 0.21 + 60.0, ivec2( 4096 ), 301 );
float band = 0.5 + 0.5 * sin( bandAt * 4.1 + 1.7 * sin( bandAt * 1.3 ) );
float thread = smoothstep( 0.55, 1.0, 0.5 + 0.5 * sin( bandAt * 19.0 + 2.5 * sin( bandAt * 2.9 ) ) );
float ash = smoothstep( 0.955, 0.995, 0.5 + 0.5 * sin( bandAt * 2.3 + 1.0 ) ) * smoothstep( 0.35, 0.7, frost );
// Snow lies in soft drifts on the shelves and thins out toward their rims. The sheer walls hold none.
float drift = glacierNoise( vWorld * 0.42 + vIce.x );
float crust = smoothstep( 0.34, 0.86, 0.95 * n0.y + 0.16 * ( frost - 0.5 ) + 0.34 * ( drift - 0.5 ) + 0.10 * ( clamp( vForm.x, 0.0, 1.0 ) - 0.35 ) ) * ( 1.0 - cave );
float washed = 1.0 - smoothstep( 0.30, 1.0 + 0.06 * vIce.y, vWorld.y + 0.6 * ( frost - 0.5 ) );
float dense = clamp( 0.25 + 0.70 * band * ( 1.0 - 0.5 * frost ) + 0.25 * thread + 0.45 * max( washed, cave ), 0.0, 1.0 );
sNormal = mix( t.normal, n0, max( 0.25 * crust, 0.70 * washed ) );
// Scallops as wide as a hand cover the clean walls, inside the large ones of the shape itself.
float carved = 1.0 - smoothstep( 0.10, 0.45, 1.7 * pixel );
if ( carved > 0.0 ) {
  vec4 scallop = glacierScallop( vWorld * vec3( 1.7, 1.3, 1.7 ) + vIce.x );
  sNormal -= 0.09 * ( 1.0 - 0.8 * crust ) * carved * ( scallop.xyz - n0 * dot( scallop.xyz, n0 ) );
}
sNormal = normalize( sNormal );
float facing = clamp( dot( sNormal, toEye ), 0.0, 1.0 );
float graze = pow( 1.0 - facing, 5.0 );
float fresnel = 0.018 + 0.982 * graze; // index 1.31
vec3 ray = refract( -toEye, sNormal, 1.0 / 1.31 );
// The way through the ice: long where the eye looks straight at a wide wall, short at the outline, in floes and in spires.
// On the outline the card asks for the ice beside the berg, where the metres run far below zero. Such ice is thin, not a lamp.
float across = clamp( vForm.y, 0.0, vIce.y );
float chord = across * mix( 0.08, 0.72, facing * facing );
float spire = 1.0 - smoothstep( 0.10, 0.42, across / vIce.y );
float tau = 2.0 * ( 1.0 - exp( -chord * mix( 0.10, 0.34, dense ) ) ) + 0.35 * cave;
vec3 light = glacierLight( n0, uAuroraLight );
vec2 inside = glacierInside( vWorld + vIce.x, ray, clamp( chord, 0.3, 2.6 ), 0.85, pixel );
vec3 deep = glacierDepth( tau );
// The night behind the berg shines through a thin spire. The deep ice sends back what enters at the near wall.
vec3 passed = glacierLight( normalize( ray + vec3( 0.0, 0.35, 0.0 ) ), uAuroraLight ) * glacierDepth( 0.6 * tau ) * exp( -0.9 * tau );
sEmit = ( deep * light + ( 0.35 + 0.90 * spire ) * passed ) * ( 1.0 - fresnel ) * ( 1.0 - 0.8 * crust );
// Old glacier ice is full of fine air. It glows pale on every wall, in layers: pale where it holds air, blue where it is dense.
// The layers bend, and they show on one part of a wall and fade on the next.
float bent = bandAt + 0.9 * glacierNoise( vWorld * 0.31 + 4.0 );
float veil = smoothstep( 0.30, 0.72, glacierNoise( vWorld * vec3( 0.15, 0.22, 0.15 ) + 9.0 + vIce.x ) );
float streak = 0.5 + 0.5 * sin( bent * 13.0 + 3.0 * sin( bent * 2.1 ) );
float layer = clamp( 0.42 + veil * ( 0.34 * ( 0.5 - band ) + 0.26 * ( pow4( streak ) - 0.3 ) ) + 0.45 * ( frost - 0.4 ) + 0.5 * ( drift - 0.5 ), 0.0, 1.0 );
float shelter = mix( 0.62, 1.0, min( 1.4 * clamp( vForm.x, 0.0, 1.0 ), 1.0 ) );
sEmit += glacierBody( n0, toEye, 2.4 * ( 1.0 - layer ) + 0.5 * washed, uAuroraLight ) * mix( 0.26, 0.86, layer ) * shelter * ( 1.0 - fresnel ) * ( 1.0 - crust );
sEmit += glacierBody( n0, toEye, 0.0, uAuroraLight ) * vec3( 0.95, 0.97, 1.0 ) * 0.62 * crust; // snow lets light in too, and is the palest of all
if ( pixel < 0.06 ) sEmit += glacierSparkle( vWorld, ray, clamp( chord, 0.3, 2.6 ), 0.9, vIce.x, uAuroraLight ) * ( 1.0 - fresnel ) * ( 1.0 - 0.9 * crust ) * ( 1.0 - smoothstep( 0.02, 0.06, pixel ) ); // far away it is a row of dashes
sEmit += light * ( 0.50 * inside.x * glacierDepth( 0.4 * tau ) + 0.35 * inside.y * mix( vec3( 0.62, 0.78, 0.86 ), GLACIER_THIN, 0.55 ) ) * ( 1.0 - 0.85 * crust );
// The roof of a cave is thin enough to let the blue core shine.
sEmit += cave * smoothstep( 0.0, 1.4, vWorld.y ) * GLACIER_THIN * light * 0.35;
// The waves cut a notch at the waterline. The ice over it is clean and lets out a turquoise light.
float notch = smoothstep( 0.03, 0.22, vWorld.y ) * ( 1.0 - smoothstep( 0.45, 1.25, vWorld.y + 0.3 * ( frost - 0.5 ) ) );
sEmit += notch * ( 1.0 - crust ) * vec3( 0.035, 0.520, 0.560 ) * light * 0.45;
// Clean ice has almost no colour at its surface: the blue comes out of the depth. Snow and hoar are white.
sAlbedo = mix( 0.13 * deep + vec3( 0.022, 0.028, 0.032 ) * frost, vec3( 0.70, 0.78, 0.86 ), crust );
sAlbedo = mix( sAlbedo, vec3( 0.045, 0.045, 0.048 ), ash * 0.75 * ( 1.0 - 0.6 * crust ) );
sRough = mix( mix( mix( 0.26, 0.44, frost ), 0.62, crust ), mix( 0.18, 0.26, frost ), washed );
sAo = t.ao * mix( 0.55, 1.0, smoothstep( -0.1, 1.2, vWorld.y ) ) * mix( 1.0, 0.45, cave );
// The swell keeps a dark, glossy band wet around the foot. Under it the shelf fades into the lagoon.
float tide = 0.12 + 0.021 * vIce.y;
float collar = 1.0 - smoothstep( tide * 0.45, tide, vWorld.y + 0.30 * tide * ( frost - 0.5 ) );
sAlbedo *= mix( 1.0, 0.30, collar );
sEmit *= mix( 1.0, 0.45, collar );
sRough = mix( sRough, ${GLACIER_ROUGH.toFixed(2)}, collar );
sAo *= mix( 1.0, 0.65, collar );
sGloss = mix( fresnel / ( 0.04 + 0.96 * graze ), 1.0, crust ); // the standard model assumes index 1.5
vec3 turnX = dFdx( sNormal );
vec3 turnY = dFdy( sNormal );
sRough = sqrt( sqrt( pow4( max( sRough, ${GLACIER_ROUGH.toFixed(2)} ) ) + min( 0.5 * ( dot( turnX, turnX ) + dot( turnY, turnY ) ), 0.02 ) ) );
sAlbedo = mix( sAlbedo, vec3( 0.13, 0.37, 0.41 ) * exp( min( vWorld.y, 0.0 ) * 0.9 ), smoothstep( 0.02, -0.10, vWorld.y ) );
`;

/** What the scanned dressing needs. `climate` is optional there too. */
interface Scans {
  readonly assets: AssetKit;
  readonly pbr: PbrTextureSet;
  readonly climate?: ClimateUniforms;
  readonly auroraLight?: { value: Color };
}

const airOf = (scans: Scans | null) => (scans?.climate ? { climate: scans.climate } : {});

function createBergs(ice: readonly LagoonBerg[], textures: ProceduralTextures, shared: Record<string, IUniform>, scans: Scans | null): Mesh[] {
  const parts = ice.map(bergGeometry);
  const tiles = mergedTiles(parts, scans);
  const material = natureMaterial({
    name: scans ? 'iceland-glacier-berg' : 'iceland-ice',
    ...airOf(scans),
    uniforms: iceUniforms(textures, shared),
    vertexHead: `attribute vec3 ice;\nvarying vec3 vIce;${scans ? '\nattribute vec2 form;\nvarying vec2 vForm;' : ''}`,
    displace: `vIce = ice;${scans ? '\nvForm = form;' : ''}`,
    // vForm: 1 on the ridge between two scallops, and the metres through the berg at that height.
    head: `varying vec3 vIce;\n${ICE_HEAD}${scans ? `varying vec2 vForm;\n${GLACIER_GLSL}` : ''}`,
    surface: scans ? GLACIER_BERG_SURFACE : BERG_SURFACE,
    finish: GLACIER_FINISH,
  });
  return iceMeshes(tiles, material, scans);
}

/** `balls` has one ball for each part, for culling. */
interface MergedTile {
  readonly geometry: BufferGeometry;
  readonly balls?: Balls;
}

/** Merges the parts of one kind and cuts them into tiles again, so that a camera skips the ice that it does not see. The plain set stays whole. */
function mergedTiles(parts: readonly BufferGeometry[], scans: Scans | null): MergedTile[] {
  const merged = mergeGeometries([...parts]);
  const tiles = scans ? tilesOfMerged(merged, parts.map((part) => trianglesOf(part) * 3)) : [{ geometry: merged }];
  parts.forEach((part) => part.dispose());
  return tiles;
}

const iceMeshes = (tiles: readonly MergedTile[], material: Material, scans: Scans | null): Mesh[] => tiles.map(({ geometry, balls }) => {
  const mesh = new Mesh(geometry, material);
  if (balls) cullByCopy(mesh, balls);
  mesh.castShadow = mesh.receiveShadow = scans !== null;
  return mesh;
});

const SKIRT_VERTEX = /* glsl */ `
attribute vec2 skirt; // metres out from the waterline, share of the shelf
varying vec3 vWorld;
varying vec2 vSkirt;
void main() {
  vWorld = position;
  vSkirt = skirt;
  gl_Position = projectionMatrix * viewMatrix * vec4( position, 1.0 );
}`;

const SKIRT_FRAGMENT = /* glsl */ `
varying vec3 vWorld;
varying vec2 vSkirt;
uniform vec3 uAuroraLight;
uniform float uClock;
void main() {
  float lap = 0.07 * sin( vWorld.x * 2.7 + vWorld.z * 1.1 + uClock * 0.9 ) * sin( vWorld.z * 3.1 - vWorld.x * 0.6 - uClock * 0.7 );
  float collar = 1.0 - smoothstep( 0.02, 0.50, vSkirt.x + lap );
  float shelf = pow( clamp( 1.0 - vSkirt.y - lap * 0.6, 0.0, 1.0 ), 1.5 ) * smoothstep( 1.0, 0.85, vSkirt.y );
  // The shelf is seen only where the surface lets the eye through.
  float through = 0.98 - 0.98 * pow( 1.0 - max( normalize( cameraPosition - vWorld ).y, 0.0 ), 5.0 );
  vec3 glow = vec3( 0.20, 0.62, 0.68 ) * ( vec3( 0.006, 0.008, 0.009 ) + uAuroraLight * 0.011 ) * shelf * through;
  gl_FragColor = vec4( glow * ( 1.0 - 0.8 * collar ), clamp( 0.70 * collar + 0.35 * shelf * through, 0.0, 0.85 ) );
}`;

/**
 * The lagoon is opaque over deep water, so the shelf that the bergs really have cannot shine through it.
 * This draws the shelf and the dark contact line on the surface, along each true waterline.
 */
function createSkirts(ice: readonly LagoonBerg[], shared: Record<string, IUniform>): Mesh {
  const position: number[] = [];
  const skirt: number[] = [];
  const index: number[] = [];
  const dir = new Vector3();
  const at = new Vector3();
  const rings = [-0.35, 0, 0.25, 0.6];
  for (const berg of ice) {
    const shape = bergShape(berg);
    const around = berg.form === 'floe' ? 28 : 72;
    const wide = 0.7 + 0.17 * berg.width;
    const steps = [...rings.map((r) => r * Math.min(1, berg.width / 5)), wide * 0.55, wide];
    const first = position.length / 3;
    for (let i = 0; i < around; i++) {
      const a = (i / around) * Math.PI * 2;
      shape(dir.set(Math.cos(a), 0, Math.sin(a)), at);
      const from = Math.hypot(at.x - berg.x, at.z - berg.z);
      for (const step of steps) {
        const k = Math.max(0.1, 1 + step / from);
        position.push(berg.x + (at.x - berg.x) * k, 0.012, berg.z + (at.z - berg.z) * k);
        skirt.push(step, clamp01(step / wide));
      }
    }
    const n = steps.length;
    for (let i = 0; i < around; i++) {
      for (let j = 0; j < n - 1; j++) {
        const a = first + i * n + j;
        const b = first + ((i + 1) % around) * n + j;
        index.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(Float32Array.from(position), 3));
  geometry.setAttribute('skirt', new BufferAttribute(Float32Array.from(skirt), 2));
  geometry.setIndex(index);
  const material = new ShaderMaterial({
    name: 'iceland-ice-shelf',
    uniforms: { uAuroraLight: shared.uAuroraLight!, uClock: shared.uClock! },
    vertexShader: SKIRT_VERTEX,
    fragmentShader: SKIRT_FRAGMENT,
    side: DoubleSide,
    transparent: true,
    premultipliedAlpha: true,
    depthWrite: false,
  });
  const mesh = new Mesh(geometry, material);
  mesh.layers.set(DETAIL_LAYER);
  mesh.renderOrder = 6; // after the lagoon
  return mesh;
}

interface Corner {
  readonly p: Vector3;
  /** The cut on the other side of the edge that starts here. */
  readonly edge: number;
}

/** The flat faces of a convex block, each as a ring of corners, anticlockwise from outside. */
function faces(cuts: readonly Cut[]): Corner[][] {
  return cuts.map(({ n, d }, i) => {
    const u = (Math.abs(n.y) > 0.9 ? new Vector3(1, 0, 0) : new Vector3(0, 1, 0)).cross(n).normalize();
    const v = n.clone().cross(u);
    let ring: Corner[] = ([[-9, -9], [9, -9], [9, 9], [-9, 9]] as const).map(([a, b]) => ({
      p: n.clone().multiplyScalar(d).addScaledVector(u, a).addScaledVector(v, b),
      edge: -1,
    }));
    cuts.forEach((other, j) => {
      if (j === i || ring.length === 0) return;
      const kept: Corner[] = [];
      ring.forEach((corner, k) => {
        const following = ring[(k + 1) % ring.length]!;
        const a = other.n.dot(corner.p) - other.d;
        const b = other.n.dot(following.p) - other.d;
        if (a <= 0) kept.push(corner);
        if (a <= 0 !== b <= 0) kept.push({ p: corner.p.clone().lerp(following.p, a / (a - b)), edge: a <= 0 ? j : corner.edge });
      });
      ring = kept;
    });
    return ring;
  });
}

/** Adds a narrow cut along each edge, uneven as real wear is. */
function bevelled(cuts: readonly Cut[], wear: number, next: () => number): Cut[] {
  const narrow: Cut[] = [];
  faces(cuts).forEach((ring, i) =>
    ring.forEach(({ p, edge }, k) => {
      if (edge <= i || cuts[i]!.n.dot(cuts[edge]!.n) > 0.97 || p.distanceTo(ring[(k + 1) % ring.length]!.p) < 0.05) return;
      const n = cuts[i]!.n.clone().add(cuts[edge]!.n).normalize();
      narrow.push({ n, d: n.dot(p) - wear * (0.4 + 1.2 * next()) });
    }),
  );
  return [...cuts, ...narrow];
}

/**
 * A sharp-cut lump with true flat faces. `hollow` gives the depth of the melt dimples at a point.
 * The attribute `edge` runs from 0 in the middle of a face to 1 on its border, and is 1 on every bevel.
 */
function faceted(cuts: readonly Cut[], wear: number, steps: number, next: () => number, hollow: (p: Vector3) => number): BufferGeometry {
  const position: number[] = [];
  const normal: number[] = [];
  const edge: number[] = [];
  const all = bevelled(cuts, wear, next);
  const p = new Vector3();
  const probe = new Vector3();
  const slope = new Vector3();
  const e = 0.015;
  faces(all).forEach((ring, i) => {
    if (ring.length < 3) return;
    const { n } = all[i]!;
    const middle = ring.reduce((sum, corner) => sum.add(corner.p), new Vector3()).divideScalar(ring.length);
    const point = (a: Vector3, b: Vector3, s: number, t: number) => {
      p.copy(middle).multiplyScalar(1 - s - t).addScaledVector(a, s).addScaledVector(b, t);
      const deep = hollow(p);
      slope.set(
        hollow(probe.set(p.x + e, p.y, p.z)) - deep,
        hollow(probe.set(p.x, p.y + e, p.z)) - deep,
        hollow(probe.set(p.x, p.y, p.z + e)) - deep,
      ).divideScalar(e);
      slope.addScaledVector(n, -slope.dot(n)).add(n).normalize();
      p.multiplyScalar(1 - deep / Math.max(0.2, p.length()));
      position.push(p.x, p.y, p.z);
      normal.push(slope.x, slope.y, slope.z);
      edge.push(i < cuts.length ? s + t : 1);
    };
    ring.forEach(({ p: a }, k) => {
      const b = ring[(k + 1) % ring.length]!.p;
      const lattice = (row: number, column: number) => point(a, b, (row - column) / steps, column / steps);
      for (let row = 0; row < steps; row++) {
        for (let column = 0; column <= row; column++) {
          lattice(row, column);
          lattice(row + 1, column);
          lattice(row + 1, column + 1);
          if (column < row) {
            lattice(row, column);
            lattice(row + 1, column + 1);
            lattice(row, column + 1);
          }
        }
      }
    });
  });
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(Float32Array.from(position), 3));
  geometry.setAttribute('normal', new BufferAttribute(Float32Array.from(normal), 3));
  geometry.setAttribute('edge', new BufferAttribute(Float32Array.from(edge), 1));
  return geometry;
}

interface Crystal {
  readonly x: number;
  readonly z: number;
  readonly ground: number;
  readonly size: number;
  readonly turn: number;
  readonly seed: number;
}

/** Lines where the last waves dropped small ice: [from x, to x, metres inland, pieces]. */
const SWASH: readonly (readonly [number, number, number, number])[] = [
  [-8.5, -0.5, 2.3, 15],
  [5.5, 15, 2.7, 19],
  [16, 24.5, 1.7, 13],
  [-20, -10.5, 2.9, 13],
  [-37, -26, 1.9, 11],
  [27, 38, 2.5, 13],
];

/** The placed chunks of the layout, plus loose shards beside them and along the swash lines. All shards are small enough to step over. */
function placeStrand(layout: Layout, terrain: IcelandTerrain, share: number): Crystal[] {
  const next = random(6151);
  const strand: Crystal[] = layout.chunks.map(({ x, z, y, size, turn, seed }) => ({ x, z, ground: y, size, turn, seed }));
  const drop = (x: number, z: number, size: number) => {
    const turn = next() * Math.PI * 2;
    const seed = 900 + strand.length * 11;
    const ground = terrain.getHeight(x, z);
    if (ground < -0.1 || strand.some((c) => Math.hypot(c.x - x, c.z - z) < (c.size + size) * 0.5)) return;
    strand.push({ x, z, ground, size, turn, seed });
  };
  const few = 0.4 + 0.6 * share;
  for (const chunk of layout.chunks) {
    const pieces = Math.round((chunk.size > 0.4 ? 3 + next() * 4 : 1 + next() * 2) * few);
    for (let i = 0; i < pieces; i++) {
      const a = next() * Math.PI * 2;
      const away = chunk.size * 0.55 + 0.12 + next() ** 2 * 1.1;
      // Waves sort the pieces along the shore more than across it.
      drop(chunk.x + Math.cos(a) * away * 1.5, chunk.z + Math.sin(a) * away * 0.75, 0.14 + 0.19 * next() ** 1.8);
    }
  }
  for (const [from, to, inland, pieces] of SWASH) {
    const bow = 0.5 + next() * 0.7;
    for (let i = 0; i < pieces * few; i++) {
      // Two draws pull the pieces into loose groups.
      const t = clamp01((Math.floor(next() * 4) + 0.5) / 4 + (next() + next() - 1) * 0.2);
      const x = from + (to - from) * t;
      const z = onShore(x, inland + bow * (4 * t * (1 - t) - 0.5) + (next() - 0.5) * 0.4);
      drop(x, z, 0.14 + 0.18 * next() ** 2.2);
    }
  }
  // The meltwater carried a few shards inland and left them on its banks.
  for (const [x, z, size] of BANK_ICE) drop(x, z, size);
  return strand;
}

/** Shards on the banks of the meltwater, south of the start: x, z, size. */
const BANK_ICE: readonly (readonly [number, number, number])[] = [
  [8.7, 49.2, 0.3], [8.3, 49.5, 0.16], [9, 49.7, 0.2], [11.4, 50.6, 0.33], [11.9, 50.9, 0.18], [11.3, 51.2, 0.15], [8, 52.6, 0.24], [7.6, 52.9, 0.15],
  [12.3, 54.2, 0.28], [12.7, 54.6, 0.17], [7.1, 56.4, 0.32], [6.7, 56.7, 0.18], [7.3, 56.9, 0.15], [13.9, 59.4, 0.26], [14.3, 59.1, 0.16], [6.6, 60.8, 0.24],
];

interface Drift {
  readonly stones: readonly Stone[];
  /** Each tuft is a place, its height in metres and its turn. */
  readonly tufts: readonly { readonly x: number; readonly z: number; readonly tall: number; readonly turn: number }[];
}

/** Cobbles and wind-swept lyme grass of the storm pockets, around the rocks that `SouthwestLandmark` beds there. No cobble is higher than a step. */
function placeDrift({ spar }: Layout, terrain: IcelandTerrain): Drift {
  const stones: Stone[] = [];
  const tufts: Drift['tufts'][number][] = [];
  const outflow: Outflow = { edge: 0, bed: 0, carve: 0 };
  STORM_POCKETS.forEach(({ x: cx, z: cz, wide, cobbles, tufts: many }, i) => {
    const next = random(8803 + i * 31);
    const spotAt = (spread: number, power: number) => {
      const [a, away] = [next() * Math.PI * 2, wide * spread * next() ** power];
      return { x: cx + Math.cos(a) * away, z: cz + Math.sin(a) * away * 0.6 };
    };
    const dry = (x: number, z: number, room: number) => outflowForm(x, z, shoreDistance(x, z), outflow).edge < -room;
    for (let tries = 0, laid = 0; laid < cobbles && tries < cobbles * 6; tries++) {
      const { x, z } = spotAt(1.9, 0.75);
      const size = 0.03 + 0.085 * next() ** 2.2;
      if (!dry(x, z, 0.25) || fromSpar(spar, { x, z }) < spar.girth + size || stones.some((o) => Math.hypot(o.x - x, o.z - z) < 0.85 * (o.size + size))) continue;
      stones.push({ x, z, y: terrain.getHeight(x, z), size, turn: next() * Math.PI * 2, squash: 0.45 + 0.25 * next(), kind: Math.floor(next() * 3), sunk: 0.42 + 0.14 * next(), rank: next() });
      laid++;
    }
    for (let tries = 0, laid = 0; laid < many && tries < many * 8; tries++) {
      // The lee of the rocks holds the sand and the roots. The tufts of one pocket stand close together.
      const { x, z } = spotAt(0.8, 0.6);
      if (!dry(x, z, 0.5) || tufts.some((o) => Math.hypot(o.x - x, o.z - z) < 0.16)) continue;
      tufts.push({ x: x + 0.25 * wide, z: z - 0.2 * wide, tall: GRASS_TALL[0] + (GRASS_TALL[1] - GRASS_TALL[0]) * 0.55 * next(), turn: next() * Math.PI * 2 });
      laid++;
    }
  });
  return { stones, tufts };
}

/** The worn body of each piece. It lies in the sand as deep as it melted in, also at the lowest edge of a sloping bed. */
function meltForms(strand: readonly Crystal[], terrain: IcelandTerrain): MeltForm[] {
  return strand.map(({ x, z, ground, size, turn, seed }) => {
    const next = random(seed);
    const large = size > 0.4;
    const plate = !large && next() < 0.35;
    const long = size * between(next, 0.48, 0.6);
    const wide = long * between(next, 0.62, 0.9);
    let bed = ground;
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      bed = Math.min(bed, terrain.getHeight(x + Math.cos(a) * long, z + Math.sin(a) * long));
    }
    return { seed, long, wide, turn, high: size * (plate ? 0.24 : between(next, 0.42, 0.68)), deep: ground - bed + 0.03 + 0.17 * size, cups: large ? 3.2 : 2.1 };
  });
}

function createCrystals(strand: readonly Crystal[], terrain: IcelandTerrain, textures: ProceduralTextures, shared: Record<string, IUniform>, scans: Scans | null): { meshes: Mesh[]; bodies: DataTexture } {
  const forms = meltForms(strand, terrain);
  const faces: Float32Array[] = [];
  const parts = strand.map(({ x, z, ground, size }, row) => {
    const { geometry, hollow, faces: broken } = meltedIce(forms[row]!, size > 0.4 ? 16 : size > 0.22 ? 8 : 6);
    faces.push(broken);
    const centre = new Float32Array(hollow.length * 3);
    const crystal = new Float32Array(hollow.length * 4);
    hollow.forEach((cup, i) => {
      centre.set([x, ground, z], i * 3);
      crystal.set([row, size, cup, ground], i * 4);
    });
    geometry.translate(x, ground, z);
    geometry.setAttribute('centre', new BufferAttribute(centre, 3));
    geometry.setAttribute('crystal', new BufferAttribute(crystal, 4));
    return geometry;
  });
  const tiles = mergedTiles(parts, scans);
  const bodies = meltBodies(forms, faces, 'iceland-ice-bodies');

  const seen = scans ? 'vIce' : 'vCrystal';
  const material = natureMaterial({
    name: scans ? 'iceland-glacier-ice' : 'iceland-crystal',
    ...airOf(scans),
    uniforms: { ...iceUniforms(textures, shared), tBodies: { value: bodies } },
    vertexHead: `attribute vec3 centre;\nattribute vec4 crystal;\nvarying vec3 vLocal;\nvarying vec4 ${seen};`,
    displace: `vLocal = position - centre;\n${seen} = crystal;`,
    head: scans ? `uniform vec3 uAuroraLight;\n${GLACIER_BLOCK_GLSL}` : CRYSTAL_HEAD,
    surface: scans ? GLACIER_BLOCK_SURFACE : CRYSTAL_SURFACE,
    finish: GLACIER_FINISH,
  });
  return { meshes: iceMeshes(tiles, material, scans), bodies };
}

const CRYSTAL_HEAD = /* glsl */ `
varying vec3 vLocal; // metres from the middle of the crystal
varying vec4 vCrystal; // row in tBodies, size, depth in a melt cup, height of the sand
${ICE_HEAD}
${MELT_EXIT_GLSL}
vec2 facePlane( vec3 p, vec3 n ) { return abs( n.y ) > 0.6 ? p.xz : abs( n.x ) > abs( n.z ) ? p.zy : p.xy; }
`;

const CRYSTAL_SCALE = (2.6 / TILE.ice).toFixed(4);
const CRYSTAL_SURFACE = /* glsl */ `
vec3 dx = dFdx( vWorld );
vec3 dy = dFdy( vWorld );
vec3 n0 = normalize( vFacing );
int row = int( vCrystal.x + 0.5 );
float size = vCrystal.y;
float above = vWorld.y - vCrystal.w;
Triplanar t = triplanar( tIceA, tIceD, vWorld, dx, dy, n0, ${CRYSTAL_SCALE}, 0.20 );
float frost = t.albedo.r;
sNormal = t.normal;
float graze = pow( 1.0 - clamp( dot( sNormal, toEye ), 0.0, 1.0 ), 5.0 );
float fresnel = 0.018 + 0.982 * graze; // index 1.31

// Bend the view into the ice, follow it to the far face, and see where it comes out.
vec3 ray = refract( -toEye, sNormal, 1.0 / 1.31 );
Exit e = leave( vLocal + ray * 0.001, ray, row );
float firstLeg = e.far;
float path = firstLeg;
vec2 gx = facePlane( dx, n0 ) * ${CRYSTAL_SCALE};
vec2 gy = facePlane( dy, n0 ) * ${CRYSTAL_SCALE};
vec2 dimple = textureGrad( tIceD, facePlane( e.at + vWorld - vLocal, e.n ) * ${CRYSTAL_SCALE}, gx, gy ).xy * 2.0 - 1.0;
vec3 away = refract( ray, -normalize( e.n + 0.18 * vec3( dimple.x, 0.0, dimple.y ) ), 1.31 );
if ( dot( away, away ) < 0.1 ) {
  // Total reflection: the inner face acts as a mirror, and the light tries the next face.
  vec3 turned = reflect( ray, e.n );
  e = leave( e.at + turned * 0.001, turned, row );
  path += e.far;
  away = refract( turned, -e.n, 1.31 );
  if ( dot( away, away ) < 0.1 ) away = reflect( turned, e.n );
}
const vec3 CORE = vec3( 0.0033, 0.0130, 0.0212 ); // #0B1E28, black sand seen through ice
vec3 sky = skyToward( normalize( vec3( away.x, abs( away.y ) + 0.02, away.z ) ), 0.05 );
float glare = 0.02 + 0.98 * pow( 1.0 - abs( away.y ), 5.0 ); // wet sand returns the sky at low angles
vec3 behind = mix( CORE * 0.09 + sky * glare * 0.5, sky * smoothstep( -0.02, 0.28, away.y ) + CORE * 0.12, smoothstep( -0.05, 0.05, away.y ) );
float leavesAt = e.at.y + vWorld.y - vLocal.y - vCrystal.w;
behind = mix( CORE * 0.07, behind, smoothstep( 0.0, 0.03 + 0.10 * size, leavesAt ) );
vec3 kept = exp( -path * vec3( 1.50, 0.42, 0.24 ) );

// Healed fractures hang inside at two depths. They move against the surface when the eye moves.
vec2 near = facePlane( vWorld + ray * firstLeg * 0.25, n0 ) * ${CRYSTAL_SCALE};
vec2 deep = facePlane( vWorld + ray * firstLeg * 0.62, n0 ) * ${(1.7 / TILE.ice).toFixed(4)} + 0.37;
float veinNear = textureGrad( tIceA, near, gx, gy ).g;
float veinDeep = textureGrad( tIceA, deep, gx, gy ).g;
float vein = 0.55 * smoothstep( 0.45, 0.95, veinNear ) + 0.75 * smoothstep( 0.50, 0.95, veinDeep );
vein *= 0.30 + 0.70 * fract( vCrystal.x * 0.618 );
float frosted = 0.42 * smoothstep( 0.55, 0.95, frost ) * smoothstep( 0.15, 0.85, n0.y );

sEmit = behind * kept * ( 1.0 - fresnel ) * ( 1.0 - 0.7 * frosted ) * ( 1.0 - 0.4 * min( vein, 1.0 ) );
sEmit += vein * vec3( 0.133, 0.539, 0.694 ) * ( vec3( 0.010, 0.013, 0.016 ) + uAuroraLight * 0.022 ) * sqrt( kept );
sAlbedo = CORE + vec3( 0.36, 0.46, 0.52 ) * frosted * 0.38;
float distant = length( cameraPosition - vWorld );
sRough = mix( ${GLACIER_ROUGH.toFixed(2)}, 0.24, smoothstep( 0.15, 0.80, frost ) * ( 1.0 - 0.5 * vCrystal.z ) ) + 0.22 * frosted + 0.14 * smoothstep( 6.0, 45.0, distant );
sGloss = fresnel / ( 0.04 + 0.96 * graze ); // the standard model assumes index 1.5
// The foot sits in a wet hollow, out of the light.
float foot = smoothstep( -0.01, 0.03 + 0.12 * size, above );
sAo = mix( 0.12, 1.0, foot );
sEmit *= mix( 0.18, 1.0, foot );
`;

/** Wet, shaded sand around the foot of each crystal. The baked contact map is too coarse for shards. */
function createHalos(strand: readonly Crystal[], terrain: IcelandTerrain, soaked: boolean): Mesh {
  const position: number[] = [];
  const color: number[] = [];
  const index: number[] = [];
  // Clear ice drips. Its collar of melt water reaches farther over the sand.
  const rings = soaked ? [[0.55, 0.86], [0.8, 0.62], [1.1, 0.34], [1.55, 0.16], [2.1, 0]] as const : [[0.55, 0.8], [0.8, 0.5], [1.1, 0.16], [1.5, 0]] as const;
  const around = 14;
  for (const { x, z, size, turn } of strand) {
    const first = position.length / 3;
    const reachOut = size * 0.5 + 0.015;
    const put = (px: number, pz: number, alpha: number) => {
      position.push(px, terrain.getHeight(px, pz) + 0.006, pz);
      color.push(0.0006, 0.0011, 0.0015, alpha);
    };
    put(x, z, 0.85);
    for (const [r, alpha] of rings) {
      for (let i = 0; i < around; i++) {
        const a = (i / around) * Math.PI * 2;
        const wide = reachOut * r * (1 + 0.22 * noise2(Math.cos(a) * 1.4 + x * 3, Math.sin(a) * 1.4 + turn));
        put(x + Math.cos(a) * wide * 1.08, z + Math.sin(a) * wide, alpha);
      }
    }
    for (let i = 0; i < around; i++) {
      const b = (i + 1) % around;
      index.push(first, first + 1 + b, first + 1 + i);
      for (let r = 0; r < rings.length - 1; r++) {
        const at = first + 1 + r * around;
        index.push(at + i, at + b, at + around + i, at + around + i, at + b, at + around + b);
      }
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(Float32Array.from(position), 3));
  geometry.setAttribute('color', new BufferAttribute(Float32Array.from(color), 4));
  geometry.setIndex(index);
  const material = new MeshBasicMaterial({
    name: 'iceland-ice-halo',
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    fog: false,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -4,
  });
  const mesh = new Mesh(geometry, material);
  mesh.layers.set(DETAIL_LAYER);
  mesh.renderOrder = 1; // before the lagoon
  return mesh;
}

const COLUMN_DEPTH = 6; // metres. Heights below are divided by it, because each column is stretched.
const COLUMN_RADIUS = 0.345;

/** Prism, unit radius, from y = -1 to 0, with a chipped, rounded and slightly dished cap. */
function columnGeometry(seed: number): BufferGeometry {
  const next = random(seed);
  const sides = 5 + (seed % 3 === 0 ? 0 : 1);
  // Built at 100 times real size: toCreasedNormals joins points on a grid of 0.01.
  const R = COLUMN_RADIUS * 100;
  // Two points for each side: a corner, more or less knocked off, and the middle of the side.
  const outline = Array.from({ length: sides * 2 }, (_, i) => {
    const corner = i % 2 === 0;
    const a = ((i / 2 + (corner ? (next() - 0.5) * 0.22 : 0)) / sides) * Math.PI * 2;
    const r = corner ? 0.95 + next() * 0.08 : Math.cos(Math.PI / sides) * (0.985 + next() * 0.025);
    const chip = corner ? 0.6 + 2.2 * next() ** 2 : 0.5 + 0.9 * next();
    const drop = -next() * 1.6;
    return { x: Math.cos(a) * r, z: Math.sin(a) * r, chip, drop };
  });
  const rings = [
    (p: (typeof outline)[number]) => [p.x * R, -COLUMN_DEPTH * 100, p.z * R, 1],
    (p: (typeof outline)[number]) => [p.x * R, p.drop - 3.4 * p.chip, p.z * R, 1],
    (p: (typeof outline)[number]) => [p.x * R * (1 - 0.030 * p.chip), p.drop - 1.2 * p.chip, p.z * R * (1 - 0.030 * p.chip), 0.95],
    (p: (typeof outline)[number]) => [p.x * R * (1 - 0.10 * p.chip), p.drop * 0.6, p.z * R * (1 - 0.10 * p.chip), 0.84],
  ];
  const position: number[] = [];
  const triangle = (...points: number[][]) => points.forEach((p) => position.push(p[0]!, p[1]!, p[2]!));
  const rim: number[] = [];
  const mark = (...points: number[][]) => points.forEach((p) => rim.push(p[3]!));
  outline.forEach((a, i) => {
    const b = outline[(i + 1) % outline.length]!;
    for (let r = 0; r < rings.length - 1; r++) {
      const [a0, a1, b0, b1] = [rings[r]!(a), rings[r + 1]!(a), rings[r]!(b), rings[r + 1]!(b)];
      triangle(a0, a1, b0, b0, a1, b1);
      mark(a0, a1, b0, b0, a1, b1);
    }
    const [a3, b3, centre] = [rings[3]!(a), rings[3]!(b), [0, -0.9, 0, 0]];
    triangle(a3, centre, b3);
    mark(a3, centre, b3);
  });
  const flat = new BufferGeometry();
  flat.setAttribute('position', new BufferAttribute(Float32Array.from(position), 3));
  // The worn top is one soft surface. The sides and the broken lip stay crisp.
  const geometry = toCreasedNormals(flat, 0.62);
  geometry.setAttribute('rim', new BufferAttribute(Float32Array.from(rim), 1));
  geometry.scale(1 / R, 0.01 / COLUMN_DEPTH, 1 / R);
  return geometry;
}

const STONE_HEAD = /* glsl */ `
varying float vTone;
uniform sampler2D tRockA;
uniform sampler2D tRockD;
${TRIPLANAR_GLSL}
`;

const COLUMN_SURFACE = /* glsl */ `
vec3 dx = dFdx( vWorld );
vec3 dy = dFdy( vWorld );
vec3 n0 = normalize( vFacing );
float distant = smoothstep( 30.0, 130.0, length( cameraPosition - vWorld ) );
float cap = smoothstep( 0.55, 0.92, n0.y );
vec3 q = vWorld + vec3( 0.0, vTone * 7.0, 0.0 );
Triplanar t = triplanar( tRockA, tRockD, q, dx, dy, n0, ${(0.8 / TILE.rock).toFixed(4)}, mix( 0.38, 0.20, cap ) );
// Cooling joints: thin horizontal cracks at uneven heights on every column. Far away they are too thin to see.
float ringAt = vWorld.y * 1.15 + vTone * 13.0;
float crackAt = abs( fract( ringAt + 0.3 * sin( ringAt * 1.7 ) ) - 0.5 );
float joint = ( 1.0 - smoothstep( 0.012, 0.035, crackAt ) ) * ( 1.0 - cap ) * ( 1.0 - distant );
float level = vWorld.y - vFoot;
float wet = 1.0 - smoothstep( 0.25, 1.05, vWorld.y + 0.35 * ( t.albedo.a - 0.5 ) );

// World-space noise from metres to grains. It runs across the columns and never follows their outline.
vec2 g = vWorld.xz;
const ivec2 WRAP = ivec2( 4096 );
float broad = tileNoise( g * 0.55 + 90.0, WRAP, 341 );
float patches = 0.62 * tileNoise( g * 1.15 + 80.0, WRAP, 331 ) + 0.38 * tileNoise( g * 3.1 + 80.0, WRAP, 332 );
float grit = tileNoise( g * 11.0 + 80.0, WRAP, 343 );
float grain = tileNoise( g * 47.0 + 80.0, WRAP, 345 );

// Charcoal to gabbro grey, #16191E to #292E36.
float tone = clamp( 0.10 + 0.45 * vTone + 0.30 * ( 0.5 + 0.5 * broad ) + 0.14 * grit + 0.10 * grain * ( 1.0 - distant ), 0.0, 1.0 );
sAlbedo = mix( vec3( 0.0080, 0.0097, 0.0130 ), vec3( 0.0222, 0.0273, 0.0369 ), tone );
float mapped = clamp( dot( t.albedo.rgb, vec3( 0.3333 ) ) / 0.023, 0.35, 2.0 );
sAlbedo *= mix( 1.0, mapped, mix( 0.85, 0.50, cap ) );
sAlbedo = mix( sAlbedo, vec3( 0.031, 0.024, 0.019 ), 0.35 * smoothstep( 0.10, 0.60, patches - 0.4 * broad ) );
sAlbedo *= 1.0 - 0.6 * joint;
// Broken lips show fresher, paler stone.
sAlbedo *= 1.0 + 0.55 * smoothstep( 0.80, 0.95, vRim ) * smoothstep( 0.25, 0.60, n0.y ) * smoothstep( -0.25, 0.45, grit ) * ( 1.0 - distant );
sAlbedo *= mix( 1.0, 0.48, wet );

// The south-west wind sweeps the tops. Fine snow stays along the lee lip, in pits and in the gaps between columns.
float lee = dot( vOff, vec2( 0.80, -0.60 ) ) / ${COLUMN_RADIUS};
float settle = 0.52 * patches + ( 0.24 * lee * smoothstep( 0.25, 0.95, vRim ) + 0.12 * smoothstep( 0.80, 0.97, vRim ) ) * clamp( 0.75 + 1.3 * patches - 0.6 * broad, 0.0, 1.5 );
settle += 0.34 * ( 0.5 - t.albedo.a ) + 0.13 * grit + 0.10 * grain * ( 1.0 - distant ) - 0.06;
float dust = smoothstep( -0.02, 0.62, settle ) * smoothstep( 0.35, 0.90, n0.y ) * smoothstep( 1.4, 2.8, vWorld.y + 0.4 * broad );
dust *= 0.74 * mix( 1.0, 0.7, distant );
sAlbedo = mix( sAlbedo, vec3( 0.40, 0.46, 0.53 ), dust );
sNormal = normalize( t.normal + 0.07 * cap * ( 1.0 - distant ) * vec3( grit + 0.6 * grain, 0.0, 0.7 * grain - grit * broad ) );
sRough = mix( mix( clamp( t.rough, 0.68, 0.88 ), 0.28, wet ), 0.74, dust );
// Sides are shaded by their neighbours, more so toward the foot. Far stacks blend into one dark rock.
sAo = mix( t.ao, 1.0, 0.5 ) * mix( smoothstep( -0.15, 0.7, level ) * 0.62 + 0.34, 1.0, cap ) * ( 1.0 - 0.6 * joint );
sAo = mix( sAo, 0.72, 0.65 * distant );
`;

/** Relief finer than a pixel spreads a highlight (Kaplanyan and Hill), so round wet stones do not sparkle. */
const SPREAD_GLOSS = /* glsl */ `
vec3 turnX = dFdx( sNormal );
vec3 turnY = dFdy( sNormal );
float spreadOut = min( 0.5 * ( dot( turnX, turnX ) + dot( turnY, turnY ) ), 0.18 );
sRough = sqrt( sqrt( min( sRough * sRough * sRough * sRough + spreadOut, 1.0 ) ) );
`;

/**
 * The two night lights stand for a wide, soft sky, not for lamps. A film of water throws back half as much as rock,
 * and no highlight grows without end.
 */
const SOFT_GLINT = /* glsl */ `
vec3 glint = reflectedLight.directSpecular * mix( 1.0, 0.5, wet );
outgoingLight += glint / ( 1.0 + 1.6 * glint ) - reflectedLight.directSpecular;
`;

const COBBLE_SURFACE = /* glsl */ `
vec3 dx = dFdx( vWorld );
vec3 dy = dFdy( vWorld );
vec3 n0 = normalize( vFacing );
Triplanar t = triplanar( tRockA, tRockD, vWorld + vTone * 11.0, dx, dy, n0, ${(3.4 / TILE.rock).toFixed(4)}, 0.26 );
float wet = 1.0 - smoothstep( 0.20, 0.75, vWorld.y );
sAlbedo = t.albedo.rgb * mix( 0.8, 1.9, vTone * vTone );
sAlbedo = mix( sAlbedo, vec3( 0.05, 0.048, 0.046 ), 0.4 * step( 0.93, vTone ) );
sAlbedo *= mix( 1.0, 0.5, wet );
sNormal = t.normal;
sRough = mix( 0.78, 0.40, wet );
sAo = mix( 0.25, 1.0, smoothstep( -0.75, 0.35, n0.y ) ) * mix( t.ao, 1.0, 0.5 );
${SPREAD_GLOSS}`;

/**
 * Rounded shingle of the strandline and the berms. The colours run from #2A2D32 to #3E4249. Stones near the
 * water are wet all over. Higher up, only some hold a damp film, so wet and dry stones lie side by side.
 */
const SHINGLE_SURFACE = /* glsl */ `
vec3 dx = dFdx( vWorld );
vec3 dy = dFdy( vWorld );
vec3 n0 = normalize( vFacing );
Triplanar t = triplanar( tRockA, tRockD, vWorld + vTone * 11.0, dx, dy, n0, ${(3.4 / TILE.rock).toFixed(4)}, 0.20 );
const ivec2 WRAP = ivec2( 4096 );
float grain = tileNoise( vWorld.xz * 23.0 + 80.0, WRAP, 351 );
float damp = tileNoise( vWorld.xz * 0.9 + 80.0, WRAP, 352 ) + 0.7 * ( vTone - 0.5 );
float shore = 1.0 - smoothstep( 0.20, 0.75, vWorld.y + 0.15 * damp );
float film = 0.65 * smoothstep( 0.05, 0.45, damp ) * ( 1.0 - smoothstep( 1.8, 3.4, vWorld.y ) );
float wet = max( shore, film );
float mapped = clamp( dot( t.albedo.rgb, vec3( 0.3333 ) ) / 0.023, 0.5, 1.6 );
sAlbedo = mix( vec3( 0.0232, 0.0262, 0.0319 ), vec3( 0.0482, 0.0545, 0.0666 ), clamp( 0.08 + 0.80 * vTone + 0.16 * grain, 0.0, 1.0 ) );
sAlbedo *= mix( 1.0, mapped, 0.40 );
sAlbedo *= mix( 1.0, 0.52, wet );
// Water fills the pores, so a wet stone is smoother and has a soft glint on its round top.
sNormal = normalize( mix( t.normal, n0, 0.55 * wet ) );
sRough = mix( clamp( 0.66 + 0.10 * grain + 0.10 * ( 0.5 - vTone ), 0.55, 0.76 ), clamp( 0.34 + 0.06 * grain, 0.28, 0.40 ), wet );
sAo = mix( 0.25, 1.0, smoothstep( -0.75, 0.35, n0.y ) ) * mix( t.ao, 1.0, 0.5 );
${SPREAD_GLOSS}`;

/** Tiled PBR rock on three world planes, for stones without UVs. `tint` is the colour over the mean colour of the map. */
const PBR_STONE_HEAD = /* glsl */ `
varying float vTone;
uniform sampler2D tStoneA; // alpha is height
uniform sampler2D tStoneN;
uniform sampler2D tStoneO; // occlusion, roughness, height
struct Stone { vec3 tint; float height; vec3 normal; float rough; float ao; };
void stonePlane( inout Stone s, inout vec3 tilt, vec2 at, vec2 gx, vec2 gy, float w, vec3 u, vec3 v ) {
  vec4 a = textureGrad( tStoneA, at, gx, gy );
  vec2 slope = textureGrad( tStoneN, at, gx, gy ).xy * 2.0 - 1.0;
  vec2 o = textureGrad( tStoneO, at, gx, gy ).rg;
  s.tint += w * a.rgb;
  s.height += w * a.a;
  s.ao += w * o.r;
  s.rough += w * o.g;
  tilt += w * ( u * slope.x + v * slope.y );
}
Stone stoneMap( vec3 p, vec3 dx, vec3 dy, vec3 n, float scale, float bump ) {
  vec3 w = pow( abs( n ), vec3( 5.0 ) );
  w /= w.x + w.y + w.z;
  p *= scale; dx *= scale; dy *= scale;
  Stone s = Stone( vec3( 0.0 ), 0.0, n, 0.0, 0.0 );
  vec3 tilt = vec3( 0.0 );
  if ( w.x > 0.02 ) stonePlane( s, tilt, p.zy, dx.zy, dy.zy, w.x, vec3( 0.0, 0.0, 1.0 ), vec3( 0.0, 1.0, 0.0 ) );
  if ( w.y > 0.02 ) stonePlane( s, tilt, p.xz, dx.xz, dy.xz, w.y, vec3( 1.0, 0.0, 0.0 ), vec3( 0.0, 0.0, 1.0 ) );
  if ( w.z > 0.02 ) stonePlane( s, tilt, p.xy, dx.xy, dy.xy, w.z, vec3( 1.0, 0.0, 0.0 ), vec3( 0.0, 1.0, 0.0 ) );
  s.tint = clamp( s.tint / max( textureLod( tStoneA, vec2( 0.5 ), 12.0 ).rgb, vec3( 0.002 ) ), 0.25, 2.4 );
  s.normal = normalize( n + tilt * bump );
  return s;
}
`;

const stoneUniforms = (shared: Record<string, IUniform>, { maps }: PbrPropTextures): Record<string, IUniform> => ({
  ...shared,
  tStoneA: { value: maps.map },
  tStoneN: { value: maps.normalMap },
  tStoneO: { value: maps.roughnessMap },
});

/** Dark volcanic pebbles and cobbles. Wet and dry stones lie side by side, and all of them are wet at the waterline. */
const pebbleSurface = (tileMetres: number) => /* glsl */ `
vec3 dx = dFdx( vWorld );
vec3 dy = dFdy( vWorld );
vec3 n0 = normalize( vFacing );
// Each stone shows its own piece of the map, at about twice its real size, so that grains and no pebbles show.
Stone s = stoneMap( vWorld + vTone * 11.0, dx, dy, n0, ${(2.1 / tileMetres).toFixed(4)}, 0.45 );
const ivec2 WRAP = ivec2( 4096 );
float grain = tileNoise( vWorld.xz * 23.0 + 80.0, WRAP, 351 );
float damp = tileNoise( vWorld.xz * 0.9 + 80.0, WRAP, 352 ) + 0.7 * ( vTone - 0.5 );
float shore = 1.0 - smoothstep( 0.20, 0.75, vWorld.y + 0.15 * damp );
float film = 0.75 * smoothstep( 0.02, 0.42, damp ) * ( 1.0 - smoothstep( 1.8, 3.4, vWorld.y ) );
float wet = max( shore, film );
// Basalt, a little rhyolite and rust: #23262B to #4A4B4C.
sAlbedo = mix( vec3( 0.0168, 0.0194, 0.0242 ), vec3( 0.0560, 0.0590, 0.0640 ), clamp( 0.06 + 0.72 * vTone * vTone + 0.14 * grain, 0.0, 1.0 ) );
sAlbedo = mix( sAlbedo, vec3( 0.058, 0.041, 0.032 ), 0.45 * step( 0.90, fract( vTone * 7.31 ) ) );
sAlbedo *= mix( vec3( 1.0 ), s.tint, 0.80 );
sAlbedo *= mix( 1.0, 0.50, wet );
sNormal = normalize( mix( s.normal, n0, 0.55 * wet ) );
sRough = mix( clamp( 0.35 + 0.5 * s.rough + 0.06 * grain, 0.58, 0.84 ), clamp( 0.33 + 0.06 * grain, 0.28, 0.40 ), wet );
sAo = mix( 0.25, 1.0, smoothstep( -0.75, 0.35, n0.y ) ) * mix( s.ao, 1.0, 0.35 );
${SPREAD_GLOSS}`;

/** The worn tops of columns that lie flush with the ground of the headland. */
const pavementSurface = (tileMetres: number) => /* glsl */ `
vec3 dx = dFdx( vWorld );
vec3 dy = dFdy( vWorld );
vec3 n0 = normalize( vFacing );
Stone s = stoneMap( vWorld + vec3( 0.0, vTone * 7.0, 0.0 ), dx, dy, n0, ${(1 / tileMetres).toFixed(4)}, 0.60 );
const ivec2 WRAP = ivec2( 4096 );
float broad = tileNoise( vWorld.xz * 0.55 + 90.0, WRAP, 341 );
float patches = tileNoise( vWorld.xz * 1.7 + 80.0, WRAP, 331 );
float wet = 1.0 - smoothstep( 0.35, 1.25, vWorld.y + 0.5 * broad );
sAlbedo = mix( vec3( 0.0130, 0.0150, 0.0185 ), vec3( 0.0330, 0.0360, 0.0410 ), clamp( 0.35 + 0.35 * vTone + 0.35 * broad, 0.0, 1.0 ) ) * s.tint;
sAlbedo *= 1.0 + 0.30 * smoothstep( 0.80, 0.95, vRim ) * smoothstep( 0.25, 0.60, n0.y );
// Ash and fine snow fill the low places of the stone and the joints, never the whole top.
float settled = smoothstep( 0.62, 0.22, s.height + 0.25 * patches ) * smoothstep( 0.55, 0.90, n0.y ) * smoothstep( 1.2, 2.6, vWorld.y );
sAlbedo = mix( sAlbedo, mix( vec3( 0.020, 0.021, 0.024 ), vec3( 0.36, 0.42, 0.50 ), smoothstep( 0.10, 0.55, patches ) ), 0.55 * settled );
sAlbedo *= mix( 1.0, 0.50, wet );
sNormal = s.normal;
sRough = mix( clamp( s.rough, 0.62, 0.90 ), 0.34, wet );
sAo = s.ao * mix( 0.45, 1.0, smoothstep( -0.05, 0.12, vWorld.y - vFoot ) );
${SPREAD_GLOSS}`;

const RAISED = 0.22; // metres. The layout blocks the walker at columns above this.
const isRaised = (c: Column) => c.top - c.ground > RAISED;

/**
 * The far western stacks lose their steps and lone towers, which read as stacked bricks from across the
 * lagoon. Each column takes the mean height around it, then long swells and small breaks shape the ridge.
 * Every column that blocks the walker stays high enough to see.
 */
function weathered(columns: readonly Column[]): Column[] {
  const far = columns.filter((c) => c.x < -70 && c.top - c.ground > RAISED);
  return columns.map((column) => {
    if (column.x >= -70 || column.top - column.ground <= RAISED) return column;
    const { x, z } = column;
    let sum = 0;
    let weight = 0;
    for (const o of far) {
      const d2 = (o.x - x) ** 2 + (o.z - z) ** 2;
      if (d2 > 9) continue;
      const w = Math.exp(-d2 / 2.4);
      sum += w * (o.top - o.ground);
      weight += w;
    }
    const share = 0.74 + 0.5 * noise2(x * 0.24 + 5, z * 0.24) + 0.16 * noise2(x * 0.8, z * 0.8 + 9);
    const chip = 0.28 * noise2(x * 2.3 + 31, z * 2.3);
    return { ...column, top: column.ground + Math.max(RAISED + 0.08, (sum / weight) * share + chip), lean: column.lean * 3.5 };
  });
}

interface Boulder {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly size: number;
  readonly turn: number;
}

/** Fallen blocks at the foot of the basalt. Large ones lean on a column, where the walker is blocked already. */
function placeTalus(columns: readonly Column[], terrain: IcelandTerrain): Boulder[] {
  const next = random(4421);
  const raised = columns.filter((c) => c.top - c.ground > RAISED);
  const cell = (v: number) => Math.floor(v / 0.8);
  const squares = new Map<string, Column[]>();
  for (const c of raised) {
    const key = `${cell(c.x)},${cell(c.z)}`;
    squares.set(key, [...(squares.get(key) ?? []), c]);
  }
  const talus: Boulder[] = [];
  for (const c of raised) {
    let count = 0;
    let [ox, oz] = [0, 0];
    for (let i = -1; i <= 1; i++) {
      for (let j = -1; j <= 1; j++) {
        for (const o of squares.get(`${cell(c.x) + i},${cell(c.z) + j}`) ?? []) {
          const d = Math.hypot(o.x - c.x, o.z - c.z);
          if (d === 0 || d > 0.75) continue;
          count++;
          ox -= o.x - c.x;
          oz -= o.z - c.z;
        }
      }
    }
    if (count >= 5) continue; // inside the stack
    const onHeadland = Math.hypot(c.x - HEADLAND.x, c.z - HEADLAND.z) < 20;
    const out = Math.atan2(oz, ox) + (next() - 0.5) * 1.1;
    const add = (away: number, size: number) => {
      const x = c.x + Math.cos(out) * away;
      const z = c.z + Math.sin(out) * away;
      talus.push({ x, z, y: terrain.getHeight(x, z) + size * 0.12, size, turn: next() * Math.PI * 2 });
    };
    if (!onHeadland && next() < 0.45) add(0.16, 0.34 + 0.2 * next());
    for (let i = 0; i < 3; i++) if (next() < (onHeadland ? 0.1 : 0.5)) add(0.5 + next() ** 1.6 * 2.2, 0.07 + 0.2 * next() ** 2);
  }
  return talus;
}

/** Copies that never change, in one draw call. */
function copiesOf(geometry: BufferGeometry, material: Material, matrices: readonly Matrix4[]): InstancedMesh {
  const mesh = new InstancedMesh(geometry, material, matrices.length);
  matrices.forEach((matrix, i) => mesh.setMatrixAt(i, matrix));
  mesh.boundingSphere = sphereOfCopies([geometry], matrices);
  return cullByCopy(mesh, ballsOfCopies([geometry], matrices));
}

function createRocks(
  layout: Layout,
  terrain: IcelandTerrain,
  textures: ProceduralTextures,
  shared: Record<string, IUniform>,
  share: number,
  scans: Scans | null,
): InstancedMesh[] {
  const uniforms = { ...shared, tRockA: { value: textures.rock.albedo }, tRockD: { value: textures.rock.detail } };
  const stone = scans ? stoneUniforms(shared, scans.pbr.props.shingle) : uniforms;
  const tone = 'vTone = fract( dot( instanceMatrix[ 3 ].xz, vec2( 12.9898, 4.1414 ) ) );';
  const columnMaterial = natureMaterial({
    name: 'iceland-columns',
    ...airOf(scans),
    uniforms: scans ? stoneUniforms(shared, scans.pbr.props.basalt) : uniforms,
    vertexHead: 'attribute float foot;\nattribute float rim;\nvarying float vTone;\nvarying float vFoot;\nvarying float vRim;\nvarying vec2 vOff;',
    displace: `${tone}\nvFoot = foot;\nvRim = rim;\nvOff = ( mat3( instanceMatrix ) * position ).xz;`,
    head: `varying float vFoot;\nvarying float vRim;\nvarying vec2 vOff;\n${scans ? PBR_STONE_HEAD : STONE_HEAD}`,
    ...(scans ? { variant: 'pavement', surface: pavementSurface(scans.pbr.props.basalt.tileMetres), finish: SOFT_GLINT } : { surface: COLUMN_SURFACE }),
  });
  const cobbleMaterial = natureMaterial({
    name: 'iceland-cobbles',
    ...airOf(scans),
    uniforms: stone,
    vertexHead: 'varying float vTone;',
    displace: tone,
    ...(scans ? { variant: 'pbr', head: PBR_STONE_HEAD, surface: pebbleSurface(scans.pbr.props.shingle.tileMetres) } : { head: STONE_HEAD, surface: COBBLE_SURFACE }),
    finish: SOFT_GLINT,
  });
  const shingleMaterial = natureMaterial({
    name: 'iceland-shingle',
    ...airOf(scans),
    uniforms: stone,
    vertexHead: 'varying float vTone;',
    displace: tone,
    ...(scans ? { variant: 'pbr', head: PBR_STONE_HEAD, surface: pebbleSurface(scans.pbr.props.shingle.tileMetres) } : { head: STONE_HEAD, surface: SHINGLE_SURFACE }),
    finish: SOFT_GLINT,
  });

  const meshes: InstancedMesh[] = [];
  /** The plain set is light, and stays whole. */
  const tilesFor = (geometry: BufferGeometry, matrices: readonly Matrix4[], worth?: number) => (scans ? tilesOfCopies([geometry], matrices, worth) : [matrices.map((_, i) => i)]);
  const at = new Vector3();
  const size = new Vector3();
  const turn = new Quaternion();
  const angles = new Euler();

  const columns = weathered(layout.columns);
  // Scanned rock stands where a column stops the walker. The flat pavement between the rocks stays.
  const drawn = scans ? columns.filter((c) => !isRaised(c)) : columns;
  const variants = [3, 4, 5, 7].map(columnGeometry);
  variants.forEach((geometry, kind) => {
    const mine = drawn.filter((_, i) => i % variants.length === kind);
    const matrices = mine.map((column) => {
      angles.set(column.lean, column.turn + Math.PI / 6, column.lean * 0.7);
      return new Matrix4().compose(at.set(column.x, column.top, column.z), turn.setFromEuler(angles), size.set(column.radius, COLUMN_DEPTH, column.radius));
    });
    for (const tile of tilesFor(geometry, matrices)) {
      // The tiles share the corners. Only the ground under each column is their own.
      const own = new BufferGeometry();
      own.setIndex(geometry.getIndex());
      for (const [name, attribute] of Object.entries(geometry.attributes)) own.setAttribute(name, attribute);
      own.setAttribute('foot', new InstancedBufferAttribute(Float32Array.from(tile, (k) => mine[k]!.ground), 1));
      const mesh = copiesOf(own, columnMaterial, tile.map((k) => matrices[k]!));
      mesh.castShadow = mesh.receiveShadow = scans !== null;
      meshes.push(mesh);
    }
  });

  // The kit has rocks of its own for the large blocks.
  const toes = layout.toes.map(({ x, z, radius, turn }) => ({ x, z, y: terrain.getHeight(x, z) + 0.2 * radius, size: radius, turn }));
  const talus = [...placeTalus(columns, terrain), ...toes].filter((rock) => !scans || rock.size < 0.12);
  [0, 1].forEach((kind) => {
    const next = random(77 + kind * 5);
    const cuts = block(next, 12, new Vector3(1, 0.72, 0.8));
    const geometry = faceted(cuts, 0.05, 1, next, (p) => 0.05 + 0.05 * noise3(p.x * 2.1 + kind * 7, p.y * 2.1, p.z * 2.1));
    geometry.deleteAttribute('edge');
    const mine = talus.filter((_, i) => i % 2 === kind);
    const matrices = mine.map((rock) => {
      angles.set(Math.sin(rock.turn * 7) * 0.5, rock.turn, Math.cos(rock.turn * 5) * 0.5);
      return new Matrix4().compose(at.set(rock.x, rock.y, rock.z), turn.setFromEuler(angles), size.setScalar(rock.size));
    });
    for (const tile of tilesFor(geometry, matrices, DETAIL_TILE_WORTH)) {
      const mesh = copiesOf(geometry, cobbleMaterial, tile.map((k) => matrices[k]!));
      mesh.layers.set(DETAIL_LAYER);
      meshes.push(mesh);
    }
  });

  [0, 1, 2].forEach((kind) => {
    const geometry = sculpt(2, (dir, out) => {
      const bump = 0.16 * noise3(dir.x * 1.3 + kind * 9, dir.y * 1.3, dir.z * 1.3) + 0.05 * noise3(dir.x * 3.1, dir.y * 3.1 + kind * 5, dir.z * 3.1);
      out.set(dir.x * 1.12, dir.y, dir.z * 0.86).multiplyScalar(1 + bump);
      return 0;
    });
    geometry.deleteAttribute('mark');
    const mine = layout.stones.filter((stone) => stone.kind === kind && stone.rank < share);
    // Each stone is half in the sand. The faces that are under it at every copy are not drawn.
    const position = geometry.getAttribute('position');
    const hidden = new Uint8Array(position.count).fill(1);
    const p = new Vector3();
    const matrices = mine.map((stone) => {
      angles.set(Math.sin(stone.turn * 3) * 0.25, stone.turn, Math.cos(stone.turn * 5) * 0.25);
      size.set(stone.size, stone.size * stone.squash, stone.size);
      const matrix = new Matrix4().compose(at.set(stone.x, stone.y + size.y * (1 - 2 * stone.sunk), stone.z), turn.setFromEuler(angles), size);
      for (let v = 0; v < position.count; v++) {
        if (hidden[v] && p.fromBufferAttribute(position, v).applyMatrix4(matrix).y > stone.y - 0.02 * stone.size) hidden[v] = 0;
      }
      return matrix;
    });
    const index = geometry.getIndex()!;
    const shown: number[] = [];
    for (let f = 0; f < index.count; f += 3) {
      const face = [index.getX(f), index.getX(f + 1), index.getX(f + 2)];
      if (!face.every((v) => hidden[v])) shown.push(...face);
    }
    geometry.setIndex(shown);
    for (const tile of tilesFor(geometry, matrices, DETAIL_TILE_WORTH)) {
      const mesh = copiesOf(geometry, shingleMaterial, tile.map((k) => matrices[k]!));
      mesh.layers.set(DETAIL_LAYER);
      meshes.push(mesh);
    }
  });
  return meshes;
}

const SPAR_SURFACE = /* glsl */ `
vec3 n0 = normalize( vFacing );
vec3 fibre = normalize( vFibre );
vec3 around = normalize( cross( fibre, n0 ) );
float close = 1.0 - smoothstep( 3.0, 10.0, distance( cameraPosition, vWorld ) );
// The grain winds slowly around the trunk. The noise repeats after one turn, so it has no seam.
float turn = atan( vRing.z, vRing.y ) / 6.2831853;
vec2 at = vec2( turn * 20.0 + vRing.x * 1.6, vRing.x * 1.5 );
const ivec2 ONCE = ivec2( 20, 4096 );
float wood = tileNoise( at, ONCE, 361 );
float beside = tileNoise( at + vec2( 0.12, 0.0 ), ONCE, 361 );
float fine = tileNoise( at * vec2( 4.0, 3.0 ), ivec2( 80, 4096 ), 362 ) * close;
float stain = tileNoise( vec2( turn * 3.0, vRing.x * 1.3 ), ivec2( 3, 4096 ), 363 );
// Drying opened long cracks along the grain.
float crack = smoothstep( 0.30, 0.62, -wood + 0.25 * fine );
float above = vWorld.y - vRing.w;
float damp = 1.0 - smoothstep( 0.01, 0.13, above + 0.05 * stain );
// Silver-grey of salt and frost, #6B7078 to #8A9098.
sAlbedo = mix( vec3( 0.147, 0.162, 0.188 ), vec3( 0.254, 0.279, 0.314 ), clamp( 0.45 + 0.5 * wood + 0.35 * fine + 0.3 * stain + 0.2 * n0.y, 0.0, 1.0 ) );
sAlbedo *= mix( 1.0, 0.30, crack ) * mix( 1.0, 0.42, damp );
sNormal = normalize( n0 - around * ( 0.9 * ( beside - wood ) + 0.12 * fine ) );
sRough = mix( 0.86, 0.60, damp );
sAo = mix( 0.22, 1.0, smoothstep( -0.02, 0.16, above ) ) * mix( 0.45, 1.0, smoothstep( -0.8, 0.3, n0.y ) ) * mix( 1.0, 0.5, crack );
`;

/**
 * One trunk that the sea stripped, bleached and half buried: a worn butt with the stumps of its roots, a slow bend,
 * knots, and a torn thin end that stands just clear of the sand. It stays low enough to step over.
 */
function sparGeometry(spar: Spar, terrain: IcelandTerrain): BufferGeometry {
  const next = random(5119);
  const position: number[] = [];
  const ring: number[] = []; // metres along the grain, cosine and sine around it, height of the sand
  const fibre: number[] = [];
  const index: number[] = [];
  const ground = (p: Vector3) => terrain.getHeight(p.x, p.z);
  const loft = (spine: readonly Vector3[], sides: number, start: number, radius: (t: number, angle: number) => number) => {
    const first = position.length / 3;
    const across = new Vector3();
    const up = new Vector3();
    const along = new Vector3();
    const p = new Vector3();
    let metres = start;
    const put = (point: Vector3, angle: number) => {
      position.push(point.x, point.y, point.z);
      ring.push(metres, Math.cos(angle), Math.sin(angle), ground(point));
      fibre.push(along.x, along.y, along.z);
    };
    spine.forEach((at, i) => {
      along.copy(spine[Math.min(i + 1, spine.length - 1)]!).sub(spine[Math.max(i - 1, 0)]!).normalize();
      across.crossVectors(along, Math.abs(along.y) > 0.9 ? EAST : UP).normalize();
      up.crossVectors(across, along);
      if (i > 0) metres += at.distanceTo(spine[i - 1]!);
      for (let k = 0; k < sides; k++) {
        const angle = (k / sides) * Math.PI * 2;
        const r = radius(i / (spine.length - 1), angle);
        put(p.copy(at).addScaledVector(across, Math.cos(angle) * r).addScaledVector(up, Math.sin(angle) * r), angle);
      }
    });
    for (let i = 0; i < spine.length - 1; i++) {
      for (let k = 0; k < sides; k++) {
        const a = first + i * sides + k;
        const b = first + i * sides + ((k + 1) % sides);
        index.push(a, a + sides, b, b, a + sides, b + sides);
      }
    }
    // Both ends close on a point in their middle.
    for (const [i, flip] of [[0, false], [spine.length - 1, true]] as const) {
      const middle = position.length / 3;
      put(spine[i]!, 0);
      for (let k = 0; k < sides; k++) {
        const a = first + i * sides + k;
        const b = first + i * sides + ((k + 1) % sides);
        index.push(middle, flip ? b : a, flip ? a : b);
      }
    }
  };

  const [cos, sin] = [Math.cos(spar.angle), Math.sin(spar.angle)];
  const girthAt = (t: number) => spar.girth * (1 - 0.48 * t ** 0.9 + 0.22 * Math.exp(-t * 14));
  const steps = 40;
  const spine = Array.from({ length: steps }, (_, i) => {
    const t = i / (steps - 1);
    const s = (t - 0.5) * spar.length;
    const aside = 0.13 * Math.sin(t * Math.PI * 1.3 + 0.2) - 0.09 + 0.025 * noise2(t * 5, 3.5);
    const p = new Vector3(spar.x + s * cos - aside * sin, 0, spar.z + s * sin + aside * cos);
    p.y = ground(p) + 0.1 * girthAt(t) + 0.09 * smoothstep(0.55, 1, t) ** 2;
    return p;
  });
  const knots = [{ t: 0.33, angle: 1.9 }, { t: 0.58, angle: 0.8 }, { t: 0.74, angle: 2.3 }];
  loft(spine, 18, 0, (t, angle) => {
    const a = angle + 1.8 * t;
    const groove = 0.055 * Math.sin(3 * a + 2 * Math.sin(t * 6)) + 0.035 * Math.sin(5 * a + 1) + 0.05 * noise2(Math.cos(a) * 1.7 + 9, Math.sin(a) * 1.7 + t * 7);
    let knot = 0;
    for (const k of knots) knot += 0.24 * Math.exp(-(((t - k.t) / 0.022) ** 2)) * Math.max(0, Math.cos(angle - k.angle)) ** 2;
    const torn = 1 - smoothstep(0.93, 1, t) * (0.5 + 0.32 * Math.sin(angle * 4 + 1));
    const worn = 0.72 + 0.28 * smoothstep(0, 0.03, t);
    return girthAt(t) * (1 + groove + knot) * torn * worn;
  });
  const limb = (from: Vector3, way: Vector3, length: number, thick: number) => {
    const bend = new Vector3(next() - 0.5, next() - 0.5, next() - 0.5).multiplyScalar(0.7 * length);
    const line = Array.from({ length: 6 }, (_, i) => from.clone().addScaledVector(way, (length * i) / 5).addScaledVector(bend, (i / 5) ** 2));
    loft(line, 7, next() * 9, (t, angle) => thick * (1 - 0.6 * t) * (1 + 0.1 * Math.sin(2 * angle + t * 4)));
  };
  // Stumps of the roots, spread around the butt, and one broken branch.
  const back = new Vector3(-cos, 0, -sin);
  const side = new Vector3(-sin, 0, cos);
  for (const [aside, rise] of [[-1, 0.1], [-0.55, 0.62], [0.35, 0.7], [1, 0.25]] as const) {
    const way = back.clone().multiplyScalar(0.55 + 0.3 * next()).addScaledVector(side, aside).addScaledVector(UP, rise).normalize();
    limb(spine[1]!.clone().addScaledVector(way, spar.girth * 0.45), way, spar.girth * (1.5 - 0.95 * rise + 0.4 * next()), spar.girth * (0.3 + 0.1 * next()));
  }
  limb(spine[26]!, new Vector3(0.55 * cos - 0.5 * sin, 0.6, 0.55 * sin + 0.5 * cos).normalize(), 0.24, girthAt(0.67) * 0.42);

  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(Float32Array.from(position), 3));
  geometry.setAttribute('ring', new BufferAttribute(Float32Array.from(ring), 4));
  geometry.setAttribute('fibre', new BufferAttribute(Float32Array.from(fibre), 3));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  return geometry;
}

function createSpar(spar: Spar, terrain: IcelandTerrain, shared: Record<string, IUniform>): Mesh {
  const material = natureMaterial({
    name: 'iceland-driftwood',
    uniforms: shared,
    vertexHead: 'attribute vec4 ring;\nattribute vec3 fibre;\nvarying vec4 vRing;\nvarying vec3 vFibre;',
    displace: 'vRing = ring;\nvFibre = fibre;',
    head: 'varying vec4 vRing;\nvarying vec3 vFibre;',
    surface: SPAR_SURFACE,
  });
  const mesh = new Mesh(sparGeometry(spar, terrain), material);
  mesh.layers.set(DETAIL_LAYER);
  return mesh;
}

/** Height of the lyme grass on the dunes, in metres, from the smallest tuft of the layout to the largest. */
const GRASS_TALL = [0.45, 0.9] as const;
const GRASS_SIZE = [0.55, 1.15] as const;

/** One tuft of lyme grass, 1 unit tall: shoots in a few tight bunches, whose blades rise together and arch outward. */
function tuftGeometry(): BufferGeometry {
  const next = random(808);
  const position: number[] = [];
  const blade: number[] = []; // height share, tone, side
  const index: number[] = [];
  const steps = 5;
  const bunches = Array.from({ length: 6 }, (_, i) => {
    const a = i * 2.39996 + next() * 0.8;
    const away = 0.03 + 0.11 * Math.sqrt(next());
    return { x: Math.cos(a) * away, z: Math.sin(a) * away, tall: 0.72 + 0.28 * next(), tone: next() };
  });
  for (let b = 0; b < 38; b++) {
    const bunch = bunches[b % bunches.length]!;
    const angle = next() * Math.PI * 2;
    const root = next() * 0.022;
    const length = bunch.tall * (0.6 + next() * 0.4);
    const arch = 0.12 + next() * 0.5;
    const width = 0.0040 + next() * 0.0030;
    // Dead leaves of one bunch have about the same colour.
    const tone = clamp01(0.65 * bunch.tone + 0.35 * next());
    const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const out = root + arch * length * t * t;
      const up = length * (t - 0.32 * arch * t * t) - 0.1; // the roots reach into the slope of the dune
      const start = position.length / 3;
      for (const side of [-1, 1]) {
        const w = side * width * (1 - t * 0.92);
        position.push(bunch.x + cos * out - sin * w, up, bunch.z + sin * out + cos * w);
        blade.push(t, tone, side);
      }
      if (i < steps) index.push(start, start + 1, start + 2, start + 2, start + 1, start + 3);
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(Float32Array.from(position), 3));
  geometry.setAttribute('blade', new BufferAttribute(Float32Array.from(blade), 3));
  geometry.setIndex(index);
  geometry.computeBoundingBox();
  geometry.scale(1, 1 / geometry.boundingBox!.max.y, 1);
  geometry.computeVertexNormals();
  return geometry;
}

function createGrass(layout: Layout, shared: Record<string, IUniform>): InstancedMesh {
  const material = natureMaterial({
    name: 'iceland-grass',
    uniforms: shared,
    parameters: { side: DoubleSide },
    vertexHead: 'attribute vec3 blade;\nvarying vec3 vBlade;\nuniform float uClock;',
    displace: /* glsl */ `
      vBlade = blade;
      vec3 root = instanceMatrix[ 3 ].xyz;
      // Far blades keep about one pixel of width, or they would flicker.
      float wide = max( 0.0, distance( cameraPosition, root ) * 0.00042 - 0.0022 );
      transformed.xz += normalize( transformed.zx * vec2( -1.0, 1.0 ) + 1e-4 ) * blade.z * wide;
      // The south-west wind of the winter has combed all tufts to one side. The turn and the size of the tuft are
      // taken out, so that this is a direction in the world.
      mat3 stand = mat3( instanceMatrix );
      vec3 wind = vec3( 0.86, 0.0, -0.51 ) * stand;
      vec2 leeward = vec2( wind.x / dot( stand[ 0 ], stand[ 0 ] ), wind.z / dot( stand[ 2 ], stand[ 2 ] ) );
      float bend = blade.x * blade.x;
      transformed.xz += leeward * bend * ( 0.15 + 0.10 * blade.y );
      transformed.y -= 0.05 * bend * transformed.y;
      float gust = 0.6 + 0.4 * sin( uClock * 0.7 + root.x * 0.13 + root.z * 0.09 );
      float sway = sin( uClock * 1.9 + root.x * 1.7 + root.z * 2.3 + blade.y * 5.0 ) * 0.5 + 0.8;
      transformed.xz += leeward * 0.087 * bend * gust * sway;`,
    head: 'varying vec3 vBlade;\nuniform vec3 uAuroraLight;',
    surface: /* glsl */ `
      // Dormant straw, #4E4736 to #695F46. The foot of the tuft is dark, where the blades shade each other.
      sAlbedo = mix( vec3( 0.0762, 0.0630, 0.0369 ), vec3( 0.1413, 0.1144, 0.0612 ), vBlade.y ) * mix( 0.35, 1.0, smoothstep( 0.0, 0.55, vBlade.x ) );
      sNormal = normalize( mix( vFacing, vec3( 0.0, 1.0, 0.0 ), 0.55 ) );
      sRough = mix( 0.78, 0.90, vBlade.y );
      sAo = mix( 0.14, 1.0, smoothstep( 0.0, 0.7, vBlade.x ) );
      sEmit = sAlbedo * uAuroraLight * 0.03 * vBlade.x;`,
  });
  const mesh = new InstancedMesh(tuftGeometry(), material, layout.grass.length);
  const matrix = new Matrix4();
  const at = new Vector3();
  const size = new Vector3();
  const turn = new Quaternion();
  layout.grass.forEach((tuft, i) => {
    turn.setFromAxisAngle(UP, tuft.turn);
    const grown = clamp01((tuft.size - GRASS_SIZE[0]) / (GRASS_SIZE[1] - GRASS_SIZE[0]));
    size.set(tuft.size, GRASS_TALL[0] + (GRASS_TALL[1] - GRASS_TALL[0]) * grown, tuft.size);
    mesh.setMatrixAt(i, matrix.compose(at.set(tuft.x, tuft.y, tuft.z), turn, size));
  });
  mesh.layers.set(DETAIL_LAYER);
  return mesh;
}

// ---------------------------------------------------------------------------------------------
// Scanned dressing
// ---------------------------------------------------------------------------------------------

/** Radius of each loose rock at size 1. */
const ROCKS = [['boulder_a', 0.97], ['rock_moss_a', 1.28], ['boulder_a', 0.97], ['rock_moss_b', 0.93]] as const;
/** A rock may reach this far from the middle of a column that stops the walker. The layout stops them at 0.585 m. */
const HELD = 0.52;

interface Piece {
  readonly name: string;
  readonly matrix: Matrix4;
  readonly covers: readonly Column[];
  readonly form?: Form;
}

/**
 * Sculpted organ pipes and scanned boulders in place of the prisms of the stacks and of the seaward headland. The obstacle
 * circles of the layout stay as they are, so each rock must lie inside them at the height of a body, and together the
 * rocks must fill them.
 */
function dressBasalt(dressing: Dressing, assets: AssetKit, layout: Layout, ground: ReturnType<typeof dressingGround>): void {
  const next = random(9241);
  const raised = layout.columns.filter(isRaised);
  const cell = (v: number) => Math.floor(v / HELD);
  const squares = new Map<number, Column[]>();
  const key = (i: number, j: number) => (i + 4096) * 8192 + j + 4096;
  for (const c of raised) {
    const at = key(cell(c.x), cell(c.z));
    const list = squares.get(at);
    if (list) list.push(c);
    else squares.set(at, [c]);
  }
  const around = (x: number, z: number, reach = HELD): Column[] => {
    const found: Column[] = [];
    for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (const c of squares.get(key(cell(x) + i, cell(z) + j)) ?? []) if (Math.hypot(c.x - x, c.z - z) < reach) found.push(c);
    return found;
  };
  /** True where a ring of this radius lies on columns that stop the walker. */
  const holds = (x: number, z: number, radius: number) =>
    Array.from({ length: 10 }, (_, i) => (i / 10) * Math.PI * 2).every((a) => around(x + Math.cos(a) * radius, z + Math.sin(a) * radius).length > 0);

  /** `tall` stretches the piece upward. */
  const pieceAt = (name: string, x: number, z: number, size: number, tall = 1, form?: Form): Piece | null => {
    const { matrix } = dressing.rest(ground.drawn, name, x, z, size, { yaw: next() * Math.PI * 2, maxTilt: 0.45 });
    matrix.scale(stretch.set(1, tall, 1));
    const { shown } = shownOf(assets, name, matrix, ground.exact, 900, form);
    const covers = new Set<Column>();
    let [low, out] = [0, 0];
    for (const { p, up } of shown) {
      if (up < 0.12) continue;
      const own = around(p.x, p.z);
      if (up < 2.1) {
        low++;
        if (own.length === 0) out++;
      }
      for (const c of own) covers.add(c);
    }
    return out <= 0.015 * low && covers.size > 0 ? { name, matrix, covers: [...covers], ...(form && { form }) } : null;
  };

  // Broken crowns and falling shoulders, as the sea leaves them. The kit cuts its pipes level.
  const broken = {
    basalt_columns_a: [13, 27, 43].map((form) => brokenPipes(assets, 'basalt_columns_a', form)),
    basalt_columns_b: [7, 19, 31].map((form) => brokenPipes(assets, 'basalt_columns_b', form)),
  };
  const tries: Piece[] = [];
  raised.forEach((c, i) => {
    if (i % 3 !== 0) return;
    const rise = c.top - c.ground;
    // The tall pipes are 7.15 m high and the low row 1.72 m, at size 1.
    const forms = [
      ['basalt_columns_a', (rise * 1.3) / 7.15, 0.16, 0.8, 1.5], ['basalt_columns_a', (rise * 0.9) / 7.15, 0.13, 0.8, 1.5],
      ['basalt_columns_b', (rise * 1.05) / 1.72, 0.16, 0.9, 2.5], ['basalt_columns_b', (rise * 0.6) / 1.72, 0.14, 0.6, 2.5],
    ] as const;
    for (const [name, size, least, most, half] of forms) {
      const own = Math.min(most, Math.max(least, size));
      if (!holds(c.x, c.z, half * own)) continue;
      // A small copy keeps a least width. Its height still follows the columns, so a stack tapers to its edge.
      const piece = pieceAt(name, c.x, c.z, own, Math.min(1.25, Math.max(0.5, size / own)), broken[name][(i / 3) % 3]);
      if (piece) tries.push(piece);
    }
  });
  const open = new Set(raised);
  const take = ({ name, matrix, covers, form }: Piece) => {
    dressing.add(name, matrix, form);
    for (const c of covers) open.delete(c);
  };
  for (;;) {
    let [best, most] = [null as Piece | null, 5];
    for (const piece of tries) {
      const gain = piece.covers.reduce((sum, c) => sum + (open.has(c) ? 1 : 0), 0);
      if (gain > most) [best, most] = [piece, gain];
    }
    if (!best) break;
    take(best);
  }
  // Boulders close the rest, the large ones first.
  for (const radius of [1.3, 0.95, 0.68, 0.5]) {
    for (const c of raised) {
      if (!open.has(c) || (radius > 0.5 && !holds(c.x, c.z, radius * 0.92))) continue;
      const [name, own] = ROCKS[Math.floor(next() * ROCKS.length)]!;
      const piece = pieceAt(name, c.x, c.z, (radius * between(next, 0.9, 1)) / own);
      if (piece && piece.covers.filter((o) => open.has(o)).length >= (radius > 0.6 ? 3 : 1)) take(piece);
    }
  }

  // Fallen rock leans on the feet of the stacks, and scree lies before it.
  layout.toes.forEach(({ x, z, radius, turn }, i) => {
    const [name, own] = ROCKS[i % ROCKS.length]!;
    dressing.add(name, settleRock(assets, ground.exact, name, dressing.rest(ground.drawn, name, x, z, radius / own, { yaw: turn, maxTilt: 0.5 }).matrix));
  });

  // Moss creeps out of the seams between the rock and the ground, above the reach of the spray.
  const cushions: Column[] = [];
  for (const c of raised) {
    if (cushions.length >= 64) break;
    const a = next() * Math.PI * 2;
    const [x, z] = [c.x + Math.cos(a) * 0.62, c.z + Math.sin(a) * 0.62];
    if (c.ground < 1.3 || next() > 0.8 || around(x, z, 0.5).length > 0 || cushions.some((o) => Math.hypot(o.x - x, o.z - z) < 1.6)) continue;
    const place = dressing.rest(ground.drawn, 'moss_cushion', x, z, between(next, 0.45, 0.95), { yaw: next() * Math.PI * 2 });
    if (place.unevenness > 0.3) continue;
    dressing.add('moss_cushion', place.matrix);
    cushions.push({ ...c, x, z });
  }
}

const stretch = new Vector3();
const between = (next: () => number, low: number, high: number) => low + (high - low) * next();

/** Length of the scanned trunk in metres. */
const TRUNK = 4.04;

/** The scanned trunk where the spar lies, along the same line, and a branch in its lee. */
function dressSpar(assets: AssetKit, dressing: Dressing, { x, z, angle, length }: Spar, ground: ReturnType<typeof dressingGround>): void {
  const lay = (name: string, px: number, pz: number, size: number, yaw: number, maxTilt: number) => {
    const { matrix } = dressing.restAlong(ground.drawn, name, px, pz, size, yaw, { maxTilt });
    dressing.add(name, bedWood(assets, ground.drawn, name, matrix, name === 'driftwood_branch'));
  };
  lay('driftwood_trunk', x, z, length / TRUNK, -angle, 0.3);
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  // On the side away from the walk, near the thin end.
  lay('driftwood_branch', x + cos * 0.75 - sin * 0.8, z + sin * 0.75 + cos * 0.8, 0.8, -angle - 0.5, 0.4);
}

/** Dormant lyme grass. The scan is 0.75 m tall at size 1. */
function dressGrass(dressing: Dressing, layout: Layout, drift: Drift, ground: ReturnType<typeof dressingGround>): void {
  const plant = (x: number, z: number, tall: number, turn: number) => {
    const { matrix } = dressing.rest(ground.drawn, 'tundra_grass', x, z, (tall + 0.08) / 0.75, { yaw: turn, maxTilt: 0.3 });
    matrix.elements[13]! -= 0.02; // The roots are in the sand.
    dressing.add('tundra_grass', matrix);
  };
  for (const { x, z, size, turn } of layout.grass) plant(x, z, GRASS_TALL[0] + (GRASS_TALL[1] - GRASS_TALL[0]) * clamp01((size - GRASS_SIZE[0]) / (GRASS_SIZE[1] - GRASS_SIZE[0])), turn);
  for (const { x, z, tall, turn } of drift.tufts) plant(x, z, tall, turn);
}

/** The farthest that `windy` moves a tip, in metres. */
const SWAY = 0.13;

/** The scan of the grass, moved by the wind of `uClock`. */
function windy(material: MeshStandardMaterial, clock: IUniform | undefined): MeshStandardMaterial {
  if (!clock) return material;
  const weather = material.onBeforeCompile;
  const key = material.customProgramCacheKey();
  material.customProgramCacheKey = () => `${key}-wind`;
  material.onBeforeCompile = (shader, renderer) => {
    shader.uniforms.uClock = clock;
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nuniform float uClock;')
      .replace('#include <begin_vertex>', /* glsl */ `#include <begin_vertex>
  #ifdef USE_INSTANCING
  {
    vec3 root = instanceMatrix[ 3 ].xyz;
    mat3 stand = mat3( instanceMatrix );
    vec3 wind = vec3( 0.86, 0.0, -0.51 ) * stand / dot( stand[ 0 ], stand[ 0 ] ); // the south-west wind, in the frame of the tuft
    float high = clamp( position.y / 0.75, 0.0, 1.0 );
    float gust = 0.6 + 0.4 * sin( uClock * 0.7 + root.x * 0.13 + root.z * 0.09 );
    float sway = 0.8 + 0.5 * sin( uClock * 1.9 + root.x * 1.7 + root.z * 2.3 + position.x * 9.0 );
    transformed += wind * high * high * ( 0.05 + 0.055 * gust * sway );
  }
  #endif`);
    weather.call(material, shader, renderer);
  };
  return material;
}

/** Metres to the coarse mesh, and to where nothing is drawn. */
const bandsOf = (name: string) =>
  name === 'tundra_grass' ? { fine: 80, reach: 80, sway: SWAY }
  : name === 'moss_cushion' ? { fine: 30, reach: 30 }
  : name.startsWith('driftwood') ? { fine: 60 }
  : name.startsWith('basalt_') ? { fine: 14 }
  : { fine: 8, reach: 170 };

/** Spray and swell keep the feet of the coast dark and smooth, up to about a metre over the lagoon. */
const COAST_SPLASH = { x: 0, z: 0, reach: 1000, level: 1.05 } as const;

function createDressing(layout: Layout, drift: Drift, terrain: IcelandTerrain, shared: Record<string, IUniform>, { assets, pbr, climate, auroraLight }: Scans): Dressing {
  const ground = dressingGround(terrain);
  const dressing = new Dressing(assets);
  dressBasalt(dressing, assets, layout, ground);
  dressSpar(assets, dressing, layout.spar, ground);
  dressGrass(dressing, layout, drift, ground);
  const light = auroraLight ?? (shared.uAuroraLight as { value: Color } | undefined);
  const weather = { ...(climate ? { climate } : {}), ...(light ? { auroraLight: light } : {}) };
  dressing.build('iceland', (name) => {
    if (name.startsWith('basalt_')) return createBasaltMaterial(pbr, { ...weather, name: `iceland-${name}`, snow: 0.4, ash: 0.35, splash: COAST_SPLASH });
    const scan = createScanMaterial(assets, name, {
      ...weather, name: `iceland-${name}`,
      ...(name === 'tundra_grass' || name === 'moss_cushion' || name.startsWith('driftwood') ? { snow: 0, ash: 0 } : { snow: 0.35, ash: 0.3 }),
      splash: COAST_SPLASH,
    });
    return name === 'tundra_grass' ? windy(scan, shared.uClock) : scan;
  }, bandsOf);
  // Thin blades would only flicker in the mirror and in the shadow maps.
  for (const mesh of dressing.meshes) if (mesh.name.includes('tundra_grass')) {
    mesh.layers.set(DETAIL_LAYER);
    mesh.castShadow = false;
    // `windy` moves the tips in the shader, which the sphere for culling cannot see.
    mesh.boundingSphere!.radius += SWAY;
  }
  return dressing;
}

export class IcelandProps {
  readonly root = new Group();

  private readonly bodies: DataTexture;
  private readonly dressing: Dressing | null;

  /**
   * With `assets` and `pbr` in `inputs`, the basalt, the driftwood and the grass are the scanned models of the kit, the shingle
   * has its PBR maps, and all ice is clear glacier ice. Then call `update` in each frame.
   *
   * `terrain` is the ground of the walker, with its baked erosion. Everything here stands on it. Left out, it is the plain
   * ground, which fits only a layout that was made without erosion.
   */
  constructor(
    private readonly layout: Layout,
    textures: ProceduralTextures,
    shared: Record<string, IUniform>,
    cobbleShare: number,
    { terrain = new IcelandTerrain(), ...inputs }: DressingInputs & { terrain?: IcelandTerrain } = {},
  ) {
    const { assets, pbr } = inputs;
    const scans: Scans | null = assets && pbr ? { ...inputs, assets, pbr } : null;
    const strand = placeStrand(layout, terrain, cobbleShare);
    const crystals = createCrystals(strand, terrain, textures, shared, scans);
    this.bodies = crystals.bodies;
    const drift = placeDrift(layout, terrain);
    this.dressing = scans && createDressing(layout, drift, terrain, shared, scans);
    const ice = [...lagoonBergs(layout), ...FLOES];
    this.root.add(
      ...createBergs(ice, textures, shared, scans),
      createSkirts(ice, shared),
      ...crystals.meshes,
      createHalos(strand, terrain, scans !== null),
      ...createRocks({ ...layout, stones: [...layout.stones, ...drift.stones] }, terrain, textures, shared, cobbleShare, scans),
      ...(this.dressing ? this.dressing.meshes : [createSpar(layout.spar, terrain, shared), createGrass(layout, shared)]),
    );
    for (const child of this.root.children) child.matrixAutoUpdate = false;
  }

  /** Gives each scanned model the mesh for its distance from the camera. */
  update(eye: Vector3): void {
    this.dressing?.update(eye);
  }

  /** World points in the heart of each berg above the water, for sounds that come from the ice. Floes stay silent. */
  getIcebergPositions(): Array<[number, number, number]> {
    return this.layout.bergs.map(({ x, z, height }) => [x, height * 0.35, z]);
  }

  dispose(): void {
    const materials = new Set<Material>();
    const scanned = new Set<Mesh>(this.dressing?.meshes);
    this.dressing?.dispose();
    for (const child of this.root.children as Mesh[]) {
      // The kit owns the geometry and the maps of the scans.
      if (scanned.has(child)) continue;
      child.geometry.dispose();
      materials.add(child.material as Material);
      if (child instanceof InstancedMesh) child.dispose();
    }
    materials.forEach((material) => material.dispose());
    this.bodies.dispose();
    this.root.clear();
  }
}

const UP = new Vector3(0, 1, 0);
const EAST = new Vector3(1, 0, 0);
