import {
  Box3,
  BufferAttribute, BufferGeometry,
  Color,
  DynamicDrawUsage,
  Euler,
  Float32BufferAttribute,
  Group,
  IcosahedronGeometry,
  InstancedMesh,
  Matrix4,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  Quaternion,
  Ray,
  Vector2,
  Vector3,
  Vector4,
} from 'three';
import type { Material, Texture } from 'three';
import { ConvexGeometry } from 'three/addons/geometries/ConvexGeometry.js';
import { CLIMATE_ATMO_GLSL, type ClimateUniforms } from '../engine/LightTransport';
import { type AssetKit, type Balls, ballsOfCopies, cullByCopy, pressIntoCliff, restOnTerrain, type RestOptions, type RestPose, someBalls, sphereOfCopies, tilesOfCopies } from './AssetKit';
import type { PbrTextureSet } from './PbrTextures';
import type { TerrainSampler } from './types';

/*
 * Landmarks for the walk from the black sand to the ridge: stone cairns, basalt columns, moss
 * hummocks, weathered lava crags in their talus, snow drifts, and the summit cairn with the rocks that
 * frame the view. Overlapping outcrops line both edges of the climb, up to a last gate below the overlook.
 *
 * Every solid shape has its origin at ground level and a flat underside below it. Placement lowers each
 * instance until that whole underside is in the ground, so nothing floats on a slope. "Ground" is the lower
 * of the exact terrain and the drawn mesh, which cuts straight across a crest. Snow drifts are different:
 * each point of a drift takes its height from the ground below it.
 *
 * Low ribs of bedrock show beside the climb, and angular scree lies along the edges of the drifts and at the
 * toes of the outcrops. Each of their blocks is set in the ground alone. They share one mesh and one draw call.
 */

const UP = new Vector3(0, 1, 0);
const EYE_HEIGHT = 1.72;
/** Added to each obstacle zone so that the camera stays outside the rock. */
const BODY_RADIUS = 0.35;
/** Clear gap kept between two obstacle zones, so that rocks never close a slope. */
const OBSTACLE_GAP = 1.6;
const CAIRN_GAP = { min: 35.5, target: 50, max: 54.5 };
/** Height of the cairns along the way, and of the one at the overlook, in metres. */
const TRAIL_CAIRN = [1.56, 1.7] as const;
const SUMMIT_CAIRN = 1.88;
/** Solid rock stays out of this half-angle ahead of the overlook, as far as `depth` metres. */
const VISTA = { halfAngle: 0.2, depth: 45 };
/** Depth of every underside below the lowest ground around its footprint, in metres. */
const SETTLE = 0.25;
/** A shape that must go deeper than this share of its height would look buried, so it needs another place. */
const BURIED = 0.4;
/** Boulders and moss lie loose: steepest ground in degrees, and greatest fall to the rim for each metre of radius. */
const LOOSE = { slope: 27, drop: 0.6 };
/** No more loose rock or moss once the whole set has this many triangles. The limit is 195,000, and one hummock has 648. */
const TRIANGLES = { rock: 154_000, moss: 194_300 };
/** Lowest ground for lava with frost in its cracks, in metres. */
const LAVA_LOW = 6;

type LiningRock = 'crag' | 'talus' | 'ledge' | 'buttress';
type LiningPart = readonly [kind: LiningRock, size: readonly [number, number]];
/** Outcrops beside the climb, in turn. The core comes first. Each other rock overlaps one before it. */
const LINING: readonly (readonly LiningPart[])[] = [
  [['crag', [1.25, 1.55]], ['ledge', [0.85, 1]], ['talus', [0.9, 1.15]]],
  [['ledge', [0.95, 1.1]], ['crag', [0.8, 1.05]], ['talus', [0.8, 1.05]]],
  [['talus', [1.05, 1.3]], ['crag', [0.6, 0.85]], ['talus', [0.7, 0.9]]],
  [['buttress', [0.85, 0.95]], ['ledge', [0.85, 1]], ['crag', [0.8, 1.05]], ['talus', [0.85, 1.1]]],
  [['crag', [0.95, 1.2]], ['talus', [0.9, 1.2]]],
];
/** Metres of the climb from one outcrop to the next. They change sides. */
const LINING_STEP = [6, 7.5] as const;
/** Metres of the climb from one try for spilled talus to the next, on both sides. */
const SPILL_STEP = 3.6;
/** The rocks that close the view until the last steps, in metres before the overlook. */
const GATE = {
  near: 11,
  far: 19,
  rocks: [['buttress', [0.85, 0.95]], ['crag', [1, 1.25]], ['ledge', [0.85, 1]], ['talus', [0.9, 1.1]]],
} as const satisfies { near: number; far: number; rocks: readonly LiningPart[] };
/** One texture repeat covers this many metres of an unscaled shape. */
const METRES_PER_TILE = 1.5;

const BASALT_DARK = new Color('#16191E');
const BASALT_LIGHT = new Color('#2B3037');
/** Worn edges and fresh breaks, which catch the skylight. */
const BASALT_EDGE = new Color('#343B44');
/** Old lava skin on the faces that look at the sky. */
const LAVA_WORN = new Color('#454D55');
const MOSS_DARK = new Color('#1D241B');
const MOSS_LIGHT = new Color('#2F3728');
const MOSS_RIME = new Color('#3E483B');
/** Close to the snow of the terrain, so that drifts and dust do not glow beside it. */
const SNOW_LIT = new Color('#B4C5D8');
const SNOW_FLUTE = new Color('#7F90A6');
/** Wet basalt scree. A drift ends in this, not in white. */
const DRIFT_EDGE = new Color('#14191F');
/** Volcanic ash that the wind lays on thin snow. Between the wet edge and the clean snow. */
const TEPHRA_DARK = new Color('#5A5E65');
const TEPHRA_LIGHT = new Color('#8A8F96');
/** Exposed bedrock, then dry scree. */
const BEDROCK = [new Color('#2B2E33'), new Color('#3C4046')] as const;
const SCREE = [new Color('#232528'), new Color('#34373B')] as const;
const SHEEN_QUIET = new Color('#3A4650');
const SHEEN_AURORA = new Color('#4F7A66');

// ---------------------------------------------------------------------------------------------
// Small maths
// ---------------------------------------------------------------------------------------------

type Random = () => number;

/** Mulberry32. The same seed always gives the same world. */
function createRandom(seed: number): Random {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const range = (random: Random, low: number, high: number) => low + (high - low) * random();
const mix = (a: number, b: number, t: number) => a + (b - a) * t;
const originOf = (matrix: Matrix4) => new Vector3().setFromMatrixPosition(matrix);
const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v));
const smoothstep = (a: number, b: number, v: number) => {
  const t = clamp((v - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

function lattice(x: number, y: number, seed: number): number {
  let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(seed, 2147483647);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

/** Smooth value noise, 0 to 1. */
function noise2(x: number, y: number, seed: number): number {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = smoothstep(0, 1, x - ix);
  const fy = smoothstep(0, 1, y - iy);
  return mix(
    mix(lattice(ix, iy, seed), lattice(ix + 1, iy, seed), fx),
    mix(lattice(ix, iy + 1, seed), lattice(ix + 1, iy + 1, seed), fx),
    fy,
  );
}

// ---------------------------------------------------------------------------------------------
// Mesh writing
// ---------------------------------------------------------------------------------------------

type Shade = (point: Vector3, normal: Vector3, target: Color) => void;

const shadeColor = new Color();
const mixColor = new Color();

/** Collects hard-edged facets and smooth patches into one indexed geometry. */
class MeshWriter {
  private readonly positions: number[] = [];
  private readonly normals: number[] = [];
  private readonly colors: number[] = [];
  private readonly uvs: number[] = [];
  private readonly indices: number[] = [];

  /** Adds a convex polygon, anticlockwise from outside, with one flat normal. */
  facet(points: readonly Vector3[], shade: Shade): void {
    const normal = polygonNormal(points);
    // The tangent frame lies in the facet, so the texture does not stretch on any slope.
    const tangent = Math.abs(normal.y) > 0.95 ? new Vector3(1, 0, 0) : new Vector3().crossVectors(UP, normal);
    tangent.addScaledVector(normal, -tangent.dot(normal)).normalize();
    const bitangent = new Vector3().crossVectors(normal, tangent);
    const base = this.positions.length / 3;
    for (let i = 2; i < points.length; i++) this.indices.push(base, base + i - 1, base + i);
    for (const point of points) this.vertex(point, normal, point.dot(tangent), point.dot(bitangent), shade);
  }

  solid(solid: Solid, shade: Shade): void {
    for (const face of solid.faces) this.facet(facePoints(solid, face), shade);
  }

  /** Adds a patch with shared vertices and smooth normals. */
  smooth(
    points: readonly Vector3[],
    triangles: readonly number[],
    shade: Shade,
    uv: (point: Vector3, index: number) => readonly [number, number] = (p) => [p.x, p.z],
  ): void {
    const normals = points.map(() => new Vector3());
    const ab = new Vector3();
    const ac = new Vector3();
    for (let i = 0; i < triangles.length; i += 3) {
      const corners = [triangles[i]!, triangles[i + 1]!, triangles[i + 2]!];
      const a = points[corners[0]!]!;
      ab.subVectors(points[corners[1]!]!, a);
      ac.subVectors(points[corners[2]!]!, a);
      ab.cross(ac);
      for (const corner of corners) normals[corner]!.add(ab);
    }
    for (const normal of normals) normal.normalize();
    // On a sharp corner one large face can outweigh a small one. No normal may point into its own face.
    for (let pass = 0; pass < 12; pass++) {
      for (let i = 0; i < triangles.length; i += 3) {
        const corners = [triangles[i]!, triangles[i + 1]!, triangles[i + 2]!];
        const a = points[corners[0]!]!;
        ab.subVectors(points[corners[1]!]!, a);
        ac.subVectors(points[corners[2]!]!, a);
        ab.cross(ac).normalize();
        for (const corner of corners) {
          const facing = normals[corner]!.dot(ab);
          if (facing < 0.03) normals[corner]!.addScaledVector(ab, 0.06 - facing).normalize();
        }
      }
    }
    const base = this.positions.length / 3;
    points.forEach((point, i) => {
      const [u, v] = uv(point, i);
      this.vertex(point, normals[i]!, u, v, shade);
    });
    for (const index of triangles) this.indices.push(base + index);
  }

  /**
   * Adds a closed hull with smooth normals that break where two faces meet at more than `crease`, given as a
   * cosine. The default is about 38°. `relief` tilts the normals by a fine noise, as pits in lava do.
   */
  creased({ points, triangles }: Hull, shade: Shade, crease = 0.79, relief = 0): void {
    const faces: { cross: Vector3; normal: Vector3; axis: 'x' | 'y' | 'z' }[] = [];
    const around = points.map((): number[] => []);
    for (let i = 0; i < triangles.length; i += 3) {
      const a = points[triangles[i]!]!;
      const cross = points[triangles[i + 1]!]!.clone().sub(a).cross(points[triangles[i + 2]!]!.clone().sub(a));
      const [x, y, z] = [Math.abs(cross.x), Math.abs(cross.y), Math.abs(cross.z)];
      faces.push({ cross, normal: cross.clone().normalize(), axis: y >= x && y >= z ? 'y' : x > z ? 'x' : 'z' });
      for (let k = 0; k < 3; k++) around[triangles[i + k]!]!.push(faces.length - 1);
    }
    const written = new Map<string, number>();
    triangles.forEach((id, corner) => {
      const face = faces[Math.floor(corner / 3)]!;
      const joined = around[id]!.filter((f) => faces[f]!.normal.dot(face.normal) > crease);
      const key = `${id}:${face.axis}:${joined.join()}`;
      let index = written.get(key);
      if (index === undefined) {
        const normal = new Vector3();
        for (const f of joined) normal.add(faces[f]!.cross);
        normal.normalize();
        const p = points[id]!;
        if (relief > 0) {
          const rough = pitted(p, normal, relief);
          if (joined.every((f) => faces[f]!.normal.dot(rough) > 0.05)) normal.copy(rough);
        }
        const [u, v] = face.axis === 'y' ? [p.x, p.z] : face.axis === 'x' ? [p.z, p.y] : [p.x, p.y];
        index = this.vertexCount;
        this.vertex(p, normal, u, v, shade);
        written.set(key, index);
      }
      this.indices.push(index);
    });
  }

  get vertexCount(): number {
    return this.positions.length / 3;
  }

  build(name: string): BufferGeometry {
    const geometry = new BufferGeometry();
    geometry.name = name;
    geometry.setAttribute('position', new Float32BufferAttribute(this.positions, 3));
    geometry.setAttribute('normal', new Float32BufferAttribute(this.normals, 3));
    geometry.setAttribute('color', new Float32BufferAttribute(this.colors, 3));
    geometry.setAttribute('uv', new Float32BufferAttribute(this.uvs, 2));
    geometry.setIndex(this.indices);
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    return geometry;
  }

  private vertex(point: Vector3, normal: Vector3, u: number, v: number, shade: Shade): void {
    shade(point, normal, shadeColor);
    this.positions.push(point.x, point.y, point.z);
    this.normals.push(normal.x, normal.y, normal.z);
    this.colors.push(shadeColor.r, shadeColor.g, shadeColor.b);
    this.uvs.push(u / METRES_PER_TILE, v / METRES_PER_TILE);
  }
}

/** The normal at `p`, tilted by the slope of a fine noise in space. */
function pitted(p: Vector3, normal: Vector3, amount: number): Vector3 {
  const bump = (x: number, y: number, z: number) =>
    noise2(x * 7 + y * 4.3 + 90, z * 7 - y * 5.1 + 90, 31) + 0.5 * noise2(x * 17 - y * 9 + 90, z * 17 + y * 13 + 90, 32);
  const e = 0.03;
  const at = bump(p.x, p.y, p.z);
  const slope = new Vector3(bump(p.x + e, p.y, p.z) - at, bump(p.x, p.y + e, p.z) - at, bump(p.x, p.y, p.z + e) - at);
  slope.addScaledVector(normal, -slope.dot(normal));
  return slope.multiplyScalar(-amount / (e * 7)).add(normal).normalize();
}

/** Newell normal, correct for polygons that are slightly out of plane. */
function polygonNormal(points: readonly Vector3[]): Vector3 {
  const normal = new Vector3();
  points.forEach((a, i) => {
    const b = points[(i + 1) % points.length]!;
    normal.x += (a.y - b.y) * (a.z + b.z);
    normal.y += (a.z - b.z) * (a.x + b.x);
    normal.z += (a.x - b.x) * (a.y + b.y);
  });
  return normal.normalize();
}

const basaltShade = (light: number, target: Color) =>
  target.lerpColors(BASALT_DARK, BASALT_LIGHT, clamp(light, 0, 1));

// ---------------------------------------------------------------------------------------------
// Convex stones, cut from a block by planes as frost splits real basalt
// ---------------------------------------------------------------------------------------------

interface Solid {
  readonly vertices: readonly Vector3[];
  /** Vertex loops, anticlockwise from outside. */
  readonly faces: readonly (readonly number[])[];
}

const facePoints = (solid: Solid, face: readonly number[]) => face.map((i) => solid.vertices[i]!);

function block(halfX: number, halfZ: number, bottom: number, top: number): Solid {
  const vertices = [bottom, top].flatMap((y) => [
    new Vector3(-halfX, y, -halfZ),
    new Vector3(halfX, y, -halfZ),
    new Vector3(halfX, y, halfZ),
    new Vector3(-halfX, y, halfZ),
  ]);
  return {
    vertices,
    faces: [[0, 1, 2, 3], [7, 6, 5, 4], [1, 0, 4, 5], [2, 1, 5, 6], [3, 2, 6, 7], [0, 3, 7, 4]],
  };
}

/**
 * Removes everything beyond the plane `normal · p = offset`. Cut points are shared by edge, so the
 * result is always closed. Returns the input when the cut misses or would leave a sliver.
 */
function cut(solid: Solid, normal: Vector3, offset: number, shortestEdge = 0.008): Solid {
  const distance = solid.vertices.map((v) => normal.dot(v) - offset);
  if (distance.every((d) => d <= 0) || distance.every((d) => d > 0)) return solid;

  const vertices: Vector3[] = [];
  const kept = new Map<number, number>();
  const crossed = new Map<string, number>();
  const add = (point: Vector3) => vertices.push(point) - 1;
  const keep = (i: number) => {
    const index = kept.get(i) ?? add(solid.vertices[i]!);
    kept.set(i, index);
    return index;
  };
  const cross = (i: number, j: number) => {
    const [a, b] = i < j ? [i, j] : [j, i];
    const key = `${a}:${b}`;
    const da = distance[a]!;
    const index =
      crossed.get(key) ??
      add(new Vector3().lerpVectors(solid.vertices[a]!, solid.vertices[b]!, da / (da - distance[b]!)));
    crossed.set(key, index);
    return index;
  };

  const faces: number[][] = [];
  const capEdges = new Map<number, number>();
  for (const face of solid.faces) {
    const loop: number[] = [];
    let exit = -1;
    let entry = -1;
    face.forEach((a, k) => {
      const b = face[(k + 1) % face.length]!;
      const aIn = distance[a]! <= 0;
      const bIn = distance[b]! <= 0;
      if (aIn) loop.push(keep(a));
      if (aIn === bIn) return;
      const point = cross(a, b);
      loop.push(point);
      if (aIn) exit = point;
      else entry = point;
    });
    if (loop.length >= 3) faces.push(loop);
    if (exit >= 0 && entry >= 0) capEdges.set(entry, exit);
  }

  const cap: number[] = [];
  const start = capEdges.keys().next().value;
  if (start === undefined) return solid;
  let current = start;
  do {
    cap.push(current);
    const next = capEdges.get(current);
    if (next === undefined || cap.length > capEdges.size) return solid;
    current = next;
  } while (current !== start);
  if (cap.length < 3) return solid;
  faces.push(cap);

  for (const face of faces) {
    for (let k = 0; k < face.length; k++) {
      const a = vertices[face[k]!]!;
      if (a.distanceTo(vertices[face[(k + 1) % face.length]!]!) < shortestEdge) return solid;
    }
  }
  return { vertices, faces };
}

interface StoneShape {
  halfX: number;
  halfZ: number;
  bottom: number;
  top: number;
  sides: number;
  /** Lean of the side faces. Positive makes the stone narrower at the top. */
  taper: readonly [number, number];
  /** Corner breaks on the upper half. */
  chips: number;
}

function carveStone(random: Random, shape: StoneShape): Solid {
  const { halfX, halfZ, bottom, top } = shape;
  const above = Math.max(bottom, 0);
  const middle = (above + top) / 2;
  let solid = block(halfX, halfZ, bottom, top);

  const lid = new Vector3(range(random, -0.09, 0.09), 1, range(random, -0.09, 0.09)).normalize();
  solid = cut(solid, lid, lid.y * (top - 0.06 * (top - above)));

  const turn = random() * Math.PI * 2;
  for (let i = 0; i < shape.sides; i++) {
    const angle = turn + ((i + range(random, -0.28, 0.28)) / shape.sides) * Math.PI * 2;
    const x = Math.cos(angle);
    const z = Math.sin(angle);
    const reach = Math.hypot(halfX * x, halfZ * z) * range(random, 0.86, 1);
    const normal = new Vector3(x, range(random, ...shape.taper), z).normalize();
    solid = cut(solid, normal, normal.x * x * reach + normal.z * z * reach + normal.y * middle);
  }
  for (let i = 0; i < shape.chips; i++) {
    const angle = turn + ((i + random()) / shape.chips) * Math.PI * 2;
    const rise = range(random, 0.35, 1.05);
    const normal = new Vector3(Math.cos(angle) * Math.cos(rise), Math.sin(rise), Math.sin(angle) * Math.cos(rise));
    const reach = Math.hypot(halfX * normal.x, (top - middle) * normal.y, halfZ * normal.z);
    solid = cut(solid, normal, normal.y * middle + reach * range(random, 0.84, 1.02));
  }
  return solid;
}

/**
 * Knocks off the outer upper corners, deepest where the stone sticks out most. On a tall stone the way from
 * its middle to a corner is nearly upright, so `rise` limits the slope of a chip. Without it a chip could plane
 * the whole top level, or cut a side away down to the foot.
 */
function chip(
  solid: Solid, count: number, depth: readonly [number, number], fromY: number, random: Random,
  rise?: readonly [number, number],
): Solid {
  const middle = centroid(solid);
  let result = solid;
  for (let i = 0; i < count; i++) {
    const corners = result.vertices.filter((v) => v.y > fromY);
    const corner = corners[Math.floor(random() * corners.length)];
    if (!corner) break;
    const normal = corner.clone().sub(middle).normalize();
    normal.x += range(random, -0.45, 0.45);
    normal.y += range(random, -0.3, 0.45);
    normal.z += range(random, -0.45, 0.45);
    if (rise) normal.y = clamp(normal.y, ...(rise.map((r) => r * Math.hypot(normal.x, normal.z)) as [number, number]));
    normal.normalize();
    result = cut(result, normal, normal.dot(corner) - range(random, ...depth), 0.02);
  }
  return result;
}

function centroid(solid: Solid): Vector3 {
  const sum = new Vector3();
  for (const v of solid.vertices) sum.addScaledVector(v, 1 / solid.vertices.length);
  return sum;
}

const transformed = (solid: Solid, matrix: Matrix4): Solid => ({
  vertices: solid.vertices.map((v) => v.clone().applyMatrix4(matrix)),
  faces: solid.faces,
});

/** Angular scree wedged around a base. Each block has a tilted break and reaches as deep as the main shape. */
function writeTalus(
  writer: MeshWriter,
  random: Random,
  options: { count: number; radiusX: number; radiusZ: number; size: readonly [number, number]; bottom: number },
): void {
  const turn = random() * Math.PI * 2;
  for (let i = 0; i < options.count; i++) {
    const angle = turn + ((i + range(random, -0.42, 0.42)) / options.count) * Math.PI * 2;
    const away = range(random, 0.84, 1.02);
    const size = mix(...options.size, random() ** 1.6);
    const top = size * range(random, 0.6, 1.35);
    const whole = carveStone(random, {
      halfX: size,
      halfZ: size * range(random, 0.55, 0.95),
      bottom: options.bottom,
      top,
      sides: 5,
      taper: [0.02, 0.42],
      chips: 2,
    });
    const lean = random() * Math.PI * 2;
    const slope = range(random, 0.35, 0.95);
    const plane = new Vector3(Math.cos(lean) * slope, 1, Math.sin(lean) * slope).normalize();
    const stone = chip(cut(whole, plane, plane.y * top * range(random, 0.55, 0.8)), 2, [0.02, 0.07], 0, random, [0.4, 1.5]);
    const matrix = new Matrix4()
      .makeRotationY(random() * Math.PI * 2)
      .setPosition(Math.cos(angle) * options.radiusX * away, 0, Math.sin(angle) * options.radiusZ * away);
    const tone = range(random, 0.4, 0.95);
    writer.solid(transformed(stone, matrix), (p, n, target) =>
      basaltShade(tone * (0.2 + 0.45 * smoothstep(-0.1, top, p.y) + 0.4 * Math.max(0, n.y)), target),
    );
  }
}

// ---------------------------------------------------------------------------------------------
// Rough lava stones: rounded by weather, with a few old break faces
// ---------------------------------------------------------------------------------------------

interface Hull {
  readonly points: Vector3[];
  readonly triangles: readonly number[];
  /** How far each point lies in a crack or a hollow, 0 to 1. */
  readonly recess?: readonly number[];
}

/** Unit spheres of even triangles with shared vertices. `cuts` is the number of parts along each edge. */
const spheres = new Map<number, Hull>();
function unitSphere(cuts: number): Hull {
  let sphere = spheres.get(cuts);
  if (!sphere) {
    const source = new IcosahedronGeometry(1, cuts - 1);
    const position = source.getAttribute('position');
    const ids = new Map<string, number>();
    const points: Vector3[] = [];
    const triangles = Array.from({ length: position.count }, (_, i) => {
      const p = new Vector3().fromBufferAttribute(position, i).normalize();
      const key = `${p.x.toFixed(4)},${p.y.toFixed(4)},${p.z.toFixed(4)}`.replaceAll('-0.0000', '0.0000');
      const id = ids.get(key) ?? points.push(p) - 1;
      ids.set(key, id);
      return id;
    });
    source.dispose();
    sphere = { points, triangles };
    spheres.set(cuts, sphere);
  }
  return sphere;
}

interface RoughStone {
  half: Vector3;
  /** 2 for a small stone, 3 for a large one, 6 for a crag. */
  cuts: number;
  /** Old break faces. */
  breaks: number;
  matrix: Matrix4;
  /** With this, the lower half goes straight down to this height and ends flat. */
  root?: number;
  /** Open joints. The rock on each side of a joint has worn back by its own amount. */
  cracks?: number;
  /** Depth of the broken steps where one lava flow lies on another, as a share of the size. */
  steps?: number;
}

function roughStone(random: Random, { half, cuts, breaks, matrix, root, cracks = 0, steps = 0 }: RoughStone): Hull {
  const sphere = unitSphere(cuts);
  const planes = Array.from({ length: breaks }, (_, i) => {
    const y = 1 - (2 * (i + random())) / breaks;
    const angle = i * 2.39996 + range(random, -0.7, 0.7);
    const flat = Math.sqrt(Math.max(0, 1 - y * y));
    return { normal: new Vector3(Math.cos(angle) * flat, y, Math.sin(angle) * flat), offset: range(random, 0.78, 1.08) };
  });
  const salt = Math.floor(random() * 1e6);
  const turn = cracks > 0 ? random() * Math.PI : 0;
  const joints = Array.from({ length: cracks }, (_, i) => {
    const angle = turn + (i * Math.PI) / cracks + range(random, -0.3, 0.3);
    const normal = new Vector3(Math.cos(angle), range(random, -0.35, 0.35), Math.sin(angle)).normalize();
    return { normal, offset: range(random, -0.3, 0.3), step: range(random, 0.05, 0.13) * (random() < 0.5 ? -1 : 1) };
  });
  // Lava breaks in sharper corners than the small stones that the weather has rolled.
  const edge = steps > 0 ? 22 : 11;
  const recess: number[] = [];
  const points = sphere.points.map((d) => {
    // A soft minimum of a rounded block and its breaks, which meet in worn edges, not in ruled lines.
    let sum = (Math.abs(d.x) ** 3.4 + Math.abs(d.y) ** 3.4 + Math.abs(d.z) ** 3.4) ** (edge / 3.4);
    for (const { normal, offset } of planes) sum += (Math.max(0, normal.dot(d)) / offset) ** edge;
    const lump = noise2(d.x * 1.9 + d.y * 1.3 + 20, d.z * 1.9 - d.y * 1.1 + 20, salt) - 0.5;
    const pit = noise2(d.x * 4.7 - d.y * 2.9 + 50, d.z * 4.7 + d.y * 3.7 + 50, salt + 1) - 0.5;
    let worn = 1 + 0.2 * lump + 0.13 * pit;
    let open = 0;
    for (const { normal, offset, step } of joints) {
      // The joints wander, so that no crack is a ruled line.
      const off = normal.dot(d) - offset + 0.2 * lump;
      const groove = Math.exp(-((off / 0.11) ** 2));
      worn += step * smoothstep(-0.12, 0.12, off) - 0.15 * groove;
      open = Math.max(open, groove);
    }
    if (steps > 0) {
      // Each flow has broken back block by block. The flows dip and swell, so that no step runs level.
      const flow = Math.floor(d.y * 2.6 + 0.9 * lump + 0.35 * d.x + 40);
      const part = Math.floor((Math.atan2(d.z, d.x) / (Math.PI * 2) + 1) * 7 + 1.1 * lump + 0.37 * flow);
      const back = lattice(flow, part, salt + 2);
      worn += steps * (back - 0.5);
      open = Math.max(open, 0.8 * smoothstep(0.6, 0.95, 1 - back));
    }
    recess.push(Math.max(open, smoothstep(0.1, 0.45, -(lump + 0.6 * pit))));
    const p = d.clone().multiplyScalar(sum ** (-1 / edge) * worn).multiply(half).applyMatrix4(matrix);
    if (root !== undefined && d.y < 0) p.y = mix(p.y, root, Math.min(1, -d.y * 1.8));
    return p;
  });
  const hull = { points, triangles: sphere.triangles, recess };
  return root === undefined ? hull : fanUnderside(hull, root);
}

/** Replaces the many triangles of a flat underside, which nobody sees, with one fan from its middle. */
function fanUnderside(hull: Hull & { recess: readonly number[] }, root: number): Hull {
  const flat = (i: number) => hull.points[i]!.y < root + 1e-6;
  const kept: number[] = [];
  const edges = new Map<string, readonly [number, number]>();
  for (let i = 0; i < hull.triangles.length; i += 3) {
    const corners = hull.triangles.slice(i, i + 3) as [number, number, number];
    if (!corners.every(flat)) {
      kept.push(...corners);
      continue;
    }
    corners.forEach((a, k) => {
      const b = corners[(k + 1) % 3]!;
      // An edge between two triangles of the underside goes away. Only the outline stays.
      if (!edges.delete(`${b}:${a}`)) edges.set(`${a}:${b}`, [a, b]);
    });
  }
  const outline = [...edges.values()];
  const middle = new Vector3();
  for (const [a] of outline) middle.addScaledVector(hull.points[a]!, 1 / outline.length);
  const opens = outline.every(([a, b]) => {
    const [p, q] = [hull.points[a]!, hull.points[b]!];
    return (p.z - middle.z) * (q.x - middle.x) - (p.x - middle.x) * (q.z - middle.z) < -1e-6;
  });
  if (outline.length < 3 || !opens) return hull;
  const center = hull.points.length;
  return {
    points: [...hull.points, middle],
    triangles: [...kept, ...outline.flatMap(([a, b]) => [center, a, b])],
    recess: [...hull.recess, 0],
  };
}

// ---------------------------------------------------------------------------------------------
// Cairn (varða)
// ---------------------------------------------------------------------------------------------

export interface CairnGeometryOptions {
  seed?: number;
  /** Rough courses of stone, 5 to 8. */
  slabs?: number;
}

const CAIRN_DEPTH = 0.62;

/**
 * A weathered route cairn about 1.7 m tall: a wide mound of rough lava stones and thin scree plates, wedged
 * over a dark core. It stands plumb, so its base goes deep enough to stay 0.15 m in the ground on a 25°
 * slope. Moss darkens the foot. Snow stays only in the recesses between the stones.
 */
export function buildCairnGeometry(options: CairnGeometryOptions = {}): BufferGeometry {
  const seed = options.seed ?? 1;
  const random = createRandom(seed);
  const count = clamp(Math.round(options.slabs ?? 7), 5, 8);
  const writer = new MeshWriter();
  const lean = random() * Math.PI * 2;
  const tall = 1.48;
  /** The mound leans a little and is not round. */
  const middle = (y: number) => new Vector2(Math.cos(lean), Math.sin(lean)).multiplyScalar(0.05 * Math.max(0, y));
  const outline = (y: number, angle: number) =>
    mix(0.74, 0.19, clamp(y / tall, 0, 1) ** 0.82) *
    (0.86 + 0.3 * noise2(Math.cos(angle) * 1.2 + y * 0.9 + 20, Math.sin(angle) * 1.2 + 20, seed + 3));

  const lay = (hull: Hull, exposed = false) => {
    const tone = range(random, 0.5, 1);
    const salt = Math.floor(random() * 1e6);
    writer.creased(hull, (p, n, target) => {
      const axis = middle(p.y);
      const [x, z] = [p.x - axis.x, p.z - axis.y];
      // Metres outside the face of the mound. Negative is in a recess.
      const out = Math.hypot(x, z) - outline(p.y, Math.atan2(z, x));
      const open = exposed ? 1 : smoothstep(-0.2, 0.03, out);
      const grain = noise2(p.x * 9 + p.y * 7 + 60, p.z * 9 - p.y * 5 + 60, salt);
      const under = n.y < -0.25 ? 0.45 : 1;
      basaltShade((tone * (0.3 + 0.32 * grain) + 0.34 * Math.max(0, n.y)) * mix(0.12, 1, open) * under, target);
      target.lerp(BASALT_EDGE, 0.5 * open * smoothstep(0.55, 0.85, grain) * smoothstep(0, 0.5, n.y));
      const damp = smoothstep(0.62, 0.05, p.y) * smoothstep(0.3, 0.62, noise2(p.x * 4 + 80, p.z * 4 + p.y * 3 + 80, seed + 5));
      target.lerp(MOSS_DARK, 0.75 * damp);
      if (exposed) return;
      const kept = smoothstep(0.34, 0.6, noise2(p.x * 3.4 + 30, p.z * 3.4 + p.y * 2 + 30, seed + 11));
      target.lerp(SNOW_LIT, 0.8 * kept * smoothstep(0.02, -0.05, out) * smoothstep(0.62, 0.9, n.y));
    });
  };
  /** A stone in the face of the mound. `out` moves it away from the middle. */
  const put = (angle: number, y: number, half: Vector3, out: number, cuts: number, tilt: number, root?: number) => {
    const axis = middle(y);
    const away = outline(y, angle) - half.z * 0.62 + out;
    // X is along the face, Z is outward. The stones lean into the mound, each by its own amount.
    const turn = new Quaternion()
      .setFromAxisAngle(UP, Math.PI / 2 - angle + range(random, -0.32, 0.32))
      .multiply(new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), range(random, -tilt, tilt * 0.5)))
      .multiply(new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), range(random, -tilt, tilt)));
    const at = new Vector3(axis.x + Math.cos(angle) * away, y, axis.y + Math.sin(angle) * away);
    lay(roughStone(random, { half, cuts, breaks: 9, matrix: new Matrix4().compose(at, turn, new Vector3(1, 1, 1)), root }));
  };

  // The core closes the gaps, so that no light passes through the mound.
  lay(
    roughStone(random, {
      half: new Vector3(0.36, 1.02, 0.36), cuts: 3, breaks: 5, matrix: new Matrix4().makeTranslation(0, 0.3, 0), root: -CAIRN_DEPTH,
    }),
  );
  const heights = Array.from({ length: count }, (_, i) => mix(1.25, 0.8, i / (count - 1)) * range(random, 0.82, 1.2));
  const scale = tall / heights.reduce((sum, h) => sum + h, 0);
  let floor = 0;
  let turn = random() * Math.PI * 2;
  heights.forEach((raw, i) => {
    const height = raw * scale;
    const around = Math.PI * 2 * outline(floor + height / 2, 0);
    const stones = Math.max(3, Math.round(around / 0.5));
    turn += Math.PI / stones + range(random, -0.3, 0.3);
    // Uneven widths, so that the joints do not line up from course to course.
    const widths = Array.from({ length: stones }, () => range(random, 0.6, 1.4));
    const total = widths.reduce((sum, w) => sum + w, 0);
    let from = 0;
    for (const width of widths) {
      const share = width / total;
      const angle = turn + (from + share / 2) * Math.PI * 2;
      from += share;
      const along = Math.min(around * share * 0.56, 0.3);
      const deep = range(random, 0.15, 0.22) * mix(1.15, 0.8, i / count);
      if (i > 1 && random() < 0.16) {
        // Two thin plates of scree in the place of one stone. The upper one reaches out.
        const thin = height * range(random, 0.26, 0.32);
        put(angle, floor + height * 0.25, new Vector3(along, thin, deep), 0, 2, 0.12);
        put(angle + 0.1, floor + height * 0.76, new Vector3(along * 0.95, thin, deep * 1.15), range(random, 0.02, 0.07), 2, 0.16);
      } else {
        const y = floor + height * range(random, 0.36, 0.64);
        const tallness = height * range(random, 0.52, 0.74);
        const cuts = along > 0.2 ? 3 : 2;
        put(angle, y, new Vector3(along, tallness, deep), range(random, -0.05, 0.05), cuts, 0.26, i === 0 ? -CAIRN_DEPTH : undefined);
      }
    }
    floor += height;
  });
  // Small stones wedged into the joints.
  for (let i = 0; i < 9; i++) {
    const size = range(random, 0.05, 0.1);
    const y = mix(0.18, tall * 0.86, (i + random()) / 9);
    put(random() * Math.PI * 2, y, new Vector3(size * 1.3, size * 0.8, size), 0.01, 2, 0.6);
  }
  // Fallen stones at the foot.
  for (let i = 0; i < 5; i++) {
    const size = range(random, 0.1, 0.19);
    const half = new Vector3(size * 1.2, size * range(random, 0.6, 0.95), size);
    put(turn + ((i + random() * 0.8) / 5) * Math.PI * 2, size * 0.15, half, size * 0.9, 2, 0.3, -CAIRN_DEPTH);
  }
  // The top stone is bare, because the wind keeps it clean.
  const top = middle(tall);
  const cap = new Quaternion()
    .setFromAxisAngle(new Vector3(Math.cos(lean * 3), 0, Math.sin(lean * 3)), range(random, 0.08, 0.22))
    .multiply(new Quaternion().setFromAxisAngle(UP, random() * 6));
  const capHalf = new Vector3(range(random, 0.17, 0.22), range(random, 0.16, 0.2), range(random, 0.12, 0.16));
  const capAt = new Vector3(top.x, tall + capHalf.y * 0.55, top.y);
  lay(roughStone(random, { half: capHalf, cuts: 3, breaks: 9, matrix: new Matrix4().compose(capAt, cap, new Vector3(1, 1, 1)) }), true);
  return writer.build('cairn');
}

// ---------------------------------------------------------------------------------------------
// Columnar basalt
// ---------------------------------------------------------------------------------------------

export interface BasaltClusterOptions {
  seed?: number;
  /** Fused columns, 5 to 9. */
  columns?: number;
  /** Lowest and highest column top above the ground, in metres. */
  height?: readonly [number, number];
}

export interface BasaltColumn {
  readonly sides: number;
  /** Diameter of the circle with the same area, in metres. */
  readonly diameter: number;
  readonly height: number;
}

const BASALT_DEPTH = 1.25;
const COLUMN_SPACING = 0.6;

/**
 * Columns are the cells of one cooling pattern, so neighbours share their faces as they do at
 * Reynisfjara. Frost has split them into worn drums with ragged tops, and scree lies around the foot.
 * The measured columns are in `geometry.userData.columns`.
 */
export function buildBasaltClusterGeometry(options: BasaltClusterOptions = {}): BufferGeometry {
  const random = createRandom(options.seed ?? 1);
  const count = clamp(Math.round(options.columns ?? 8), 5, 9);
  const [low, high] = options.height ?? [1.3, 4.7];
  const cells = coolingPattern(random, count);
  const writer = new MeshWriter();
  const columns: BasaltColumn[] = [];
  // Nearly plumb, so that two clusters set tall end to tall end do not part at the top.
  const lean = new Vector2(range(random, -0.03, 0.005), range(random, -0.025, 0.025));
  // Low outcrops are old stumps, so the frost has broken them more.
  const decay = high < 3 ? 1.7 : 1;

  const along = cells.map(({ center }) => center.x + center.y * 0.55);
  const first = Math.min(...along);
  const last = Math.max(...along);
  cells.forEach(({ outline, center }, i) => {
    // The tops fall along the outcrop, but frost has broken many columns short, each at its own height.
    const t = (along[i]! - first) / (last - first);
    const broken = t > 0 && t < 1 ? range(random, -0.34, 0.16) * (high - low) : 0;
    const stepped = mix(high, low, smoothstep(0.12, 1, t)) + broken;
    const height = clamp(stepped, low + 0.2, high);
    const diameter = 2 * Math.sqrt(polygonArea(outline) / Math.PI);
    columns.push({ sides: outline.length, diameter, height: writeColumn(writer, random, outline, center, height, lean, decay) });
  });

  const box = new Vector2();
  for (const { outline } of cells) for (const p of outline) box.max(new Vector2(Math.abs(p.x), Math.abs(p.y)));
  writeTalus(writer, random, {
    count: 8,
    radiusX: box.x,
    radiusZ: box.y,
    size: [0.14, 0.42],
    bottom: -BASALT_DEPTH,
  });

  const geometry = writer.build('basalt-cluster');
  geometry.userData.columns = columns;
  return geometry;
}

function polygonArea(outline: readonly Vector2[]): number {
  let area = 0;
  outline.forEach((a, i) => (area += a.cross(outline[(i + 1) % outline.length]!)));
  return Math.abs(area) / 2;
}

interface Cell {
  /** Anticlockwise in the X-Z plane as seen with X right and Z up. */
  outline: Vector2[];
  center: Vector2;
}

/** Voronoi cells of a slightly irregular hexagonal grid: 5 and 6 sided, all about one size. */
function coolingPattern(random: Random, count: number): Cell[] {
  for (let attempt = 0; ; attempt++) {
    const jitter = COLUMN_SPACING * Math.max(0, 0.17 - attempt * 0.012);
    const sites: Vector2[] = [];
    for (let row = -5; row <= 5; row++) {
      for (let column = -6; column <= 6; column++) {
        sites.push(
          new Vector2(
            (column + (row & 1) / 2) * COLUMN_SPACING + range(random, -jitter, jitter),
            row * COLUMN_SPACING * 0.866 + range(random, -jitter, jitter),
          ),
        );
      }
    }
    // The outcrop is longer than it is deep.
    const rank = (p: Vector2) => Math.hypot(p.x * 0.72, p.y * 1.15);
    const chosen = [...sites].sort((a, b) => rank(a) - rank(b)).slice(0, count);
    const outlines = chosen.map((site) => tidyOutline(voronoiCell(site, sites)));
    if (outlines.some((outline) => outline.length < 5) && attempt < 14) continue;

    const middle = new Vector2();
    const points = outlines.flat();
    middle.x = (Math.min(...points.map((p) => p.x)) + Math.max(...points.map((p) => p.x))) / 2;
    middle.y = (Math.min(...points.map((p) => p.y)) + Math.max(...points.map((p) => p.y))) / 2;
    return outlines.map((outline, i) => {
      const center = chosen[i]!.clone().sub(middle);
      // The small shrink leaves a dark joint between columns.
      return {
        center,
        outline: outline.map((p) => p.clone().sub(middle).sub(center).multiplyScalar(0.975).add(center)),
      };
    });
  }
}

function voronoiCell(site: Vector2, sites: readonly Vector2[]): Vector2[] {
  const r = COLUMN_SPACING * 2;
  let cell = [new Vector2(-r, -r), new Vector2(r, -r), new Vector2(r, r), new Vector2(-r, r)].map((p) => p.add(site));
  for (const other of sites) {
    if (other === site || other.distanceTo(site) > r * 2) continue;
    const normal = other.clone().sub(site);
    const offset = normal.dot(other.clone().add(site).multiplyScalar(0.5));
    const next: Vector2[] = [];
    cell.forEach((a, i) => {
      const b = cell[(i + 1) % cell.length]!;
      const da = normal.dot(a) - offset;
      const db = normal.dot(b) - offset;
      if (da <= 0) next.push(a);
      if (da <= 0 !== db <= 0) next.push(a.clone().lerp(b, da / (da - db)));
    });
    cell = next;
  }
  return cell;
}

/** Merges the shortest edges until at most six sides remain and none is a sliver. */
function tidyOutline(outline: Vector2[]): Vector2[] {
  const result = [...outline];
  while (result.length > 3) {
    const lengths = result.map((p, i) => p.distanceTo(result[(i + 1) % result.length]!));
    const shortest = Math.min(...lengths);
    if (shortest > 0.09 && result.length <= 6) break;
    const i = lengths.indexOf(shortest);
    const j = (i + 1) % result.length;
    result[i] = result[i]!.clone().lerp(result[j]!, 0.5);
    result.splice(j, 1);
  }
  return result;
}

/** An upright prism on an outline that is anticlockwise in the X-Z plane. */
function prism(outline: readonly Vector2[], bottom: number, top: number): Solid {
  const n = outline.length;
  const ring = outline.map((_, i) => i);
  return {
    vertices: [bottom, top].flatMap((y) => outline.map((p) => new Vector3(p.x, y, p.y))),
    faces: [ring, ring.map((i) => 2 * n - 1 - i), ...ring.map((i) => [(i + 1) % n, i, n + i, n + ((i + 1) % n)])],
  };
}

/** Writes one weathered column and returns its height. */
function writeColumn(
  writer: MeshWriter,
  random: Random,
  outline: readonly Vector2[],
  center: Vector2,
  height: number,
  lean: Vector2,
  decay: number,
): number {
  const tone = range(random, 0.55, 1);
  const joints = [-BASALT_DEPTH];
  // The top drum is long enough for its breaks. A cut through the joint would bare the flat drum below.
  for (let y = range(random, 0.25, 0.8); y < height - 0.36 * decay - 0.2; y += range(random, 0.42, 1.25)) joints.push(y);
  joints.push(height);

  let peak = 0;
  for (let k = 1; k < joints.length; k++) {
    const bottom = joints[k - 1]!;
    const top = joints[k]!;
    const crown = k === joints.length - 1;
    // Frost has worn each drum by its own amount and has moved it a little out of line.
    const wear = k === 1 ? 1 : range(random, 0.92, 0.99);
    const turn = k === 1 ? 0 : range(random, -0.05, 0.05);
    const shift = k === 1 ? new Vector2() : new Vector2(range(random, -0.02, 0.02), range(random, -0.02, 0.02));
    shift.addScaledVector(lean, Math.max(0, bottom));
    const ring = outline.map((p) => p.clone().sub(center).multiplyScalar(wear).rotateAround(new Vector2(), turn).add(center).add(shift));
    let drum = prism(ring, k === 1 ? bottom : bottom - 0.015, top);
    if (crown) {
      // Two or three old breaks at different angles leave a ragged top. The first one takes the whole lid.
      const breaks = random() < 0.45 ? 3 : 2;
      const first = random() * Math.PI * 2;
      for (let b = 0; b < breaks; b++) {
        const angle = first + b * range(random, 1.5, 2.6);
        const slope = Math.min(1.5, decay * (b === 0 ? range(random, 0.12, 0.42) : range(random, 0.5, 1.3)));
        const normal = new Vector3(Math.cos(angle) * slope, 1, Math.sin(angle) * slope).normalize();
        const from = new Vector3(center.x + shift.x, top + (b === 0 ? -0.34 * slope : 0.09 * slope - 0.12), center.y + shift.y);
        // `cut` returns its input when it would leave a sliver. A lower break then gives clean faces.
        for (let tries = 0; tries < 12; tries++) {
          const broken = cut(drum, normal, normal.dot(from) - tries * 0.012, tries < 8 ? 0.012 : 0.003);
          if (broken === drum) continue;
          drum = broken;
          break;
        }
      }
      drum = chip(drum, Math.round(5 * decay), [0.03 * decay, 0.11 * decay], top - 0.4, random, [0.7, 1.4]);
      peak = Math.max(...drum.vertices.map((v) => v.y));
    } else {
      drum = chip(drum, random() < 0.6 ? 2 : 1, [0.02, 0.09 * decay], top - 0.02, random, [0.6, 1.5]);
    }

    const drumTone = tone * range(random, 0.82, 1);
    for (const face of drum.faces) {
      const points = facePoints(drum, face);
      const faceTone = range(random, 0.78, 1);
      // Breaks are smaller than the old walls, and they catch more light.
      const fresh = points.every((p) => p.distanceTo(points[0]!) < 0.34) ? 0.16 : 0;
      writer.facet(points, (p, n, target) => {
        // Faces that look at the middle of the outcrop are closed in by their neighbours.
        const outward = clamp(0.5 + (n.x * p.x + n.z * p.z) * 0.7, 0, 1);
        const ground = mix(0.35, 1, smoothstep(-0.1, 0.9, p.y));
        const wall = drumTone * faceTone * ground * mix(0.35, 0.85, outward);
        const lid = 0.4 * Math.max(0, n.y) * mix(0.6, 1, noise2(p.x * 4 + 30, p.z * 4 + 30, 7));
        basaltShade((wall * mix(1, 0.6, Math.max(0, n.y)) + lid + fresh * ground) * (n.y < -0.5 ? 0.2 : 1), target);
      });
    }
  }
  return peak;
}

// ---------------------------------------------------------------------------------------------
// Moss hummock (Racomitrium lanuginosum)
// ---------------------------------------------------------------------------------------------

export interface MossHummockOptions {
  seed?: number;
  /** Cushions that merge into the hummock, 6 to 14. */
  lobes?: number;
}

/** Deep, so that the smallest hummock is well in the ground and keeps its full height above it. */
const MOSS_DEPTH = 0.9;

/**
 * Woolly fringe moss over broken lava, about 1.5 m wide and 0.35 m tall. Large cushions merge into the
 * hummock, small tufts cover them, and dark rock shows between and below.
 */
export function buildMossHummockGeometry(options: MossHummockOptions = {}): BufferGeometry {
  const seed = options.seed ?? 1;
  const random = createRandom(seed);
  const count = clamp(Math.round(options.lobes ?? 11), 6, 14);
  const segments = 32;
  const bands = 8;

  // The origin is inside every cushion, so each direction leaves the surface once.
  const turn = random() * Math.PI * 2;
  const lobes = Array.from({ length: count }, (_, i) => {
    // Low cushions around the edge, then a few higher ones, then one on top.
    const outer = i < Math.ceil(count * 0.62);
    const angle = turn + (i + range(random, -0.38, 0.38)) * (outer ? (Math.PI * 2) / Math.ceil(count * 0.62) : 2.4);
    const away = i === count - 1 ? 0.06 : outer ? range(random, 0.34, 0.64) : range(random, 0.22, 0.38);
    const center = new Vector3(Math.cos(angle) * away * 1.12, outer ? range(random, 0, 0.1) : range(random, 0.26, 0.42), Math.sin(angle) * away);
    return { center, radius: center.length() + range(random, 0.04, 0.18) };
  });
  const reach = (direction: Vector3) => {
    const exits = lobes
      .map(({ center, radius }) => {
        const b = direction.dot(center);
        return b + Math.sqrt(b * b - center.lengthSq() + radius * radius);
      })
      .sort((a, b) => b - a);
    const sum = exits.reduce((total, t) => total + t ** 26, 0);
    // Zero where two cushions meet.
    return { distance: sum ** (1 / 26), crease: smoothstep(0, 0.12, exits[0]! / exits[1]! - 1) };
  };
  // Tufts: uneven cells over the dome, each with its own height.
  const tufts = Array.from({ length: 44 }, (_, i) => {
    const y = 1 - (i + random()) / 44;
    const angle = i * 2.39996 + range(random, -0.5, 0.5);
    const flat = Math.sqrt(1 - y * y);
    return { at: new Vector3(Math.cos(angle) * flat, y, Math.sin(angle) * flat), lift: range(random, 0.4, 1) };
  });
  /** 1 on the crown of a tuft, 0 in the gap between tufts. */
  const tuftAt = (direction: Vector3) => {
    let first = Infinity;
    let second = Infinity;
    let lift = 0;
    for (const tuft of tufts) {
      const d = tuft.at.distanceTo(direction);
      if (d < first) [second, first, lift] = [first, d, tuft.lift];
      else if (d < second) second = d;
    }
    return { crown: smoothstep(0, 0.2, second - first), lift };
  };

  const points: Vector3[] = [];
  const creases: number[] = [];
  const arc: number[] = [];
  const place = (polar: number, angle: number) => {
    const direction = new Vector3(Math.sin(polar) * Math.cos(angle), Math.cos(polar), Math.sin(polar) * Math.sin(angle));
    const { distance, crease } = reach(direction);
    const { crown, lift } = tuftAt(direction);
    const rough = 0.1 * (noise2(direction.x * 5 + 40, direction.z * 5 + direction.y * 3 + 40, seed) - 0.5);
    const swell = 0.86 + 0.06 * crease + 0.2 * crown * lift + rough;
    points.push(direction.multiplyScalar(distance * swell));
    points[points.length - 1]!.y *= 0.5;
    creases.push(Math.min(crown, 0.35 + 0.65 * crease) * mix(0.7, 1, lift));
  };
  place(0, 0);
  arc.push(0);
  for (let band = 1; band <= bands; band++) {
    for (let i = 0; i < segments; i++) {
      // Every second ring is turned by half a step, so that no spokes show.
      place((band / bands) * (Math.PI / 2), ((i + (band % 2) * 0.5) / segments) * Math.PI * 2);
      const index = points.length - 1;
      const inner = band === 1 ? 0 : index - segments;
      arc.push(arc[inner]! + points[index]!.distanceTo(points[inner]!));
    }
  }
  // The skirt turns under, into the ground.
  const rim = points.length - segments;
  for (let i = 0; i < segments; i++) {
    const p = points[rim + i]!;
    points.push(new Vector3(p.x * 0.96, -MOSS_DEPTH, p.z * 0.96));
    creases.push(0);
    arc.push(arc[rim + i]! + MOSS_DEPTH);
  }

  const triangles: number[] = [];
  for (let i = 0; i < segments; i++) triangles.push(0, 1 + ((i + 1) % segments), 1 + i);
  for (let band = 0; band < bands; band++) {
    const a = 1 + band * segments;
    const b = a + segments;
    // Rings with an odd number are half a step ahead. The last band is the skirt, which has no turn.
    const ahead = (band + 1) % 2 === 1 && band < bands - 1;
    for (let i = 0; i < segments; i++) {
      const j = (i + 1) % segments;
      if (ahead) triangles.push(a + i, b + j, b + i, a + i, a + j, b + j);
      else triangles.push(a + i, a + j, b + i, a + j, b + j, b + i);
    }
  }

  const creaseAt = new Map(points.map((p, i) => [p, creases[i]!]));
  const writer = new MeshWriter();
  writer.smooth(
    points,
    triangles,
    (p, n, target) => {
      const crown = creaseAt.get(p)!;
      const patch = noise2(p.x * 3.1 + 20, p.z * 3.1 + 20, seed + 7);
      const light = 0.62 * crown + 0.2 * Math.max(0, n.y) + 0.36 * (patch - 0.4);
      target.lerpColors(MOSS_DARK, MOSS_LIGHT, clamp(light, 0, 1));
      // Rime sits on the tips of the highest tufts only.
      target.lerp(MOSS_RIME, 0.85 * smoothstep(0.62, 0.95, crown) * smoothstep(0.35, 0.85, n.y) * smoothstep(0.35, 0.7, patch));
      // Lava shows low on the sides, in worn patches and deep between the tufts.
      const worn = smoothstep(0.66, 0.84, noise2(p.x * 2.3 + 60, p.z * 2.3 + 60, seed + 19));
      const deep = 0.5 * (1 - smoothstep(0.02, 0.2, crown)) * smoothstep(0.3, 0.12, p.y);
      const bare = Math.max(0.9 * smoothstep(0.11, -0.02, p.y - 0.1 * patch), 0.7 * worn, deep);
      target.lerp(basaltShade(0.3, mixColor), bare);
    },
    // Unrolled from the top, so the texture does not stretch down the sides.
    (p, i) => {
      const flat = Math.hypot(p.x, p.z);
      return flat < 1e-6 ? [0, 0] : [(p.x / flat) * arc[i]!, (p.z / flat) * arc[i]!];
    },
  );
  // The outline is not convex, so the underside is a fan from its middle.
  const under: number[] = [];
  for (let i = 0; i < segments; i++) under.push(0, 1 + i, 1 + ((i + 1) % segments));
  writer.smooth([new Vector3(0, -MOSS_DEPTH, 0), ...points.slice(-segments)], under, (_p, _n, target) =>
    basaltShade(0, target),
  );

  // Corners of the lava below break through the foot of the moss.
  const rocks = 2;
  for (let i = 0; i < rocks; i++) {
    const angle = turn + ((i + range(random, -0.35, 0.35)) / rocks) * Math.PI * 2;
    const rim = points[1 + (bands - 1) * segments + (Math.floor((angle / (Math.PI * 2)) * segments) % segments)]!;
    const size = range(random, 0.13, 0.24);
    const top = size * range(random, 0.7, 1.1);
    const stone = carveStone(random, { halfX: size, halfZ: size * 0.75, bottom: -MOSS_DEPTH, top, sides: 5, taper: [0.05, 0.4], chips: 1 });
    const matrix = new Matrix4().makeRotationY(random() * 6).setPosition(rim.x * 0.95, 0, rim.z * 0.95);
    writer.solid(transformed(stone, matrix), (p, n, target) =>
      basaltShade(0.1 + 0.4 * smoothstep(-0.05, top, p.y) + 0.3 * Math.max(0, n.y), target),
    );
  }
  return writer.build('moss-hummock');
}

// ---------------------------------------------------------------------------------------------
// Lava crag and talus
// ---------------------------------------------------------------------------------------------

export interface ErraticBoulderOptions {
  seed?: number;
  /** One weathered crag with its fallen stones, or a low spill of stones only. */
  form?: 'crag' | 'talus';
}

const ERRATIC_DEPTH = 0.8;

/**
 * Weathered lava, never one block alone. A crag about 1.3 m tall has open joints and three to five fallen
 * stones wedged around its foot. A talus is a low spill of six or seven stones, longest along X. All stones
 * go down to one flat underside. Frost stays in the cracks, between the stones and low on the lee side (+Z).
 * The tops are bare, because the wind keeps them clean.
 */
export function buildErraticBoulderGeometry(options: ErraticBoulderOptions = {}): BufferGeometry {
  const seed = options.seed ?? 1;
  const random = createRandom(seed);
  const writer = new MeshWriter();
  const crag = options.form !== 'talus';

  /** `inward` points from a fallen stone to the middle of the cluster. */
  const lay = (stone: RoughStone, inward?: Vector3) => {
    const hull = roughStone(random, stone);
    const at = originOf(stone.matrix);
    const peak = Math.max(...hull.points.map((p) => p.y));
    const recess = new Map(hull.points.map((p, i) => [p, hull.recess![i]!]));
    const tone = range(random, 0.6, 1);
    const salt = Math.floor(random() * 1e6);
    writer.creased(hull, (p, n, target) => {
      const grain = noise2(p.x * 8 + p.y * 6 + 60, p.z * 8 - p.y * 5 + 60, salt);
      const patch = noise2(p.x * 2.3 + p.y * 1.7 + 60, p.z * 2.3 - p.y * 1.4 + 60, salt + 1);
      const hollow = recess.get(p)!;
      // Fallen stones shade each other on the inner side.
      const inner = inward ? smoothstep(0, 0.8, (inward.x * (p.x - at.x) + inward.z * (p.z - at.z)) / stone.half.x) : 0;
      const open = (1 - 0.72 * hollow) * mix(0.4, 1, smoothstep(-0.1, 0.35, p.y)) * (1 - 0.35 * inner);
      const sky = Math.max(0, n.y);
      basaltShade((tone * (0.34 + 0.4 * grain) + 0.36 * sky) * open * (n.y < -0.25 ? 0.45 : 1), target);
      target.lerp(LAVA_WORN, 0.42 * open * smoothstep(0.35, 0.75, 0.5 * grain + 0.5 * patch) * smoothstep(-0.1, 0.7, n.y));
      const tucked = Math.max(smoothstep(0.3, 0.75, hollow), smoothstep(0.35, 0.9, inner));
      target.lerp(SNOW_LIT, frost(p, n, tucked, peak, seed));
    }, 0.74, 0.35);
  };
  const upright = (yaw: number, tilt: number, at: Vector3) => {
    const lean = random() * Math.PI * 2;
    const turn = new Quaternion()
      .setFromAxisAngle(new Vector3(Math.cos(lean), 0, Math.sin(lean)), tilt)
      .multiply(new Quaternion().setFromAxisAngle(UP, yaw));
    return new Matrix4().compose(at, turn, new Vector3(1, 1, 1));
  };

  const body = crag
    ? new Vector3(range(random, 0.92, 1.06), range(random, 1.02, 1.2), range(random, 0.74, 0.88))
    : new Vector3(range(random, 0.5, 0.62), range(random, 0.42, 0.52), range(random, 0.38, 0.46));
  const place = crag ? new Vector3(0, 0.2, 0) : new Vector3(range(random, -0.3, 0.3), 0.1, range(random, -0.1, 0.1));
  lay({
    half: body,
    cuts: crag ? 6 : 3,
    breaks: crag ? 11 : 8,
    cracks: crag ? 3 : 1,
    steps: crag ? 0.26 : 0.16,
    matrix: upright(crag ? range(random, -0.4, 0.4) : random() * Math.PI, range(random, 0.05, 0.2), place),
    root: -ERRATIC_DEPTH,
  });

  // Each stone leans on the ones beside it, from knee height down to ankle height.
  const count = crag ? 3 + Math.floor(random() * 3) : 5 + Math.floor(random() * 2);
  const [spreadX, spreadZ] = crag ? [body.x * 1.02, body.z * 1.06] : [0.86, 0.5];
  const turn = random() * Math.PI * 2;
  for (let i = 0; i < count; i++) {
    const angle = turn + ((i + range(random, -0.3, 0.3)) / count) * Math.PI * 2;
    const size = mix(crag ? 0.4 : 0.36, 0.17, (i + 0.6 * random()) / count);
    const away = crag ? range(random, 0.9, 1.1) : range(random, 0.75, 1);
    const at = new Vector3(Math.cos(angle) * spreadX * away, size * range(random, 0.05, 0.3), Math.sin(angle) * spreadZ * away);
    const half = new Vector3(size * range(random, 1, 1.35), size * range(random, 0.75, 1.15), size * range(random, 0.75, 1));
    const inward = new Vector3(place.x - at.x, 0, place.z - at.z).normalize();
    const matrix = upright(random() * Math.PI, range(random, 0.1, 0.45), at);
    lay({ half, cuts: i < (crag ? 2 : 1) ? 3 : 2, breaks: 9, steps: 0.12, matrix, root: -ERRATIC_DEPTH }, inward);
  }
  return writer.build('erratic-boulder');
}

/** Share of frost, 0 to 1: a thin, broken dust in sheltered places, and none on a top or on a wall. */
function frost(p: Vector3, n: Vector3, tucked: number, peak: number, seed: number): number {
  const broad = noise2(p.x * 3.1 + 40, p.z * 3.1 + p.y * 1.7 + 40, seed + 21);
  const fine = noise2(p.x * 11 + 70, p.z * 11 + p.y * 7 + 70, seed + 22);
  const lee = 0.55 * smoothstep(0.1, 0.6, p.z) * smoothstep(0.75, 0.45, p.y / peak);
  const cover = smoothstep(0.47, 0.72, 0.5 * broad + 0.5 * fine) * Math.max(tucked, lee);
  return 0.62 * cover * smoothstep(0.42, 0.75, n.y) * smoothstep(0.02, 0.14, p.y) * smoothstep(0.94, 0.8, p.y / peak);
}

// ---------------------------------------------------------------------------------------------
// Snow drift
// ---------------------------------------------------------------------------------------------

export interface SnowDriftOptions {
  seed?: number;
}

/** One drift in the mesh of all placed drifts, listed in `geometry.userData.drifts`. */
export interface PlacedDrift {
  /** The rock that holds the snow. */
  readonly rock: GroundPoint;
  /** Where the snow meets the lee wall of that rock. */
  readonly contact: GroundPoint;
  /** Vertices of the upper surface in the merged geometry. The outer ring is the last `ring` of them. */
  readonly start: number;
  readonly count: number;
  readonly ring: number;
}

/** Depth of the outer edge below the ground, in metres. */
const DRIFT_DEPTH = 0.45;
/** The snow ends at this share of the way out. The rest is a skirt that dives into the ground. */
const DRIFT_SHORE = 0.65;
/** Distance between the vertices of the drawn ground on the ridge, in metres. */
const GROUND_CELL = 1.2;
/** Largest bulge in the ground, in metres, that a drift can cover. */
const DRIFT_ROUGHNESS = 0.09;
/** Lowest drift worth its triangles, in metres. */
const DRIFT_LEAST = 0.11;
/** Snow is no obstacle, so a drift may reach nearer to the middle of the route than rock, in metres. */
const DRIFT_CLEARANCE = 1.6;
/** Lengths to try for a drift. A short pocket still fits where a long one would cross the path. */
const DRIFT_LENGTHS = [1, 0.75, 0.55, 0.4];
const DRIFT_RAYS = 28;
const DRIFT_RINGS = [0.1, 0.22, 0.34, 0.45, 0.54, 0.61, 0.69, 0.81, 1];
/** Index of the first ring below the ground. */
const DRIFT_BRINK = DRIFT_RINGS.findIndex((share) => share > DRIFT_SHORE);

interface DriftShape {
  /** Y is the height above the ground. The middle comes first, then the rings from the inside out. */
  readonly points: readonly Vector3[];
  /** Depth in a wind flute, 0 to 1, for each point. */
  readonly flutes: readonly number[];
  readonly triangles: readonly number[];
  readonly seed: number;
}

/**
 * Snow in the lee of a rock of radius 1 at the origin. It is deepest against the rock at (0, 0, 1) and
 * thins in uneven tongues downwind, to +Z. The rock cuts off the upwind part. No part has a wall: the
 * surface reaches the ground at a few degrees and goes on below it as a wide skirt.
 */
function driftShape(seed: number): DriftShape {
  const random = createRandom(seed);
  const side = random() < 0.5 ? -1 : 1;
  const tongues = [
    { at: side * range(random, 0.12, 0.34), width: 0.34, length: range(random, 1, 1.4) },
    { at: -side * range(random, 0.55, 0.8), width: 0.24, length: range(random, 0.2, 0.45) },
    { at: side * range(random, 0.95, 1.2), width: 0.2, length: range(random, 0.15, 0.4) },
  ];
  const reach = (angle: number) => {
    const [x, z] = [Math.sin(angle), Math.cos(angle)];
    let length = 1 / Math.hypot(x / 1.45, z / (z > 0 ? 1.35 : 0.8));
    for (const { at, width, length: more } of tongues) length += more * Math.exp(-(((angle - at) / width) ** 2));
    return length * (0.9 + 0.2 * noise2(x * 2.4 + 20, z * 2.4 + 20, seed));
  };

  const points = [new Vector3(0, 0, 1)];
  const flutes = [0];
  const place = (share: number, angle: number) => {
    const away = share * reach(angle);
    const x = Math.sin(angle) * away;
    const z = 1 + Math.cos(angle) * away;
    const flute = noise2(x * 5.5 + 50, z * 0.9 + 50, seed + 5);
    const ripple = 0.5 + 0.5 * Math.sin(z * 8.5 + 3.2 * noise2(x * 2.2 + 12, z * 0.8 + 12, seed + 6));
    const inner = 1 - share / DRIFT_SHORE;
    const carved = 4 * Math.max(0, inner) * Math.min(1, 1 - inner);
    const skirt = (share - DRIFT_SHORE) / (1 - DRIFT_SHORE);
    const height =
      inner > 0
        ? (0.44 * smoothstep(0, 1, inner) + 0.05 * inner) *
          mix(1, 0.8 + 0.4 * noise2(x * 1.6 + 9, z * 1.6 + 9, seed + 1), carved) *
          (1 - carved * (0.26 * flute + 0.1 * ripple))
        : -(0.03 * skirt + (DRIFT_DEPTH - 0.03) * skirt * skirt);
    points.push(new Vector3(x, height, z));
    flutes.push(carved * (0.68 * flute + 0.32 * ripple));
  };
  points[0]!.y = 0.49;
  for (const share of DRIFT_RINGS) for (let i = 0; i < DRIFT_RAYS; i++) place(share, ((i / DRIFT_RAYS) * 2 - 1) * Math.PI);

  const triangles: number[] = [];
  for (let i = 0; i < DRIFT_RAYS; i++) {
    const j = (i + 1) % DRIFT_RAYS;
    triangles.push(0, 1 + i, 1 + j);
    for (let ring = 1; ring < DRIFT_RINGS.length; ring++) {
      const outer = 1 + ring * DRIFT_RAYS;
      const inner = outer - DRIFT_RAYS;
      triangles.push(inner + i, outer + i, outer + j, inner + i, outer + j, inner + j);
    }
  }
  return { points, flutes, triangles, seed };
}

/** The middle of the underside. */
const DRIFT_BOTTOM = new Vector3(0, -DRIFT_DEPTH - 0.15, 1);

/** Writes the drift with its points moved to `points` and `bottom`. */
function writeDrift(writer: MeshWriter, shape: DriftShape, points: readonly Vector3[], bottom: Vector3): void {
  const source = new Map(points.map((p, i) => [p, i]));
  writer.smooth(points, shape.triangles, (point, n, target) => {
    const i = source.get(point)!;
    const p = shape.points[i]!;
    const streak = noise2(p.x * 6 + 90, p.z * 1.5 + 90, shape.seed + 9);
    const lit = clamp(1 - 0.8 * shape.flutes[i]! + 0.25 * smoothstep(0.8, 1, n.y) - 0.1, 0, 1);
    mixColor.lerpColors(SNOW_FLUTE, SNOW_LIT, lit);
    // Ash darkens the thin apron, and the flanks that face the wind, in streaks along the wind.
    const thin = 1 - smoothstep(0.1, 0.25, p.y - 0.09 * (streak - 0.5));
    const windward = 0.5 - (0.5 * (p.z - 1)) / Math.max(1e-6, Math.hypot(p.x, p.z - 1));
    const dust = Math.max(thin, 0.55 * windward * smoothstep(0.45, 0.75, streak));
    target.lerpColors(TEPHRA_DARK, TEPHRA_LIGHT, clamp(0.15 + 0.8 * streak, 0, 1));
    mixColor.lerp(target, i === 0 ? 0 : dust);
    // Wet basalt at the edge and on the whole skirt.
    target.lerpColors(DRIFT_EDGE, mixColor, smoothstep(0.03, 0.07, p.y));
  });
  const rim = points.slice(-DRIFT_RAYS);
  const under = rim.flatMap((_, i) => [0, 1 + ((i + 1) % rim.length), 1 + i]);
  writer.smooth([bottom, ...rim], under, (_p, _n, target) => target.copy(DRIFT_EDGE));
}

export function buildSnowDriftGeometry(options: SnowDriftOptions = {}): BufferGeometry {
  const writer = new MeshWriter();
  const shape = driftShape(options.seed ?? 1);
  writeDrift(writer, shape, shape.points, DRIFT_BOTTOM);
  return writer.build('snow-drift');
}

// ---------------------------------------------------------------------------------------------
// Bedrock ribs and scree
// ---------------------------------------------------------------------------------------------

/** One block or stone in the merged bedrock mesh. */
interface StonePart {
  /** Its vertices in the merged geometry. */
  readonly start: number;
  readonly count: number;
}

/** A rib of exposed lava bedrock, listed in `geometry.userData.ribs`. */
export interface PlacedRib {
  readonly x: number;
  readonly z: number;
  /** Highest point above the ground, in metres. */
  readonly height: number;
  readonly blocks: readonly StonePart[];
}

/** An angular stone, listed in `geometry.userData.clasts`. */
export interface PlacedClast extends StonePart {
  readonly x: number;
  readonly z: number;
  /** Widest side in metres, and the height above the ground as a share of it. */
  readonly size: number;
  readonly squash: number;
  /** What the stone lies against. */
  readonly at: 'drift' | 'toe';
}

/** Rock without an obstacle zone stays this far from the middle of the route, so the climb is 5.8 m wide. */
const BARE_CLEARANCE = 2.95;
const RIB = {
  count: 11,
  /** Fewer than this would leave the climb uniform again at a low density. */
  least: 8,
  /** Highest point above the ground, in metres. */
  height: [0.2, 0.54],
  /** Depth of the underside below the ground, in metres. */
  depth: 0.58,
  /** Metres from one rib to the next. */
  apart: 6,
  /** Farthest middle from the route, in metres. */
  reach: 7.5,
} as const;
const CLAST = {
  count: 160,
  /** Stones that lie together. */
  cluster: 5,
  size: [0.08, 0.35],
  squash: [0.45, 0.7],
  depth: 0.45,
} as const;
/** Metres that uneven ground may pull a block or a stone down. More would hide it. */
const PULLED = 0.09;

/** `cut` returns its input when it would leave a sliver. A slightly lower plane then gives clean faces. */
function cleave(solid: Solid, normal: Vector3, offset: number): Solid {
  for (let tries = 0; tries < 12; tries++) {
    const cleft = cut(solid, normal, offset - tries * 0.006, 0.012);
    if (cleft !== solid) return cleft;
  }
  return solid;
}

/** A block between joints that are never square, under a cleavage plane that slopes by `dip`. */
function carveBlock(
  random: Random,
  shape: { halfX: number; halfZ: number; depth: number; top: number; dip: Vector2; joints: number; chips: number },
): Solid {
  const { halfX, halfZ, top } = shape;
  let solid = block(halfX, halfZ, -shape.depth, top * 1.6 + 0.05);
  const turn = random() * Math.PI * 2;
  for (let i = 0; i < shape.joints; i++) {
    const angle = turn + ((i + range(random, -0.25, 0.25)) / shape.joints) * Math.PI * 2;
    const [x, z] = [Math.cos(angle), Math.sin(angle)];
    const normal = new Vector3(x, range(random, 0.03, 0.3), z).normalize();
    const out = Math.hypot(halfX * x, halfZ * z) * range(random, 0.9, 1.06);
    solid = cut(solid, normal, normal.x * x * out + normal.z * z * out + normal.y * top * 0.4, 0.02);
  }
  const lid = new Vector3(shape.dip.x, 1, shape.dip.y).normalize();
  solid = cleave(solid, lid, lid.y * top);
  return chip(solid, shape.chips, [0.1 * top, 0.3 * top], 0, random, [0.5, 1.5]);
}

/** One block of a rib, with its middle in the frame of the rib: X along the strike, Z to the path. */
interface RibBlock {
  readonly x: number;
  readonly z: number;
  readonly solid: Solid;
}

/** Two rows of blocks that step down to the path. The ends are lower, as the rib dives under the gravel. */
function carveRib(random: Random): RibBlock[] {
  const high = range(random, 0.34, 0.47);
  const dip = new Vector2(range(random, -0.1, 0.1), range(random, 0.04, 0.2));
  const blocks: RibBlock[] = [];
  for (const [row, count] of [[0, 4], [1, 3]] as const) {
    const lengths = Array.from({ length: count }, () => range(random, 0.55, 1.05));
    const wide = row === 0 ? range(random, 0.5, 0.72) : range(random, 0.38, 0.6);
    let x = -lengths.reduce((sum, l) => sum + l, 0) / 2 + range(random, -0.3, 0.3);
    lengths.forEach((length, i) => {
      const end = i === 0 || i === count - 1 ? 0.68 : 1;
      const top = high * (row === 0 ? range(random, 0.76, 1) : range(random, 0.36, 0.6)) * end;
      const solid = carveBlock(random, {
        // The blocks overlap a little, so that no gap opens at a joint.
        halfX: length * 0.54,
        halfZ: wide * 0.56,
        depth: RIB.depth,
        top,
        dip: new Vector2(dip.x + range(random, -0.09, 0.09), dip.y + range(random, -0.08, 0.08)),
        joints: 3,
        chips: 2,
      });
      blocks.push({ x: x + length / 2, z: (row === 0 ? -0.5 : 0.5) * wide + range(random, -0.07, 0.07), solid });
      x += length;
    });
  }
  return blocks;
}

// ---------------------------------------------------------------------------------------------
// Route
// ---------------------------------------------------------------------------------------------

export interface GroundPoint {
  readonly x: number;
  readonly z: number;
}

class Route {
  readonly length: number;
  private readonly starts: number[] = [];

  constructor(private readonly points: readonly GroundPoint[]) {
    let total = 0;
    points.forEach((p, i) => {
      if (!Number.isFinite(p.x) || !Number.isFinite(p.z)) throw new RangeError(`Invalid waypoint ${p.x}, ${p.z}`);
      const last = points[i - 1];
      if (last) total += Math.hypot(p.x - last.x, p.z - last.z);
      this.starts.push(total);
    });
    this.length = total;
    if (points.length < 2 || total === 0) throw new RangeError('The route needs two different waypoints');
  }

  /** Position and unit direction after `s` metres. */
  at(s: number): { x: number; z: number; dx: number; dz: number } {
    let i = 1;
    while (i < this.points.length - 1 && (this.starts[i]! < s || this.starts[i] === this.starts[i - 1])) i++;
    const a = this.points[i - 1]!;
    const b = this.points[i]!;
    const span = this.starts[i]! - this.starts[i - 1]! || 1;
    const t = clamp((s - this.starts[i - 1]!) / span, 0, 1);
    return { x: mix(a.x, b.x, t), z: mix(a.z, b.z, t), dx: (b.x - a.x) / span, dz: (b.z - a.z) / span };
  }

  distanceTo(x: number, z: number): number {
    let best = Infinity;
    for (let i = 1; i < this.points.length; i++) {
      const a = this.points[i - 1]!;
      const b = this.points[i]!;
      const dx = b.x - a.x;
      const dz = b.z - a.z;
      const t = clamp(((x - a.x) * dx + (z - a.z) * dz) / (dx * dx + dz * dz || 1), 0, 1);
      best = Math.min(best, Math.hypot(x - a.x - dx * t, z - a.z - dz * t));
    }
    return best;
  }
}

/** True when the ground does not hide `target` from a walker who stands at `from`. */
function canSee(terrain: TerrainSampler, from: GroundPoint, target: Vector3): boolean {
  const eyeY = terrain.getHeight(from.x, from.z) + EYE_HEIGHT;
  const steps = Math.ceil(Math.hypot(target.x - from.x, target.z - from.z));
  for (let i = 1; i < steps; i++) {
    const t = i / steps;
    if (terrain.getHeight(mix(from.x, target.x, t), mix(from.z, target.z, t)) > mix(eyeY, target.y, t)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------------------------
// Placement and the assembled set
// ---------------------------------------------------------------------------------------------

/**
 * Seamless maps with repeat wrapping. The caller keeps ownership. A roughness map holds final
 * roughness values, so it replaces the default value.
 */
export interface SurfaceMaps {
  normalMap?: Texture;
  roughnessMap?: Texture;
  normalScale?: number;
}

export interface RidgeAssetsOptions extends DressingInputs {
  /** Walking line from the shoreline berm to the ridge overlook, in that order. */
  waypoints: readonly GroundPoint[];
  seed?: number;
  /** Scales the number of scattered shapes, 0 to 1. Cairns and the rocks at the overlook always stay. */
  density?: number;
  /** Width kept free for the middle of the body along the route, in metres. Rock stays 0.35 m farther out. */
  corridorWidth?: number;
  /** How far from the route shapes may stand, in metres. */
  spread?: number;
  /** The direction the wind blows to. Drifts form on that side of the rocks. */
  windDirection?: GroundPoint;
  textures?: { rock?: SurfaceMaps; moss?: SurfaceMaps; snow?: SurfaceMaps };
}

/**
 * The scanned models and maps of the first wave. The scanned set shows only when both `assets` and `pbr` are there.
 * Their owner keeps them: no dressing ever frees a geometry of the kit or a texture of either.
 */
export interface DressingInputs {
  assets?: AssetKit;
  pbr?: PbrTextureSet;
  /** With it, the materials draw the valley fog and the rim light of the sky. Without it, they use the fog of the scene. */
  climate?: ClimateUniforms;
  /** The light that the aurora gives the air. The same uniform as the land has. */
  auroraLight?: { value: Color };
}

export interface ObstacleZone {
  x: number;
  z: number;
  radius: number;
}

export interface RidgeAssetsHandle {
  readonly group: Group;
  /** `drawCalls` is for the main view. Each shadow map pass draws the shadow casters again. */
  readonly stats: { drawCalls: number; triangles: number; instances: number };
  /**
   * The rocks do not move. The moss and the bedrock pick up the colour of the aurora, 0 to 1. With `eye`, each scanned
   * rock takes the mesh for its distance.
   */
  update(elapsed: number, auroraIntensity: number, eye?: Vector3): void;
  /**
   * Circles the player must stay out of, for solid rock only. They already include body clearance.
   * Add them to the walkable test after creation, not to the sampler used for placement.
   */
  getObstacleZones(): ObstacleZone[];
  dispose(): void;
}

/** Eight directions around a footprint. Entry `i + 4` is opposite entry `i`. */
const COMPASS = Array.from({ length: 8 }, (_, i) => [Math.cos((i * Math.PI) / 4), Math.sin((i * Math.PI) / 4)] as const);
/** Half lengths of the chords that `drawnFloor` tests. The coarsest ground mesh has cells of about 2 m here. */
const CHORDS = [0.5 * GROUND_CELL, GROUND_CELL];

/**
 * The lowest height that the drawn ground can have at a place. A mesh triangle is a flat cut between points
 * of the terrain, so on a crest it passes below the exact height. On an even slope both are the same.
 */
function drawnFloor(terrain: Pick<TerrainSampler, 'getHeight'>, x: number, z: number): number {
  let floor = terrain.getHeight(x, z);
  for (const half of CHORDS) {
    for (const [dx, dz] of COMPASS.slice(0, 4)) {
      const chord = terrain.getHeight(x + dx * half, z + dz * half) + terrain.getHeight(x - dx * half, z - dz * half);
      floor = Math.min(floor, chord / 2);
    }
  }
  return floor;
}

/** One geometry with all of its instances. */
class Prop {
  readonly matrices: Matrix4[] = [];
  readonly tints: number[] = [];
  /** Underside corners. All of them must end below the ground. */
  readonly contacts: Vector3[];
  /** Eight points around the underside, each as far out as the corners on that side. */
  readonly rim: Vector3[];
  /** Largest horizontal distance from the origin. */
  readonly radius: number;
  readonly height: number;
  readonly triangles: number;

  constructor(
    readonly geometry: BufferGeometry,
    readonly material: MeshStandardMaterial,
    /** How far below the exact ground the underside must be for a place to qualify, in metres. */
    readonly embed: number,
    readonly castShadow: boolean,
  ) {
    const position = geometry.getAttribute('position');
    const { min, max } = geometry.boundingBox!;
    const contacts = new Map<string, Vector3>();
    let radius = 0;
    for (let i = 0; i < position.count; i++) {
      const p = new Vector3().fromBufferAttribute(position, i);
      radius = Math.max(radius, Math.hypot(p.x, p.z));
      if (p.y < min.y + 1e-4) contacts.set(`${p.x.toFixed(4)},${p.z.toFixed(4)}`, p);
    }
    this.contacts = [...contacts.values()];
    this.rim = COMPASS.map(([dx, dz]) => {
      const beside = this.contacts.filter((p) => p.x * dx + p.z * dz > 0.92 * Math.hypot(p.x, p.z));
      const foot = Math.max(0, ...beside.map((p) => p.x * dx + p.z * dz));
      return new Vector3(dx * foot, min.y, dz * foot);
    });
    this.radius = radius;
    this.height = max.y;
    this.triangles = geometry.getIndex()!.count / 3;
  }
}

interface Pose {
  x: number;
  z: number;
  yaw: number;
  scale: Vector3;
  /** 0 stands plumb, 1 follows the slope. */
  tilt: number;
}

interface Seat {
  matrix: Matrix4;
  /** Metres the shape went down so that its whole underside is in the ground. */
  sunk: number;
  footprint: GroundPoint[];
}

const slopeNormal = new Vector3();

/** Quick measure for the choice of a place, on the exact ground. `settle` gives the final height. */
function seat(terrain: TerrainSampler, prop: Prop, pose: Pose): Seat {
  const ground = terrain.getHeight(pose.x, pose.z);
  const normal = terrain.getNormal(pose.x, pose.z, slopeNormal).clone().lerp(UP, 1 - pose.tilt).normalize();
  const rotation = new Quaternion()
    .setFromUnitVectors(UP, normal)
    .multiply(new Quaternion().setFromAxisAngle(UP, pose.yaw));
  const matrix = new Matrix4().compose(new Vector3(pose.x, 0, pose.z), rotation, pose.scale);
  let y = ground;
  const footprint = prop.contacts.map((contact) => {
    const p = contact.clone().applyMatrix4(matrix);
    y = Math.min(y, terrain.getHeight(p.x, p.z) - prop.embed - p.y);
    return { x: p.x, z: p.z };
  });
  matrix.setPosition(pose.x, y, pose.z);
  return { matrix, sunk: ground - y, footprint };
}

/**
 * Lowers a chosen shape until its whole underside is `SETTLE` below the drawn ground, all around its
 * footprint. Returns the metres that it stands below its place on the exact ground.
 */
function settle(
  terrain: TerrainSampler, prop: Pick<Prop, 'contacts' | 'rim'>, { matrix, sunk }: Pick<Seat, 'matrix' | 'sunk'>,
): number {
  let lower = 0;
  for (const contact of [...prop.contacts, ...prop.rim]) {
    const p = contact.clone().applyMatrix4(matrix);
    lower = Math.max(lower, p.y + SETTLE - drawnFloor(terrain, p.x, p.z));
  }
  matrix.elements[13]! -= lower;
  return sunk + lower;
}

interface Bedded {
  readonly solid: Solid;
  /** Height of each corner above the ground, and the highest of them. */
  readonly above: ReadonlyMap<Vector3, number>;
  readonly up: number;
}

/** Sets one block in the ground at its own place. Null when uneven ground would pull it out of sight. */
function bed(terrain: TerrainSampler, solid: Solid, x: number, z: number, turn: Quaternion): Bedded | null {
  const low = Math.min(...solid.vertices.map((v) => v.y));
  const contacts = solid.vertices.filter((v) => v.y < low + 1e-4);
  const matrix = new Matrix4().compose(new Vector3(x, terrain.getHeight(x, z), z), turn, new Vector3(1, 1, 1));
  // A block is smaller than one cell of the drawn ground, so its corners are enough.
  if (settle(terrain, { contacts, rim: [] }, { matrix, sunk: 0 }) > PULLED) return null;
  const set = transformed(solid, matrix);
  const above = new Map(set.vertices.map((p) => [p, p.y - terrain.getHeight(p.x, p.z)]));
  return { solid: set, above, up: Math.max(...above.values()) };
}

/** The turn of a shape that follows the slope at a place. */
const alongSlope = (terrain: TerrainSampler, x: number, z: number, yaw: number) =>
  new Quaternion()
    .setFromUnitVectors(UP, terrain.getNormal(x, z, slopeNormal))
    .multiply(new Quaternion().setFromAxisAngle(UP, yaw));

interface Rock extends GroundPoint {
  readonly radius: number;
  readonly prop: Prop;
  readonly matrix: Matrix4;
}

interface LeeWall {
  /** Metres downwind from the rock's origin to its wall, just above the ground. */
  distance: number;
  /** Half the width of the rock across the wind, and the sideways place of its middle. */
  halfWidth: number;
  offset: number;
  /** Height of the rock above the ground. */
  height: number;
}

/** Finds the distance from a place in a rock to its outermost face along the ground. 0 when there is none. */
function wallFinder(terrain: TerrainSampler, rock: Rock): (x: number, z: number, dx: number, dz: number) => number {
  const position = rock.prop.geometry.getAttribute('position');
  const index = rock.prop.geometry.getIndex()!;
  const points = Array.from({ length: position.count }, (_, i) =>
    new Vector3().fromBufferAttribute(position, i).applyMatrix4(rock.matrix),
  );
  const ray = new Ray();
  const hit = new Vector3();
  return (x, z, dx, dz) => {
    const y = terrain.getHeight(x, z);
    const rise = terrain.getHeight(x + dx * rock.radius, z + dz * rock.radius) - y;
    ray.set(new Vector3(x, y + 0.15, z), new Vector3(dx * rock.radius, rise, dz * rock.radius).normalize());
    let best = 0;
    for (let i = 0; i < index.count; i += 3) {
      const [a, b, c] = [points[index.getX(i)]!, points[index.getX(i + 1)]!, points[index.getX(i + 2)]!];
      if (ray.intersectTriangle(a, b, c, false, hit)) best = Math.max(best, Math.hypot(hit.x - x, hit.z - z));
    }
    return best;
  };
}

/** Measures the real rock on the side the wind blows to. Null when no wall stands above the ground there. */
function leeWall(terrain: TerrainSampler, rock: Rock, wind: Vector2): LeeWall | null {
  const find = wallFinder(terrain, rock);
  /** From a place `across` the wind. */
  const wallAt = (across: number, dx: number, dz: number) => find(rock.x + wind.y * across, rock.z - wind.x * across, dx, dz);
  const right = wallAt(0, wind.y, -wind.x);
  const left = wallAt(0, -wind.y, wind.x);
  const halfWidth = (right + left) / 2;
  const offset = (right - left) / 2;
  const walls = [-0.4, 0, 0.4].map((share) => wallAt(offset + share * halfWidth, wind.x, wind.y)).sort((a, b) => a - b);
  if (halfWidth === 0 || walls[0] === 0) return null;
  const position = rock.prop.geometry.getAttribute('position');
  const corner = new Vector3();
  let top = -Infinity;
  for (let i = 0; i < position.count; i++) top = Math.max(top, corner.fromBufferAttribute(position, i).applyMatrix4(rock.matrix).y);
  const height = top - terrain.getHeight(rock.x, rock.z);
  return { distance: walls[1]!, halfWidth, offset, height };
}

/**
 * Long work in small pieces. After each piece it yields the share that is done, 0 to 1. `finish` does all of it at once, and
 * `finishInTurns` lets the page draw in between. Both make the same thing.
 */
export type Steps<T> = Generator<number, T, void>;

export function finish<T>(steps: Steps<T>): T {
  for (;;) {
    const step = steps.next();
    if (step.done) return step.value;
  }
}

/** The same work as a part of a longer one, from the share `from` to the share `to`. */
export function* within<T>(steps: Steps<T>, from: number, to: number): Steps<T> {
  for (;;) {
    const step = steps.next();
    if (step.done) return step.value;
    yield mix(from, to, step.value);
  }
}

/**
 * Milliseconds of work between two turns of the page. Each turn costs 4 ms or more, because browsers hold back timers that follow each
 * other, and a busy computer adds to that. The loader moves without the page, so 20 steps of its bar in a second are enough. A page that
 * nobody sees draws nothing, and its timers are slow, so it gets few turns.
 */
const TURN_MS = { shown: 48, hidden: 1000 };
export const pageTurn = () => new Promise<void>((done) => setTimeout(done, 0));

/** Does the work and lets the page draw every few milliseconds. `onStep` gets the share that is done, before each turn. */
export async function finishInTurns<T>(steps: Steps<T>, onStep?: (share: number) => void): Promise<T> {
  let began = performance.now();
  for (;;) {
    const step = steps.next();
    if (step.done) return step.value;
    if (performance.now() - began < (globalThis.document?.hidden ? TURN_MS.hidden : TURN_MS.shown)) continue;
    onStep?.(step.value);
    await pageTurn();
    began = performance.now();
  }
}

/** Share of the work on the plain set that is done after each part. The scanned set takes nearly all of the time. */
const PLAIN = { cairns: 0.02, lining: 0.05, scatter: 0.1 } as const;

export const createRidgeAssets = (terrain: TerrainSampler, options: RidgeAssetsOptions): RidgeAssetsHandle => finish(ridgeSteps(terrain, options));

/** `createRidgeAssets` in small pieces. */
export function* ridgeSteps(terrain: TerrainSampler, options: RidgeAssetsOptions): Steps<RidgeAssetsHandle> {
  const seed = options.seed ?? 20261;
  const density = clamp(options.density ?? 1, 0, 1);
  const clearance = (options.corridorWidth ?? 5) / 2;
  const spread = options.spread ?? 55;
  const wind = new Vector2(options.windDirection?.x ?? 0.8, options.windDirection?.z ?? 0.6);
  const lee = Math.atan2(wind.x, wind.y);
  wind.set(Math.sin(lee), Math.cos(lee));
  const route = new Route(options.waypoints);
  const { assets, pbr } = options;
  const scanned = assets && pbr ? { ...options, assets, pbr } : null;

  const materials = createMaterials(options.textures ?? {}, options);
  const cairn = new Prop(buildCairnGeometry({ seed: seed + 1, slabs: 7 }), materials.stone, 0.15, true);
  const buttress = new Prop(buildBasaltClusterGeometry({ seed: seed + 2, columns: 9 }), materials.basalt, 0.2, true);
  const ledge = new Prop(
    buildBasaltClusterGeometry({ seed: seed + 3, columns: 6, height: [1.25, 2.3] }),
    materials.basalt,
    0.2,
    true,
  );
  const crag = new Prop(buildErraticBoulderGeometry({ seed: seed + 4 }), materials.stone, 0.12, true);
  const talus = new Prop(buildErraticBoulderGeometry({ seed: seed + 5, form: 'talus' }), materials.stone, 0.12, true);
  const hummocks = [6, 7].map(
    (n) => new Prop(buildMossHummockGeometry({ seed: seed + n }), materials.moss, 0.04, false),
  );

  const zones: ObstacleZone[] = [];
  const solids = [cairn, buttress, ledge, crag, talus, ...hummocks];
  /** Triangles of the merged meshes: the drifts, the ribs and the scree. */
  let mergedTriangles = 0;
  const written = () => solids.reduce((sum, prop) => sum + prop.triangles * prop.matrices.length, mergedTriangles);
  const slopeAt = (x: number, z: number) =>
    (Math.acos(clamp(terrain.getNormal(x, z, slopeNormal).y, -1, 1)) * 180) / Math.PI;
  /** True where a loose shape would hang on a steep face or over an edge instead of lying on the ground. */
  const overhangs = (x: number, z: number, radius: number) => {
    const lowest = Math.min(...COMPASS.map(([dx, dz]) => terrain.getHeight(x + dx * radius, z + dz * radius)));
    return slopeAt(x, z) > LOOSE.slope || terrain.getHeight(x, z) - lowest > LOOSE.drop * radius;
  };
  const isDry = (x: number, z: number) => {
    const surface = terrain.getSurfaceType(x, z);
    return terrain.getWaterDepth(x, z) === 0 && surface !== 'water' && surface !== 'ice' && surface !== 'wet-sand';
  };
  const overlook = route.at(route.length);
  /** A place seen from the overlook: metres ahead along the last leg, and metres to its right. */
  const fromOverlook = (ahead: number, aside: number): GroundPoint => ({
    x: overlook.x + overlook.dx * ahead - overlook.dz * aside,
    z: overlook.z + overlook.dz * ahead + overlook.dx * aside,
  });
  const blocksVista = (x: number, z: number, radius: number) => {
    const ahead = (x - overlook.x) * overlook.dx + (z - overlook.z) * overlook.dz;
    const aside = Math.abs((z - overlook.z) * overlook.dx - (x - overlook.x) * overlook.dz);
    return ahead > 0 && ahead < VISTA.depth && aside * Math.cos(VISTA.halfAngle) - ahead * Math.sin(VISTA.halfAngle) < radius;
  };
  const addZone = (x: number, z: number, solidRadius: number) => {
    const zone = { x, z, radius: solidRadius + BODY_RADIUS };
    zones.push(zone);
    return zone;
  };
  const zoneFits = (x: number, z: number, solidRadius: number, joined: readonly ObstacleZone[] = []) => {
    const radius = solidRadius + BODY_RADIUS;
    return (
      route.distanceTo(x, z) >= radius + clearance &&
      !blocksVista(x, z, radius) &&
      zones.every((zone) => {
        const gap = Math.hypot(zone.x - x, zone.z - z) - zone.radius - radius;
        return gap >= OBSTACLE_GAP || (gap <= 0 && joined.includes(zone));
      })
    );
  };

  // Cairns, from the overlook down to the shore. A walker beside each one can see the next one up.
  const cairns: { x: number; z: number; radius: number; height: number }[] = [];
  {
    const random = createRandom(seed + 100);
    let next: { x: number; z: number; s: number; top: Vector3 } | undefined;
    for (;;) {
      yield PLAIN.cairns;
      const scale = (next ? range(random, ...TRAIL_CAIRN) : SUMMIT_CAIRN) / cairn.height;
      const reach = cairn.radius * scale;
      const yaw = random() * Math.PI * 2;
      const offset = clearance + reach + BODY_RADIUS + range(random, 0.15, 0.7);
      let best: { x: number; z: number; s: number; seat: Seat; score: number } | undefined;
      if (!next) {
        // Beside the brow, on the higher side, about 22° off the last leg of the route. When the site keeps
        // that place free, the nearest one that it allows.
        const level = terrain.getHeight(overlook.x, overlook.z);
        for (let ahead = 0; ahead <= 8.5; ahead += 0.5) {
          yield PLAIN.cairns;
          for (let aside = 2.4; aside <= 7.6; aside += 0.4) {
            for (const side of [-1, 1]) {
              const { x, z } = fromOverlook(ahead, aside * side);
              if (Math.hypot(ahead, aside) > 8.8 || !isDry(x, z) || slopeAt(x, z) > 30 || !zoneFits(x, z, reach)) continue;
              const rise = clamp(terrain.getHeight(x, z) - level, -2, 0.5);
              const place = 4 * rise - 1.5 * Math.abs(ahead - 8) - 2 * Math.abs(aside - 3.2);
              // Seating is slow and only lowers the score, so a worse place needs no seat.
              if (best && place <= best.score) continue;
              const spot = seat(terrain, cairn, { x, z, yaw, scale: new Vector3(scale, scale, scale), tilt: 0 });
              if (spot.sunk > 0.15) continue;
              const score = place - 20 * spot.sunk;
              if (!best || score > best.score) best = { x, z, s: route.length, seat: spot, score };
            }
          }
        }
      }
      const from = next ? next.s - CAIRN_GAP.min * 0.6 : route.length;
      // With no safe place at the brow, the summit cairn stands beside the end of the route.
      const to = best ? Infinity : Math.max(0, next ? next.s - 160 : route.length - 6);
      for (let s = from; s >= to; s -= 1) {
        yield PLAIN.cairns;
        const p = route.at(s);
        for (const side of [-1, 1]) {
          const x = p.x - p.dz * offset * side;
          const z = p.z + p.dx * offset * side;
          const gap = next ? Math.hypot(x - next.x, z - next.z) : CAIRN_GAP.target;
          if (gap < CAIRN_GAP.min || gap > CAIRN_GAP.max) continue;
          if (!isDry(x, z) || slopeAt(x, z) > 36 || !zoneFits(x, z, reach)) continue;
          if (best && 100 - Math.abs(gap - CAIRN_GAP.target) <= best.score) continue;
          const spot = seat(terrain, cairn, { x, z, yaw, scale: new Vector3(scale, scale, scale), tilt: 0 });
          if (spot.sunk > 0.35) continue;
          const visible = !next || canSee(terrain, p, next.top);
          const score = (visible ? 100 : 0) - Math.abs(gap - CAIRN_GAP.target) - 20 * spot.sunk;
          if (!best || score > best.score) best = { x, z, s, seat: spot, score };
        }
      }
      if (!best) break;
      settle(terrain, cairn, best.seat);
      cairn.matrices.push(best.seat.matrix);
      cairns.push({ x: best.x, z: best.z, radius: reach, height: cairn.height * scale });
      addZone(best.x, best.z, reach);
      const top = new Vector3(best.x, best.seat.matrix.elements[13]! + cairn.height * scale * 0.95, best.z);
      next = { x: best.x, z: best.z, s: best.s, top };
    }
  }

  /** Tries random spots beside the route until `count` shapes stand or the tries run out. */
  const scatter = function* (salt: number, count: number, reach: number, attempt: (x: number, z: number, random: Random) => boolean): Steps<void> {
    const random = createRandom(seed + salt);
    let left = Math.round(count * density);
    for (let tries = count * 60; left > 0 && tries > 0; tries--) {
      yield PLAIN.scatter;
      const p = route.at(random() * route.length);
      const side = (random() < 0.5 ? -1 : 1) * (clearance + random() ** 1.4 * (reach - clearance));
      const along = range(random, -4, 4);
      if (attempt(p.x - p.dz * side + p.dx * along, p.z + p.dx * side + p.dz * along, random)) left--;
    }
  };
  const inBand = (x: number, z: number, low: number, high: number, maxSlope: number) => {
    const y = terrain.getHeight(x, z);
    return y >= low && y <= high && isDry(x, z) && slopeAt(x, z) <= maxSlope;
  };
  const rocks: Rock[] = [];
  /** `joined` zones belong to the same outcrop, so the new rock may touch them. */
  const addRock = (prop: Prop, pose: Pose, maxSunk: number, joined: readonly ObstacleZone[] = []): ObstacleZone | null => {
    const radius = prop.radius * Math.max(pose.scale.x, pose.scale.z) + prop.height * pose.scale.y * tiltReach(pose);
    if (!zoneFits(pose.x, pose.z, radius, joined)) return null;
    const spot = seat(terrain, prop, pose);
    if (spot.sunk > maxSunk) return null;
    if (settle(terrain, prop, spot) > BURIED * prop.height * pose.scale.y) return null;
    prop.matrices.push(spot.matrix);
    rocks.push({ x: pose.x, z: pose.z, radius, prop, matrix: spot.matrix });
    return addZone(pose.x, pose.z, radius);
  };
  /** Sideways travel of the top per metre of height when a shape follows the slope. */
  const tiltReach = (pose: Pose) => {
    const n = terrain.getNormal(pose.x, pose.z, slopeNormal);
    return pose.tilt * Math.hypot(n.x, n.z);
  };

  // All outcrops belong to one lava flow, so they line up in about the same direction. In a high
  // outcrop two buttresses meet at their tall ends, and low ledges lean on the flanks.
  const strike = createRandom(seed + 200)() * Math.PI * 2;
  const addColumns = (prop: Prop, x: number, z: number, yaw: number, size: number, joined: readonly ObstacleZone[]) =>
    inBand(x, z, 3, Infinity, 40)
      ? addRock(prop, { x, z, yaw, scale: new Vector3(size, size, size), tilt: 0 }, prop === ledge ? 0.45 : 0.7, joined)
      : null;
  const flank = (joined: ObstacleZone[], x: number, z: number, yaw: number, random: Random) => {
    const side = random() < 0.5 ? 0 : Math.PI;
    const angle = yaw + Math.PI / 2 + side + range(random, -0.35, 0.35);
    const away = range(random, 1.5, 1.9);
    const zone = addColumns(
      ledge, x + Math.cos(angle) * away, z - Math.sin(angle) * away, yaw + side, range(random, 0.98, 1.12), joined,
    );
    if (zone) joined.push(zone);
  };
  // Low, weathered steps of basalt on both sides of the overlook. They fall towards the middle of the view.
  if (cairn.matrices.length > 0) {
    const random = createRandom(seed + 150);
    const place = originOf(cairn.matrices[0]!);
    const aside = (place.z - overlook.z) * overlook.dx - (place.x - overlook.x) * overlook.dz;
    const summitSide = aside >= 0 ? 1 : -1;
    const ahead = (place.x - overlook.x) * overlook.dx + (place.z - overlook.z) * overlook.dz;
    /** Tries places around the wanted one, nearest first. */
    const step = (wantAhead: number, wantAside: number, wide: number, tall: number, joined: ObstacleZone[]) => {
      const inward = -Math.sign(wantAside);
      const facing = Math.atan2(-overlook.dx * inward, -overlook.dz * inward);
      const yaw = facing + range(random, -0.3, 0.3);
      const scale = new Vector3(wide, tall, wide);
      for (let ring = 0; ring <= 6; ring += 0.4) {
        for (let k = 0; k < (ring === 0 ? 1 : 16); k++) {
          const angle = (k / 16) * Math.PI * 2;
          const { x, z } = fromOverlook(wantAhead + Math.sin(angle) * ring, wantAside + Math.cos(angle) * ring);
          if (!isDry(x, z) || slopeAt(x, z) > 34) continue;
          const zone = addRock(ledge, { x, z, yaw, scale, tilt: 0 }, 0.3 * tall, joined);
          if (!zone) continue;
          joined.push(zone);
          return;
        }
      }
    };
    yield PLAIN.cairns;
    const near = [zones[0]!];
    // Behind the cairn as seen from the path, so that a walker can still pass beside it.
    step(ahead + 2.1, aside + 0.5 * summitSide, 1.05, 0.5, near);
    const other: ObstacleZone[] = [];
    step(ahead + 0.6, -aside - 1.6 * summitSide, 1.1, 0.46, other);
    step(ahead - 1.1, -aside - 3.2 * summitSide, 0.95, 0.62, other);
  }
  /** Lava lies loose: never on a steep face or over an edge. Its +Z side is the lee side, where the frost lies. */
  const addLava = (prop: Prop, x: number, z: number, yaw: number, scale: Vector3, joined: readonly ObstacleZone[] = []) => {
    const size = Math.max(scale.x, scale.z);
    if (!inBand(x, z, LAVA_LOW, Infinity, LOOSE.slope) || overhangs(x, z, prop.radius * size)) return null;
    return addRock(prop, { x, z, yaw, scale, tilt: 0.55 }, 0.3 * size, joined);
  };

  // The climb goes through a cleft. Outcrops stand close on both sides by turns: each one is a core of
  // columns or lava with fallen rock against it, so the gaps between them stay wide enough to walk out.
  const lining: ObstacleZone[] = [];
  if (density > 0) {
    const random = createRandom(seed + 180);
    const put = (kind: LiningRock, x: number, z: number, yaw: number, size: number, joined: readonly ObstacleZone[]) => {
      if (kind === 'crag' || kind === 'talus') {
        // The spill of a talus lies along the path. The crag keeps its lee side downwind.
        const flip = Math.cos(yaw - lee) < 0 ? Math.PI : 0;
        const turn = kind === 'talus' ? yaw + flip + range(random, -0.35, 0.35) : lee + range(random, -0.9, 0.9);
        const scale = new Vector3(size * range(random, 0.9, 1.12), size * range(random, 0.85, 1.12), size);
        return addLava(kind === 'crag' ? crag : talus, x, z, turn, scale, joined);
      }
      if (!inBand(x, z, 3, Infinity, 34)) return null;
      const [prop, tall] = kind === 'ledge' ? [ledge, range(random, 0.7, 1)] : [buttress, range(random, 0.46, 0.6)];
      const scale = new Vector3(size, size * tall, size);
      return addRock(prop, { x, z, yaw: strike + range(random, -0.5, 0.5), scale, tilt: 0 }, 0.45, joined);
    };
    const reachOf = (kind: LiningRock) => ({ crag, talus, ledge, buttress })[kind].radius;
    /** Builds one outcrop beside the route, as near to the free lane as its core can stand. */
    const outcrop = (s: number, side: number, [core, ...fallen]: readonly LiningPart[]): boolean => {
      const p = route.at(s);
      const yaw = Math.atan2(-p.dz, p.dx);
      const size = range(random, ...core![1]);
      let first: ObstacleZone | null = null;
      for (let out = range(random, 0.05, 0.5); !first && out < 4; out += 0.4) {
        const away = side * (clearance + BODY_RADIUS + reachOf(core![0]) * size + out);
        first = put(core![0], p.x - p.dz * away, p.z + p.dx * away, yaw, size, []);
      }
      if (!first) return false;
      const joined = [first];
      for (const [kind, sizes] of fallen) {
        const more = range(random, ...sizes);
        const host = joined[Math.floor(random() * joined.length)]!;
        const turn = random() * Math.PI * 2;
        // Close to the core, so that the rocks overlap. The places nearest to the path come first.
        const near = Array.from({ length: 14 }, (_, k) => {
          const angle = turn + (k / 14) * Math.PI * 2;
          const away = (host.radius + reachOf(kind) * more) * range(random, 0.56, 0.78);
          const [x, z] = [host.x + Math.cos(angle) * away, host.z + Math.sin(angle) * away];
          return { x, z, rank: route.distanceTo(x, z) + range(random, 0, 1.2) };
        }).sort((a, b) => a.rank - b.rank);
        if (random() > density) continue;
        for (const { x, z } of near) {
          const zone = put(kind, x, z, yaw, more, joined);
          if (!zone) continue;
          joined.push(zone);
          break;
        }
      }
      lining.push(...joined);
      return true;
    };
    // The last break before the view: rock on both sides, a few steps below the overlook.
    for (const side of [-1, 1]) {
      for (let back = GATE.near; back < GATE.far && !outcrop(route.length - back, side, GATE.rocks); back += 1) yield PLAIN.lining;
    }
    let side = random() < 0.5 ? -1 : 1;
    let kind = 0;
    for (let s = route.length - GATE.far; s > 0; s -= range(random, ...LINING_STEP)) {
      // On a side where nothing can stand, the other side gets the outcrop.
      const rocks = LINING[kind % LINING.length]!;
      if (outcrop(s, side, rocks) || outcrop(s, -side, rocks)) kind++;
      side = -side;
      yield PLAIN.lining;
    }
    // Spilled talus fills the edges of the lane between the outcrops and may lean on them.
    for (let s = route.length - GATE.far; s > 0; s -= SPILL_STEP) {
      for (const edge of [-1, 1]) {
        const size = range(random, 0.75, 1.25);
        const at = s + range(random, -1.5, 1.5);
        const out = range(random, 0.05, 1.2);
        const kindHere: LiningRock = random() < 0.75 ? 'talus' : 'crag';
        if (random() > density || written() > TRIANGLES.rock) continue;
        const p = route.at(at);
        const away = edge * (clearance + BODY_RADIUS + reachOf(kindHere) * size + out);
        const zone = put(kindHere, p.x - p.dz * away, p.z + p.dx * away, Math.atan2(-p.dz, p.dx), size, lining);
        if (zone) lining.push(zone);
        yield PLAIN.lining;
      }
    }
  }

  // High outcrops keep their distance, so that none towers over the path and hides the lagoon.
  yield* scatter(201, 2, Math.min(spread, 32), (x, z, random) => {
    if (route.distanceTo(x, z) < 11 || !inBand(x, z, 12, Infinity, 38)) return false;
    const yaw = strike + range(random, -0.3, 0.3);
    const first = addColumns(buttress, x, z, yaw, range(random, 0.94, 1), []);
    if (!first) return false;
    const joined = [first];
    // The tall end of a buttress is on its -X side.
    const away = range(random, 1.95, 2.25);
    const px = x - Math.cos(yaw) * away;
    const pz = z + Math.sin(yaw) * away;
    const second = addColumns(buttress, px, pz, yaw + Math.PI, range(random, 0.88, 0.94), joined);
    if (second) joined.push(second);
    flank(joined, x, z, yaw, random);
    if (second) flank(joined, px, pz, yaw, random);
    return true;
  });
  yield* scatter(203, 4, Math.min(spread, 30), (x, z, random) => {
    const size = mix(0.7, 1.7, random() ** 1.6);
    const scale = new Vector3(size * range(random, 0.88, 1.12), size * range(random, 0.85, 1.1), size);
    return addLava(random() < 0.6 ? crag : talus, x, z, lee + range(random, -0.9, 0.9), scale) !== null;
  });

  const clearsRoute = (footprint: readonly GroundPoint[]) =>
    footprint.every((p) => route.distanceTo(p.x, p.z) >= clearance);
  const drifts: { x: number; z: number; radius: number }[] = [];
  /** Heights around a place, as far away as the vertices of the drawn ground can be. */
  const around = (x: number, z: number) =>
    [[1, 0], [0, 1], [-1, 0], [0, -1]].map(([dx, dz]) => terrain.getHeight(x + dx! * GROUND_CELL, z + dz! * GROUND_CELL));
  /** Metres that the ground stands above the chords through a place. Negative in a hollow. */
  const bulges = ({ x, z }: GroundPoint) => {
    const [east, south, west, north] = around(x, z) as [number, number, number, number];
    const y = terrain.getHeight(x, z);
    return [y - (east + west) / 2, y - (north + south) / 2];
  };
  /** The drawn ground cuts a crest away, which would show the edge of the snow. In a hollow it only covers more. */
  const unevenness = (p: GroundPoint) => Math.max(...bulges(p).flatMap((b) => [b, -0.32 * b]));
  const snow = new MeshWriter();
  const placed: PlacedDrift[] = [];
  /** Where the snow of each drift goes under the gravel, from one side of the lee tail to the other. */
  const margins: GroundPoint[][] = [];
  {
    const random = createRandom(seed + 300);
    // The scanned rocks hold their snow in their own cracks.
    if (!scanned) rocks.forEach((rock, i) => {
      if (random() > density || !inBand(rock.x, rock.z, 10.5, Infinity, 36)) return;
      // Only the last rock downwind in an outcrop holds a drift.
      const leeX = rock.x + wind.x * rock.radius;
      const leeZ = rock.z + wind.y * rock.radius;
      if (rocks.some((other) => other !== rock && Math.hypot(other.x - leeX, other.z - leeZ) < other.radius * 0.5)) return;
      // Snow never lies free on open ground: without a lee wall there is no drift.
      const wall = leeWall(terrain, rock, wind);
      if (!wall) return;
      const longest = clamp(wall.distance * range(random, 0.85, 1.05), 0.4, 1.35);
      const wide = clamp(wall.halfWidth * range(random, 0.9, 1.05), 0.4, 1.7);
      const slope = Math.tan((slopeAt(rock.x, rock.z) * Math.PI) / 180);
      // The pile is flatter on a slope and in a hollow, where the drawn ground covers its foot. A steep pile
      // would come out of that ground as a wall.
      const foot = {
        x: rock.x + wind.y * wall.offset + wind.x * wall.distance,
        z: rock.z - wind.x * wall.offset + wind.y * wall.distance,
      };
      const hollow = Math.max(...bulges(foot).map((b) => -b));
      const flat = mix(1, 0.7, smoothstep(0.2, 0.6, slope)) * mix(1, 0.72, smoothstep(0.02, 0.12, hollow));
      const shape = driftShape(seed + 800 + i);
      for (const share of DRIFT_LENGTHS) {
        const long = Math.max(0.4, longest * share);
        const tall = (flat * Math.min(0.5, 0.45 * wall.height, 0.36 * long, 0.4 * wide)) / 0.49;
        if (tall * 0.49 < DRIFT_LEAST) break;
        // Each point follows the ground below it, so the drift bends over crests and into hollows.
        // Below the snow it goes under the lowest ground near by, because the drawn ground is coarser.
        const toGround = (p: Vector3) => {
          const across = wall.offset + p.x * wide;
          const away = wall.distance + (p.z - 1) * long;
          const x = rock.x + wind.y * across + wind.x * away;
          const z = rock.z - wind.x * across + wind.y * away;
          const y = terrain.getHeight(x, z);
          if (p.y >= 0) return new Vector3(x, y + p.y * tall, z);
          const buried = clamp(-p.y / DRIFT_DEPTH, 0, 1);
          return new Vector3(x, mix(y, Math.min(y, ...around(x, z)), buried * buried) + p.y, z);
        };
        const footprint = shape.points.slice(-DRIFT_RAYS).map(toGround);
        if (footprint.some((p) => route.distanceTo(p.x, p.z) < DRIFT_CLEARANCE || terrain.getHeight(p.x, p.z) < 10)) continue;
        // The edge of a drift has the colour of wet rock. The snow of the terrain needs no drift on top.
        const onSnow = footprint.filter((p) => terrain.getSurfaceType(p.x, p.z) === 'snow').length;
        if (onSnow > footprint.length * 0.25) continue;
        // Steps in the ground would cut through the snow and show its edge.
        const points = [...shape.points.slice(0, -DRIFT_RAYS).map(toGround), ...footprint];
        if (points.some((p, k) => k % 3 === 0 && shape.points[k]!.y > -0.2 && unevenness(p) > DRIFT_ROUGHNESS)) continue;
        // The first ring of the skirt must not stand above the lowest ground that the mesh can draw. The skirt
        // drops steeply from there, so that step would show as a wall.
        const brink = points.slice(1 + DRIFT_BRINK * DRIFT_RAYS, 1 + (DRIFT_BRINK + 1) * DRIFT_RAYS);
        if (brink.some((p) => p.y - drawnFloor(terrain, p.x, p.z) > 0.025)) continue;
        const contact = points[0]!;
        placed.push({
          rock: { x: rock.x, z: rock.z },
          contact: { x: contact.x, z: contact.z },
          start: snow.vertexCount,
          count: shape.points.length,
          ring: DRIFT_RAYS,
        });
        writeDrift(snow, shape, points, toGround(DRIFT_BOTTOM));
        const last = points.slice(1 + (DRIFT_BRINK - 1) * DRIFT_RAYS, 1 + DRIFT_BRINK * DRIFT_RAYS);
        // Ray 14 points downwind. The rays behind 100 degrees end below the rock.
        margins.push(last.map((p, k) => ({ x: (p.x + brink[k]!.x) / 2, z: (p.z + brink[k]!.z) / 2 })).slice(6, 23));
        drifts.push({ x: contact.x + wind.x * long * 0.5, z: contact.z + wind.y * long * 0.5, radius: Math.max(long, wide) });
        break;
      }
    });
  }
  // The drifts have their final places in the geometry, so one instance shows them all.
  const drift = new Prop(snow.build('snow-drift'), materials.snow, 0, false);
  drift.geometry.userData.drifts = placed;
  mergedTriangles = drift.triangles;
  if (placed.length > 0) drift.matrices.push(new Matrix4());

  const bedrock = new MeshWriter();
  const ribs: PlacedRib[] = [];
  const clasts: PlacedClast[] = [];
  /** Places of the ribs and the scree, which moss must not cover. */
  const bare: { x: number; z: number; radius: number }[] = [];
  /** Writes one set block. Its walls are darker toward the ground, because the root is dark. */
  const writeStone = ({ solid, above }: Bedded, [dark, light]: readonly [Color, Color], tone: number): StonePart => {
    const start = bedrock.vertexCount;
    const salt = seed + start;
    bedrock.solid(solid, (p, n, target) => {
      if (above.get(p)! < 0) {
        target.copy(BASALT_DARK);
        return;
      }
      const grain = noise2(p.x * 7 + p.y * 5 + 900, p.z * 7 - p.y * 4 + 900, salt);
      target.lerpColors(dark, light, clamp(tone * (0.2 + 0.4 * grain) + 0.5 * Math.max(0, n.y) * (0.6 + 0.4 * grain), 0, 1));
    });
    return { start, count: bedrock.vertexCount - start };
  };
  const clearOfLane = (solid: Solid) => solid.vertices.every((p) => route.distanceTo(p.x, p.z) >= BARE_CLEARANCE);

  // Bedrock shows through the gravel on both shoulders of the climb. All ribs run along the strike of the flow.
  if (density > 0 && !scanned) {
    const random = createRandom(seed + 500);
    const count = clamp(Math.round(RIB.count * density), RIB.least, RIB.count);
    const raised = Array.from({ length: Math.ceil(route.length) }, (_, s) => s).filter((s) => {
      const p = route.at(s);
      return terrain.getHeight(p.x, p.z) > LAVA_LOW;
    });
    const [first, last] = [raised[0] ?? 0, route.length - 4];
    /** Even places along the climb, then the places between them, for ribs that found no free ground. */
    const slots = [0.25, 0.75].flatMap((half) => Array.from({ length: count }, (_, i) => (i + half) / count));
    for (const share of slots) {
      const blocks = carveRib(random);
      const along = mix(first, last, clamp(share + range(random, -0.15, 0.15) / count, 0, 1));
      const swing = strike + range(random, -0.25, 0.25);
      const tone = range(random, 0.7, 1);
      const wanted = random() < 0.5 ? -1 : 1;
      if (ribs.length >= count) break;
      const places: { x: number; z: number; yaw: number; score: number; middles: GroundPoint[] }[] = [];
      for (const shift of [0, -1.2, 1.2, -2.4, 2.4, -3.6, 3.6]) {
        const p = route.at(clamp(along + shift, 0, route.length));
        for (const side of [wanted, -wanted]) {
          for (let away = BARE_CLEARANCE + 0.5; away <= RIB.reach; away += 0.35) {
            const [x, z] = [p.x - p.dz * away * side, p.z + p.dx * away * side];
            if (ribs.some((rib) => Math.hypot(rib.x - x, rib.z - z) < RIB.apart)) continue;
            // The low row of blocks is on the side of the path.
            const yaw = (p.x - x) * Math.sin(swing) + (p.z - z) * Math.cos(swing) < 0 ? swing + Math.PI : swing;
            const [cos, sin] = [Math.cos(yaw), Math.sin(yaw)];
            const middles = blocks.map((b) => ({ x: x + b.x * cos + b.z * sin, z: z - b.x * sin + b.z * cos }));
            if (middles.some((m) => route.distanceTo(m.x, m.z) < BARE_CLEARANCE)) continue;
            if (cairn.matrices.some((_, k) => middles.some((m) => Math.hypot(zones[k]!.x - m.x, zones[k]!.z - m.z) < zones[k]!.radius))) continue;
            // A rib may run into an outcrop, but most of it must be in sight.
            const hidden = middles.filter((m) => zones.some((o) => Math.hypot(o.x - m.x, o.z - m.z) < 0.8 * (o.radius - BODY_RADIUS))).length;
            if (hidden > 2) continue;
            places.push({ x, z, yaw, middles, score: away + 1.2 * hidden + 0.25 * Math.abs(shift) + (side === wanted ? 0 : 0.8) });
          }
        }
      }
      places.sort((a, b) => a.score - b.score);
      // The ground is slow to read, so only the best places come this far.
      for (const { x, z, yaw, middles } of places) {
        if (slopeAt(x, z) > 34 || middles.some((m) => !isDry(m.x, m.z))) continue;
        const turn = alongSlope(terrain, x, z, yaw);
        const set: Bedded[] = [];
        for (const { x: bx, z: bz, solid } of blocks) {
          const at = new Vector3(bx, 0, bz).applyQuaternion(turn);
          const one = bed(terrain, solid, x + at.x, z + at.z, turn);
          if (!one || one.up < 0.05 || one.up > RIB.height[1] || !clearOfLane(one.solid)) break;
          set.push(one);
        }
        const height = Math.max(0, ...set.map((one) => one.up));
        if (set.length < blocks.length || height < RIB.height[0]) continue;
        ribs.push({ x, z, height, blocks: set.map((one) => writeStone(one, BEDROCK, tone * range(random, 0.75, 1))) });
        for (const { solid } of set) {
          const middle = centroid(solid);
          bare.push({ x: middle.x, z: middle.z, radius: 0.5 });
        }
        break;
      }
    }
  }

  // Frost and wind leave sharp stones where the snow ends and where the outcrops shed them, never on open ground.
  {
    const random = createRandom(seed + 600);
    /** Lays one stone at a wanted place. */
    const lay = (x: number, z: number, size: number, at: PlacedClast['at']): boolean => {
      if (route.distanceTo(x, z) < BARE_CLEARANCE || bare.some((o) => Math.hypot(o.x - x, o.z - z) < o.radius + 0.3 * size)) return false;
      if (!isDry(x, z) || slopeAt(x, z) > 34) return false;
      const squash = range(random, ...CLAST.squash);
      const solid = carveBlock(random, {
        halfX: size / 2,
        halfZ: (size / 2) * range(random, 0.62, 0.92),
        depth: CLAST.depth,
        top: size * squash,
        dip: new Vector2(range(random, -0.35, 0.35), range(random, -0.35, 0.35)),
        joints: 3,
        chips: 1,
      });
      const yaw = random() * Math.PI * 2;
      const one = bed(terrain, solid, x, z, alongSlope(terrain, x, z, yaw));
      if (!one || one.up < CLAST.squash[0] * size || one.up > CLAST.squash[1] * size || !clearOfLane(one.solid)) return false;
      clasts.push({ x, z, size, squash: one.up / size, at, ...writeStone(one, SCREE, range(random, 0.6, 1)) });
      bare.push({ x, z, radius: 0.35 * size });
      return true;
    };
    /** A large stone first, then smaller ones beside it. */
    const cluster = (at: PlacedClast['at'], spot: (k: number) => GroundPoint | null) => {
      for (let k = 0; k < CLAST.cluster; k++) {
        const size = mix(CLAST.size[1], CLAST.size[0], clamp((k + range(random, 0, 1.1)) / CLAST.cluster, 0, 1) ** 0.8);
        for (let tries = 0; tries < 4; tries++) {
          const p = spot(k);
          if (p && lay(p.x, p.z, size, at)) break;
        }
      }
    };
    const tasks: (() => void)[][] = [[], [], []];
    margins.forEach((margin, i) => {
      const middle = placed[i]!.contact;
      for (const half of [0, 1]) {
        const from = (half + random()) * 0.5 * (margin.length - 1);
        tasks[half]!.push(() =>
          cluster('drift', (k) => {
            const t = clamp(from + range(random, -0.9, 0.9) * Math.min(k, 2), 0, margin.length - 1.001);
            const [a, b] = [margin[Math.floor(t)]!, margin[Math.floor(t) + 1]!];
            const [x, z] = [mix(a.x, b.x, t % 1), mix(a.z, b.z, t % 1)];
            // Some stones stand in the thin snow, and most lie just outside it.
            const [out, far] = [range(random, -0.14, 0.32), Math.hypot(x - middle.x, z - middle.z) || 1];
            return { x: x + ((x - middle.x) / far) * out, z: z + ((z - middle.z) / far) * out };
          }),
        );
      }
    });
    for (const rock of rocks) {
      yield PLAIN.scatter;
      if (route.distanceTo(rock.x, rock.z) > 7.5 || terrain.getHeight(rock.x, rock.z) < LAVA_LOW) continue;
      let near = route.at(0);
      for (let s = 0; s <= route.length; s += 1) {
        const p = route.at(s);
        if (Math.hypot(p.x - rock.x, p.z - rock.z) < Math.hypot(near.x - rock.x, near.z - rock.z)) near = p;
      }
      const facing = Math.atan2(near.z - rock.z, near.x - rock.x) + range(random, -0.9, 0.9);
      tasks[2]!.push(() => {
        const find = wallFinder(terrain, rock);
        cluster('toe', () => {
          const angle = facing + range(random, -0.45, 0.45);
          const [dx, dz] = [Math.cos(angle), Math.sin(angle)];
          const wall = find(rock.x, rock.z, dx, dz);
          const away = wall + range(random, 0.04, 0.42);
          return wall > 0 ? { x: rock.x + dx * away, z: rock.z + dz * away } : null;
        });
      });
    }
    // Every drift and outcrop gets its turn before any gets a second one, from the top down to the beach.
    const order = tasks.map((list) => list.map((task) => ({ task, rank: random() })).sort((a, b) => a.rank - b.rank));
    for (let i = 0; order.some((list) => i < list.length); i++) {
      for (const list of order) if (!scanned && list[i] && clasts.length + CLAST.cluster <= CLAST.count * density) list[i]!.task();
    }
  }
  const outcrops = new Prop(bedrock.build('ridge-bedrock'), materials.bedrock, 0, true);
  outcrops.geometry.userData.ribs = ribs;
  outcrops.geometry.userData.clasts = clasts;
  mergedTriangles += outcrops.triangles;
  if (outcrops.triangles > 0) outcrops.matrices.push(new Matrix4());

  const cushions: { x: number; z: number; radius: number }[] = [];
  /** `nestle` is the share of its radius that a hummock keeps out of the zone of a rock. */
  const plant = (x: number, z: number, size: number, nestle: number, random: Random): boolean => {
    if (written() > TRIANGLES.moss || !inBand(x, z, 6, 28, 33.5) || terrain.getSurfaceType(x, z) === 'snow') return false;
    const prop = hummocks[random() < 0.5 ? 0 : 1]!;
    const radius = prop.radius * size;
    if (cushions.some((c) => Math.hypot(c.x - x, c.z - z) < 0.62 * (c.radius + radius))) return false;
    if (zones.some((c) => Math.hypot(c.x - x, c.z - z) < c.radius + radius * nestle)) return false;
    if (drifts.some((c) => Math.hypot(c.x - x, c.z - z) < c.radius + radius)) return false;
    if (bare.some((c) => Math.hypot(c.x - x, c.z - z) < c.radius + 0.8 * radius)) return false;
    const scale = new Vector3(size * range(random, 0.85, 1.15), size * range(random, 0.75, 1.2), size);
    const spot = seat(terrain, prop, { x, z, yaw: random() * Math.PI * 2, scale, tilt: 0.9 });
    if (spot.sunk > 0.12 * size || !clearsRoute(spot.footprint)) return false;
    const tint = range(random, 0.86, 1);
    // A place that is too steep stays bare, so that the rest of the colony keeps its layout.
    cushions.push({ x, z, radius });
    if (overhangs(x, z, radius) || settle(terrain, prop, spot) > BURIED * prop.height * scale.y) return false;
    prop.matrices.push(spot.matrix);
    prop.tints.push(tint);
    return true;
  };
  // Moss first takes the sheltered feet of the outcrops beside the path, then the open slope.
  {
    const random = createRandom(seed + 390);
    for (const rock of lining) {
      yield PLAIN.scatter;
      const turn = random() * Math.PI * 2;
      const size = range(random, 0.5, 0.95);
      if (random() > 0.6 * density) continue;
      for (let k = 0; k < 8; k++) {
        const angle = turn + (k / 8) * Math.PI * 2;
        const away = rock.radius - BODY_RADIUS + 0.35 * size;
        if (plant(rock.x + Math.cos(angle) * away, rock.z + Math.sin(angle) * away, size, -0.45, random)) break;
      }
    }
  }
  yield* scatter(400, 48, Math.min(spread, 36), (x, z, random) => {
    // Moss grows in colonies, not as an even sprinkle.
    if (noise2(x * 0.085 + 500, z * 0.085 + 500, seed) < range(random, 0.38, 0.62)) return false;
    return plant(x, z, mix(0.45, 1.35, random() ** 1.7), 0.4, random);
  });

  const dressed = scanned && (yield* within(dressCleft(terrain, route, scanned, {
    rocks: rocks.map((rock) => ({ ...rock, tall: rock.prop === buttress, columns: rock.prop === buttress || rock.prop === ledge })),
    moss: hummocks.flatMap((prop) => prop.matrices.map((m) => ({ ...originOf(m), radius: prop.radius * m.getMaxScaleOnAxis() }))),
    cairns, zones, addZone, blocksVista, isDry, clearance, density, seed,
  }), PLAIN.scatter, 1));
  // The scanned set stands in the same circles, and nothing of the plain set stays.
  if (dressed) for (const prop of [cairn, buttress, ledge, crag, talus, ...hummocks]) prop.matrices.length = 0;

  const props = [...solids, drift, outcrops];
  const group = new Group();
  group.name = 'ridge-assets';
  const meshes: InstancedMesh[] = [];
  const stats = { drawCalls: 0, triangles: 0, instances: 0 };
  for (const prop of props) {
    if (prop.matrices.length === 0) continue;
    const mesh = new InstancedMesh(prop.geometry, prop.material, prop.matrices.length);
    mesh.name = prop.geometry.name;
    mesh.castShadow = prop.castShadow;
    mesh.receiveShadow = true;
    prop.matrices.forEach((matrix, i) => mesh.setMatrixAt(i, matrix));
    prop.tints.forEach((tint, i) => mesh.setColorAt(i, mixColor.setScalar(tint)));
    mesh.computeBoundingBox();
    mesh.computeBoundingSphere();
    meshes.push(mesh);
    group.add(mesh);
    stats.drawCalls += 1;
    stats.instances += prop.matrices.length;
    stats.triangles += prop.triangles * prop.matrices.length;
  }

  const cairnStats = { ...stats };
  if (dressed) {
    group.add(...dressed.meshes);
    Object.defineProperties(stats, {
      drawCalls: { get: () => cairnStats.drawCalls + dressed.stats().drawCalls },
      triangles: { get: () => cairnStats.triangles + dressed.stats().triangles },
      instances: { get: () => cairnStats.instances + dressed.stats().instances },
    });
  }

  return {
    group,
    stats,
    update(_elapsed, auroraIntensity, eye) {
      if (eye) dressed?.update(eye);
      for (const { sheenColor } of [materials.moss, materials.bedrock]) {
        sheenColor.lerpColors(SHEEN_QUIET, SHEEN_AURORA, clamp(auroraIntensity, 0, 1));
      }
    },
    getObstacleZones: () => zones.map((zone) => ({ ...zone })),
    dispose() {
      group.removeFromParent();
      group.clear();
      for (const mesh of meshes) mesh.dispose();
      dressed?.dispose();
      for (const prop of props) prop.geometry.dispose();
      for (const material of Object.values(materials)) material.dispose();
      meshes.length = 0;
    },
  };
}

/** Roughness values are from the material table in docs/reference-study.md. */
function createMaterials(textures: NonNullable<RidgeAssetsOptions['textures']>, { climate, auroraLight }: DressingInputs) {
  const common = { vertexColors: true, metalness: 0 };
  const basalt = new MeshStandardMaterial({ ...common, name: 'ridge-basalt', roughness: 0.8 });
  // Cairns and erratics carry snow and rock on one mesh. This value is in the range of both.
  const stone = new MeshStandardMaterial({ ...common, name: 'ridge-stone', roughness: 0.76 });
  const snow = new MeshStandardMaterial({ ...common, name: 'ridge-snow', roughness: 0.68 });
  // This value is in the range of both bedrock and dry scree. The sheen is faint light at a low angle.
  const bedrock = new MeshPhysicalMaterial({
    ...common,
    name: 'ridge-bedrock',
    roughness: 0.78,
    sheen: 0.22,
    sheenRoughness: 0.45,
    sheenColor: SHEEN_QUIET,
  });
  const moss = new MeshPhysicalMaterial({
    ...common,
    name: 'ridge-moss',
    roughness: 0.93,
    sheen: 0.28,
    sheenRoughness: 0.8,
    sheenColor: SHEEN_QUIET,
  });
  const apply = (material: MeshStandardMaterial, maps: SurfaceMaps | undefined) => {
    if (maps?.normalMap) {
      material.normalMap = maps.normalMap;
      material.normalScale.setScalar(maps.normalScale ?? 1);
    }
    if (maps?.roughnessMap) {
      material.roughnessMap = maps.roughnessMap;
      material.roughness = 1;
    }
  };
  apply(basalt, textures.rock);
  apply(stone, textures.rock);
  apply(bedrock, textures.rock);
  apply(snow, textures.snow);
  apply(moss, textures.moss);
  const all = { basalt, stone, bedrock, snow, moss };
  if (climate) for (const material of Object.values(all)) inValleyAir(material, climate, auroraLight);
  return all;
}

/** Puts a plain material in the fog of the valley. A scene with `climate` has no fog of its own. */
export function inValleyAir(material: MeshStandardMaterial, climate: ClimateUniforms, auroraLight: { value: Color } = { value: new Color(0, 0, 0) }): void {
  material.fog = false;
  material.customProgramCacheKey = () => 'ridge-valley-air';
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, climate, { uAuroraLight: auroraLight });
    shader.vertexShader = after(after(shader.vertexShader, 'common', 'varying vec3 vRidgePlace;'), 'begin_vertex', /* glsl */ `
  vec4 ridgePlace = vec4( transformed, 1.0 );
  #ifdef USE_INSTANCING
    ridgePlace = instanceMatrix * ridgePlace;
  #endif
  vRidgePlace = ( modelMatrix * ridgePlace ).xyz;`);
    shader.fragmentShader = before(
      after(shader.fragmentShader, 'common', `varying vec3 vRidgePlace;\nuniform vec3 uAuroraLight;\n${CLIMATE_ATMO_GLSL}`),
      'opaque_fragment', 'outgoingLight = icelandHeightFog( outgoingLight, vRidgePlace, cameraPosition, uAuroraLight );',
    );
  };
}

// ---------------------------------------------------------------------------------------------
// Scanned dressing: material, placing and levels of detail. The shore and the sea-arch use them too.
// ---------------------------------------------------------------------------------------------

/** Metres for one UV unit of the sculpted basalt (`uvMetres` in the model list). */
const SCULPT_UV = 2;
/**
 * The cliff map reflects 1.8 % of the light, as the ground wants it. Baked cover, joints and spray take more away on the
 * sculpted basalt, which left it black on a quiet night. This brings it to 3 to 5 %, beside the scans with their 5 to 6 %.
 */
export const SCULPT_TINT = 2.2;

/** The least roughness of scanned rock, dry and wet. Old volcanic rock is matt. Below this the low moon draws it as varnish or foil. */
export const ROCK_FLOOR = { dry: 0.72, wet: 0.45 } as const;

/** Metres that driftwood lies deeper than its scan asks for. Years of storms have filled the sand in around it. */
export const DRIFT_SINK = 0.14;

export interface RockFinish extends Pick<DressingInputs, 'climate' | 'auroraLight'> {
  readonly name: string;
  /** Snow in the cracks that look at the sky, 0 to 1. */
  readonly snow?: number;
  /** Black sand and ash on the ledges, 0 to 1. It ties a rock to the ground beside it. */
  readonly ash?: number;
  /** Water wets the rock up to the height `level`, within `reach` metres of (x, z). */
  readonly splash?: { readonly x: number; readonly z: number; readonly reach: number; readonly level: number };
  /** Multiplies the colour of the maps. */
  readonly tint?: number;
}

export interface BasaltFinish extends RockFinish {
  /** Metres of rock for one unit of the UVs. Smaller gives finer cracks, for rock that a walker can touch. */
  readonly uvMetres?: number;
  /** Strength of the normal map. */
  readonly relief?: number;
}

/** Kaplanyan and Hill: what a pixel cannot show of the normals goes into the roughness. No facet glitters. */
export const ROCK_AA = /* glsl */ `
  vec3 rockDx = dFdx( normal );
  vec3 rockDy = dFdy( normal );
  float rockSpread = min( 0.5 * ( dot( rockDx, rockDx ) + dot( rockDy, rockDy ) ), 0.22 );
  roughnessFactor = max( roughnessFactor, 0.30 );
  roughnessFactor = sqrt( sqrt( clamp( pow4( roughnessFactor ) + rockSpread, 0.0, 1.0 ) ) );`;

const ROCK_NOISE = /* glsl */ `
float rockHash( vec3 p ) {
  p = fract( p * 0.1031 );
  p += dot( p, p.zyx + 31.32 );
  return fract( ( p.x + p.y ) * p.z );
}
float rockNoise( vec3 p ) {
  vec3 i = floor( p );
  vec3 f = fract( p );
  f = f * f * ( 3.0 - 2.0 * f );
  return mix(
    mix( mix( rockHash( i ), rockHash( i + vec3( 1.0, 0.0, 0.0 ) ), f.x ),
         mix( rockHash( i + vec3( 0.0, 1.0, 0.0 ) ), rockHash( i + vec3( 1.0, 1.0, 0.0 ) ), f.x ), f.y ),
    mix( mix( rockHash( i + vec3( 0.0, 0.0, 1.0 ) ), rockHash( i + vec3( 1.0, 0.0, 1.0 ) ), f.x ),
         mix( rockHash( i + vec3( 0.0, 1.0, 1.0 ) ), rockHash( i + vec3( 1.0, 1.0, 1.0 ) ), f.x ), f.y ), f.z );
}`;

const after = (source: string, chunk: string, code: string): string => {
  const mark = `#include <${chunk}>`;
  if (!source.includes(mark)) throw new Error(`The rock material needs ${mark}`);
  return source.replace(mark, `${mark}\n${code}`);
};

const before = (source: string, chunk: string, code: string): string => {
  const mark = `#include <${chunk}>`;
  if (!source.includes(mark)) throw new Error(`The rock material needs ${mark}`);
  return source.replace(mark, `${code}\n${mark}`);
};

/** Gives a standard material the weather of this coast. `uv` scales the UVs of the mesh. `sculpted` meshes have COLOR_0 and _curvature. */
function weatherRock(material: MeshStandardMaterial, finish: RockFinish, { uv = 1, sculpted = false } = {}): MeshStandardMaterial {
  const { climate, splash } = finish;
  const auroraLight = finish.auroraLight ?? { value: new Color(0, 0, 0) };
  const splashAt = { value: splash ? new Vector4(splash.x, splash.z, splash.reach, splash.level) : new Vector4(0, 0, 1, -1000) };
  const ground = { value: new Vector3(finish.snow ?? 0, finish.ash ?? 0, finish.tint ?? 1) };
  material.name = finish.name;
  material.metalness = 0;
  material.metalnessMap = null;
  if (climate) material.fog = false; // The fog of the valley takes its place.
  material.userData.rock = { splash: splashAt, ground };
  const variant = `rock-2-${sculpted}-${uv.toFixed(4)}-${climate !== undefined}`;
  material.customProgramCacheKey = () => variant;
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, { uRockSplash: splashAt, uRockGround: ground }, climate ? { ...climate, uAuroraLight: auroraLight } : {});
    const varyings = `varying vec3 vRockPlace;${sculpted ? '\nvarying float vRockWear;' : ''}`;
    let vertex = after(shader.vertexShader, 'common', `${sculpted ? 'attribute float _curvature;\n' : ''}${varyings}`);
    vertex = after(vertex, 'begin_vertex', /* glsl */ `
  vec4 rockPlace = vec4( transformed, 1.0 );
  #ifdef USE_INSTANCING
    rockPlace = instanceMatrix * rockPlace;
  #endif
  vRockPlace = ( modelMatrix * rockPlace ).xyz;
  ${sculpted ? 'vRockWear = _curvature;' : ''}`);
    if (uv !== 1) {
      const scale = uv.toFixed(6);
      vertex = after(vertex, 'uv_vertex', ['MAP|vMapUv', 'NORMALMAP|vNormalMapUv', 'ROUGHNESSMAP|vRoughnessMapUv', 'AOMAP|vAoMapUv']
        .map((pair) => pair.split('|'))
        .map(([define, name]) => `#ifdef USE_${define}\n  ${name} *= ${scale};\n#endif`).join('\n'));
    }
    shader.vertexShader = vertex;

    // The scans and the PBR maps have full normals. Nothing outside may turn on the two-channel kind for them.
    let fragment = `#undef USE_PACKED_NORMALMAP\n${shader.fragmentShader}`;
    fragment = after(fragment, 'common', `${varyings}
uniform vec4 uRockSplash;
uniform vec3 uRockGround;
${ROCK_NOISE}
${climate ? `uniform vec3 uAuroraLight;\n${CLIMATE_ATMO_GLSL}` : ''}`);
    // The baked occlusion darkens the skylight. On the colour itself it only leaves dust and damp in the cracks.
    // The kit bakes it in gray. Only the broken floor stones have a tone of their own.
    if (sculpted) fragment = fragment.replace('#include <color_fragment>', '#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA )\n  diffuseColor.rgb *= mix( 0.62, 1.12, vColor.r ) * ( vColor.rgb + 0.0001 ) / ( vColor.r + 0.0001 );\n#endif');
    fragment = after(fragment, 'normal_fragment_maps', /* glsl */ `
  float rockCavity = 1.0;
  #ifdef USE_AOMAP
    rockCavity *= texture2D( aoMap, vAoMapUv ).r;
  #endif
  ${sculpted ? `#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA )
    rockCavity *= vColor.r;
  #endif` : ''}
  roughnessFactor = mix( ${ROCK_FLOOR.dry.toFixed(2)}, 1.0, roughnessFactor );
  {
    vec3 rockUp = inverseTransformDirection( normal, viewMatrix );
    float rockBroad = rockNoise( vRockPlace * 0.37 );
    float rockFine = rockNoise( vRockPlace * 2.9 + 17.0 );
    diffuseColor.rgb *= uRockGround.z * mix( 0.80, 1.20, rockBroad );
    ${sculpted ? `// Chipped edges are lighter and rougher. Damp and dust stay in the joints.
    float rockChip = smoothstep( 0.45, 0.98, vRockWear ) * ( 0.35 + 0.65 * rockFine );
    float rockJoint = smoothstep( -0.35, -0.95, vRockWear );
    diffuseColor.rgb *= ( 1.0 + 0.42 * rockChip ) * ( 1.0 - 0.30 * rockJoint );
    roughnessFactor = min( 1.0, roughnessFactor + 0.06 * rockChip );` : ''}
    float rockAsh = uRockGround.y * smoothstep( 0.62, 0.93, rockUp.y + 0.16 * ( rockFine - 0.5 ) );
    diffuseColor.rgb = mix( diffuseColor.rgb, vec3( 0.020, 0.021, 0.024 ) * ( 0.75 + 0.6 * rockFine ), 0.72 * rockAsh );
    // Snow lies only where a ledge or a crack looks at the sky.
    float rockHollow = smoothstep( 0.80, 0.42, rockCavity + 0.22 * ( rockFine - 0.5 ) );
    float rockSnow = uRockGround.x * smoothstep( 0.55, 0.84, rockUp.y ) * rockHollow * smoothstep( 0.30, 0.58, rockBroad );
    // The fine grain of a steep wall has no ledge that can hold snow. There it would only draw white scratches.
    rockSnow *= smoothstep( 0.22, 0.55, inverseTransformDirection( nonPerturbedNormal, viewMatrix ).y );
    diffuseColor.rgb = mix( diffuseColor.rgb, vec3( 0.42, 0.49, 0.60 ), 0.85 * rockSnow );
    roughnessFactor = mix( roughnessFactor, 0.80, rockSnow );
    // Spray and surf: dark, damp rock with a ragged upper edge. The film fills the fine grain, so its normals are softer.
    float rockWet = 1.0 - smoothstep( uRockSplash.w - 0.45, uRockSplash.w + 0.45, vRockPlace.y + 1.1 * ( rockBroad - 0.5 ) + 0.4 * ( rockFine - 0.5 ) );
    rockWet *= 1.0 - smoothstep( 0.7 * uRockSplash.z, uRockSplash.z, distance( vRockPlace.xz, uRockSplash.xy ) );
    diffuseColor.rgb *= 1.0 - 0.48 * rockWet;
    roughnessFactor = mix( roughnessFactor, ${ROCK_FLOOR.wet.toFixed(2)} + 0.13 * rockFine, 0.94 * rockWet );
    normal = normalize( mix( normal, nonPerturbedNormal, ${sculpted ? '0.20' : '0.50'} * rockWet ) );
  }
${ROCK_AA}`);
    if (sculpted) fragment = after(fragment, 'aomap_fragment', /* glsl */ `
  #if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA )
    reflectedLight.indirectDiffuse *= mix( 0.22, 1.0, vColor.r );
    reflectedLight.indirectSpecular *= mix( 0.12, 1.0, vColor.r );
  #endif`);
    if (climate) fragment = before(fragment, 'opaque_fragment', /* glsl */ `
  {
    vec3 rockNormal = inverseTransformDirection( normal, viewMatrix );
    vec3 rockToEye = normalize( cameraPosition - vRockPlace );
    // The moon keeps out of this rim: its shadow is not known here.
    outgoingLight += rockCavity * icelandBasaltRim( rockNormal, rockToEye, roughnessFactor, 0.0 );
    outgoingLight = icelandHeightFog( outgoingLight, vRockPlace, cameraPosition, uAuroraLight );
  }`);
    shader.fragmentShader = fragment;
  };
  return material;
}

/** The material of a scan, with its own maps, in the weather of this coast. Dispose the copy, never its textures. */
export const createScanMaterial = (assets: AssetKit, name: string, finish: RockFinish): MeshStandardMaterial =>
  weatherRock((assets.get(name).material as MeshStandardMaterial).clone(), finish);

/** Tiled cliff basalt for the sculpted columns and the arch. */
export function createBasaltMaterial(pbr: PbrTextureSet, { uvMetres = SCULPT_UV, relief = 1, ...finish }: BasaltFinish): MeshStandardMaterial {
  const { maps, tileMetres } = pbr.props.basalt;
  const material = new MeshStandardMaterial({ ...maps, metalness: 0, roughness: 1, vertexColors: true });
  material.normalScale.setScalar(relief);
  return weatherRock(material, { tint: SCULPT_TINT, ...finish }, { uv: SCULPT_UV ** 2 / (tileMetres * uvMetres), sculpted: true });
}

const isSculpted = (name: string) => name.startsWith('basalt_');

type Ground = Pick<TerrainSampler, 'getHeight'>;

/** Remembers heights on a square grid and reads between them. Placing asks for the same ground many times. */
function gridGround(read: (x: number, z: number) => number, cell: number): Ground {
  const tiles = new Map<number, Float64Array<ArrayBuffer>>();
  let last = new Float64Array(0);
  let lastKey = NaN;
  const at = (i: number, j: number) => {
    const key = ((i >> 6) + 4096) * 8192 + (j >> 6) + 4096;
    if (key !== lastKey) {
      let tile = tiles.get(key);
      if (!tile) tiles.set(key, (tile = new Float64Array(4096).fill(NaN)));
      last = tile;
      lastKey = key;
    }
    const tile = last;
    const place = (i & 63) * 64 + (j & 63);
    const y = tile[place]!;
    return Number.isNaN(y) ? (tile[place] = read(i * cell, j * cell)) : y;
  };
  return {
    getHeight(x, z) {
      const i = Math.floor(x / cell);
      const j = Math.floor(z / cell);
      const u = x / cell - i;
      const w = z / cell - j;
      return mix(mix(at(i, j), at(i + 1, j), u), mix(at(i, j + 1), at(i + 1, j + 1), u), w);
    },
  };
}

/** The exact ground, and the lowest ground that the drawn mesh can show. Both read from a grid. */
export function dressingGround(terrain: Ground): { exact: Ground; drawn: Ground } {
  const exact = gridGround((x, z) => terrain.getHeight(x, z), 0.3);
  return { exact, drawn: gridGround((x, z) => drawnFloor(exact, x, z), 0.6) };
}

/** Copies of the meshes of a kit model with another shape, near and far. The `Dressing` that places them frees them. */
export type Form = readonly BufferGeometry[];

export interface ScanPlace {
  readonly name: string;
  readonly matrix: Matrix4;
  /** Left out, the place shows the meshes of the kit. */
  readonly form?: Form;
  /** Metres where a small thing is no longer drawn. Left out, the model decides. */
  readonly reach?: number;
}

/** Gives a mesh a new shape. `move` changes a point. The normals follow from how it moves the space around the point. */
export function reshaped(source: BufferGeometry, move: (p: Vector3) => Vector3): BufferGeometry {
  const geometry = source.clone();
  const [position, normal] = [source.getAttribute('position'), source.getAttribute('normal')];
  const [at, way] = [new Float32Array(position.count * 3), new Float32Array(position.count * 3)];
  const [p, n, here, a, b, c, turned] = Array.from({ length: 7 }, () => new Vector3()) as [Vector3, Vector3, Vector3, Vector3, Vector3, Vector3, Vector3];
  const e = 0.03;
  for (let i = 0; i < position.count; i++) {
    p.fromBufferAttribute(position, i);
    n.fromBufferAttribute(normal, i);
    move(here.copy(p));
    move(a.copy(p).setX(p.x + e)).sub(here);
    move(b.copy(p).setY(p.y + e)).sub(here);
    move(c.copy(p).setZ(p.z + e)).sub(here);
    const face = turned.crossVectors(b, c).multiplyScalar(n.x).add(p.crossVectors(c, a).multiplyScalar(n.y)).add(p.crossVectors(a, b).multiplyScalar(n.z)).normalize();
    here.toArray(at, i * 3);
    face.toArray(way, i * 3);
  }
  geometry.setAttribute('position', new Float32BufferAttribute(at, 3));
  geometry.setAttribute('normal', new Float32BufferAttribute(way, 3));
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return geometry;
}

/**
 * A mesh with fewer triangles and the same maps, for a stone as small as a hand. The shortest edges go first. Corners on a
 * seam of the map stay, so no part of the picture smears over the next.
 */
export function coarser(source: BufferGeometry, triangles: number): BufferGeometry {
  const [p, normals] = [cornersOf(source), source.getAttribute('normal')];
  const n = p.map((_, i) => new Vector3().fromBufferAttribute(normals, i));
  const same = new Map<string, number>();
  const keyOf = (v: Vector3) => v.toArray().map((c) => Math.round(c * 1e4)).join();
  for (const v of p) same.set(keyOf(v), (same.get(keyOf(v)) ?? 0) + 1);
  let faces = Array.from({ length: source.getIndex()!.count / 3 }, (_, f) => [0, 1, 2].map((k) => source.getIndex()!.getX(3 * f + k)));
  const [u, v, w] = [new Vector3(), new Vector3(), new Vector3()];
  const facing = (a: number, b: number, c: number, out: Vector3) => out.subVectors(p[b]!, p[a]!).cross(w.subVectors(p[c]!, p[a]!));
  for (let left = 60; faces.length > triangles && left > 0; left--) {
    const around = p.map((): number[] => []);
    faces.forEach((face, f) => face.forEach((corner) => around[corner]!.push(f)));
    const edges = faces.flatMap((face) => face.map((a, k) => ({ a, b: face[(k + 1) % 3]! }))).filter(({ a }) => same.get(keyOf(p[a]!)) === 1);
    const cost = ({ a, b }: { a: number; b: number }) => p[a]!.distanceTo(p[b]!) * (1.2 - n[a]!.dot(n[b]!));
    const moved = new Map<number, number>();
    const still = new Set<number>();
    let gone = 0;
    for (const { a, b } of edges.map((edge) => ({ ...edge, price: cost(edge) })).sort((x, y) => x.price - y.price)) {
      if (faces.length - gone <= triangles) break;
      const ring = new Set(around[a]!.flatMap((f) => faces[f]!));
      if ([...ring].some((corner) => still.has(corner))) continue;
      const kept = around[a]!.map((f) => faces[f]!).filter((face) => !face.includes(b));
      // No face may turn over or fold.
      if (kept.some((face) => {
        const [x, y, z] = face.map((corner) => (corner === a ? b : corner)) as [number, number, number];
        return facing(x, y, z, u).normalize().dot(facing(face[0]!, face[1]!, face[2]!, v).normalize()) < 0.35;
      })) continue;
      moved.set(a, b);
      ring.forEach((corner) => still.add(corner));
      gone += around[a]!.length - kept.length;
    }
    if (moved.size === 0) break;
    faces = faces.map((face) => face.map((corner) => moved.get(corner) ?? corner)).filter(([a, b, c]) => a !== b && b !== c && c !== a);
  }
  const used = [...new Set(faces.flat())];
  const place = new Map(used.map((corner, i) => [corner, i]));
  const geometry = new BufferGeometry();
  for (const [name, { array, itemSize, normalized }] of Object.entries(source.attributes)) {
    const own = new (array.constructor as new (length: number) => typeof array)(used.length * itemSize);
    used.forEach((corner, i) => { for (let k = 0; k < itemSize; k++) own[i * itemSize + k] = array[corner * itemSize + k]!; });
    geometry.setAttribute(name, new BufferAttribute(own, itemSize, normalized));
  }
  geometry.setIndex(faces.flat().map((corner) => place.get(corner)!));
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return geometry;
}

/** One coarse mesh of a loose rock, for copies as small as a hand. A place that shows it needs a `reach` of its own. */
export const screeOf = (assets: AssetKit, name: string): Form => [coarser(assets.get(name).geometries[1] ?? assets.get(name).geometries[0]!, 150)];

/** Green and blue of a broken floor stone, for 1 of red. The basalt map is blue in the shade of a cleft. This makes plain, dark lava of it. */
const BROKEN_TONE = [0.82, 0.64] as const;
/** Shapes of loose stone for the floors. The first ones are blocky clasts, the last ones are flat slabs. */
const FLOOR_FORMS = { clasts: 5, slabs: 3 } as const;
export type FloorStones = { readonly clasts: readonly Form[]; readonly slabs: readonly Form[] };

/**
 * Broken basalt for the floors: sharp, flat faces and about 30 triangles, so that a floor can hold a thousand of them. The
 * scanned rocks cannot go under 200, because the seams of their maps must stay. It wears the basalt of the columns, whose map
 * repeats everywhere. One unit is the radius of the stone, and its widest part is at height 0.
 *
 * `broken` stones are for the foot of a wall: a ragged outline and a tilted break in place of a level top. Their faces are open
 * to the sky, so the material keeps its pale snow of the joints off them. That snow drew level tops as blue cubes in the cleft.
 */
export function floorStones(seed: number, broken = false): FloorStones {
  const next = createRandom(seed);
  const cut = (slab: boolean): Form => {
    const points: Vector3[] = [];
    const [tilt, low] = broken ? [range(next, 0.08, 0.2), next() * Math.PI * 2] : [0, 0];
    const ring = (count: number, y: number, wide: number, jitter: number) => {
      const first = next() * Math.PI * 2;
      for (let k = 0; k < count; k++) {
        const a = first + ((k + 0.7 * (next() - 0.5)) / count) * Math.PI * 2;
        // A slab is longer than it is broad.
        const r = wide * range(next, 1 - jitter, 1);
        const slant = y > 0.3 ? tilt * Math.cos(a - low) : 0;
        points.push(new Vector3(Math.cos(a) * r, y + slant + range(next, -0.08, 0.08), Math.sin(a) * r * 0.78));
      }
    };
    if (broken) {
      ring(slab ? 7 : 6, 0.5, slab ? 0.84 : 0.7, 0.46);
      ring(8, 0, 1, 0.34);
      ring(4, -0.6, 0.66, 0.3);
    } else if (slab) {
      ring(6, 0.5, 0.86, 0.22);
      ring(7, 0, 1, 0.16);
      ring(4, -0.6, 0.72, 0.3);
    } else {
      ring(5, 0.58, 0.74, 0.3);
      ring(7, 0.02, 1, 0.2);
      ring(3, -0.6, 0.62, 0.3);
    }
    const hull = new ConvexGeometry(points);
    const [position, normal] = [hull.getAttribute('position'), hull.getAttribute('normal')];
    const uv = new Float32Array(position.count * 2);
    const color = new Uint8Array(position.count * 4);
    for (let i = 0; i < position.count; i++) {
      const [x, y, z] = [position.getX(i), position.getY(i), position.getZ(i)];
      const [nx, ny, nz] = [Math.abs(normal.getX(i)), Math.abs(normal.getY(i)), Math.abs(normal.getZ(i))];
      uv.set(ny >= nx && ny >= nz ? [x, z] : nx > nz ? [z, y] : [x, y], i * 2);
      const shade = Math.round(255 * ((broken ? 0.86 : 0.5) + (broken ? 0.1 : 0.14) * normal.getY(i)));
      const [green, blue] = broken ? BROKEN_TONE : [1, 1];
      color.set([shade, Math.round(shade * green), Math.round(shade * blue), 255], i * 4);
    }
    hull.setAttribute('uv', new BufferAttribute(uv.map((c) => (0.4 * c) / SCULPT_UV + 0.37), 2));
    hull.setAttribute('color', new BufferAttribute(color, 4, true));
    hull.setAttribute('_curvature', new BufferAttribute(new Float32Array(position.count), 1));
    hull.setIndex(Array.from({ length: position.count }, (_, i) => i));
    hull.computeBoundingBox();
    hull.computeBoundingSphere();
    return [hull];
  };
  return { clasts: Array.from({ length: FLOOR_FORMS.clasts }, () => cut(false)), slabs: Array.from({ length: FLOOR_FORMS.slabs }, () => cut(true)) };
}

/**
 * One stone of the apron at the foot of a cleft wall, `away` metres from the middle of the way, or null for a bare place. Frost
 * drops the stones at the wall, so they lie thickest there and thin out toward the lane. The end of the apron runs in and out
 * along the way: a bed that ended at the lane itself drew a kerb. All are flat, and lower than a step.
 */
export function apronStone(random: () => number, s: number, side: number, foot: number, clearance: number): { slab: boolean; radius: number; high: number; away: number } | null {
  const [kind, size, flat, share, luck] = [random(), random(), random(), random(), random()];
  const slab = kind > 0.9;
  const radius = slab ? mix(0.24, 0.6, size) : kind > 0.5 ? mix(0.08, 0.2, size) : mix(0.035, 0.08, size);
  const most = foot + 0.9;
  const away = most - (most - clearance - radius - 0.03) * share ** 1.5;
  const end = clearance + 0.15 + (foot - clearance) * clamp(1.5 * noise2(s * 0.31 + 11 + side * 17, 3.5, 75) - 0.3, 0, 0.85);
  const thick = clamp((away - radius - end) / 1.2, 0, 1);
  // Thick beds, thin places and bare ground take turns.
  const bed = noise2(s * 0.42 + 40 + side * 31, away * 0.7 + 5, 73) + 0.35 * (noise2(s * 1.3 + 9, away * 1.7 + 20 + side * 9, 74) - 0.5);
  if (luck > (2.9 * bed - 0.55) * (0.05 + 0.95 * thick)) return null;
  return { slab, radius, high: slab ? mix(0.03, 0.07, flat) : Math.min(0.08, radius * mix(0.28, 0.5, flat)), away };
}

/** The lowest corner of a floor stone is at least this deep in the ground, in metres. */
const STONE_SINK = 0.022;

/**
 * Beds one floor stone. It lies along the ground, its top stands `high` over it, and its lower half is in it at every corner,
 * so none floats or shows its underside. Gives null where the ground bends too much for that.
 */
export function bedStone(ground: Ground, form: Form, x: number, z: number, radius: number, high: number, turn: number): Matrix4 | null {
  const slope = (dx: number, dz: number) => (ground.getHeight(x + dx, z + dz) - ground.getHeight(x - dx, z - dz)) / (2 * radius);
  const lie = new Quaternion().setFromUnitVectors(UP, new Vector3(-slope(radius, 0), 1, -slope(0, radius)).normalize());
  const matrix = new Matrix4().compose(new Vector3(x, 0, z), lie.multiply(new Quaternion().setFromAxisAngle(UP, turn)), new Vector3(radius, high * 2.4, radius));
  const places = uniquePlaces(form[0]!);
  const ups = upsOf(ground, places, matrix);
  const lift = high - Math.max(...ups);
  if (ups.some((up, i) => places.xyz[i * 3 + 1]! < -0.3 && up + lift > -0.01)) return null;
  // The thinnest pebbles are only 2 cm tall, so one can rest on the ground more than in it. It goes down a little more.
  matrix.elements[13] = Math.min(lift, -STONE_SINK - Math.min(...ups));
  return matrix;
}

/** The pipes of the kit: height, reach of the crown along and across, share left at the outside, height of the crown, and lean toward it. */
const PIPES = {
  basalt_columns_a: { high: 7.15, along: 3.5, across: 2.3, low: 0.4, top: 1.1, lean: 0.17, rough: [0.32, 0.08] },
  basalt_columns_b: { high: 1.72, along: 4.2, across: 2.4, low: 0.36, top: 1.16, lean: 0.07, rough: [0.62, 0.42] },
} as const;

/**
 * Organ pipes that the sea and the frost broke. The kit cuts all pipes level, so a row of them stands as a wall with
 * battlements. Here one crown stands off the middle, the shoulders fall away from it on all sides, and each pipe ends in a
 * slanting break.
 */
export function brokenPipes(assets: AssetKit, name: keyof typeof PIPES, seed: number): Form {
  const { high, along, across, low, top, lean, rough } = PIPES[name];
  const [x0, z0] = [(noise2(seed * 3.7, 1.5, 71) - 0.5) * 1.5 * along, (noise2(seed * 2.9, 4.5, 72) - 0.5) * 0.8 * across];
  const kept = (x: number, z: number) =>
    low + (top - low) * Math.exp(-(Math.hypot((x - x0) / along, (z - z0) / across) ** 2.1))
    + rough[0] * (noise2(x * 0.62 + 40, z * 0.62 + 40, seed) - 0.5) + rough[1] * (noise2(x * 1.7 + 40, z * 1.7 + 40, seed + 1) - 0.5);
  return assets.get(name).geometries.map((geometry) => reshaped(geometry, (p) => {
    if (p.y <= 0) return p;
    const share = p.y / high;
    const drawn = 1 - lean * share * share;
    return p.set(x0 + (p.x - x0) * drawn, p.y * Math.max(0.16, kept(p.x, p.z)), z0 + (p.z - z0) * drawn);
  }));
}

/** Distances in metres: where the fine mesh ends, and where a copy is no longer drawn. */
export interface Bands {
  readonly fine: number;
  readonly reach?: number;
  /** The mesh before the first `update`: 0 is the fine one. Left out, it is the coarse one. */
  readonly first?: 0 | 1;
  /** How far the shader moves a corner, in metres. The balls for culling get this much room. */
  readonly sway?: number;
}

interface Stock {
  readonly meshes: readonly InstancedMesh[];
  readonly matrices: readonly Matrix4[];
  readonly bands: Bands;
  /** The mesh for each copy: its number in `meshes`, or -1 for none. */
  readonly level: number[];
  /** One for each copy, for culling. */
  readonly balls: Balls;
}

/**
 * Collects places of kit models by name and draws each model, or each shape of it, in at most two calls for each tile of the
 * land: near and far. A camera skips the tiles that it does not see. `createInstancedLod` of the kit does the same, but it
 * always draws every copy. Here a copy past `reach` costs nothing, which the long cleft needs.
 */
export class Dressing {
  readonly places: ScanPlace[] = [];
  readonly meshes: InstancedMesh[] = [];
  private readonly stocks: Stock[] = [];
  private readonly materials: Material[] = [];
  private readonly forms = new Set<Form>();

  constructor(private readonly assets: AssetKit) {}

  add(name: string, matrix: Matrix4, form?: Form, reach?: number): void {
    this.places.push({ name, matrix, ...(form && { form }), ...(reach && { reach }) });
  }

  /** Rests a model on the drawn ground. `size` scales it. */
  rest(ground: Ground, name: string, x: number, z: number, size: number, options: RestOptions = {}): RestPose {
    const { rest: own, bounds } = this.assets.get(name).entries[0]!;
    // The tall columns are made for a wall, but their back is closed, so a small copy can stand free on its root.
    const rest = own ?? { radiusX: 0.42 * (bounds.max[0]! - bounds.min[0]!), radiusZ: 0.42 * (bounds.max[2]! - bounds.min[2]!), sink: 0.05 };
    return restOnTerrain(ground, x, z, rest.radiusX * size, rest.radiusZ * size, rest.sink, { ...options, scale: size });
  }

  /**
   * Rests a long model along one line, `yaw`, where `rest` would turn it to its best bed. Ground beside the strip under the
   * model counts as a wall, so no other bearing fits.
   */
  restAlong(ground: Ground, name: string, x: number, z: number, size: number, yaw: number, options: RestOptions = {}): RestPose {
    const { rest } = this.assets.get(name).entries[0]!;
    if (!rest) throw new Error(`${name} has no footprint`);
    const [c, s, half] = [Math.cos(yaw), Math.sin(yaw), rest.radiusZ * size * 1.02 + 0.01];
    const strip: Ground = {
      getHeight: (px, pz) => ground.getHeight(px, pz) + (Math.abs((px - x) * s + (pz - z) * c) > half ? 50 : 0),
    };
    return this.rest(strip, name, x, z, size, { ...options, yaw });
  }

  /** Makes the meshes. Until the first `update`, every copy shows, so nothing is missing without one. */
  build(prefix: string, materialOf: (name: string) => MeshStandardMaterial, bandsOf: (name: string) => Bands): InstancedMesh[] {
    const materials = new Map<string, MeshStandardMaterial>();
    const kinds: { readonly form: Form; readonly alike: ScanPlace[] }[] = [];
    for (const place of this.places) {
      const form = place.form ?? this.assets.get(place.name).geometries;
      const kind = kinds.find((o) => o.form === form && o.alike[0]!.reach === place.reach);
      if (kind) kind.alike.push(place);
      else kinds.push({ form, alike: [place] });
      if (place.form) this.forms.add(place.form);
    }
    for (const { form, alike } of kinds) {
      const { name, reach } = alike[0]!;
      const material = materials.get(name) ?? materialOf(name);
      materials.set(name, material);
      const bands = reach ? { ...bandsOf(name), reach } : bandsOf(name);
      const shapes = form.slice(0, 2);
      for (const tile of tilesOfCopies(shapes, alike.map((p) => p.matrix))) {
        const matrices = tile.map((i) => alike[i]!.matrix);
        const sphere = sphereOfCopies(shapes, matrices);
        const meshes = shapes.map((geometry, level) => {
          const mesh = new InstancedMesh(geometry, material, matrices.length);
          mesh.name = `${prefix}-${name}-${level}`;
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          mesh.instanceMatrix.setUsage(DynamicDrawUsage);
          mesh.boundingSphere = sphere.clone();
          return mesh;
        });
        const stock = { meshes, matrices, bands, balls: ballsOfCopies(shapes, matrices, bands.sway), level: matrices.map(() => Math.min(bands.first ?? 1, meshes.length - 1)) };
        this.write(stock);
        this.stocks.push(stock);
        this.meshes.push(...meshes);
      }
    }
    this.materials.push(...materials.values());
    return this.meshes;
  }

  private write({ meshes, matrices, level, balls }: Stock): void {
    meshes.forEach((mesh, l) => {
      let count = 0;
      matrices.forEach((m, i) => {
        if (level[i] === l) mesh.setMatrixAt(count++, m);
      });
      mesh.count = count;
      mesh.visible = count > 0;
      mesh.instanceMatrix.needsUpdate = true;
      cullByCopy(mesh, someBalls(balls, level.flatMap((own, i) => (own === l ? [i] : []))));
    });
  }

  /** Gives each copy the mesh for its distance. Writes to the graphics card only when a copy changes. */
  update(eye: Vector3): void {
    for (const stock of this.stocks) {
      const { matrices, level, meshes, bands: { fine, reach = Infinity } } = stock;
      let changed = false;
      matrices.forEach(({ elements: m }, i) => {
        const away = Math.hypot(m[12]! - eye.x, m[13]! - eye.y, m[14]! - eye.z);
        const now = level[i]!;
        // A little slack, so that a walker at a limit does not make a rock flicker.
        const next = away > reach * (now < 0 ? 0.96 : 1.04) ? -1 : away > fine * (now === 0 ? 1.06 : 0.94) ? meshes.length - 1 : 0;
        if (next === now) return;
        level[i] = next;
        changed = true;
      });
      if (changed) this.write(stock);
    }
  }

  /** What the main view draws now. */
  stats(): { drawCalls: number; triangles: number; instances: number } {
    const drawn = this.meshes.filter((mesh) => mesh.visible && mesh.count > 0);
    return {
      drawCalls: drawn.length,
      triangles: drawn.reduce((sum, { geometry, count }) => sum + (count * geometry.getIndex()!.count) / 3, 0),
      instances: this.places.length,
    };
  }

  /** Frees the copies, their own shapes and the materials made for them. The kit keeps its geometry and its textures. */
  dispose(): void {
    for (const mesh of this.meshes) mesh.dispose();
    for (const material of new Set(this.materials)) material.dispose();
    for (const form of this.forms) for (const geometry of form) geometry.dispose();
    this.forms.clear();
    this.meshes.length = 0;
  }
}

/** The corners of a mesh, thinned to about `most`. Copies: the caller may move them. */
export function cornersOf(geometry: BufferGeometry, most = Infinity): Vector3[] {
  const position = geometry.getAttribute('position');
  const step = Math.max(1, Math.floor(position.count / most));
  return Array.from({ length: Math.floor(position.count / step) }, (_, i) => new Vector3().fromBufferAttribute(position, i * step));
}

/** The places of all corners of a mesh, each place once, as x, y, z. `at` gives the place of each corner, and `uses` how many corners share a place. */
interface Places {
  readonly xyz: Float64Array;
  readonly at: Uint32Array;
  readonly uses: Uint32Array;
}

const placesOf = new WeakMap<BufferGeometry, Places>();

/** A mesh repeats a corner wherever the map or the shading has a seam. The ground under a place needs to be read only once. */
function uniquePlaces(geometry: BufferGeometry): Places {
  const known = placesOf.get(geometry);
  if (known) return known;
  const position = geometry.getAttribute('position');
  const found = new Map<string, number>();
  const [xyz, uses]: [number[], number[]] = [[], []];
  const at = new Uint32Array(position.count);
  for (let i = 0; i < position.count; i++) {
    const [x, y, z] = [position.getX(i), position.getY(i), position.getZ(i)];
    const key = `${x},${y},${z}`;
    let place = found.get(key);
    if (place === undefined) {
      found.set(key, (place = uses.length));
      xyz.push(x, y, z);
      uses.push(0);
    }
    uses[place]! += 1;
    at[i] = place;
  }
  const places = { xyz: new Float64Array(xyz), at, uses: new Uint32Array(uses) };
  placesOf.set(geometry, places);
  return places;
}

/** Height over the ground of each place of a mesh that `matrix` puts in the world. */
function upsOf(ground: Ground, { xyz, uses }: Places, matrix: Matrix4): Float64Array {
  const p = new Vector3();
  return Float64Array.from(uses, (_, i) => {
    p.fromArray(xyz, i * 3).applyMatrix4(matrix);
    return p.y - ground.getHeight(p.x, p.z);
  });
}

const rims = new WeakMap<BufferGeometry, readonly Vector3[]>();

/** The corners on the open edge of a shell. Do not move them. */
export function rimOf(geometry: BufferGeometry): readonly Vector3[] {
  const known = rims.get(geometry);
  if (known) return known;
  const corners = cornersOf(geometry);
  const same = new Map<string, number>();
  // Corners that differ only in their UVs or normals are one corner here.
  const ids = corners.map((p, i) => {
    const key = `${Math.round(p.x * 1e4)},${Math.round(p.y * 1e4)},${Math.round(p.z * 1e4)}`;
    if (!same.has(key)) same.set(key, i);
    return same.get(key)!;
  });
  const edges = new Map<number, number>();
  const index = geometry.getIndex()!;
  for (let i = 0; i < index.count; i += 3) {
    for (let k = 0; k < 3; k++) {
      const [a, b] = [ids[index.getX(i + k)]!, ids[index.getX(i + ((k + 1) % 3))]!];
      const key = Math.min(a, b) * corners.length + Math.max(a, b);
      edges.set(key, (edges.get(key) ?? 0) + 1);
    }
  }
  const open = new Set([...edges].flatMap(([key, uses]) => (uses === 1 ? [Math.floor(key / corners.length), key % corners.length] : [])));
  const rim = [...open].map((i) => corners[i]!);
  rims.set(geometry, rim);
  return rim;
}

/** A corner of a coarse mesh that stands out of the ground, in world space, and its height above the ground. */
export interface Shown {
  readonly p: Vector3;
  readonly up: number;
}

/** The corners of a placed model that stand out of the ground, from about `most` of all corners, and their share. */
export function shownOf(
  assets: AssetKit, name: string, matrix: Matrix4, ground: Ground, most = Infinity, geometries: Form = assets.get(name).geometries,
): { shown: Shown[]; out: number } {
  const corners = cornersOf(geometries[1] ?? geometries[0]!, most);
  const shown = corners.flatMap((corner) => {
    const p = corner.applyMatrix4(matrix);
    const up = p.y - ground.getHeight(p.x, p.z);
    return up > 0.02 ? [{ p, up }] : [];
  });
  return { shown, out: shown.length / corners.length };
}

/** Rise over run of the ground at a place. */
export const steepness = (ground: Ground, x: number, z: number): number =>
  Math.hypot(ground.getHeight(x + 0.25, z) - ground.getHeight(x - 0.25, z), ground.getHeight(x, z + 0.25) - ground.getHeight(x, z - 0.25)) / 0.5;

/** Height above the ground where a rock would touch a walker. */
const BODY_HEIGHT = 2.1;

/** True where a circle already keeps a walker away. A plain loop: placing asks this for a hundred thousand corners. */
function standsIn(zones: readonly ObstacleZone[], x: number, z: number): boolean {
  for (let i = 0; i < zones.length; i++) {
    const o = zones[i]!;
    const reach = o.radius - BODY_RADIUS + 0.03;
    const dx = o.x - x;
    const dz = o.z - z;
    // The two sides alone rule out nearly every circle, and the exact distance is slow.
    if (Math.abs(dx) < reach && Math.abs(dz) < reach && Math.hypot(dx, dz) < reach) return true;
  }
  return false;
}

/**
 * Lays circles under a placed model wherever a walker could stand in it. `room` is the most metres that a circle may have
 * at a place, so that a free way stays free. Places on slopes that nobody can climb, and below `least`, need none.
 */
export function blockWalker(
  shown: readonly Shown[], ground: Ground, zones: readonly ObstacleZone[], add: (x: number, z: number, radius: number) => void,
  room: (x: number, z: number) => number, least = 0.12,
): void {
  for (const { p, up } of shown) {
    // A walker climbs 38 degrees at most.
    if (up < least || up > BODY_HEIGHT || steepness(ground, p.x, p.z) > 0.95) continue;
    if (standsIn(zones, p.x, p.z)) continue;
    const radius = Math.min(room(p.x, p.z), 0.6 + BODY_RADIUS);
    if (radius > 0.1) add(p.x, p.z, radius);
  }
}

export interface PressedShell {
  readonly name: string;
  readonly matrix: Matrix4;
  /** Way out of the rock. */
  readonly normal: Vector3;
  /** Share of the shell that stands out of the ground. */
  readonly out: number;
  readonly shown: readonly Shown[];
  /** True when the whole rim is in the ground. */
  readonly buried: boolean;
}

/** Depth of the whole flat rim of a shell under the lowest ground that can be drawn, in metres. */
export const RIM_DEPTH = 0.2;

/**
 * Presses one shell into a slope and measures what still shows of it. `pressIntoCliff` hides the whole back plane of the
 * shell. Only its rim must stay hidden, so the shell then comes out again until the first corner of the rim is at `embed`.
 */
export function pressShell(
  assets: AssetKit, ground: Ground, name: string, x: number, z: number, scale: number, { lean = 1, roll = 0, embed = RIM_DEPTH, relief = 1 } = {},
): PressedShell {
  const asset = assets.get(name);
  const { press } = asset.entries[0]!;
  if (!press) throw new Error(`${name} is no shell`);
  const pose = pressIntoCliff(ground, x, z, embed, press.radius * scale * 0.6, {
    halfWidth: press.halfWidth * scale, height: press.height * scale, lean, roll, scale,
  });
  // A flat scan on a rough wall would drown between the ribs. More relief leaves its rim, at z = 0, where it is.
  pose.matrix.scale(new Vector3(1, 1, relief));
  const rim = asset.geometries.flatMap((geometry) => rimOf(geometry)).map((p) => p.clone().applyMatrix4(pose.matrix));
  const hidden = (out: number) => rim.every((p) => {
    const [px, py, pz] = [p.x + pose.normal.x * out, p.y + pose.normal.y * out, p.z + pose.normal.z * out];
    return ground.getHeight(px, pz) - py >= embed;
  });
  let out = 0;
  // On a wall with a notch the rim can still show. The shell then goes deeper, and `buried` says if that was enough.
  while (out > -2.4 && !hidden(out)) out -= 0.12;
  const buried = hidden(out);
  while (out >= 0 && out < 3 && hidden(out + 0.12)) out += 0.12;
  pose.matrix.setPosition(new Vector3().setFromMatrixPosition(pose.matrix).addScaledVector(pose.normal, out));
  return { name, matrix: pose.matrix, normal: pose.normal, buried, ...shownOf(assets, name, pose.matrix, ground, 500) };
}

/**
 * `pressShell` reads the ground from a grid, which cuts off knobs and notches. This looks at the ground itself and takes the
 * shell further in, until its rim is hidden there too. Null when 1.5 m do not help.
 */
export function settleShell(assets: AssetKit, terrain: Ground, shell: PressedShell): PressedShell | null {
  const rim = assets.get(shell.name).geometries.flatMap((geometry) => rimOf(geometry)).map((p) => p.clone().applyMatrix4(shell.matrix));
  for (let deep = 0; deep < 1.5; deep += 0.06) {
    if (!rim.every((p) => terrain.getHeight(p.x - shell.normal.x * deep, p.z - shell.normal.z * deep) - p.y + shell.normal.y * deep >= RIM_DEPTH * 0.75)) continue;
    if (deep === 0) return shell;
    const matrix = shell.matrix.clone();
    matrix.setPosition(new Vector3().setFromMatrixPosition(matrix).addScaledVector(shell.normal, -deep));
    return { ...shell, matrix, ...shownOf(assets, shell.name, matrix, terrain, 500) };
  }
  return null;
}

/** A coarse copy of each ground. It only says which corners are worth a look first, never where a rock goes. */
const guesses = new WeakMap<Ground, Ground>();

/**
 * The height that a twentieth of the corners of a mesh stays under, or `enough` when it is not above that. Most rocks lie deep
 * enough already, and the lowest corners alone prove it: the ground under all the others then does not matter.
 */
function twentieth(ground: Ground, geometry: BufferGeometry, matrix: Matrix4, enough: number): number {
  const { xyz, at, uses } = uniquePlaces(geometry);
  const need = Math.floor(at.length * 0.05) + 1;
  let guess = guesses.get(ground);
  if (!guess) guesses.set(ground, (guess = gridGround((x, z) => ground.getHeight(x, z), 0.3)));
  const p = new Vector3();
  const ups = new Float64Array(uses.length);
  const later: number[] = [];
  let low = 0;
  /** True when enough corners are at or below `enough`. */
  const proves = (i: number) => {
    const up = (ups[i] = p.y - ground.getHeight(p.x, p.z));
    return up <= enough && (low += uses[i]!) >= need;
  };
  for (let i = 0; i < uses.length; i++) {
    p.fromArray(xyz, i * 3).applyMatrix4(matrix);
    if (p.y - guess.getHeight(p.x, p.z) > enough) later.push(i);
    else if (proves(i)) return enough;
  }
  for (const i of later) {
    p.fromArray(xyz, i * 3).applyMatrix4(matrix);
    if (proves(i)) return enough;
  }
  return Float64Array.from(at, (i) => ups[i]!).sort()[need - 1]!;
}

/** Takes a loose rock down until a twentieth of its corners is in the ground itself. Changes `matrix`. */
export function settleRock(assets: AssetKit, terrain: Ground, name: string, matrix: Matrix4, geometries: Form = assets.get(name).geometries): Matrix4 {
  // The far mesh has few corners, so it goes first and sets the mark for the near one.
  const lift = geometries.slice(0, 2).reduceRight((most, geometry) => Math.max(most, twentieth(terrain, geometry, matrix, most)), -0.02);
  if (lift > -0.02) matrix.elements[13]! -= lift + 0.02;
  return matrix;
}

/** Parts along a piece of driftwood that must each reach the sand. */
const WOOD_PARTS = 12;

/**
 * Beds driftwood along its whole length. The root of the trunk props up the shaft, and a branch arches, so a piece that only
 * rests has air under it. This turns it until its underside follows the ground, then takes it down by `DRIFT_SINK` on average,
 * with every part in the sand. A thin branch goes down by two fifths of its thickness at most, or it would be gone. With `roll`
 * it may turn to its flattest side.
 */
export function bedWood(assets: AssetKit, ground: Ground, name: string, matrix: Matrix4, roll = false): Matrix4 {
  const { entries, geometries } = assets.get(name);
  const { min, max } = entries[0]!.bounds;
  const [from, long] = [min[0]!, max[0]! - min[0]!];
  const middle = new Vector3((min[0]! + max[0]!) / 2, (min[1]! + max[1]!) / 2, (min[2]! + max[2]!) / 2);
  const shapes = geometries.slice(0, 2).map((geometry) => cornersOf(geometry));
  /** Height of the underside over the ground, part by part, and of the top. The mesh that leaves the most air counts. */
  const measure = (m: Matrix4, of = shapes) => {
    const parts: number[] = new Array(WOOD_PARTS).fill(-Infinity);
    const tops: number[] = new Array(WOOD_PARTS).fill(-Infinity);
    for (const corners of of) {
      const low: number[] = new Array(WOOD_PARTS).fill(Infinity);
      for (const corner of corners) {
        const i = Math.min(WOOD_PARTS - 1, Math.max(0, Math.floor(((corner.x - from) / long) * WOOD_PARTS)));
        const p = at.copy(corner).applyMatrix4(m);
        const up = p.y - ground.getHeight(p.x, p.z);
        low[i] = Math.min(low[i]!, up);
        tops[i] = Math.max(tops[i]!, up);
      }
      low.forEach((up, i) => up < Infinity && (parts[i] = Math.max(parts[i]!, up)));
    }
    // Free tips of root and twig at both ends may stand in the air, as they do on a beach.
    return { parts: parts.slice(1, -1), tops: tops.slice(1, -1) };
  };
  const at = new Vector3();
  const mean = (values: readonly number[]) => values.reduce((a, b) => a + b, 0) / values.length;
  const level = (m: Matrix4, of = shapes): Matrix4 => {
    const along = new Vector3().setFromMatrixColumn(m, 0);
    const reach = (long * along.length()) / WOOD_PARTS;
    along.setY(0).normalize();
    for (let pass = 0; pass < 3; pass++) {
      const { parts } = measure(m, of);
      const [centre, height] = [(parts.length - 1) / 2, mean(parts)];
      const slope = parts.reduce((sum, up, i) => sum + (up - height) * (i - centre), 0) / parts.reduce((sum, _, i) => sum + (i - centre) ** 2, 0) / reach;
      const pivot = middle.clone().applyMatrix4(m);
      m.premultiply(new Matrix4().makeTranslation(-pivot.x, -pivot.y, -pivot.z))
        .premultiply(new Matrix4().makeRotationAxis(new Vector3(along.z, 0, -along.x), Math.atan(slope)))
        .premultiply(new Matrix4().makeTranslation(pivot.x, pivot.y, pivot.z));
    }
    return m;
  };
  const turned = (angle: number) => matrix.clone()
    .multiply(new Matrix4().makeTranslation(middle.x, middle.y, middle.z))
    .multiply(new Matrix4().makeRotationX(angle))
    .multiply(new Matrix4().makeTranslation(-middle.x, -middle.y, -middle.z));
  let best = 0;
  if (roll) {
    const coarse = shapes.slice(-1);
    const arch = Array.from({ length: 16 }, (_, k) => {
      const { parts } = measure(level(turned((k * Math.PI) / 8), coarse), coarse);
      return Math.max(...parts) - mean(parts);
    });
    best = arch.indexOf(Math.min(...arch));
  }
  matrix.copy(level(turned((best * Math.PI) / 8)));
  const { parts, tops } = measure(matrix);
  const depth = Math.min(DRIFT_SINK, 0.4 * (mean(tops) - mean(parts)));
  matrix.elements[13]! -= Math.max(Math.max(...parts) + depth / 4, mean(parts) + depth);
  return matrix;
}

// ---------------------------------------------------------------------------------------------
// The cleft in scanned rock
// ---------------------------------------------------------------------------------------------

/** Shells for a wall of the cleft, in turn: model, its height as a share of the height of the wall, and its turn. A shell on its head is another cliff. */
const WALL_SHELLS = [
  ['cliff_wall_b', 1.04, 0], ['rock_face_a', 1.02, 0], ['cliff_wall_b', 0.98, Math.PI], ['cliff_wall_a', 0.9, 0],
  ['rock_face_a', 1.12, Math.PI], ['cliff_wall_b', 0.9, 0], ['rock_face_b', 0.95, 0],
] as const;
/** Stretch of the flat scans out of the wall. */
const RELIEF: Readonly<Record<string, number>> = { rock_face_a: 1.7, rock_face_b: 1.7, cliff_wall_a: 1.5 };
/** Smaller shells for the gaps between them. */
const GAP_SHELLS = [
  [['rock_face_a', 0.72, 0], ['cliff_wall_b', 0.66, Math.PI], ['rock_face_b', 0.7, 0]],
  [['rock_face_b', 0.75, Math.PI], ['cliff_wall_b', 0.72, 0], ['rock_face_a', 0.6, Math.PI]],
] as const;
/** Bulging shells for the brow of the wall. */
const BROW_SHELLS = [['cliff_wall_b', 0.72, 0], ['rock_face_a', 0.68, 0], ['cliff_wall_b', 0.62, Math.PI], ['rock_face_b', 0.62, 0]] as const;
/** Metres up for each metre to the side, where a walker looks for bare slope. */
const LOOKS = [-0.05, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75];
/** Edge of the cells that remember where a shell is, in metres. */
const FILL = 0.22;
const CLEFT = {
  /** Metres between two shells along the route. Each one is wider, so they lock into each other. */
  step: 3.7,
  /** The last shell stands this far before the overlook, behind a walker who sees the lagoon. */
  end: 6,
  /** The rise that makes a wall, in metres. */
  least: 3.2,
};

/** A piece of scree is a few pixels wide at this distance in metres, and is not drawn past it. */
const SCREE_REACH = 28;
/** The same for the light stones of the floors. */
export const FLOOR_REACH = 34;
/** The kit model whose basalt the floor stones wear. */
export const FLOOR_ROCK = 'basalt_columns_b';
/** The same for the slabs and the talus blocks between the scree. */
const TALUS_REACH = 50;

/** The skyline over the cleft, in metres: the grid that finds it, its farthest place and the farthest corner. Then half degrees to each side, and how many degrees a corner bends the line. */
const SKYLINE = { cell: 0.7, far: 52, near: 32, span: 5, bend: 1.5 } as const;

/** Ways to lay a shell on a wall: how far it leans with the slope, and metres past the middle of the wall. */
const BROW_PRESSES = [[1, 0.3], [0.75, 0.6], [1, 1]] as const;
const PRESSES = [[0.35, 0.2], [0.35, 0.8], [0.6, 0.2], [0.6, 0.8], [0.85, 0.4], [1, 0]] as const;

const CAIRN_STONES = [['boulder_a', 0.97], ['rock_moss_b', 0.93], ['boulder_a', 0.97], ['rock_moss_a', 1.28]] as const;
/** Cells of the relief that a stone drops on, in metres. */
const PILE_CELL = 0.035;

/**
 * Piles scanned stones into a cairn, as walkers do: a heart and a ring of stones bedded in the ground, then course on course
 * with a cap. Each stone tries places near its own, takes the lowest one that carries most of its underside, and beds in there,
 * so none hangs in the air or stands on a point.
 */
function* pileCairn(
  assets: AssetKit, dressing: Dressing, terrain: Ground, drawn: Ground, { x, z, radius, height }: CleftSite['cairns'][number], random: Random,
): Steps<void> {
  const relief = new Map<number, number>();
  /** Calls `each` for the cells that the faces of a stone cover, with their height there. */
  const sweep = (name: string, matrix: Matrix4, each: (cell: number, y: number) => void) => {
    const geometry = assets.get(name).geometries[1] ?? assets.get(name).geometries[0]!;
    const corners = cornersOf(geometry).map((p) => p.applyMatrix4(matrix));
    const index = geometry.getIndex()!;
    for (let f = 0; f < index.count; f += 3) {
      const [a, b, c] = [corners[index.getX(f)]!, corners[index.getX(f + 1)]!, corners[index.getX(f + 2)]!];
      const steps = Math.max(1, Math.ceil(Math.max(Math.hypot(b.x - a.x, b.z - a.z), Math.hypot(c.x - a.x, c.z - a.z), Math.hypot(c.x - b.x, c.z - b.z)) / PILE_CELL));
      for (let i = 0; i <= steps; i++) {
        for (let j = 0; j <= steps - i; j++) {
          const [u, w] = [i / steps, j / steps];
          const [px, py, pz] = [a.x + (b.x - a.x) * u + (c.x - a.x) * w, a.y + (b.y - a.y) * u + (c.y - a.y) * w, a.z + (b.z - a.z) * u + (c.z - a.z) * w];
          each((Math.round((px - x) / PILE_CELL) + 512) * 1024 + Math.round((pz - z) / PILE_CELL) + 512, py);
        }
      }
    }
  };
  let top = -Infinity;
  const keep = (name: string, matrix: Matrix4) => {
    dressing.add(name, matrix);
    sweep(name, matrix, (cell, y) => {
      relief.set(cell, Math.max(relief.get(cell) ?? -Infinity, y));
      top = Math.max(top, y);
    });
  };
  const pick = () => CAIRN_STONES[Math.floor(random() * CAIRN_STONES.length)]!;
  const bed = (px: number, pz: number, wide: number, flat: number) => {
    const [name, own] = pick();
    const { matrix } = dressing.rest(drawn, name, px, pz, wide / own, { yaw: random() * Math.PI * 2, maxTilt: 0.3 });
    keep(name, settleRock(assets, terrain, name, matrix.scale(new Vector3(1, flat, 1))));
  };
  const drop = (px: number, pz: number, wide: number) => {
    const [name, own] = pick();
    const size = wide / own;
    let best: { score: number; matrix: Matrix4 } | null = null;
    for (let tries = 0; tries < 4; tries++) {
      const turn = new Quaternion().setFromEuler(new Euler(range(random, -0.25, 0.25), random() * Math.PI * 2, range(random, -0.25, 0.25)));
      const pose = new Matrix4().compose(new Vector3(px, 0, pz), turn, new Vector3(size, size * range(random, 0.85, 1.15), size));
      const under = new Map<number, number>();
      let high = -Infinity;
      sweep(name, pose, (cell, y) => {
        under.set(cell, Math.min(under.get(cell) ?? Infinity, y));
        high = Math.max(high, y);
      });
      const most = Math.ceil((0.17 * radius) / PILE_CELL);
      for (let i = -most; i <= most; i += 2) {
        for (let j = -most; j <= most; j += 2) {
          const [dx, dz] = [i * PILE_CELL, j * PILE_CELL];
          if (Math.hypot(px + dx - x, pz + dz - z) + wide > radius) continue;
          const lifts: number[] = [];
          for (const [cell, y] of under) {
            const below = relief.get(cell + i * 1024 + j);
            if (below !== undefined) lifts.push(below - y);
          }
          const carried = lifts.length / under.size;
          if (carried < 0.7) continue;
          // Part of the underside sinks between the stones below. The rest closes on them.
          const rest = lifts.sort((a, b) => a - b)[Math.floor(0.76 * lifts.length)]!;
          const score = rest + high + 0.5 * wide * (1 - carried) + 0.7 * Math.hypot(dx, dz);
          if (best && score >= best.score) continue;
          const matrix = pose.clone();
          matrix.setPosition(px + dx, rest, pz + dz);
          best = { score, matrix };
        }
      }
    }
    if (best) keep(name, best.matrix);
  };

  const ground = terrain.getHeight(x, z);
  const ring = function* (stones: number, away: number, lay: (px: number, pz: number) => void): Steps<void> {
    const first = random() * Math.PI * 2;
    for (let k = 0; k < stones; k++) {
      const angle = first + ((k + range(random, -0.18, 0.18)) / stones) * Math.PI * 2;
      lay(x + Math.cos(angle) * away, z + Math.sin(angle) * away);
      yield 0;
    }
  };
  bed(x, z, 0.6 * radius, 1.15);
  yield* ring(7, 0.58 * radius, (px, pz) => bed(px, pz, radius * range(random, 0.36, 0.42), range(random, 0.85, 1.1)));
  // Fewer and smaller stones in each course, up to one cap.
  for (let course = 0; course < 9; course++) {
    const up = clamp((top - ground) / height, 0, 1);
    if (up > 0.92) break;
    const wide = mix(0.44, 0.27, up) * radius;
    yield* ring(up < 0.45 ? 5 : up < 0.62 ? 4 : up < 0.78 ? 3 : 1, up < 0.78 ? 0.5 * (1 - up) * radius : 0, (px, pz) => drop(px, pz, wide * range(random, 0.88, 1.05)));
  }
}

interface CleftSite {
  readonly rocks: readonly (GroundPoint & { readonly radius: number; readonly columns: boolean; readonly tall: boolean })[];
  readonly moss: readonly (GroundPoint & { readonly radius: number })[];
  /** Circles without a rock go out of this list. */
  readonly zones: ObstacleZone[];
  readonly addZone: (x: number, z: number, solidRadius: number) => ObstacleZone;
  readonly blocksVista: (x: number, z: number, radius: number) => boolean;
  readonly isDry: (x: number, z: number) => boolean;
  /** The circle that each cairn may fill, and how tall it stands. */
  readonly cairns: readonly (GroundPoint & { readonly radius: number; readonly height: number })[];
  readonly clearance: number;
  readonly density: number;
  readonly seed: number;
}

interface Wall {
  readonly foot: number;
  readonly middle: number;
  readonly crest: number;
  readonly height: number;
}

/** Share of the work in the cleft that is done after each part. */
const CLEFT_WORK = { walls: 0.12, brows: 0.19, gaps: 0.42, cairns: 0.55, rubble: 0.61, tips: 0.72, litter: 0.89, floor: 0.94 } as const;

/** A rock that stands lower than this over the ground stops nobody. */
const LOWEST_ROCK = 0.2;

/** Takes out each circle that has no corner of a rock over `LOWEST_ROCK` in it, so that nobody walks into empty air. */
export function* dropEmptyZones(assets: AssetKit, ground: Ground, places: readonly ScanPlace[], zones: ObstacleZone[]): Steps<void> {
  const CELL = 2;
  const keyOf = (x: number, z: number) => (Math.floor(x / CELL) + 512) * 1024 + Math.floor(z / CELL) + 512;
  const empty = new Map<number, ObstacleZone[]>();
  const left = new Set(zones);
  for (const zone of zones) {
    const { x, z, radius } = zone;
    for (let i = Math.floor((x - radius) / CELL); i <= Math.floor((x + radius) / CELL); i++) {
      for (let j = Math.floor((z - radius) / CELL); j <= Math.floor((z + radius) / CELL); j++) {
        const key = keyOf(i * CELL, j * CELL);
        const list = empty.get(key);
        if (list) list.push(zone);
        else empty.set(key, [zone]);
      }
    }
  }
  const p = new Vector3();
  // The far meshes have few corners and prove nearly every circle. The near ones speak for the rest.
  for (const level of [1, 0]) {
    for (const { name, matrix, form = assets.get(name).geometries } of places) {
      yield CLEFT_WORK.floor;
      const { xyz, uses } = uniquePlaces(form[level] ?? form[0]!);
      for (let i = 0; i < uses.length; i++) {
        p.fromArray(xyz, i * 3).applyMatrix4(matrix);
        const near = empty.get(keyOf(p.x, p.z));
        if (!near?.length) continue;
        const here = near.filter((o) => left.has(o) && (o.x - p.x) ** 2 + (o.z - p.z) ** 2 < o.radius ** 2);
        if (here.length === 0 || p.y - ground.getHeight(p.x, p.z) <= LOWEST_ROCK) continue;
        for (const zone of here) left.delete(zone);
      }
      if (left.size === 0) return;
    }
    for (const [key, list] of empty) empty.set(key, list.filter((o) => left.has(o)));
  }
  zones.splice(0, zones.length, ...zones.filter((o) => !left.has(o)));
}

function* dressCleft(
  terrain: TerrainSampler, route: Route, inputs: DressingInputs & { assets: AssetKit; pbr: PbrTextureSet }, site: CleftSite,
): Steps<Dressing> {
  const { assets, pbr, climate, auroraLight } = inputs;
  const { zones, addZone, blocksVista, isDry, clearance, seed } = site;
  const { exact, drawn } = dressingGround(terrain);
  const dressing = new Dressing(assets);
  const random = createRandom(seed + 900);
  const free = clearance + BODY_RADIUS + 0.15;
  /** `isDry` for each cell of 0.5 m, asked once. */
  const asked = new Map<string, boolean>();
  const dry = (x: number, z: number) => {
    const [i, j] = [Math.round(x * 2), Math.round(z * 2)];
    const key = `${i},${j}`;
    let answer = asked.get(key);
    if (answer === undefined) asked.set(key, (answer = isDry(i / 2, j / 2)));
    return answer;
  };
  const nearCairn = (x: number, z: number, radius: number) => site.cairns.some((c) => Math.hypot(c.x - x, c.z - z) < radius + 1.6);
  const beside = (s: number, away: number) => {
    const p = route.at(s);
    return { x: p.x - p.dz * away, z: p.z + p.dx * away };
  };

  /** The steep part of the ground on one side of the route, in metres from it. */
  const wallAt = (s: number, side: number, high = 0.5): Wall | null => {
    const path = route.at(s);
    const level = exact.getHeight(path.x, path.z);
    const rise = Array.from({ length: 30 }, (_, i) => {
      const { x, z } = beside(s, side * (3 + i * 0.4));
      return exact.getHeight(x, z) - level;
    });
    const foot = rise.findIndex((y, i) => (rise[i + 1] ?? y) - y > 0.3 && Math.max(...rise.slice(i, i + 11)) - y > CLEFT.least);
    if (foot < 0) return null;
    const above = rise.slice(foot, foot + 13);
    const height = Math.max(...above) - rise[foot]!;
    const middle = above.findIndex((y) => y - rise[foot]! > height * high);
    return { foot: 3 + foot * 0.4, middle: 3 + (foot + middle) * 0.4, crest: 3 + (foot + above.indexOf(Math.max(...above))) * 0.4, height };
  };

  /** Shells stay out of the lane, the way down, the wet hollow and the view from the overlook. */
  const inTheWay = ({ shown }: PressedShell) =>
    shown.some(({ p, up }) => (up < BODY_HEIGHT + 0.5 && route.distanceTo(p.x, p.z) < free) || !dry(p.x, p.z) || blocksVista(p.x, p.z, 0.3));

  /** Small cells of space, and the shells with a piece in each. */
  const filled = new Map<number, Set<PressedShell>>();
  const cellOf = (x: number, y: number, z: number) =>
    ((Math.floor(x / FILL) + 4096) * 8192 + Math.floor(z / FILL) + 4096) * 512 + clamp(Math.floor(y / FILL), 0, 511);
  const shells: PressedShell[] = [];
  const keep = (shell: PressedShell) => {
    shells.push(shell);
    const geometry = assets.get(shell.name).geometries[1]!;
    const corners = cornersOf(geometry).map((p) => p.applyMatrix4(shell.matrix));
    const index = geometry.getIndex()!;
    const middles = Array.from({ length: index.count / 3 }, (_, i) => {
      const [a, b, c] = [corners[index.getX(3 * i)]!, corners[index.getX(3 * i + 1)]!, corners[index.getX(3 * i + 2)]!];
      return new Vector3((a.x + b.x + c.x) / 3, (a.y + b.y + c.y) / 3, (a.z + b.z + c.z) / 3);
    });
    for (const { x, y, z } of [...corners, ...middles]) {
      if (y < exact.getHeight(x, z) + 0.04) continue;
      const cell = cellOf(x, y, z);
      if (!filled.has(cell)) filled.set(cell, new Set());
      filled.get(cell)!.add(shell);
    }
  };
  /** Where a walker at `s` who looks to one side, `rise` metres up for each metre, sees the slope. */
  const look = (s: number, side: number, rise: number): { away: number; p: Vector3; back: Vector3 } | null => {
    const path = route.at(s);
    const level = exact.getHeight(path.x, path.z);
    for (let away = 3; away < 15; away += 0.12) {
      const { x, z } = beside(s, side * away);
      const y = level + EYE_HEIGHT + rise * away;
      if (exact.getHeight(x, z) < y) continue;
      return { away, p: new Vector3(x, y, z), back: new Vector3(path.x - x, -rise * away, path.z - z).normalize() };
    }
    return null;
  };
  /** The shells that hide the slope there. */
  const hiding = ({ p, back }: { p: Vector3; back: Vector3 }): Set<PressedShell> => {
    const found = new Set<PressedShell>();
    for (let out = 0; out < 3.4; out += 0.1) {
      for (const shell of filled.get(cellOf(p.x + back.x * out, p.y + back.y * out, p.z + back.z * out)) ?? []) found.add(shell);
    }
    return found;
  };
  const bare = (s: number, side: number, rise: number) => {
    const seen = look(s, side, rise);
    return seen && hiding(seen).size === 0 ? seen : null;
  };
  /** The best way to press one of `models` on the wall beside `s`, or none. `middle` is its distance from the route. */
  const press = (
    s: number, side: number, models: readonly (readonly [string, number, number])[], enough: number, { middle = 0, size = 1, bulge = 1 } = {},
  ) => {
    const wall = wallAt(s, side);
    if (!wall) return null;
    const fits: { shell: PressedShell; score: number }[] = [];
    for (const [k, [name, share, turn]] of models.entries()) {
      const { height } = assets.get(name).entries[0]!.press!;
      const scale = clamp((wall.height * share * size * 1.12) / height, 0.34, name === 'rock_face_b' ? 2.4 : 1.65);
      const roll = turn + range(random, -0.09, 0.09);
      for (const [lean, shift] of bulge > 1 ? BROW_PRESSES : PRESSES) {
        const { x, z } = beside(s, side * ((middle || wall.middle) + shift));
        const shell = pressShell(assets, drawn, name, x, z, scale, { lean, roll, relief: (RELIEF[name] ?? 1) * bulge });
        // The next model in turn wins unless it fits badly.
        const score = shell.out - 0.1 * k;
        if (!shell.buried || shell.out <= 0.2 || inTheWay(shell)) continue;
        fits.push({ shell, score });
        if (score > enough) {
          const settled = settleShell(assets, terrain, shell);
          if (settled && settled.out > 0.2) return settled;
        }
      }
    }
    for (const { shell } of fits.sort((a, b) => b.score - a.score).slice(0, 5)) {
      const settled = settleShell(assets, terrain, shell);
      if (settled && settled.out > 0.2) return settled;
    }
    return null;
  };
  for (const side of [-1, 1]) {
    let turn = side < 0 ? 0 : 3;
    for (let s = 30; s < route.length - CLEFT.end; s += CLEFT.step) {
      const models = [0, 1, 2].map((k) => WALL_SHELLS[(turn + k) % WALL_SHELLS.length]!);
      const shell = press(s + range(random, -0.3, 0.3), side, models, 0.62);
      turn++;
      if (shell) keep(shell);
      yield CLEFT_WORK.walls * (((side + 1) / 2 + s / route.length) / 2);
    }
  }
  // A second row leans over the brow, where the slope turns into the top.
  for (const side of [-1, 1]) {
    let turn = side < 0 ? 0 : 1;
    for (let s = 38; s < route.length - CLEFT.end; s += 2.6) {
      const shell = press(s + range(random, -0.3, 0.3), side, [0, 1].map((k) => BROW_SHELLS[(turn + k) % BROW_SHELLS.length]!), 0.6, { middle: wallAt(s, side, 0.85)?.middle ?? 0, bulge: 1.35 });
      turn++;
      if (shell) keep(shell);
      yield CLEFT_WORK.walls;
    }
  }
  // Then smaller faces close the gaps, where a walker could still see the bare slope.
  for (let round = 0; round < 2; round++) {
    for (const side of [-1, 1]) {
      for (let s = 30; s < route.length - CLEFT.end; s += 1.1) {
        for (const rise of LOOKS) {
          yield CLEFT_WORK.brows;
          const seen = bare(s, side, rise);
          if (!seen) continue;
          const shell = rise > 0.4
            ? press(s, side, BROW_SHELLS.slice(round, round + 3), 0.5, { middle: seen.away, size: 0.9, bulge: 1.35 })
            : press(s, side, GAP_SHELLS[(round + Math.floor(random() * 2)) % 2]!, 0.45, { middle: seen.away });
          if (shell) keep(shell);
        }
      }
    }
  }
  // A flat rim cannot follow the last knobs and notches. A closed block can stand half in the wall there.
  const WEDGED = ['boulder_a', 'rock_moss_a', 'rock_moss_b'] as const;
  for (const side of [-1, 1]) {
    for (let s = 30; s < route.length - CLEFT.end; s += 0.55) {
      for (const rise of LOOKS) {
        yield CLEFT_WORK.gaps;
        const seen = bare(s, side, rise);
        if (!seen) continue;
        const name = WEDGED[Math.floor(random() * WEDGED.length)]!;
        const tall = assets.get(name).entries[0]!.bounds.max[1]!;
        const wide = range(random, 1.7, 2.4) / Math.max(1, tall);
        const out = seen.back.clone().setY(0.3 + 0.5 * rise).normalize();
        const turn = new Quaternion().setFromAxisAngle(out, random() * Math.PI * 2).multiply(new Quaternion().setFromEuler(new Euler(random() * 6, random() * 6, 0)));
        for (const [share, deep] of [[1, 0.1], [1, 0.3], [0.7, 0.15], [0.7, 0.35]] as const) {
          const size = share * wide;
          const middle = seen.p.clone().addScaledVector(out, -deep * size);
          const matrix = new Matrix4().compose(
            middle.sub(new Vector3(0, (tall * size) / 2, 0).applyQuaternion(turn)), turn, new Vector3(size, size, size),
          );
          const block = { name, matrix, normal: out, buried: true, ...shownOf(assets, name, matrix, drawn) };
          // More than this in the open would look like a stone that hangs in the air.
          if (block.out > 0.78 || inTheWay(block)) continue;
          keep(block);
          break;
        }
      }
    }
  }
  // A shell that hides nothing which another one does not hide costs time and shows nothing.
  {
    const views: Set<PressedShell>[] = [];
    for (const side of [-1, 1]) {
      for (let i = 0; i < Math.floor((route.length - CLEFT.end - 28) / 0.55); i++) {
        yield CLEFT_WORK.gaps;
        for (const rise of LOOKS) {
          const seen = look(28 + i * 0.55, side, rise);
          if (seen) views.push(hiding(seen));
        }
      }
    }
    const uses = new Map<PressedShell, Set<PressedShell>[]>();
    for (const shell of shells) {
      uses.set(shell, views.filter((view) => view.has(shell)));
      yield CLEFT_WORK.gaps;
    }
    for (const shell of [...shells].sort((a, b) => uses.get(a)!.length - uses.get(b)!.length)) {
      const alone = uses.get(shell)!.filter((view) => view.size === 1).length;
      if (alone > 2) continue;
      for (const view of uses.get(shell)!) view.delete(shell);
      shells.splice(shells.indexOf(shell), 1);
    }
  }
  for (const { name, matrix } of shells) dressing.add(name, matrix);

  // Where a shell stands on ground that a walker can reach, a chain of zones follows its foot.
  const covered = (x: number, z: number, margin: number) => zones.some((o) => Math.hypot(o.x - x, o.z - z) < o.radius - margin);
  for (const { shown } of shells) {
    yield CLEFT_WORK.gaps;
    blockWalker(shown, exact, zones, (x, z, radius) => addZone(x, z, radius - BODY_RADIUS), (x, z) => Math.max(route.distanceTo(x, z) - clearance, BODY_RADIUS + 0.12));
  }

  /** Sets a rock so that nothing at the height of a body leaves its circle. Null when it would sink out of sight. */
  const setRock = (name: string, x: number, z: number, radius: number, yaw?: number): Matrix4 | null => {
    const geometry = assets.get(name).geometries[1] ?? assets.get(name).geometries[0]!;
    const corners = cornersOf(geometry);
    const reach = Math.max(...corners.map((p) => Math.hypot(p.x, p.z)));
    const tall = geometry.boundingBox?.max.y ?? new Box3().setFromBufferAttribute(geometry.getAttribute('position') as never).max.y;
    let size = radius / reach;
    for (let tries = 0; tries < 4; tries++) {
      const { matrix } = dressing.rest(drawn, name, x, z, size, { maxTilt: isSculpted(name) ? 0.12 : 0.5, ...(yaw === undefined ? {} : { yaw }) });
      let [far, top] = [0, 0];
      for (const corner of corners) {
        const p = corner.clone().applyMatrix4(matrix);
        const up = p.y - drawn.getHeight(p.x, p.z);
        top = Math.max(top, up);
        if (up > 0.05) far = Math.max(far, Math.hypot(p.x - x, p.z - z));
      }
      if (far <= radius + 0.02) return top > 0.42 * tall * size ? settleRock(assets, terrain, name, matrix) : null;
      size *= (radius / far) * 0.99;
    }
    return null;
  };

  /**
   * The ground behind the crest ends in tips of a few flat triangles, and from the floor they stand against the sky as bare
   * spikes. A walker looks around at every few steps here, and each tip that no rock hides gets a weathered rock over it.
   */
  const capTips = function* (): Steps<void> {
    const random = createRandom(seed + 960);
    const BINS = 720;
    const degree = 180 / Math.PI;
    const caps: { x: number; z: number; radius: number }[] = [];
    const rough = gridGround((x, z) => terrain.getHeight(x, z), SKYLINE.cell);
    const rock: Vector3[] = [];
    for (const { name, matrix } of [...dressing.places]) {
      rock.push(...shownOf(assets, name, matrix, exact, 220).shown.map(({ p }) => p));
      yield CLEFT_WORK.rubble;
    }
    for (let s = 24; s < route.length - 4; s += 3.5) {
      yield CLEFT_WORK.rubble;
      const eye = route.at(s);
      const level = exact.getHeight(eye.x, eye.z) + EYE_HEIGHT;
      const covered = new Float64Array(BINS).fill(-90);
      const hide = (p: Vector3) => {
        const away = Math.hypot(p.x - eye.x, p.z - eye.z);
        if (away < 0.5 || away > SKYLINE.far) return;
        const bin = Math.round(((Math.atan2(p.z - eye.z, p.x - eye.x) / Math.PI + 1) / 2) * BINS);
        const up = Math.atan2(p.y - level, away) * degree;
        // One corner stands for the piece of rock around it.
        const wide = Math.min(4, Math.ceil((14 / away) * (BINS / 360) * 0.5));
        for (let k = -wide; k <= wide; k++) covered[(bin + k + BINS) % BINS] = Math.max(covered[(bin + k + BINS) % BINS]!, up);
      };
      for (const [i, p] of rock.entries()) {
        hide(p);
        if (i % 20_000 === 0) yield CLEFT_WORK.rubble;
      }
      const tops: { up: number; at: number; angle: number }[] = [];
      for (let i = 0; i < BINS; i++) {
        if (i % 40 === 0) yield CLEFT_WORK.rubble;
        const angle = ((i / BINS) * 2 - 1) * Math.PI;
        let [up, at] = [-90, 0];
        const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
        for (let away = 4; away < SKYLINE.far; away += 0.5) {
          const here = (rough.getHeight(eye.x + cos * away, eye.z + sin * away) - level) / away;
          if (here > up) [up, at] = [here, away];
        }
        // The coarse grid cuts the points off, so the drawn ground gives the last word.
        for (let away = Math.max(4, at - 0.75), end = at + 0.8; away < end; away += 0.25) {
          const here = (exact.getHeight(eye.x + cos * away, eye.z + sin * away) - level) / away;
          if (here > up) [up, at] = [here, away];
        }
        tops.push({ up: Math.atan(up) * degree, at, angle });
      }
      const seen = (i: number) => Math.max(tops[(i + BINS) % BINS]!.up, covered[(i + BINS) % BINS]!);
      for (const [i, { up, at, angle }] of tops.entries()) {
        if (at > SKYLINE.near || up < 4 || up < covered[i]! + 0.1) continue;
        // A round brow bends slowly. A corner of the coarse ground bends the line at once, on a slope of the crest as well as at a tip.
        const bend = (k: number) => 2 * seen(k) - seen(k - SKYLINE.span) - seen(k + SKYLINE.span);
        if (bend(i) < SKYLINE.bend || [-2, -1, 1, 2].some((k) => bend(i + k) > bend(i))) continue;
        const [x, z] = [eye.x + Math.cos(angle) * at, eye.z + Math.sin(angle) * at];
        // A second rock on one place is smaller, and a third is the last.
        const crowd = caps.filter((o) => Math.hypot(o.x - x, o.z - z) < 0.55 * o.radius).length;
        const radius = clamp((SKYLINE.span * 2.6 * Math.PI * at) / BINS, 0.9, 1.9) * 0.75 ** crowd;
        if (crowd > 2 || route.distanceTo(x, z) < radius + free || !isDry(x, z) || blocksVista(x, z, radius + 0.2)) continue;
        yield CLEFT_WORK.rubble;
        const name = (['rock_moss_a', 'boulder_a', 'rock_moss_b'] as const)[Math.floor(random() * 3)]!;
        const { min, max } = assets.get(name).entries[0]!.bounds;
        const size = (1.12 * radius) / Math.max(max[0]!, max[2]!);
        const turn = new Quaternion().setFromEuler(new Euler(range(random, -0.3, 0.3), random() * Math.PI * 2, range(random, -0.3, 0.3)));
        // Its shoulders reach down around the tip to where the ground is as wide as the rock, so it grows out of the crest and does not balance on a point.
        const tip = exact.getHeight(x, z) + 0.08 * radius;
        const foot = Math.min(...Array.from({ length: 8 }, (_, k) => exact.getHeight(x + Math.cos(k * 0.785) * 0.8 * radius, z + Math.sin(k * 0.785) * 0.8 * radius)));
        const tall = clamp((tip - foot + 0.3 * radius) / ((max[1]! - min[1]!) * size), 0.9, 1.3);
        const matrix = new Matrix4().compose(new Vector3(x, tip - max[1]! * size * tall, z), turn, new Vector3(size, size * tall, size));
        settleRock(assets, terrain, name, matrix);
        // A turned rock is lower than its bounds. It comes up until the point is under it.
        const over = Math.max(...shownOf(assets, name, matrix, exact, 220).shown.map(({ p }) => p.y), -Infinity) - tip;
        if (Number.isFinite(over)) matrix.elements[13]! -= Math.min(0, over - 0.06 * radius);
        const { shown, out } = shownOf(assets, name, matrix, exact, 220);
        if (out === 0 || shown.some(({ p, up: high }) => high < BODY_HEIGHT + 0.5 && route.distanceTo(p.x, p.z) < free)) continue;
        dressing.add(name, matrix);
        caps.push({ x, z, radius });
        shown.forEach(({ p }) => {
          rock.push(p);
          hide(p);
        });
        blockWalker(shownOf(assets, name, matrix, exact).shown, exact, zones, (px, pz, room) => addZone(px, pz, room - BODY_RADIUS), (px, pz) => Math.max(route.distanceTo(px, pz) - clearance, BODY_RADIUS + 0.12));
      }
    }
  };

  /**
   * Frost breaks the floor along the foot of both walls: angular scree in clumps, slabs of bedrock that it heaved half out of
   * the ground, and larger talus at the edge of the snow. The lane in the middle stays bare.
   */
  const litter = function* (): Steps<void> {
    const random = createRandom(seed + 970);
    const lain: { x: number; z: number; radius: number }[] = [];
    const each = <T>(make: (name: (typeof LOOSE_ROCKS)[number]) => T) => Object.fromEntries(LOOSE_ROCKS.map((name) => [name, make(name)])) as Record<(typeof LOOSE_ROCKS)[number], T>;
    const scree = each((name) => screeOf(assets, name));
    // Half a metre of rock needs only the far mesh of the kit, also from close by.
    const talus = each((name): Form => [(assets.get(name).geometries[1] ?? assets.get(name).geometries[0]!).clone()]);
    const few = each((name) => {
      const places = uniquePlaces(scree[name][0]!);
      return { places, wide: Math.max(...cornersOf(scree[name][0]!).map((p) => Math.hypot(p.x, p.z))) };
    });
    const lay = (s: number, side: number, away: number, radius: number, flat: number) => {
      const { x, z } = beside(s, side * away);
      const reach = route.distanceTo(x, z);
      if (reach < radius + clearance + (radius > 0.2 ? BODY_RADIUS + 0.04 : 0.02) || !isDry(x, z) || blocksVista(x, z, radius + 0.2) || nearCairn(x, z, radius - 0.4)) return;
      if (lain.some((o) => Math.hypot(o.x - x, o.z - z) < 0.72 * (o.radius + radius)) || steepness(exact, x, z) > 0.8) return;
      const solid = radius > 0.2;
      if (solid && covered(x, z, BODY_RADIUS + 0.4 * radius)) return;
      // The map of the boulder has many seams, so its coarse mesh is not coarse enough for thousands of copies.
      const name = LOOSE_ROCKS[solid ? Math.floor(random() * 3) : random() < 0.5 ? 1 : 2]!;
      let matrix: Matrix4 | null;
      if (solid) {
        matrix = setRock(name, x, z, radius);
        if (!matrix) return;
        matrix.scale(new Vector3(1, flat, 1));
        settleRock(assets, terrain, name, matrix);
        addZone(x, z, radius);
      } else {
        // There are thousands of these, so a few corners of each tell how it lies. A sixth of them is in the ground.
        const { places, wide } = few[name];
        const size = radius / wide;
        matrix = new Matrix4().compose(new Vector3(x, 0, z), new Quaternion().setFromAxisAngle(UP, random() * Math.PI * 2), new Vector3(size, size * flat, size));
        const own = upsOf(terrain, places, matrix);
        const ups = Float64Array.from(places.at, (i) => own[i]!).sort();
        // A walker steps over what is lower than this. Everything else has a circle.
        matrix.elements[13] = -Math.max(ups[Math.floor(ups.length / 6)]!, ups[0]! + 0.04, ups[ups.length - 1]! - 0.1);
      }
      if (solid) dressing.add(name, matrix, talus[name], TALUS_REACH);
      else dressing.add(name, matrix, scree[name], SCREE_REACH);
      lain.push({ x, z, radius });
    };
    for (const side of [-1, 1]) {
      for (let s = 28; s < route.length - 5; s += range(random, 1.1, 2.7)) {
        yield CLEFT_WORK.tips;
        // Each clump has a slab or a talus block for its heart, and its scree runs out from it toward the lane.
        if (random() > 0.55 + 0.4 * site.density) continue;
        const foot = clamp(wallAt(s, side)?.foot ?? 4.4, 3, 6.5);
        const slab = random() < 0.55;
        const radius = slab ? range(random, 0.34, 0.72) : range(random, 0.24, 0.5);
        const heart = Math.max(clearance + BODY_RADIUS + radius + 0.06, mix(clearance + 1, foot, random() ** 0.5));
        lay(s, side, heart, radius, slab ? range(random, 0.34, 0.5) : range(random, 0.75, 1));
        const pieces = Math.round(range(random, 9, 20) * (0.4 + 0.6 * site.density));
        for (let k = 0; k < pieces; k++) {
          const [out, angle] = [radius + 1.6 * random() ** 1.3, random() * Math.PI * 2];
          lay(s + Math.cos(angle) * out * 1.4, side, heart + Math.sin(angle) * out, mix(0.05, 0.2, random() ** 1.6), range(random, 0.6, 1));
        }
      }
    }
  };

  /** Broken basalt on the floor, in an apron at the foot of each wall. All of it is lower than a step, so it needs no circle. */
  const floor = function* (): Steps<void> {
    const random = createRandom(seed + 1010);
    const stones = floorStones(seed + 1011, true);
    const slabs: { x: number; z: number; radius: number }[] = [];
    for (const side of [-1, 1]) {
      for (let s = 8; s < route.length - 5; s += 0.034) {
        yield CLEFT_WORK.litter;
        const stone = apronStone(random, s, side, clamp(wallFoot(s, side), 3.4, 7), clearance);
        if (!stone) continue;
        const { slab, radius, high, away } = stone;
        const { x, z } = beside(s, side * away);
        if (route.distanceTo(x, z) < radius + clearance + 0.02 || !isDry(x, z) || nearCairn(x, z, radius - 0.4) || steepness(exact, x, z) > 0.8) continue;
        if (slabs.some((o) => Math.hypot(o.x - x, o.z - z) < 0.85 * o.radius + (slab ? 0.8 : 0.5) * radius)) continue;
        const forms = slab ? stones.slabs : stones.clasts;
        const form = forms[Math.floor(random() * forms.length)]!;
        const matrix = bedStone(terrain, form, x, z, radius, high, random() * Math.PI * 2);
        if (!matrix) continue;
        dressing.add(FLOOR_ROCK, matrix, form, FLOOR_REACH);
        if (slab) slabs.push({ x, z, radius });
      }
    }
  };
  const feet = new Map<string, number>();
  const wallFoot = (s: number, side: number): number => {
    const key = `${Math.round(s)},${side}`;
    if (!feet.has(key)) feet.set(key, wallAt(Math.round(s), side)?.foot ?? 5.5);
    return feet.get(key)!;
  };

  for (const [i, cairn] of site.cairns.entries()) {
    yield CLEFT_WORK.gaps;
    yield* within(pileCairn(assets, dressing, terrain, drawn, cairn, createRandom(seed + 950 + i * 13)), CLEFT_WORK.gaps, CLEFT_WORK.gaps);
  }

  // Each outcrop of the plain set keeps its circle, so the lane and the gaps stay as they were proved.
  const LOOSE_ROCKS = ['boulder_a', 'rock_moss_a', 'rock_moss_b'] as const;
  for (const [i, rock] of site.rocks.entries()) {
    yield CLEFT_WORK.cairns;
    let near = route.at(0);
    for (let s = 0; s <= route.length; s += 1) {
      const p = route.at(s);
      if (Math.hypot(p.x - rock.x, p.z - rock.z) < Math.hypot(near.x - rock.x, near.z - rock.z)) near = p;
    }
    const facing = Math.atan2(near.x - rock.x, near.z - rock.z);
    const wanted: readonly string[] = rock.columns
      ? [rock.tall ? 'basalt_columns_a' : 'basalt_columns_b', 'boulder_a', 'rock_moss_b']
      : LOOSE_ROCKS.map((_, k) => LOOSE_ROCKS[(i + k) % LOOSE_ROCKS.length]!);
    let stands = false;
    for (const name of wanted) {
      const matrix = setRock(name, rock.x, rock.z, rock.radius, rock.columns ? facing : undefined);
      if (!matrix) continue;
      dressing.add(name, matrix);
      stands = true;
      break;
    }
    // On the worst ground a rock goes deep, but its circle never stands empty.
    if (!stands) dressing.add('boulder_a', settleRock(assets, terrain, 'boulder_a', dressing.rest(drawn, 'boulder_a', rock.x, rock.z, rock.radius * 0.9, { maxTilt: 0.3 }).matrix));
  }

  // Fallen rock hides the seam between the shells and the floor. Large pieces get a circle of their own.
  const rubble: { x: number; z: number; radius: number }[] = [];
  for (let s = 32; s < route.length - 4; s += 1.15) {
    yield CLEFT_WORK.cairns;
    for (const side of [-1, 1]) {
      if (random() > 0.35 + 0.6 * site.density) continue;
      const wall = wallAt(s, side);
      if (!wall) continue;
      const small = random() < 0.62;
      const radius = small ? range(random, 0.14, 0.3) : range(random, 0.42, 0.85);
      const { x, z } = beside(s + range(random, -0.5, 0.5), side * (wall.foot - range(random, -0.7, small ? 1.6 : 0.6)));
      const away = route.distanceTo(x, z);
      if (away < radius + clearance + BODY_RADIUS || !isDry(x, z) || blocksVista(x, z, radius + 0.2) || nearCairn(x, z, radius)) continue;
      if (rubble.some((o) => Math.hypot(o.x - x, o.z - z) < 0.8 * (o.radius + radius)) || covered(x, z, BODY_RADIUS + 0.4 * radius)) continue;
      const name = LOOSE_ROCKS[Math.floor(random() * 3)]!;
      const matrix = setRock(name, x, z, radius);
      if (!matrix) continue;
      dressing.add(name, matrix);
      rubble.push({ x, z, radius });
      if (!small) addZone(x, z, radius);
    }
  }

  // No shell can hide the round brow of the slope, because its rim must stay in the ground. Broken rock stands there instead.
  // Only weathered, round rock: the flat back of a row of pipes would stand there as a slab.
  const CREST_ROCKS = ['rock_moss_a', 'boulder_a', 'rock_moss_b', 'boulder_a', 'rock_moss_a'] as const;
  for (const side of [-1, 1]) {
    let turn = side < 0 ? 0 : 3;
    for (let s = 40; s < route.length - CLEFT.end - 3; s += range(random, 2.4, 4.4)) {
      yield CLEFT_WORK.cairns;
      const wall = wallAt(s, side);
      const name = CREST_ROCKS[turn++ % CREST_ROCKS.length]!;
      const radius = range(random, 0.8, 1.7);
      if (!wall) continue;
      const { x, z } = beside(s, side * (wall.crest - range(random, 0.1, 0.9)));
      if (route.distanceTo(x, z) < radius + free || !isDry(x, z) || blocksVista(x, z, radius + 0.2) || nearCairn(x, z, radius)) continue;
      const matrix = setRock(name, x, z, radius, Math.atan2(route.at(s).x - x, route.at(s).z - z));
      if (!matrix) continue;
      dressing.add(name, matrix);
      if (steepness(exact, x, z) < 0.95) addZone(x, z, radius);
      // Part of it can still stand over a ledge that a walker reaches.
      blockWalker(shownOf(assets, name, matrix, exact).shown, exact, zones, (px, pz, wide) => addZone(px, pz, wide - BODY_RADIUS), (px, pz) => Math.max(route.distanceTo(px, pz) - clearance, BODY_RADIUS + 0.12));
    }
  }

  yield* capTips();
  yield* litter();
  yield* floor();

  // Cushions take the places of the plain hummocks.
  const cushion = assets.get('moss_cushion').entries[0]!.rest!;
  for (const { x, z, radius } of site.moss.slice(0, 46)) {
    yield CLEFT_WORK.floor;
    const size = clamp(radius / cushion.radiusX, 0.8, 2.1);
    dressing.add('moss_cushion', settleRock(assets, terrain, 'moss_cushion', dressing.rest(drawn, 'moss_cushion', x, z, size, { maxTilt: 0.7 }).matrix));
  }

  yield* dropEmptyZones(assets, terrain, dressing.places, zones);

  const coat = { ...(climate ? { climate } : {}), ...(auroraLight ? { auroraLight } : {}) };
  dressing.build(
    'ridge',
    (name) => {
      const finish = { ...coat, name: `ridge-${name}`, snow: name === 'moss_cushion' ? 0 : 0.8, ash: name === 'moss_cushion' ? 0 : 0.55 };
      return isSculpted(name) ? createBasaltMaterial(pbr, finish) : createScanMaterial(assets, name, finish);
    },
    (name) => (assets.get(name).entries[0]!.kind === 'cliff' ? { fine: 8.5, reach: 60 } : name === 'moss_cushion' ? { fine: 0, reach: 30 } : { fine: 6, reach: 80 }),
  );
  return dressing;
}
