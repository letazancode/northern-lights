import {
  BufferAttribute,
  BufferGeometry,
  ClampToEdgeWrapping,
  Color,
  DataTexture,
  Float32BufferAttribute,
  FloatType,
  Group,
  IcosahedronGeometry,
  type IUniform,
  LinearFilter,
  LinearMipmapLinearFilter,
  type Material,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  RepeatWrapping,
  RGBAFormat,
  ShaderMaterial,
  type Texture,
  UniformsLib,
  UniformsUtils,
  Vector3,
  Vector4,
} from 'three';
import { mergeGeometries, mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { CLIMATE_ATMO_GLSL } from '../engine/LightTransport';
import { type AssetKit, type Balls, cullByCopy, placeSouthwestArch, tilesOfMerged, trianglesOf } from './AssetKit';
import { SKY_REFLECTION_GLSL, SKY_SHOWN_GLSL, type SkyUniforms } from './AuroraSky';
import { DETAIL_LAYER } from './LagoonWater';
import { natureMaterial } from './natureMaterial';
import { clamp01, lerp, noise2, noise3, random, smoothstep } from './noise';
import type { PbrTextureSet } from './PbrTextures';
import {
  bedStone, bedWood, blockWalker, brokenPipes, createBasaltMaterial, createScanMaterial, Dressing, dressingGround, type DressingInputs, FLOOR_REACH, FLOOR_ROCK, floorStones, type Form, pressShell, type PressedShell, settleRock, settleShell, type Shown, shownOf,
  type SurfaceMaps,
  screeOf,
} from './RidgeAssets';
import type { TerrainSampler, VantagePoint } from './types';

/*
 * The walk to the south and west. Driftwood and basalt ribs lead over the near sand to a sea-arch that
 * grows out of the broken headland, beside a meltwater tarn and a ruined stone shelter. Sea-stacks stand behind them, in front of the tableland.
 *
 * All shapes are written in world space, straight onto the height field, so the ground may change freely.
 */

/** Middle of the meltwater tarn. The terrain has a shallow hollow here. */
export const SW_TARN_CENTER = { x: -56, z: 78 } as const;

const ARCH = { x: -65.2, z: 80.6 } as const;
/** The common line of the basalt ribs. It points from the near beach to the arch. */
const DYKES = { x: -0.956, z: 0.2934 } as const;
/**
 * The way through the arch, from the tarn to the south-south-west. The span runs across it, from the headland
 * of the terrain in the west to the tarn in the east, so the way passes east of the headland.
 */
const THROUGH = { x: -0.4384, z: 0.8988 } as const;

/** On the north shore of the tarn. Looks over the water and through the arch. */
export const SW_ARCH_VANTAGE: VantagePoint = {
  name: 'southwest-arch',
  x: ARCH.x - THROUGH.x * 19,
  z: ARCH.z - THROUGH.z * 19,
  yaw: Math.atan2(-THROUGH.x, -THROUGH.z),
  pitch: 0.09,
};

/** On the walk from the start, 32 m before the arch. Driftwood and a rib lead to the headland and the arch. */
export const SW_ARCH_APPROACH_VANTAGE: VantagePoint = {
  name: 'sw-arch-approach',
  x: -37.5,
  z: 64.6,
  yaw: Math.atan2(-37.5 - ARCH.x, 64.6 - ARCH.z),
  pitch: 0.06,
};

/** On dry sand, close behind the arch. Looks back through the vault to the tarn, the lagoon and the northern sky. */
export const SW_ARCH_THROUGH_VANTAGE: VantagePoint = {
  name: 'sw-arch-through',
  x: ARCH.x + THROUGH.x * 6.2,
  z: ARCH.z + THROUGH.z * 6.2,
  yaw: Math.atan2(THROUGH.x, THROUGH.z),
  pitch: 0.12,
};

/** With `assets` and `pbr`, the arch, the rock and the driftwood are the scanned and sculpted models of the kit. */
export interface SouthwestLandmarkOptions extends DressingInputs {
  seed?: number;
  /** Seamless rock normal map, the same one that the ridge uses. The caller keeps ownership. */
  rock?: SurfaceMaps;
  /** True when that map holds only x and y of the normal, as the maps of ProceduralTextures do. */
  packedNormals?: boolean;
  /** Live sky values. With them the tarn mirrors the real aurora. Without them it mirrors a plain night sky. */
  sky?: SkyUniforms;
}

export interface LandmarkZone {
  x: number;
  z: number;
  radius: number;
}

export interface SouthwestLandmarkHandle {
  readonly group: Group;
  readonly stats: { readonly drawCalls: number; readonly triangles: number };
  /** The two piers of the arch, body clearance included. The passage between them stays open. */
  getObstacleZones(): LandmarkZone[];
  /** Other solid things: the rock of the headland, rubble, high ribs, thick driftwood, ice, the shelter wall and the sea-stacks. */
  getSecondaryObstacleZones(): LandmarkZone[];
  /** `eye` is the place of the camera. It gives each scanned model the mesh for its distance. */
  update(elapsed: number, auroraColor: Color, auroraIntensity: number, eye?: Vector3): void;
  dispose(): void;
}

const BODY_RADIUS = 0.35;
const TAU = Math.PI * 2;

const BASALT_DARK = new Color('#16191E');
const BASALT_LIGHT = new Color('#2B3037');
const BASALT_EDGE = new Color('#3A424C');
const SNOW = new Color('#B8C8DC');
const SNOW_SHADE = new Color('#7F90A6');
const MOSS = new Color('#2F3728');
const WOOD_DARK = new Color('#6B7078');
const WOOD_PALE = new Color('#8A9098');
/** Volcanic sand that holds so much water that it has almost no colour of its own. */
const WET_SAND = new Color('#0A0E13');
/** Basalt that the tarn keeps wet. */
const WET_BASALT = new Color('#090C10');

// ---------------------------------------------------------------------------------------------
// Mesh writing
// ---------------------------------------------------------------------------------------------

/** Colour of a point. `ring` and `side` tell where on the shape it is. Ring -1 and `rings.length` are the end points. */
type Shade = (p: Vector3, n: Vector3, target: Color, ring: number, side: number) => void;

interface LoftOptions {
  shade: Shade;
  /** Shared, soft normals. Without it every face is flat, as broken rock is. */
  smooth?: { around: number; metres: number };
}

const TEXTURE_METRES = 1.5;
const UP = new Vector3(0, 1, 0);
const tint = new Color();

function faceNormal(a: Vector3, b: Vector3, c: Vector3): Vector3 {
  return new Vector3().subVectors(b, a).cross(new Vector3().subVectors(c, a));
}

/** Collects closed shapes into one indexed geometry. */
class Writer {
  readonly position: number[] = [];
  private readonly normal: number[] = [];
  private readonly color: number[] = [];
  private readonly uv: number[] = [];
  private readonly index: number[] = [];

  /** Closes a stack of rings, all with the same number of points, with a middle point at each end. */
  loft(rings: readonly (readonly Vector3[])[], options: LoftOptions): void {
    const n = rings[0]!.length;
    const last = rings.length - 1;
    const ends = [rings[0]!, rings[last]!].map((ring) =>
      ring.reduce((sum, p) => sum.add(p), new Vector3()).divideScalar(n),
    ) as [Vector3, Vector3];
    const start = rings.length * n;
    const points = [...rings.flat(), ...ends];
    const faces: number[][] = [];
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n;
      faces.push([start, j, i]);
      for (let r = 0; r < last; r++) faces.push([r * n + i, r * n + j, (r + 1) * n + j, (r + 1) * n + i]);
      faces.push([start + 1, last * n + i, last * n + j]);
    }
    // Any order of points works. The sign of the volume tells which side is out.
    const from = ends[0];
    let volume = 0;
    for (const f of faces) {
      for (let k = 2; k < f.length; k++) {
        const [a, b, c] = [f[0]!, f[k - 1]!, f[k]!].map((v) => points[v]!.clone().sub(from)) as [Vector3, Vector3, Vector3];
        volume += a.dot(b.cross(c));
      }
    }
    if (volume < 0) for (const f of faces) f.reverse();
    const place = (v: number): [ring: number, side: number] =>
      v === start ? [-1, 0] : v === start + 1 ? [rings.length, 0] : [Math.floor(v / n), v % n];
    if (options.smooth) this.writeSmooth(points, faces, n, rings.length, options.shade, options.smooth);
    else for (const f of faces) this.writeFlat(f, points, place, options.shade);
  }

  build(name: string): BufferGeometry {
    const geometry = new BufferGeometry();
    geometry.name = name;
    geometry.setAttribute('position', new Float32BufferAttribute(this.position, 3));
    geometry.setAttribute('normal', new Float32BufferAttribute(this.normal, 3));
    geometry.setAttribute('color', new Float32BufferAttribute(this.color, 3));
    geometry.setAttribute('uv', new Float32BufferAttribute(this.uv, 2));
    geometry.setIndex(this.index);
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    return geometry;
  }

  private writeFlat(f: readonly number[], points: readonly Vector3[], place: (v: number) => [number, number], shade: Shade): void {
    const triangles = f.length === 3 ? [f] : [[f[0]!, f[1]!, f[2]!], [f[0]!, f[2]!, f[3]!]];
    const normals = triangles.map(([a, b, c]) => faceNormal(points[a!]!, points[b!]!, points[c!]!));
    const whole = normals.length === 2 && normals.every((v) => v.length() > 1e-7);
    if (whole && normals[0]!.clone().normalize().dot(normals[1]!.clone().normalize()) > 0.9995) {
      const normal = normals[0]!.add(normals[1]!).normalize();
      const base = this.polygon(f, points, normal, place, shade);
      this.index.push(base, base + 1, base + 2, base, base + 2, base + 3);
      return;
    }
    triangles.forEach((t, k) => {
      if (normals[k]!.length() <= 1e-7) return;
      const base = this.polygon(t, points, normals[k]!.normalize(), place, shade);
      this.index.push(base, base + 1, base + 2);
    });
  }

  private polygon(f: readonly number[], points: readonly Vector3[], normal: Vector3, place: (v: number) => [number, number], shade: Shade): number {
    // The texture plane lies in the face, so nothing stretches on a cliff.
    const across = Math.abs(normal.y) > 0.95 ? new Vector3(1, 0, 0) : new Vector3().crossVectors(UP, normal);
    across.addScaledVector(normal, -across.dot(normal)).normalize();
    const along = new Vector3().crossVectors(normal, across);
    const base = this.position.length / 3;
    for (const v of f) {
      const p = points[v]!;
      this.vertex(p, normal, p.dot(across) / TEXTURE_METRES, p.dot(along) / TEXTURE_METRES, shade, ...place(v));
    }
    return base;
  }

  private writeSmooth(
    points: readonly Vector3[],
    faces: readonly (readonly number[])[],
    n: number,
    rings: number,
    shade: Shade,
    { around, metres }: { around: number; metres: number },
  ): void {
    const triangles = faces
      .flatMap((f) => (f.length === 3 ? [f] : [[f[0]!, f[1]!, f[2]!], [f[0]!, f[2]!, f[3]!]]))
      .map((t) => ({ t, face: faceNormal(points[t[0]!]!, points[t[1]!]!, points[t[2]!]!) }))
      .filter(({ face }) => face.length() > 1e-9);
    const normals = points.map(() => new Vector3());
    for (const { t, face } of triangles) for (const v of t) normals[v]!.add(face);
    for (const normal of normals) normal.normalize();
    // In a deep groove one large face can outweigh a small one. No normal may point into its own face.
    for (const { face } of triangles) face.normalize();
    for (let pass = 0; pass < 24; pass++) {
      for (const { t, face } of triangles) {
        for (const v of t) {
          const facing = normals[v]!.dot(face);
          if (facing < 0.04) normals[v]!.addScaledVector(face, 0.08 - facing).normalize();
        }
      }
    }
    // The seam has two copies of each point, because the texture starts and ends there.
    const base = this.position.length / 3;
    const middle = (r: number) => {
      const sum = new Vector3();
      for (let i = 0; i < n; i++) sum.add(points[r * n + i]!);
      return sum.divideScalar(n);
    };
    let travelled = 0;
    let before = middle(0);
    for (let r = 0; r < rings; r++) {
      const here = middle(r);
      travelled += here.distanceTo(before);
      before = here;
      for (let i = 0; i <= n; i++) {
        const v = r * n + (i % n);
        this.vertex(points[v]!, normals[v]!, (i / n) * around, travelled / metres, shade, r, i % n);
      }
    }
    const ends = base + rings * (n + 1);
    this.vertex(points[rings * n]!, normals[rings * n]!, 0.5 * around, -0.1, shade, -1, 0);
    this.vertex(points[rings * n + 1]!, normals[rings * n + 1]!, 0.5 * around, travelled / metres + 0.1, shade, rings, 0);
    for (const { t, face } of triangles) {
      const seam = t.some((v) => v < rings * n && v % n === n - 1);
      for (const v of t) {
        if (normals[v]!.dot(face) < 0.02) {
          // A fold that no shared normal can serve gets a hard edge.
          const [r, side] = v >= rings * n ? [v === rings * n ? -1 : rings, 0] : [Math.floor(v / n), v % n];
          this.index.push(this.position.length / 3);
          this.vertex(points[v]!, face, (side / n) * around, Math.max(0, r) / 8, shade, r, side);
          continue;
        }
        if (v >= rings * n) this.index.push(ends + v - rings * n);
        else this.index.push(base + Math.floor(v / n) * (n + 1) + (seam && v % n === 0 ? n : v % n));
      }
    }
  }

  /** Adds one point and gives its number. For shapes that bring their own faces. */
  point(p: Vector3, normal: Vector3, u: number, v: number, shade: Shade): number {
    this.vertex(p, normal, u, v, shade, 0, 0);
    return this.position.length / 3 - 1;
  }

  face(a: number, b: number, c: number): void {
    this.index.push(a, b, c);
  }

  private vertex(p: Vector3, normal: Vector3, u: number, v: number, shade: Shade, ring: number, side: number): void {
    shade(p, normal, tint, ring, side);
    this.position.push(p.x, p.y, p.z);
    this.normal.push(normal.x, normal.y, normal.z);
    this.color.push(tint.r, tint.g, tint.b);
    this.uv.push(u, v);
  }
}

type Random = () => number;
const between = (next: Random, low: number, high: number) => low + (high - low) * next();

const basalt = (light: number, target: Color) => target.lerpColors(BASALT_DARK, BASALT_LIGHT, clamp01(light));

/** Patches of fine snow, 0 to 1, with ragged edges. */
function frostAt(p: Vector3, shelter: number): number {
  const patch = 0.6 * noise2(p.x * 0.9 + 40, p.z * 0.9 + p.y * 0.3) + 0.4 * noise2(p.x * 3.3, p.z * 3.3 + 70);
  return smoothstep(-0.18, 0.4, patch + shelter);
}

// ---------------------------------------------------------------------------------------------
// Columnar basalt
// ---------------------------------------------------------------------------------------------

/** A place and a direction on the map. `u` runs along the direction, `w` across it. */
interface Frame {
  readonly x: number;
  readonly z: number;
  readonly dx: number;
  readonly dz: number;
}

const frameAt = (x: number, z: number, dx: number, dz: number): Frame => {
  const length = Math.hypot(dx, dz);
  return { x, z, dx: dx / length, dz: dz / length };
};
const toWorld = (f: Frame, u: number, w: number): [x: number, z: number] => [f.x + u * f.dx - w * f.dz, f.z + u * f.dz + w * f.dx];

interface ColumnForm {
  /** Metres above the base. */
  readonly top: number;
  /** Metres above the base where a hanging column is broken off. Without it, the column goes into the ground. */
  readonly hang?: number;
}

interface ColumnField {
  readonly frame: Frame;
  readonly reach: readonly [u: number, w: number];
  /** Metres from one column to the next. */
  readonly pitch: number;
  /** Shortest and longest drum between two cooling joints. */
  readonly drum: readonly [number, number];
  /** Metres that the joints cut into the edge. 0 leaves them out, for far shapes. */
  readonly joint: number;
  /** Steepest slope of a broken top. */
  readonly break: number;
  readonly snow: number;
  /** Height that `top` and `hang` count from. Without it, the ground at each column. */
  readonly base?: number;
  form(u: number, w: number): ColumnForm | null;
  /** Sideways shift at a height, so that columns lean and curve together. It must be 0 at the ground. */
  bend(u: number, w: number, y: number): readonly [du: number, dw: number];
}

interface Column {
  readonly x: number;
  readonly z: number;
  readonly rise: number;
}

/** The six neighbours of a place in the cooling pattern. */
function beside(i: number, j: number): [number, number][] {
  const shift = j & 1 ? 1 : -1;
  return [[i - 1, j], [i + 1, j], [i, j - 1], [i, j + 1], [i + shift, j - 1], [i + shift, j + 1]];
}

/** The outline of one cell: all places nearer to its site than to the sites around it. */
function coolingCell([u, w]: readonly [number, number], others: readonly (readonly [number, number])[], pitch: number): [number, number][] {
  let outline: [number, number][] = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => [u + a! * pitch, w + b! * pitch]);
  for (const other of others) {
    const [nu, nw] = [other[0] - u, other[1] - w];
    const limit = (nu * (other[0] + u) + nw * (other[1] + w)) / 2;
    const kept: [number, number][] = [];
    outline.forEach((a, k) => {
      const b = outline[(k + 1) % outline.length]!;
      const da = nu * a[0] + nw * a[1] - limit;
      const db = nu * b[0] + nw * b[1] - limit;
      if (da <= 0) kept.push(a);
      if (da <= 0 !== db <= 0) kept.push([a[0] + ((b[0] - a[0]) * da) / (da - db), a[1] + ((b[1] - a[1]) * da) / (da - db)]);
    });
    outline = kept;
  }
  // No slivers.
  return outline.filter((a, k) => {
    const b = outline[(k + 1) % outline.length]!;
    return Math.hypot(a[0] - b[0], a[1] - b[1]) > pitch * 0.09;
  });
}

/**
 * Columns are the cells of one cooling pattern, so neighbours share their faces. Each column is a stack of
 * closed drums. Drums that rock hides on all sides are left out.
 */
function writeColumns(writer: Writer, terrain: TerrainSampler, next: Random, field: ColumnField): Column[] {
  const { frame, pitch, joint } = field;
  const rows = Math.ceil(field.reach[1] / (pitch * 0.866)) + 1;
  const wide = Math.ceil(field.reach[0] / pitch) + 1;
  const sites = new Map<string, { u: number; w: number }>();
  for (let j = -rows - 1; j <= rows + 1; j++) {
    for (let i = -wide - 1; i <= wide + 1; i++) {
      sites.set(`${i},${j}`, {
        u: (i + (j & 1) * 0.5 + (next() - 0.5) * 0.3) * pitch,
        w: (j + (next() - 0.5) * 0.3) * pitch * 0.866,
      });
    }
  }
  interface Cell {
    readonly outline: readonly (readonly [number, number])[];
    readonly u: number;
    readonly w: number;
    readonly base: number;
    readonly foot: number;
    readonly bottom: number;
    readonly top: number;
    readonly hangs: boolean;
  }
  const cells = new Map<string, Cell>();
  for (let j = -rows; j <= rows; j++) {
    for (let i = -wide; i <= wide; i++) {
      const site = sites.get(`${i},${j}`)!;
      const form = field.form(site.u, site.w);
      if (!form) continue;
      const outline = coolingCell([site.u, site.w], beside(i, j).map(([a, b]) => sites.get(`${a},${b}`)!).map((o) => [o.u, o.w] as const), pitch);
      if (outline.length < 4) continue;
      const ground = outline.map(([u, w]) => terrain.getHeight(...toWorld(frame, u, w)));
      const foot = Math.min(...ground);
      const base = field.base ?? terrain.getHeight(...toWorld(frame, site.u, site.w));
      const hangs = form.hang !== undefined;
      const bottom = hangs ? base + form.hang! : foot - 0.6;
      const top = Math.max(base + form.top, hangs ? bottom + 0.5 : Math.max(...ground) + 0.08);
      cells.set(`${i},${j}`, { outline, u: site.u, w: site.w, base, foot, bottom, top, hangs });
    }
  }

  const columns: Column[] = [];
  for (const [key, cell] of cells) {
    const { outline, base, foot } = cell;
    const [i, j] = key.split(',').map(Number) as [number, number];
    const near = beside(i, j).map(([a, b]) => cells.get(`${a},${b}`));
    const [x, z] = toWorld(frame, cell.u, cell.w);
    if (!cell.hangs) columns.push({ x, z, rise: cell.top - terrain.getHeight(x, z) });

    const tone = between(next, 0.45, 1);
    const sideTone = outline.map(() => between(next, 0.7, 1));
    const chips = outline.map(() => next() ** 3 * 0.42 * pitch);
    const slope = (): [number, number] => [(next() - 0.5) * 2 * field.break, (next() - 0.5) * 2 * field.break];
    // Each column shrinks a little from its cell. That is the open joint between neighbours.
    const fit = 1 - between(next, 0.006, 0.022);
    const topSlope = slope();
    const lowSlope = slope();
    const higher = near.filter((o) => o && o.top > cell.top + 0.25).length / 6;
    const shelter = field.snow * (0.1 + 0.5 * higher) - 0.12 + (next() - 0.5) * 0.24;

    const joints = [cell.bottom];
    let y = cell.hangs ? cell.bottom : foot;
    for (;;) {
      y += between(next, ...field.drum);
      if (y > cell.top - field.drum[0] * 0.7) break;
      joints.push(y);
    }
    joints.push(cell.top);

    for (let d = 0; d < joints.length - 1; d++) {
      const low = joints[d]!;
      const high = joints[d + 1]!;
      const crown = d === joints.length - 2;
      const hidden = !crown && near.every((o) => o && o.bottom <= low - 0.1 && o.top >= high + 0.5);
      if (hidden && (d > 0 || cell.hangs)) continue;
      const nudge = d === 0 && !cell.hangs ? 0 : pitch * 0.025;
      const [offU, offW] = [(next() - 0.5) * nudge, (next() - 0.5) * nudge];
      const ring = (at: number, inset: number, tilt: readonly [number, number] = [0, 0], chip = 0) =>
        outline.map(([u, w], k) => {
          const [du, dw] = [u - cell.u, w - cell.w];
          const share = fit - Math.min(0.85, inset / Math.hypot(du, dw));
          const height = at + tilt[0] * du * share + tilt[1] * dw * share - chip * chips[k]!;
          const [bu, bw] = field.bend(u, w, height - base);
          const [px, pz] = toWorld(frame, cell.u + du * share + offU + bu, cell.w + dw * share + offW + bw);
          return new Vector3(px, height, pz);
        });
      const rings: Vector3[][] = [];
      if (d === 0 && cell.hangs) rings.push(ring(low, joint * 2, lowSlope), ring(low + 0.09, 0, lowSlope));
      else if (d === 0 || joint === 0) rings.push(ring(low, 0));
      else rings.push(ring(low, joint), ring(low + joint, 0));
      if (crown) {
        // A worn lip, then a slightly dished top where the snow lies.
        const lip = Math.max(joint, pitch * 0.05);
        rings.push(ring(high - lip, 0, topSlope, 1), ring(high, lip * 1.3, topSlope, 0.95));
        if (joint > 0) rings.push(ring(high - 0.015, pitch * 0.2, topSlope, 0.85));
      } else if (joint === 0) rings.push(ring(high, 0));
      else rings.push(ring(high - joint, 0), ring(high, joint));
      // A short, steep crown must not fold through its own foot.
      for (let r = 1; r < rings.length; r++) {
        rings[r]!.forEach((p, k) => (p.y = Math.max(p.y, rings[r - 1]![k]!.y + (crown && joint > 0 && r === rings.length - 1 ? -0.3 * pitch : 0.01))));
      }

      const lid = crown ? rings.length - (joint > 0 ? 2 : 1) : Infinity;
      writer.loft(rings, {
        shade: (p, n, target, r, side) => {
          const inJoint = joint > 0 && !crown && (r === rings.length - 1 || r === rings.length);
          const inFoot = joint > 0 && d > 0 && r <= 0;
          const open = lerp(0.3, 1, smoothstep(-0.1, 1.3, p.y - foot));
          const under = n.y < -0.3 ? 0.25 : 1;
          const mottle = 0.86 + 0.3 * noise2(p.x * 1.7 + p.y * 0.9, p.z * 1.7 - p.y * 0.7);
          basalt(tone * (sideTone[side] ?? 1) * open * under * mottle * (inJoint || inFoot ? 0.3 : 1) + 0.15 * Math.max(0, n.y), target);
          if (!crown) return;
          if (r === lid || (r === lid - 1 && n.y > 0.2)) target.lerp(BASALT_EDGE, 0.8 * open);
          const lies = r > lid ? 1 : r === lid ? 0.35 : 0;
          const frost = lies * smoothstep(0.5, 0.85, n.y) * frostAt(p, shelter);
          target.lerp(SNOW, 0.85 * frost);
        },
      });
    }
  }
  return columns;
}

// ---------------------------------------------------------------------------------------------
// Loose shapes
// ---------------------------------------------------------------------------------------------

interface Lump {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  /** Half sizes along, up and across. */
  readonly size: readonly [number, number, number];
  readonly turn: number;
  readonly sides: number;
  /** Height (-1 to 1) and width of each ring. */
  readonly rings: readonly (readonly [number, number])[];
  /** How uneven it is, 0 to 1. */
  readonly rough: number;
  /** Sideways lean for each metre of height. */
  readonly lean?: number;
}

function lumpRings(next: Random, lump: Lump): Vector3[][] {
  const { size, sides, rough } = lump;
  const [cos, sin] = [Math.cos(lump.turn), Math.sin(lump.turn)];
  const lean = (lump.lean ?? 0) * (next() < 0.5 ? -1 : 1);
  const spokes = Array.from({ length: sides }, (_, i) => ({
    angle: ((i + (next() - 0.5) * 0.55) / sides) * TAU,
    reach: 1 - rough * 0.55 * next(),
  }));
  return lump.rings.map(([level, width]) =>
    spokes.map(({ angle, reach }) => {
      const r = width * reach * (1 + (next() - 0.5) * rough * 0.4);
      // Nearly square corners, as split stone has.
      const square = 1 / Math.max(Math.abs(Math.cos(angle)), Math.abs(Math.sin(angle))) ** 0.55;
      const y = level * size[1] + (next() - 0.5) * rough * 0.3 * size[1] * (level > -0.95 ? 1 : 0);
      const a = Math.cos(angle) * r * square * size[0] + lean * y;
      const b = Math.sin(angle) * r * square * size[2];
      return new Vector3(lump.x + a * cos - b * sin, lump.y + y, lump.z + a * sin + b * cos);
    }),
  );
}

const STONE_RINGS = [[-1, 0.86], [0, 1], [0.72, 0.9], [1, 0.6]] as const;
const SLAB_RINGS = [[-1, 0.96], [0.1, 1], [1, 0.95]] as const;

const stoneShade = (tone: number, foot: number, frost: number, moss = 0): Shade => (p, n, target) => {
  const open = lerp(0.35, 1, smoothstep(-0.05, 0.5, p.y - foot));
  basalt(tone * open * (0.75 + 0.35 * noise2(p.x * 4.1, p.z * 4.1 + p.y * 3)) * (n.y < -0.3 ? 0.4 : 1) + 0.2 * Math.max(0, n.y), target);
  if (moss > 0) target.lerp(MOSS, moss * smoothstep(-0.1, 0.35, noise2(p.x * 1.9 + 9, p.z * 1.9 + p.y * 2.2)) * smoothstep(-0.2, 0.6, n.y));
  if (frost > 0) target.lerp(SNOW, 0.8 * smoothstep(0.55, 0.9, n.y) * frostAt(p, frost - 0.2));
};

/** Rings around a line in space. The frame turns with the line and never flips. */
function tube(spine: readonly Vector3[], sides: number, radius: (t: number, angle: number) => number): Vector3[][] {
  const across = new Vector3();
  return spine.map((at, i) => {
    const along = spine[Math.min(i + 1, spine.length - 1)]!.clone().sub(spine[Math.max(i - 1, 0)]!).normalize();
    if (i === 0) across.crossVectors(along, Math.abs(along.y) > 0.9 ? new Vector3(1, 0, 0) : UP);
    across.addScaledVector(along, -across.dot(along)).normalize();
    const up = new Vector3().crossVectors(across, along);
    return Array.from({ length: sides }, (_, k) => {
      const angle = (k / sides) * TAU;
      const r = radius(i / (spine.length - 1), angle);
      return at.clone().addScaledVector(across, Math.cos(angle) * r).addScaledVector(up, Math.sin(angle) * r);
    });
  });
}

interface Log {
  readonly x: number;
  readonly z: number;
  readonly angle: number;
  readonly length: number;
  readonly girth: number;
}

/** A trunk that the sea has worn: twisted grain, a torn end, and a root plate that stands out of the sand. */
function writeLog(writer: Writer, terrain: TerrainSampler, seed: number, log: Log): LandmarkZone[] {
  const next = random(seed);
  const [cos, sin] = [Math.cos(log.angle), Math.sin(log.angle)];
  const steps = 26;
  const sway = between(next, 0.35, 0.65) * (next() < 0.5 ? -1 : 1);
  const twist = between(next, 1.4, 2.6) * (next() < 0.5 ? -1 : 1);
  const lift = between(next, 0.15, 0.5);
  const girthAt = (t: number) => log.girth * (lerp(1, 0.5, t ** 0.9) + 0.26 * Math.exp(-t * 16));
  const ground = (p: Vector3) => terrain.getHeight(p.x, p.z);
  const spine = Array.from({ length: steps }, (_, i) => {
    const t = i / (steps - 1);
    const s = (t - 0.5) * log.length;
    const aside = sway * Math.sin(t * Math.PI * 1.35 + 0.3) + 0.12 * noise2(t * 5 + seed, 3);
    const p = new Vector3(log.x + s * cos - aside * sin, 0, log.z + s * sin + aside * cos);
    // Half in the sand along the middle. The thin end and the root plate stand clear.
    p.y = ground(p) + girthAt(t) * 0.78 - 0.36 + lift * smoothstep(0.6, 1, t) ** 2 + 0.16 * smoothstep(0.16, 0, t);
    return p;
  });
  const groove = (t: number, angle: number) => {
    const a = angle + twist * t;
    return 0.5 * Math.sin(3 * a + 2 * Math.sin(t * 7 + seed)) + 0.3 * Math.sin(5 * a + seed) + 0.5 * noise2(Math.cos(a) * 1.7 + seed, Math.sin(a) * 1.7 + t * 6);
  };
  const wood = (rings: number, sides: number, line: (t: number, angle: number) => number, tone: number): Shade => (p, n, target, r, side) => {
    const worn = line(clamp01(r / (rings - 1)), (side / sides) * TAU);
    const pale = 0.5 + 0.55 * worn + 0.25 * Math.max(0, n.y) + 0.2 * noise2(p.x * 2.1, p.z * 2.1);
    target.lerpColors(WOOD_DARK, WOOD_PALE, clamp01(pale)).multiplyScalar(tone);
    // Grooves and the damp line at the sand are darker.
    target.multiplyScalar(lerp(0.5, 1, smoothstep(-0.85, -0.05, worn)) * lerp(0.4, 1, smoothstep(-0.02, 0.16, p.y - ground(p))));
  };
  const sides = 12;
  const knot = { t: between(next, 0.35, 0.6), angle: between(next, 0.4, 2.6) };
  const trunk = tube(spine, sides, (t, angle) => {
    const bump = 0.3 * Math.exp(-(((t - knot.t) / 0.035) ** 2)) * Math.max(0, Math.cos(angle - knot.angle));
    // The far end is torn into splinters.
    const torn = 1 - smoothstep(0.93, 1, t) * (0.45 + 0.35 * Math.sin(angle * 4 + seed));
    return girthAt(t) * (0.96 + 0.13 * groove(t, angle) + bump) * torn;
  });
  writer.loft(trunk, { smooth: { around: 2, metres: 1.6 }, shade: wood(steps, sides, groove, 1) });

  const limb = (from: Vector3, way: Vector3, length: number, thick: number, droop: number) => {
    const bend = new Vector3(next() - 0.5, next() - 0.5, next() - 0.5).normalize().multiplyScalar(0.75);
    const kink = new Vector3(next() - 0.5, next() - 0.5, next() - 0.5).normalize().multiplyScalar(0.055);
    const line = Array.from({ length: 7 }, (_, i) => {
      const t = i / 6;
      const p = from.clone().addScaledVector(way, length * t).addScaledVector(bend, length * t * t * 0.7).addScaledVector(kink, length * Math.sin(t * 7));
      p.y -= droop * t * t;
      return p;
    });
    const ridge = (t: number, angle: number) => 0.6 * Math.sin(2 * angle + t * 4 + thick * 90);
    writer.loft(tube(line, 6, (t, angle) => thick * lerp(1, 0.3, t ** 0.7) * (1 + 0.14 * ridge(t, angle))), {
      smooth: { around: 1, metres: 0.8 },
      shade: wood(7, 6, ridge, 0.94),
    });
  };
  const butt = spine[0]!;
  const back = butt.clone().sub(spine[2]!).normalize();
  const across = new Vector3().crossVectors(back, UP).normalize();
  const upward = new Vector3().crossVectors(across, back);
  const roots = 7;
  const first = next() * TAU;
  for (let k = 0; k < roots; k++) {
    const angle = first + ((k + (next() - 0.5) * 0.6) / roots) * TAU;
    const way = back.clone().multiplyScalar(between(next, 0.25, 0.7));
    way.addScaledVector(across, Math.cos(angle)).addScaledVector(upward, Math.sin(angle) * 0.62).normalize();
    const from = spine[1]!.clone().addScaledVector(way, log.girth * 0.5);
    // Roots that stood up broke off short. The others reach out over the sand.
    const kept = lerp(1, 0.45, clamp01(way.y * 1.3));
    limb(from, way, log.girth * between(next, 1.7, 3.2) * kept, log.girth * between(next, 0.27, 0.42), between(next, 0.05, 0.3));
  }
  // A broken branch near the thin end.
  const at = Math.round((steps - 1) * between(next, 0.62, 0.76));
  const stub = new Vector3(cos * 0.5 - sin * (next() - 0.5), 0.95, sin * 0.5 + cos * (next() - 0.5)).normalize();
  limb(spine[at]!, stub, between(next, 0.28, 0.6), girthAt(at / (steps - 1)) * 0.5, 0);

  return spine
    .filter((p, i) => i % 2 === 0 && p.y + girthAt(i / (steps - 1)) - ground(p) > 0.38)
    .map((p) => ({ x: p.x, z: p.z, radius: log.girth + BODY_RADIUS }));
}

// ---------------------------------------------------------------------------------------------
// Where everything stands
// ---------------------------------------------------------------------------------------------

/** Ribs of one dyke swarm: x, z, half length, half width, height, turn away from the common line. */
const RIBS: readonly (readonly [number, number, number, number, number, number])[] = [
  [-7.5, 61.5, 2.4, 0.75, 0.85, 0.12],
  [-13.5, 55.5, 3.2, 0.8, 1.05, -0.16],
  [-17.5, 67.5, 3.4, 0.9, 1.3, 0.1],
  [-21.5, 59, 2.6, 0.7, 0.75, 0.2],
  [-27.5, 63.5, 3.6, 0.95, 1.45, -0.08],
  [-10, 70.5, 2.7, 0.8, 0.95, -0.22],
  [-25, 69.5, 2.2, 0.7, 0.7, 0.16],
  [-31.5, 59.5, 2.5, 0.75, 1.0, 0.05],
  [-48.6, 65.4, 2.6, 0.75, 0.9, 0.14],
];

const LOGS: readonly Log[] = [
  { x: -5.6, z: 57.4, angle: 0.5, length: 6.4, girth: 0.37 },
  { x: -10.6, z: 64.6, angle: 0.55, length: 6.6, girth: 0.42 },
  { x: -18.2, z: 62.6, angle: 2.9, length: 5.2, girth: 0.34 },
  { x: -23, z: 65.6, angle: -0.35, length: 7.2, girth: 0.44 },
  { x: -15.2, z: 73, angle: 1.15, length: 4.6, girth: 0.33 },
  { x: -49.6, z: 88.4, angle: 1.95, length: 5.4, girth: 0.38 },
  { x: -44.6, z: 65.6, angle: 0.75, length: 5, girth: 0.38 },
];

/**
 * Sea-stacks in the south-west and a low spur in the south: x, z, half length, half width, height, direction.
 */
const STACKS: readonly (readonly [number, number, number, number, number, number])[] = [
  [-98, 121, 6.8, 4.4, 12.5, 0.5],
  [-112, 130, 5.4, 4.2, 18, 1.2],
  [-126, 104, 6.4, 4.4, 9.5, 0.2],
  [-89, 110, 3.6, 3, 5.6, 0.9],
  [-123, 127, 3.8, 3, 7, 2.1],
  [-10, 101, 7.4, 3.2, 4.4, 0.25],
  [5, 108, 9, 4.2, 7.4, 0.1],
  [21, 112, 6.4, 3.6, 5, -0.2],
];

/** Start of the random numbers for the cobbles. It keeps them where they lay before the ice was cut anew. */
const COBBLE_SEED = 1495792522;

const SHELTER = { x: -42, z: 86, radius: 2.85, gap: 0.72 } as const;

/** Half length and half width of the tarn, along x and z. */
const TARN = { along: 9, across: 6 } as const;

/** The irregular outline of the tarn, in metres from its middle. */
function tarnReach(angle: number): number {
  const [c, s] = [Math.cos(angle), Math.sin(angle)];
  const oval = 1 / Math.hypot(c / TARN.along, s / TARN.across);
  return oval * (0.97 + 0.13 * noise2(c * 1.25 + 11, s * 1.25 + 5) + 0.05 * noise2(c * 3.7, s * 3.7 + 21));
}

/** True on the way over the sand and through the arch. Nothing loose lies there. */
function onPassage(x: number, z: number): boolean {
  const ahead = (x - ARCH.x) * THROUGH.x + (z - ARCH.z) * THROUGH.z;
  const aside = Math.abs((x - ARCH.x) * THROUGH.z - (z - ARCH.z) * THROUGH.x);
  return ahead > -7.6 && ahead < 10 && aside < 2.6;
}

// ---------------------------------------------------------------------------------------------
// The arch and its headland
// ---------------------------------------------------------------------------------------------

/** Metres from the middle of the way to the middle of each pier, and the circle that stops the walker there. */
const PIER = { at: 5.3, radius: 2.95 } as const;
/** Half width of the way through, and its height above the sand. No rock enters it. */
const FREE_WAY = { half: 2.78, high: 3.4 } as const;
/** Highest point of the broken vault above the foot of the arch. It is high enough to show sky from the start of the walk. */
const SOFFIT = 8;
/** Height where the sides of the opening begin to lean together. */
const SPRING = 3.6;
/**
 * Middle line of the rock that joins the western pier to the headland of the terrain: metres along the span,
 * metres toward the tarn, height, half width. It steps down over the first crest of the headland and sinks into the next.
 */
const HEADLAND = [[-5.2, 0, 10.2, 2.9], [-8.4, -0.3, 9.6, 3.7], [-12.6, 0, 8, 3.7], [-17, 0.3, 6.3, 3.1], [-20.4, 0.4, 3.8, 1.7]] as const;

/** Skyline from the headland over the span and down the worn eastern toe into the tarn: metres along, height. */
const SKYLINE = [
  [-8, 9.4], [-5.6, 10.6], [-3.6, 10.3], [-1.6, 10.7], [0.4, 10.2], [2.1, 10.4], [3.8, 9.5], [5, 8.6], [6.1, 6.5], [7.1, 4.1], [7.9, 2.2], [8.7, 0.7], [10, -1],
] as const;

function skyline(u: number): number {
  for (let i = 1; i < SKYLINE.length; i++) {
    const to = SKYLINE[i]!;
    if (u > to[0]) continue;
    const from = SKYLINE[i - 1]!;
    return lerp(from[1], to[1], clamp01((u - from[0]) / (to[0] - from[0])));
  }
  return -1;
}

/** A place at the arch. `u` runs along the span to the east, `w` toward the tarn. */
const spot = (f: Frame, u: number, w: number) => toWorld(f, u, -w);

/**
 * About how many metres a point is inside the rock, before it broke. Negative is outside. `y` counts from the
 * foot of the arch, `ground` is the sand below the point on the same scale.
 */
function rockDepth(u: number, w: number, y: number, ground = 0): number {
  // The vault leans a little to the headland, and it turns toward the beach, so that the sky shows through it from there.
  const middle = 0.2 * w - 0.3 * smoothstep(3, 9, y);
  const wide = 3.5 + 0.36 * noise2(y * 0.5 + 70, w * 0.5 + (u < 0 ? 7 : 0));
  const top = SOFFIT + 0.5 * noise2(u * 0.7 + 80, w * 0.6) + 0.05 * w * w;
  // Steep sides, and a round, ragged top.
  const side = Math.abs(u - middle) / wide;
  const opening = (y <= SPRING ? side - 1 : (side ** 2.8 + ((y - SPRING) / (top - SPRING)) ** 2.8) ** (1 / 2.8) - 1) * wide;

  let rock = -4;
  if (u > -10.5) {
    const half =
      lerp(1.45, 2.35, smoothstep(8.6, 1.5, y)) + 0.35 * smoothstep(2.6, 5, Math.abs(u)) - 0.85 * smoothstep(5.6, 9, u) + 0.5 * noise2(u * 0.5 + 30, y * 0.42 + 4);
    const aside = Math.abs(w - 0.55 * noise2(u * 0.28 + 9, 2));
    const crown = skyline(u) + lerp(0.95, 0.4, smoothstep(4, 7, u)) * noise2(u * 0.62 + 3, w * 0.7) - 1.3 * smoothstep(0.35, 1, aside / half) - y;
    rock = Math.max(rock, Math.min(half - aside, crown, u + 8.5));
  }
  if (u < 0.5) {
    const swell = 1 + 0.24 * noise2(u * 0.24 + 12, w * 0.24) + 0.14 * noise2(u * 0.7, w * 0.7 + 31);
    const crest = 1.5 * noise2(u * 0.33 + 7, w * 0.33) - y;
    for (let i = 1; i < HEADLAND.length; i++) {
      const a = HEADLAND[i - 1]!;
      const b = HEADLAND[i]!;
      const du = b[0] - a[0];
      const dw = b[1] - a[1];
      const t = clamp01(((u - a[0]) * du + (w - a[1]) * dw) / (du * du + dw * dw));
      const away = Math.sqrt((u - a[0] - du * t) ** 2 + (w - a[1] - dw * t) ** 2);
      const reach = lerp(a[3], b[3], t) * swell;
      // Broken steps: a crest, a wide shelf and a low outer shelf.
      const share = 1 - 0.2 * smoothstep(0.42, 0.52, away / reach) - 0.34 * smoothstep(0.76, 0.86, away / reach);
      rock = Math.max(rock, Math.min(lerp(a[2], b[2], t) * share + crest, reach - away));
    }
  }
  // The surf cut a hollow at the foot. Above it the rock leans out.
  const above = y - ground;
  const notch = 0.75 * smoothstep(2.4, 0.3, above) * smoothstep(-0.2, 0.4, above) * smoothstep(3.8, 2.4, y) * (0.72 + 0.55 * noise2(u * 0.9 + 21, w * 0.9 + 4));
  return Math.min(rock, opening) - notch;
}

// --- Cooling joints. The shell and the shader read the same pattern, so that the fine joints lie on the edges of the mesh.

const CRACK_TILE = 64;
/** Metres from one column to the next: the thick lower columns, and the thin ones that fan over the vault. */
const CRACK_PITCH = [0.72, 0.4] as const;
/** Shortest and longest drum of a column in each flow. */
const CRACK_DRUM = [[0.5, 1.35], [0.32, 0.9]] as const;
/** Metres over which the upper columns spread by their own width, and the height where they are straight. */
const FAN = { deep: 7, from: 7.5, most: 0.7 } as const;

/** Sideways shift of the site, a random tone and a random phase for each column of one tile. */
function crackPattern(seed: number): Float32Array<ArrayBuffer> {
  const next = random(seed);
  return Float32Array.from({ length: CRACK_TILE * CRACK_TILE * 4 }, (_, i) => (i % 4 < 2 ? (next() - 0.5) * 0.52 : next()));
}

/** Height of the contact between the thick columns and the hackly rock above them. */
const contactAt = (u: number, w: number) =>
  3.2 + 1.1 * (0.5 * Math.sin(u * 0.83 + 1.3 * Math.sin(w * 0.61 + 0.4)) + 0.3 * Math.sin(u * 1.9 - w * 1.4 + 2.1) + 0.2 * Math.sin(w * 2.7 + u * 0.7));

/** Where the column through a point has its place in the cooling pattern. The columns lean, and the upper ones fan. */
function crackPlace(tier: number, u: number, w: number, y: number): [s: number, t: number] {
  if (tier === 0) return [u - 0.07 * y + 0.12 * Math.sin(y * 0.55 + w * 0.4), w + 0.05 * y + 0.1 * Math.sin(y * 0.45 + u * 0.35)];
  const up = y - FAN.from;
  const s = u / (1 + up / FAN.deep);
  const far = FAN.most * FAN.deep;
  return [Math.abs(s) <= far ? s : u - Math.sign(u) * FAN.most * up, w - 0.08 * up + 0.13 * Math.sin(y * 0.8 + u * 0.3)];
}

/** One bite that the surf quarried out of a pier: a hollow ball. */
interface Spall {
  readonly u: number;
  readonly w: number;
  readonly y: number;
  readonly radius: number;
}

/** The broken rock as one field. Positive is inside, in metres near the surface. */
class ArchField {
  private readonly drums = new Map<number, number>();
  private readonly sites = new Float64Array(9 * 4); // place in the pattern, then the two numbers of the column
  private readonly spalls: Spall[] = [];
  private readonly sand: Float64Array;
  private static readonly SAND = { u: -24, w: -9, step: 0.5, wide: 72, deep: 37 } as const;

  constructor(terrain: TerrainSampler, frame: Frame, base: number, private readonly pattern: Float32Array, next: Random) {
    const { u, w, step, wide, deep } = ArchField.SAND;
    this.sand = Float64Array.from({ length: wide * deep }, (_, i) => terrain.getHeight(...spot(frame, u + (i % wide) * step, w + Math.floor(i / wide) * step)) - base);
    // Six bites in each pier at the height of the eye, on all its sides, and two in the flank of the headland.
    for (const side of [-1, 1]) for (let k = 0; k < 6; k++) this.bite(next, side * (k < 2 ? 3 : 5), 0, k < 2 ? (side < 0 ? 0 : Math.PI) + between(next, -0.5, 0.5) : (k % 2 ? 1 : -1) * between(next, 0.9, 2.2));
    for (const [u, turn] of [[-9.5, 1.4], [-12.5, 1.7]] as const) this.bite(next, u, 0, turn);
  }

  /** Height of the sand above the foot of the arch. */
  ground(u: number, w: number): number {
    const { u: u0, w: w0, step, wide, deep } = ArchField.SAND;
    const a = Math.min(wide - 1.001, Math.max(0, (u - u0) / step));
    const b = Math.min(deep - 1.001, Math.max(0, (w - w0) / step));
    const [i, j] = [Math.floor(a), Math.floor(b)];
    const at = j * wide + i;
    return lerp(lerp(this.sand[at]!, this.sand[at + 1]!, a - i), lerp(this.sand[at + wide]!, this.sand[at + wide + 1]!, a - i), b - j);
  }

  whole(u: number, w: number, y: number): number {
    return rockDepth(u, w, y, this.ground(u, w));
  }

  /** Puts a bite on the face that looks along `turn` (0 = east, a quarter turn = the tarn). */
  private bite(next: Random, u: number, w: number, turn: number): void {
    const [a, b] = [Math.cos(turn), Math.sin(turn)];
    const y = this.ground(u, w) + between(next, 1.1, 3.4);
    let out = 5;
    while (out > 0 && this.whole(u + a * out, w + b * out, y) < 0) out -= 0.1;
    // A wide, shallow shell that faces out and a little up.
    const radius = between(next, 0.9, 1.7);
    const [up, aslant] = [between(next, 0.3, 0.75), between(next, -0.6, 0.6)];
    const back = (radius - between(next, 0.26, 0.44)) / Math.hypot(1, up, aslant);
    this.spalls.push({ u: u + a * (out + back) - b * aslant * back, w: w + b * (out + back) + a * aslant * back, y: y + up * back, radius });
  }

  /** +1 where the drum still stands, -1 where it fell. The middle of a drum decides for all of it, so it breaks as a whole. */
  private drum(tier: number, i: number, j: number, k: number, s: number, t: number, length: number, phase: number): number {
    const key = tier + 2 * (i + 512 + 1024 * (j + 512 + 1024 * (k + 512)));
    const known = this.drums.get(key);
    if (known !== undefined) return known;
    const y = (k + 0.5 - phase) * length;
    const up = y - FAN.from;
    // Back from the pattern to the place. The small waves of the lean hardly change over it.
    let [u, w] = [s, t];
    for (let pass = 0; pass < 3; pass++) {
      const [ps, pt] = crackPlace(tier, u, w, y);
      const spread = tier === 1 && Math.abs(s) <= FAN.most * FAN.deep ? 1 + up / FAN.deep : 1;
      u += (s - ps) * spread;
      w += t - pt;
    }
    const roll = this.pattern[(((i + 7 * k) & 63) + ((j + 13 * k) & 63) * CRACK_TILE) * 4 + 2]!;
    const column = this.pattern[((i & 63) + (j & 63) * CRACK_TILE) * 4 + 2]!;
    const outset = tier === 0 ? lerp(-0.25, 0.35, 0.6 * column + 0.4 * roll) - (roll > 0.91 ? 0.5 : 0) : lerp(-0.2, 0.24, 0.3 * column + 0.7 * roll) - (roll > 0.92 ? 0.3 : 0);
    const stands = this.whole(u, w, y) + outset > 0 ? 1 : -1;
    this.drums.set(key, stands);
    return stands;
  }

  /** Metres to the nearest joint between rock that stands and rock that fell. The faces of the columns lie there. */
  private columns(tier: number, u: number, w: number, y: number): number {
    const pitch = CRACK_PITCH[tier]!;
    const [shortest, longest] = CRACK_DRUM[tier]!;
    const [s, t] = crackPlace(tier, u, w, y);
    const { sites, pattern } = this;
    const j0 = Math.round(t / (pitch * 0.866));
    let own = 0;
    let nearest = Infinity;
    const cells: [number, number][] = [];
    for (let n = 0; n < 9; n++) {
      const j = j0 + Math.floor(n / 3) - 1;
      const i = Math.round(s / pitch - 0.5 * (j & 1)) + (n % 3) - 1;
      const at = ((i & 63) + (j & 63) * CRACK_TILE) * 4;
      const [ps, pt] = [(i + 0.5 * (j & 1) + pattern[at]!) * pitch, (j + pattern[at + 1]!) * pitch * 0.866];
      sites[n * 4] = ps;
      sites[n * 4 + 1] = pt;
      sites[n * 4 + 2] = lerp(shortest, longest, pattern[at + 3]!);
      sites[n * 4 + 3] = pattern[at + 2]! * 7;
      cells.push([i, j]);
      const d = (s - ps) ** 2 + (t - pt) ** 2;
      if (d < nearest) [nearest, own] = [d, n];
    }
    const drumAt = (n: number, step = 0) => {
      const [length, phase] = [sites[n * 4 + 2]!, sites[n * 4 + 3]!];
      const [i, j] = cells[n]!;
      return this.drum(tier, i, j, Math.floor(y / length + phase) + step, sites[n * 4]!, sites[n * 4 + 1]!, length, phase);
    };
    const stands = drumAt(own);
    let away = 0.45;
    for (let n = 0; n < 9; n++) {
      if (n === own || drumAt(n) === stands) continue;
      const [ds, dt] = [sites[n * 4]! - sites[own * 4]!, sites[n * 4 + 1]! - sites[own * 4 + 1]!];
      const half = (ds * (0.5 * (sites[n * 4]! + sites[own * 4]!) - s) + dt * (0.5 * (sites[n * 4 + 1]! + sites[own * 4 + 1]!) - t)) / Math.sqrt(ds * ds + dt * dt);
      away = Math.min(away, half);
    }
    const length = sites[own * 4 + 2]!;
    const part = y / length + sites[own * 4 + 3]!;
    const share = part - Math.floor(part);
    if (share * length < away && drumAt(own, -1) !== stands) away = share * length;
    if ((1 - share) * length < away && drumAt(own, 1) !== stands) away = (1 - share) * length;
    return stands * away;
  }

  /** The surface after all breaking and wear. `whole` saves work when the caller knows it. */
  at(u: number, w: number, y: number, whole = this.whole(u, w, y)): number {
    const above = y - this.ground(u, w);
    let depth = whole;
    if (whole > -0.85 && whole < 1.1 && above > -1) {
      const upper = smoothstep(-0.12, 0.12, y - contactAt(u, w));
      const rough = noise3(u * 0.8, y * 0.8, w * 0.8);
      let low = 0;
      let high = 0;
      if (upper < 1) {
        // The surf and its gravel wore the joints away near the sand.
        const worn = clamp01(0.3 + 0.25 * rough + 0.4 * smoothstep(1.7, 0.3, above));
        low = lerp(this.columns(0, u, w, y), whole + 0.1 * rough, worn);
      }
      if (upper > 0) {
        const warp = 0.6 * rough;
        // No wave here is shorter than four cells of the grid. The shader brings the finer hackle.
        const hackle = 0.16 * noise3(u * 1.1 + warp, y * 1.1, w * 1.1 - warp) + 0.025 * noise3(u * 2.7, y * 2.7 + warp, w * 2.7);
        // The hackly flow stands out over the columns, as a lip. Its blocks are small, so they stand out only a little.
        high = lerp(this.columns(1, u, w, y), whole + 0.08, clamp01(0.42 + 0.3 * rough)) + hackle;
      }
      depth = lerp(low, high, upper);
    }
    for (const spall of this.spalls) {
      const out = Math.sqrt((u - spall.u) ** 2 + (w - spall.w) ** 2 + (y - spall.y) ** 2) - spall.radius;
      if (out > 1.5) continue;
      const mix = clamp01(0.5 + (depth - out) / 0.12);
      depth = lerp(depth, out, mix) - 0.06 * mix * (1 - mix);
    }
    if (above < FREE_WAY.high + 0.3) depth = Math.min(depth, Math.abs(u) - FREE_WAY.half + 0.6 * smoothstep(FREE_WAY.high - 0.2, FREE_WAY.high + 0.3, above));
    return depth;
  }
}

/** Grid lines from `from` to `to`. `size` gives the distance to the next line. */
function gridLines(from: number, to: number, size: (v: number) => number): Float64Array {
  const lines = [from];
  while (lines.at(-1)! < to) lines.push(lines.at(-1)! + size(lines.at(-1)!));
  return Float64Array.from(lines);
}

/** Rock that lies deeper than this below the sand is not drawn. */
const BURIED = 0.55;

/** The part of the skin that a walker sees from close by: the vault and the piers around the way. */
const CLOSE = { u: 6.8, w: 3.6, low: 1.2 } as const;
/** Longest side of a face there, and the most triangles that the skin may have after it got its finer faces. */
const FINE = { side: 0.24, most: 32_600 } as const;
/** How far the points of the hackly rock move to the middle of their neighbours, and back so that the rock keeps its size. */
const TAUBIN = { passes: 2, shrink: 0.33, grow: -0.35 } as const;

interface Shell {
  readonly points: readonly Vector3[]; // u, y, w
  readonly triangles: readonly (readonly [number, number, number])[];
  /** Points and triangles from here on are the plain skirt under the sand. */
  readonly skirt: number;
}

type Face = [number, number, number];

/** How much a point looks into the opening, 0 to 1. `n` is the way out of the rock. */
const facesWay = (p: Vector3, n: Vector3) => clamp01(0.35 - (n.x * p.x + n.y * Math.max(0, p.y - SPRING)) / (Math.hypot(p.x, Math.max(0, p.y - SPRING)) || 1));

const outward = (points: readonly Vector3[], triangles: readonly Face[]): Vector3[] => {
  const normals = points.map(() => new Vector3());
  for (const t of triangles) {
    const n = faceNormal(points[t[0]]!, points[t[1]]!, points[t[2]]!);
    for (const v of t) normals[v]!.add(n);
  }
  for (const n of normals) n.normalize();
  return normals;
};

/**
 * Cuts the long sides of the faces near the way in two and puts each new point on the rock. A cut always takes both faces
 * at the side, so the skin stays closed. The longest sides that look into the opening go first, until the budget is used.
 */
function refine(field: ArchField, points: Vector3[], triangles: Face[], slope: (u: number, w: number, y: number, here: number) => [number, number, number]): void {
  for (let pass = 0; pass < 4 && triangles.length + 2 <= FINE.most; pass++) {
    const normals = outward(points, triangles);
    const sides = new Map<number, number[]>();
    triangles.forEach((t, i) => {
      for (let k = 0; k < 3; k++) {
        const [a, b] = [t[k]!, t[(k + 1) % 3]!];
        const key = Math.min(a, b) * 2 ** 24 + Math.max(a, b);
        const known = sides.get(key);
        if (known) known.push(i);
        else sides.set(key, [i]);
      }
    });
    const cuts: { a: number; b: number; pair: number[]; rank: number }[] = [];
    for (const [key, pair] of sides) {
      const [a, b] = [Math.floor(key / 2 ** 24), key % 2 ** 24];
      const [p, q] = [points[a]!, points[b]!];
      if (pair.length !== 2 || Math.max(Math.abs(p.x), Math.abs(q.x)) > CLOSE.u || Math.max(Math.abs(p.z), Math.abs(q.z)) > CLOSE.w) continue;
      if (Math.min(p.y - field.ground(p.x, p.z), q.y - field.ground(q.x, q.z)) < CLOSE.low) continue;
      const long = p.distanceTo(q);
      if (long > FINE.side) cuts.push({ a, b, pair, rank: long * (0.4 + facesWay(p, normals[a]!)) });
    }
    cuts.sort((one, other) => other.rank - one.rank || one.a - other.a || one.b - other.b);
    const used = new Set<number>();
    for (const { a, b, pair } of cuts) {
      if (triangles.length + 2 > FINE.most) break;
      if (pair.some((i) => used.has(i))) continue;
      const [p, q] = [points[a]!, points[b]!];
      const from = p.clone().add(q).multiplyScalar(0.5);
      const at = from.clone();
      for (let step = 0; step < 2; step++) {
        const depth = field.at(at.x, at.z, at.y);
        const [nu, ny, nw] = slope(at.x, at.z, at.y, depth);
        at.add(new Vector3(nu, ny, nw).multiplyScalar(depth));
      }
      // The point may leave the old side only a little, so that no face turns over.
      const off = at.sub(from);
      from.addScaledVector(off, Math.min(1, (0.3 * p.distanceTo(q)) / (off.length() || 1)));
      const m = points.push(from) - 1;
      for (const i of pair) {
        used.add(i);
        const t = triangles[i]!;
        triangles.push(t.map((v) => (v === a ? m : v)) as Face);
        triangles[i] = t.map((v) => (v === b ? m : v)) as Face;
      }
    }
  }
}

/** Takes the thorns off the hackly rock and keeps its size. The feet of the piers and the thick columns stay as they broke. */
function relax(field: ArchField, points: readonly Vector3[], triangles: readonly Face[], hackly: (p: Vector3) => number): void {
  const beside = points.map(() => new Set<number>());
  for (const [a, b, c] of triangles) {
    beside[a]!.add(b).add(c);
    beside[b]!.add(c).add(a);
    beside[c]!.add(a).add(b);
  }
  const normals = outward(points, triangles);
  const share = points.map((p, v) => (beside[v]!.size === 0 ? 0 : hackly(p) * smoothstep(0.4, 1, p.y - field.ground(p.x, p.z)) * lerp(0.6, 1, facesWay(p, normals[v]!))));
  for (let pass = 0; pass < TAUBIN.passes * 2; pass++) {
    const way = pass % 2 === 0 ? TAUBIN.shrink : TAUBIN.grow;
    const moves = points.map((p, v) => {
      if (share[v]! <= 0) return undefined;
      const middle = new Vector3();
      for (const o of beside[v]!) middle.add(points[o]!);
      return middle.divideScalar(beside[v]!.size).sub(p).multiplyScalar(way * share[v]!);
    });
    moves.forEach((move, v) => move && points[v]!.add(move));
  }
}

/**
 * One closed skin around the field. Each cell of the grid that the surface crosses gets one point, on the edge or
 * the corner of the rock where there is one, so that columns stay sharp. Under the sand the skin ends in a plain skirt.
 */
function skin(field: ArchField): Shell {
  const us = gridLines(-22.4, 9.9, (u) => lerp(0.27, 0.5, smoothstep(-7, -10.5, u)));
  const ws = gridLines(-6.6, 6.6, (w) => lerp(0.265, 0.4, smoothstep(3, 5.4, Math.abs(w))));
  const sand = Float64Array.from({ length: us.length * ws.length }, (_, n) => field.ground(us[n % us.length]!, ws[Math.floor(n / us.length)]!));
  const deepest = sand.reduce((least, y) => Math.min(least, y), 0);
  const ys = gridLines(deepest - BURIED - 0.7, 12.4, (y) => (y < 0 ? 0.3 : lerp(0.235, 0.29, smoothstep(4.6, 6, y))));
  const [nu, ny, nw] = [us.length, ys.length, ws.length];
  const [stepY, stepW] = [nu, nu * ny];
  const value = new Float32Array(nu * ny * nw);
  const at = (i: number, k: number, j: number) => i + k * stepY + j * stepW;
  const edge = (i: number, k: number, j: number) => i === 0 || k === 0 || j === 0 || i === nu - 1 || k === ny - 1 || j === nw - 1;
  for (let j = 0; j < nw; j++) {
    for (let i = 0; i < nu; i++) {
      const [u, w] = [us[i]!, ws[j]!];
      const floor = sand[i + j * nu]! - BURIED - 0.65;
      let known = -Infinity;
      let depth = 0;
      for (let k = 0; k < ny; k++) {
        // What is under the skirt only has to be the same on both sides.
        const y = Math.max(ys[k]!, floor);
        // Far from the surface the next samples up the line lie on the same side of it.
        if (y > known) {
          const whole = field.whole(u, w, y);
          depth = field.at(u, w, y, whole);
          known = y + Math.max(0, Math.abs(whole) - 1.3) / 1.6;
        }
        value[at(i, k, j)] = edge(i, k, j) ? -1 : depth;
      }
    }
  }

  // Loose pieces fall away, closed holes fill, and rock that would touch rock only along a line joins it.
  const neighbours = [1, -1, stepY, -stepY, stepW, -stepW];
  const flood = (inside: boolean, starts: number[]): Uint8Array => {
    const seen = new Uint8Array(value.length);
    for (const v of starts) seen[v] = 1;
    for (let v = starts.pop(); v !== undefined; v = starts.pop()) {
      for (const step of neighbours) {
        const o = v + step;
        if (o < 0 || o >= value.length || seen[o] || value[o]! > 0 !== inside) continue;
        seen[o] = 1;
        starts.push(o);
      }
    }
    return seen;
  };
  // The heart of the western pier is solid on every ground.
  let heart = at(us.findIndex((u) => u > -5.4), ys.findIndex((y) => y > 5.4), ws.findIndex((w) => w > 0));
  while (value[heart]! <= 0) heart -= 1;
  const held = flood(true, [heart]);
  // The cell where the surface lies over the heart.
  let top = heart;
  for (let v = 0; v < value.length; v++) if (value[v]! > 0 && !held[v]) value[v] = -0.04;
  const pairs = [[1, stepY], [1, stepW], [stepY, stepW]] as const;
  const corners = [0, 1, stepY, stepY + 1, stepW, stepW + 1, stepW + stepY, stepW + stepY + 1];
  let suspects: Iterable<number> = Array.from({ length: value.length - stepW - stepY - 1 }, (_, v) => v).filter((v) => {
    const own = value[v]! > 0;
    return corners.some((c) => value[v + c]! > 0 !== own);
  });
  for (let changed = true; changed; ) {
    changed = false;
    const again = new Set<number>();
    const fill = (v: number) => {
      value[v] = 0.03;
      changed = true;
      for (const c of corners) again.add(v - c);
    };
    for (const v of suspects) {
      for (const [a, b] of pairs) {
        for (const o of [v, v + 1 + stepY + stepW - a - b]) {
          const p = value[o]! > 0;
          const q = value[o + a]! > 0;
          if (p === q || p !== value[o + a + b]! > 0 || q !== value[o + b]! > 0) continue;
          const [x, y] = p ? [o + a, o + b] : [o, o + a + b];
          fill(value[x]! > value[y]! ? x : y);
        }
      }
      // Rock only in two opposite corners of the cell.
      if (value[v]! > 0 && value[v + corners[7]!]! > 0 && corners.slice(1, 7).every((c) => value[v + c]! <= 0)) fill(v + 1);
    }
    suspects = again;
  }
  const open = flood(false, [0]);
  for (let v = 0; v < value.length; v++) if (value[v]! <= 0 && !open[v]) value[v] = 0.03;

  while (value[top + stepY]! > 0) top += stepY;

  const points: Vector3[] = [];
  const cell = new Int32Array(value.length).fill(-1);
  /** 1 in the hackly rock over the contact, 0 in the thick columns. */
  const hackly = (p: Vector3) => smoothstep(-0.12, 0.12, p.y - contactAt(p.x, p.z));
  const slope = (u: number, w: number, y: number, here: number): [number, number, number] => {
    const e = 0.035;
    const [a, b, c] = [here - field.at(u + e, w, y), here - field.at(u, w, y + e), here - field.at(u, w + e, y)];
    const length = Math.hypot(a, b, c) || 1;
    return [a / length, b / length, c / length];
  };
  /** Where the surface crosses a grid edge, and its normal there. Four cells share each edge. */
  const crossings = new Map<number, Float64Array>();
  const crossing = (v: number, axis: number): Float64Array => {
    const key = v * 3 + axis;
    let hit = crossings.get(key);
    if (hit) return hit;
    const place = [v % nu, Math.floor(v / stepY) % ny, Math.floor(v / stepW)] as [number, number, number];
    const p = [us[place[0]]!, ys[place[1]]!, ws[place[2]]!] as [number, number, number];
    const size = [us, ys, ws][axis]![place[axis]! + 1]! - p[axis]!;
    let [a, b] = [value[v]!, value[v + [1, stepY, stepW][axis]!]!];
    let [t0, t1] = [0, 1];
    let t = 0.5;
    let here = 0;
    for (let pass = 0; pass < 2; pass++) {
      t = lerp(t0, t1, Math.min(0.92, Math.max(0.08, a / (a - b))));
      const q = [...p] as [number, number, number];
      q[axis]! += size * t;
      here = field.at(q[0], q[2], q[1]);
      if (here > 0 === a > 0) [a, t0] = [here, t];
      else [b, t1] = [here, t];
    }
    p[axis]! += size * t;
    hit = Float64Array.from([...p, ...slope(p[0], p[2], p[1], here)]);
    crossings.set(key, hit);
    return hit;
  };
  const edges = [[0, 0], [2, 0], [4, 0], [6, 0], [0, 1], [1, 1], [4, 1], [5, 1], [0, 2], [1, 2], [2, 2], [3, 2]] as const;
  const across = [1, 2, 4];
  const vertex = (v: number): number => {
    if (cell[v]! >= 0) return cell[v]!;
    const [i, k, j] = [v % nu, Math.floor(v / stepY) % ny, Math.floor(v / stepW)];
    const hits = edges.flatMap(([c, axis]) => (value[v + corners[c]!]! > 0 !== value[v + corners[c + across[axis]!]!]! > 0 ? [crossing(v + corners[c]!, axis)] : []));
    const mean = new Vector3();
    for (const h of hits) mean.add(new Vector3(h[0], h[1], h[2]));
    mean.divideScalar(hits.length);
    // The point that lies best on all the planes, held to the middle. The small blocks of the upper flow are near the
    // size of a cell, and a loose hold there throws the point out as a thorn.
    const hold = lerp(0.12, 0.42, hackly(mean));
    const m = [hold, 0, 0, hold, 0, hold]; // upper half of a symmetric matrix
    const r = [0, 0, 0];
    for (const h of hits) {
      const [a, b, c] = [h[3]!, h[4]!, h[5]!];
      const d = a * (h[0]! - mean.x) + b * (h[1]! - mean.y) + c * (h[2]! - mean.z);
      m[0]! += a * a; m[1]! += a * b; m[2]! += a * c; m[3]! += b * b; m[4]! += b * c; m[5]! += c * c;
      r[0]! += a * d; r[1]! += b * d; r[2]! += c * d;
    }
    const [xx, xy, xz, yy, yz, zz] = m as [number, number, number, number, number, number];
    const [c0, c1, c2] = [yy * zz - yz * yz, xz * yz - xy * zz, xy * yz - xz * yy];
    const whole = xx * c0 + xy * c1 + xz * c2;
    mean.x += (c0 * r[0]! + c1 * r[1]! + c2 * r[2]!) / whole;
    mean.y += (c1 * r[0]! + (xx * zz - xz * xz) * r[1]! + (xy * xz - xx * yz) * r[2]!) / whole;
    mean.z += (c2 * r[0]! + (xy * xz - xx * yz) * r[1]! + (xx * yy - xy * xy) * r[2]!) / whole;
    const inCell = (p: number, lines: Float64Array, n: number) => Math.min(lerp(lines[n]!, lines[n + 1]!, 0.94), Math.max(lerp(lines[n]!, lines[n + 1]!, 0.06), p));
    cell[v] = points.push(new Vector3(inCell(mean.x, us, i), inCell(mean.y, ys, k), inCell(mean.z, ws, j))) - 1;
    return cell[v]!;
  };

  const deep: boolean[] = [];
  const isDeep = (p: number) => (deep[p] ??= points[p]!.y < field.ground(points[p]!.x, points[p]!.z) - BURIED);
  const all: [number, number, number][] = [];
  const beside = [[stepY, stepW], [stepW, 1], [1, stepY]] as const;
  for (let v = 0; v < value.length; v++) {
    for (let axis = 0; axis < 3; axis++) {
      const o = v + [1, stepY, stepW][axis]!;
      if (o >= value.length || value[v]! > 0 === value[o]! > 0) continue;
      // Deep rock takes time and nobody sees it.
      if (ys[Math.floor(v / stepY) % ny]! < sand[(v % nu) + Math.floor(v / stepW) * nu]! - BURIED - 2) continue;
      const [a, b] = beside[axis]!;
      const quad = [vertex(v - a - b), vertex(v - b), vertex(v), vertex(v - a)] as [number, number, number, number];
      if (quad.every(isDeep)) continue;
      if (value[v]! <= 0) quad.reverse();
      const [p, q, r, s] = quad.map((n) => points[n]!) as [Vector3, Vector3, Vector3, Vector3];
      // The diagonal that folds the least.
      const fold = (a0: Vector3, a1: Vector3, a2: Vector3, a3: Vector3) => faceNormal(a0, a1, a2).normalize().dot(faceNormal(a0, a2, a3).normalize());
      if (fold(p, q, r, s) >= fold(q, r, s, p)) all.push([quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]);
      else all.push([quad[1], quad[2], quad[3]], [quad[1], quad[3], quad[0]]);
    }
  }

  // Small tips that come out of the sand apart from the arch are left out, so that the skin is one piece.
  const parent = points.map((_, n) => n);
  const root = (n: number): number => {
    while (parent[n] !== n) n = parent[n] = parent[parent[n]!]!;
    return n;
  };
  for (const [a, b, c] of all) {
    parent[root(a)] = root(b);
    parent[root(b)] = root(c);
  }
  const main = root(cell[top]!);
  const triangles = all.filter(([a]) => root(a) === main);
  refine(field, points, triangles, slope);
  relax(field, points, triangles, hackly);

  // The open rim under the sand goes straight down to one flat floor.
  const skirt = points.length;
  const half = new Set<number>();
  const key = (a: number, b: number) => a * 2 ** 24 + b;
  for (const [a, b, c] of triangles) for (const e of [key(a, b), key(b, c), key(c, a)]) half.add(e);
  const onward = new Map<number, number[]>();
  for (const [a, b, c] of triangles) {
    for (const [p, q] of [[a, b], [b, c], [c, a]] as const) if (!half.has(key(q, p))) onward.set(q, [...(onward.get(q) ?? []), p]);
  }
  const floor = points.reduce((least, p) => Math.min(least, p.y), Infinity) - 0.25;
  const close = (loop: readonly number[]) => {
    const heart = loop.reduce((sum, n) => sum.add(points[n]!), new Vector3()).divideScalar(loop.length).setY(floor - 0.12);
    // A little inward, so that two loops that share a point do not share an edge. Not quite level, so that two
    // points of the rim that stand over each other stay apart.
    const low = loop.map((n) => points.push(points[n]!.clone().lerp(heart, 0.05).setY(floor + 0.02 * (points[n]!.y - floor))) - 1);
    const middle = points.push(heart) - 1;
    loop.forEach((a, n) => {
      const m = (n + 1) % loop.length;
      triangles.push([a, loop[m]!, low[m]!], [a, low[m]!, low[n]!], [low[n]!, low[m]!, middle]);
    });
  };
  for (const start of onward.keys()) {
    const path = [start];
    while (path.length > 0) {
      const to = onward.get(path.at(-1)!)!.pop();
      if (to === undefined) break;
      // A path that comes back to a point closes a loop there.
      const back = path.indexOf(to);
      if (back >= 0) close(path.splice(back));
      if (back !== 0 || onward.get(start)!.length > 0) path.push(to);
    }
  }
  return { points, triangles, skirt };
}

/** Everything about the arch that the materials, the water and the walker need. */
interface Arch {
  readonly geometry: BufferGeometry;
  readonly frame: Frame;
  readonly base: number;
  readonly pattern: Float32Array<ArrayBuffer>;
  readonly piers: LandmarkZone[];
  readonly zones: LandmarkZone[];
}

function createArch(terrain: TerrainSampler, seed: number, patches: Patch[]): Arch {
  const next = random(seed);
  const frame = frameAt(ARCH.x, ARCH.z, THROUGH.z, -THROUGH.x);
  let base = -Infinity;
  for (let u = -3; u <= 3; u++) for (let w = -2; w <= 2; w++) base = Math.max(base, terrain.getHeight(...spot(frame, u, w)));

  const piers = [-1, 1].map((side): LandmarkZone => {
    const [x, z] = spot(frame, side * PIER.at, 0);
    return { x, z, radius: PIER.radius };
  });
  const zones: LandmarkZone[] = [];
  /** Blocks the walker at a piece of rock, if no larger circle does so already. */
  const block = (x: number, z: number, radius: number) => {
    if (![...piers, ...zones].some((o) => Math.hypot(o.x - x, o.z - z) + radius <= o.radius)) zones.push({ x, z, radius });
  };

  const pattern = crackPattern(seed + 3);
  const field = new ArchField(terrain, frame, base, pattern, next);
  const writer = new Writer();
  const above = writeShell(writer, terrain, field, frame, base, block);
  writeRubble(writer, terrain, next, field, frame, block);

  const geometry = writer.build('sw-arch');
  // For the shader: 1 on the shell and 0 on loose rock, and the metres above the sand.
  const position = geometry.getAttribute('position');
  const rock = Array.from({ length: position.count }, (_, i) =>
    i < above.length ? [1, above[i]!] : [0, position.getY(i) - terrain.getHeight(position.getX(i), position.getZ(i))],
  ).flat();
  geometry.setAttribute('rock', new Float32BufferAttribute(rock, 2));

  for (const { x, z, radius } of piers) patches.push({ x, z, along: radius * 0.95, across: radius * 0.95, angle: 0, dark: 0.7 });
  // Damp shade at the foot of the headland, in pieces that are small enough to lie on the slope.
  for (const [u, w] of [[-9, 3.6], [-12.4, 3.6], [-15.6, 3.3], [-9, -3.6], [-12.4, -3.6], [-15.6, -3], [7.6, 1.8]] as const) {
    const [x, z] = spot(frame, u, w);
    patches.push({ x, z, along: 1.9, across: 1.5, angle: u, dark: 0.55 });
  }
  return { geometry, frame, base, pattern, piers, zones };
}

/** Faces that meet at less than this angle share a soft normal. Steeper edges stay sharp. */
const CREASE = Math.cos((56 * Math.PI) / 180);

/** Writes the shell and gives the metres above the sand of each point that it wrote. */
function writeShell(writer: Writer, terrain: TerrainSampler, field: ArchField, frame: Frame, base: number, block: (x: number, z: number, radius: number) => void): number[] {
  const { points, triangles, skirt } = skin(field);
  const world = points.map((p) => {
    const [x, z] = spot(frame, p.x, p.z);
    // The same numbers that the graphics card gets, so that no face turns over when they are rounded.
    return new Vector3(Math.fround(x), Math.fround(base + p.y), Math.fround(z));
  });
  // Turning the frame to the world mirrors it.
  const faces = triangles.map(([a, b, c]) => [a, c, b] as const);
  const normals = faces.map(([a, b, c]) => faceNormal(world[a]!, world[b]!, world[c]!));
  const units = normals.map((n) => n.clone().normalize());
  const around: number[][] = points.map(() => []);
  faces.forEach((f, i) => f.forEach((v) => around[v]!.push(i)));

  /** The corner of a face at a point. A wide corner has more to say about the normal there than a narrow one. */
  const angleAt = (f: readonly [number, number, number], v: number): number => {
    const [a, b] = f.filter((o) => o !== v).map((o) => world[o]!.clone().sub(world[v]!)) as [Vector3, Vector3];
    return a.angleTo(b);
  };

  // Light from the open sky at each point.
  const open = points.map((p, v) => {
    if (v >= skirt || around[v]!.length === 0) return 0;
    const n = around[v]!.reduce((sum, i) => sum.add(normals[i]!), new Vector3()).normalize();
    // Back from the world to the frame.
    const [nu, nw] = [n.x * frame.dx + n.z * frame.dz, n.x * frame.dz - n.z * frame.dx];
    const reach = 0.45;
    return clamp01(-field.at(p.x + nu * reach, p.z + nw * reach, p.y + n.y * reach) / (reach * 0.85));
  });

  const height = points.map((p) => p.y - field.ground(p.x, p.z));
  const written: number[] = [];
  const known: { side: number; normal: Vector3; at: number }[][] = points.map(() => []);
  const span = new Vector3(frame.dx, 0, frame.dz);
  const through = new Vector3(frame.dz, 0, -frame.dx);
  faces.forEach((f, i) => {
    const unit = units[i]!;
    // The texture lies on the box side that this face looks at.
    const [a, b, c] = [Math.abs(unit.dot(span)), Math.abs(unit.y), Math.abs(unit.dot(through))];
    const side = b > a && b > c ? 1 : a > c ? 0 : 2;
    const corners = f.map((v) => {
      const normal = new Vector3();
      for (const o of around[v]!) if (units[o]!.dot(unit) > CREASE) normal.addScaledVector(normals[o]!, angleAt(faces[o]!, v));
      normal.normalize();
      if (!(normal.dot(unit) > 0.05)) normal.copy(unit);
      const same = known[v]!.find((o) => o.side === side && o.normal.dot(normal) > 0.99999);
      if (same) return same.at;
      const p = points[v]!;
      const uv = side === 0 ? [p.z, p.y] : side === 1 ? [p.x, p.z] : [p.x, p.y];
      const at = writer.point(world[v]!, normal, uv[0]! / TEXTURE_METRES, uv[1]! / TEXTURE_METRES, (place, n, target) => shellShade(p, place, n, open[v]!, field, target));
      known[v]!.push({ side, normal, at });
      written.push(height[v]!);
      return at;
    });
    writer.face(corners[0]!, corners[1]!, corners[2]!);
  });

  // What the body of the walker can touch, from the shin to over the head, in circles about as wide as a step.
  const touched = new Map<string, Vector3[]>();
  world.forEach((p, v) => {
    if (v >= skirt || around[v]!.length === 0) return;
    if (Math.abs(height[v]! - 1.4) > 2.4) return;
    const above = p.y - terrain.getHeight(p.x, p.z);
    if (above < 0.35 || above > 2.5) return;
    const key = `${Math.round(points[v]!.x / 0.8)},${Math.round(points[v]!.z / 0.8)}`;
    touched.set(key, [...(touched.get(key) ?? []), p]);
  });
  for (const list of touched.values()) {
    const middle = list.reduce((sum, p) => sum.add(p), new Vector3()).divideScalar(list.length);
    block(middle.x, middle.z, Math.max(...list.map((p) => Math.hypot(p.x - middle.x, p.z - middle.z))) + BODY_RADIUS);
  }
  return written;
}

/** Fresh dry basalt, and the warm brown-grey dust on old hackly rock. */
const ROCK_DRY = [new Color('#1F2227'), new Color('#343840')] as const;
const ROCK_OLD = new Color('#35332F');

function shellShade(p: Vector3, world: Vector3, n: Vector3, open: number, field: ArchField, target: Color): void {
  const mottle = 0.5 + 0.42 * noise2(world.x * 1.6 + world.y * 1.1, world.z * 1.6 - world.y * 0.8) + 0.25 * noise2(world.x * 0.35 + 8, world.y * 0.5 + world.z * 0.3);
  target.lerpColors(ROCK_DRY[0], ROCK_DRY[1], clamp01(mottle));
  const contact = contactAt(p.x, p.z);
  target.lerp(ROCK_OLD, 0.6 * smoothstep(-0.1, 0.5, p.y - contact) * smoothstep(-0.35, 0.45, noise2(world.x * 0.5 + 60, world.z * 0.5 + world.y * 0.6)));
  // Baked shade: hollows, the roof of the vault, and the thin dark line where the two flows meet.
  const lit = lerp(0.24, 1, open) * lerp(1, 0.42, smoothstep(-0.2, -0.8, n.y)) * lerp(0.4, 1, smoothstep(-0.1, 0.9, p.y - field.ground(p.x, p.z)));
  target.multiplyScalar(lit * lerp(0.7, 1, smoothstep(0, 0.22, Math.abs(p.y - contact))));
  const lies = smoothstep(0.62, 0.9, n.y) * smoothstep(0.35, 0.8, open) * smoothstep(1.4, 2.6, p.y);
  target.lerp(SNOW, 0.7 * lies * frostAt(world, -0.05));
}

interface Boulder {
  readonly u: number;
  readonly w: number;
  readonly size: number;
}

/** Rock that fell: angular blocks, broken pieces of columns and grit, banked against both feet and into the tarn. */
function writeRubble(writer: Writer, terrain: TerrainSampler, next: Random, field: ArchField, frame: Frame, block: (x: number, z: number, radius: number) => void): void {
  const big: Boulder[] = [];
  const depthAt = (u: number, w: number) => field.whole(u, w, field.ground(u, w) + 0.7);
  const free = (u: number, w: number, size: number) => Math.abs(u) - size * 1.35 - BODY_RADIUS > (Math.abs(w) < 4 ? 2.32 : 1.75) && !(w > 4.2 && Math.abs(Math.abs(u) - PIER.at) < 1.7) && depthAt(u, w) < 0.25 && !big.some((o) => Math.hypot(o.u - u, o.w - w) < (o.size + size) * 0.72);

  /** Moves a shape down until its lowest corner is well under the lowest ground below it. */
  const seated = (rings: Vector3[][], deep: number): Vector3[][] => {
    const all = rings.flat();
    const drop = Math.min(...all.map((p) => terrain.getHeight(p.x, p.z))) - deep - Math.min(...all.map((p) => p.y));
    for (const p of all) p.y += drop;
    return rings;
  };
  const fence = (rings: readonly (readonly Vector3[])[], x: number, z: number) => {
    const all = rings.flat();
    if (Math.max(...all.map((p) => p.y - terrain.getHeight(p.x, p.z))) > 0.4) block(x, z, Math.max(...all.map((p) => Math.hypot(p.x - x, p.z - z))) + BODY_RADIUS);
  };
  const boulder = (u: number, w: number, size: number): boolean => {
    if (!free(u, w, size)) return false;
    big.push({ u, w, size });
    const [x, z] = spot(frame, u, w);
    const high = size * between(next, 0.55, 0.95);
    const rings = seated(
      lumpRings(next, {
        x, z, y: 0, size: [size, high * 0.5 + 0.2, size * between(next, 0.62, 0.95)], turn: next() * TAU, sides: next() < 0.5 ? 5 : 7,
        rings: [[-1, 0.84], [-0.1, 1], [0.6, between(next, 0.75, 0.98)], [1, between(next, 0.35, 0.7)]], rough: 0.8, lean: between(next, 0, 0.5),
      }),
      0.34,
    );
    writer.loft(rings, { shade: stoneShade(between(next, 0.4, 1), terrain.getHeight(x, z), 0.25) });
    fence(rings, x, z);
    return true;
  };
  /** A piece of a hexagonal column that lies or leans, with a broken end. */
  const drum = (u: number, w: number, radius: number, length: number): boolean => {
    if (!free(u, w, Math.max(radius, length * 0.55))) return false;
    big.push({ u, w, size: Math.max(radius, length * 0.45) });
    const [x, z] = spot(frame, u, w);
    const way = next() * TAU;
    const rise = between(next, 0.27, 1.2);
    const along = new Vector3(Math.cos(way) * Math.cos(rise), Math.sin(rise), Math.sin(way) * Math.cos(rise));
    const across = new Vector3().crossVectors(along, UP).normalize();
    const up = new Vector3().crossVectors(across, along);
    const roll = next() * TAU;
    const spokes = Array.from({ length: 6 }, (_, k) => ({ a: roll + ((k + (next() - 0.5) * 0.3) / 6) * TAU, r: radius * between(next, 0.88, 1.06), torn: (next() - 0.5) * 0.5 * radius }));
    const ring = (at: number, share: number, torn: number) =>
      spokes.map(({ a, r, torn: t }) => new Vector3(x, 0, z).addScaledVector(along, at + t * torn).addScaledVector(across, Math.cos(a) * r * share).addScaledVector(up, Math.sin(a) * r * share));
    const half = length / 2;
    const rings = seated([ring(-half, 0.86, 0.4), ring(-half + 0.06, 1, 0.4), ring(half - 0.06, 1, 1), ring(half, 0.84, 1)], 0.42);
    writer.loft(rings, { shade: stoneShade(between(next, 0.5, 1), terrain.getHeight(x, z), 0.15) });
    fence(rings, x, z);
    return true;
  };
  const grit = (u: number, w: number, size: number): boolean => {
    if (!free(u, w, size)) return false;
    const [x, z] = spot(frame, u, w);
    const deep = 0.42;
    const rings = seated(
      lumpRings(next, { x, z, y: 0, size: [size * 1.2, (size + deep) / 2, size * 0.85], turn: next() * TAU, sides: 5, rings: [[-1, 0.8], [0.3, 1], [1, 0.6]], rough: 0.5 }),
      deep,
    );
    writer.loft(rings, { shade: stoneShade(between(next, 0.4, 1), terrain.getHeight(x, z) - 0.1, size > 0.18 ? 0.12 : 0) });
    return true;
  };
  /** Puts down `count` pieces. Places that are taken are tried again elsewhere, but not for ever. */
  const scatter = (count: number, piece: () => boolean) => {
    for (let tries = count * 5; tries > 0 && count > 0; tries--) if (piece()) count -= 1;
  };

  // Large pieces first. Small ones fill the room between them. The toe breaks down into the shallows of the tarn.
  /** The place at the foot of the wall that a line from the heart of the rock meets. `turn` 0 is east, a quarter turn the tarn. */
  const wedged = (u: number, turn: number): [number, number] => {
    let out = 7;
    while (out > 0 && depthAt(u + Math.cos(turn) * out, Math.sin(turn) * out) < -0.12) out -= 0.1;
    return [u + Math.cos(turn) * out, Math.sin(turn) * out];
  };
  const toe = (): [number, number] => {
    const t = next();
    return [between(next, 3.4, 9) - 0.6 * t, -2.4 + 7.4 * t + (next() - 0.5) * 1.4];
  };
  /** Before the western pier and the foot of the headland, down to the shore. */
  const foot = (): [number, number] => {
    const t = next();
    return [-3.6 - 9 * t + (next() - 0.5), 3 + 2.6 * next()];
  };
  /** On both flanks of the headland. */
  const scree = (): [number, number] => {
    const at = next() * 2.6;
    const i = Math.floor(at);
    const [a, b] = [HEADLAND[i]!, HEADLAND[i + 1]!];
    const [du, dw] = [b[0] - a[0], b[1] - a[1]];
    const out = (lerp(a[3], b[3], at - i) * (1 + 0.55 * next() ** 1.5)) / Math.hypot(du, dw);
    const flank = next() < 0.62 ? 1 : -1;
    return [lerp(a[0], b[0], at - i) - flank * dw * out, lerp(a[1], b[1], at - i) + flank * du * out];
  };
  // Two blocks side by side before each pier. A walker who goes straight at the pier stops between them.
  for (const [u, w, size] of [[4.55, 3.95, 0.95], [6.05, 3.9, 0.9], [7.8, 3.9, 0.8], [8.4, 0.4, 0.85], [-4.55, 3.9, 0.9], [-6.05, 3.95, 0.95], [-8, 4.2, 0.85], [-4.3, -4.2, 0.75]] as const) boulder(u, w, size);
  // Drums of broken columns, wedged against the rock that they fell from.
  scatter(7, () => drum(...wedged(5.2, between(next, -2.6, 2.6)), between(next, 0.2, 0.4), between(next, 0.5, 1.1)));
  scatter(7, () => drum(...wedged(-5.2, (next() < 0.5 ? 1 : -1) * between(next, 0.9, 2)), between(next, 0.2, 0.4), between(next, 0.5, 1.1)));
  scatter(8, () => drum(...wedged(-between(next, 8, 16), (next() < 0.6 ? 1 : -1) * between(next, 1.2, 1.9)), between(next, 0.2, 0.4), between(next, 0.5, 1.1)));
  scatter(13, () => boulder(...toe(), between(next, 0.34, 0.74)));
  scatter(10, () => boulder(...foot(), between(next, 0.3, 0.7)));
  scatter(16, () => boulder(...scree(), between(next, 0.35, 0.95)));
  scatter(24, () => grit(...toe(), between(next, 0.12, 0.26)));
  scatter(20, () => grit(...foot(), between(next, 0.09, 0.25)));
  scatter(12, () => grit(...scree(), between(next, 0.12, 0.28)));
}

// ---------------------------------------------------------------------------------------------
// The tarn
// ---------------------------------------------------------------------------------------------

interface Pool {
  /** Height of the water, or null where the ground has no hollow. Then a film of water lies on the sand. */
  readonly level: number | null;
  /** Metres from the middle to the edge of the mesh. */
  reach(angle: number): number;
  /** Metres from the middle to the shore. */
  shore(angle: number): number;
  /** Metres of soaked, glossy sand from the shore outward. */
  margin(angle: number): number;
}

const FILM = 0.03;
/** Least and most metres of wet margin. The most is where the rills run out of the hollow. */
const MARGIN = [1.5, 5.6] as const;
/** Metres of one step along the margin. */
const MARGIN_STEP = 0.1;

function findPool(terrain: TerrainSampler): Pool {
  const { x, z } = SW_TARN_CENTER;
  const at = (angle: number, r: number) => terrain.getHeight(x + Math.cos(angle) * r, z + Math.sin(angle) * r);
  const angles = Array.from({ length: 96 }, (_, i) => (i / 96) * TAU);
  const marginFrom = (shore: (angle: number) => number) => (angle: number) => {
    const from = shore(angle);
    let wide = 0;
    while (wide < MARGIN[1] && terrain.getSurfaceType(x + Math.cos(angle) * (from + wide), z + Math.sin(angle) * (from + wide)) === 'wet-sand') wide += MARGIN_STEP;
    return Math.max(MARGIN[0], wide);
  };
  let floor = Infinity;
  for (const a of angles) for (const share of [0, 0.2, 0.4]) floor = Math.min(floor, at(a, tarnReach(a) * share));
  // The best closed rim. Water that stays under its lowest point cannot run out.
  let [spill, wider] = [-Infinity, 0];
  for (const extra of [0, 0.8, 1.6, 2.4, 3.2, 4, 5]) {
    const lowest = Math.min(...angles.map((a) => at(a, tarnReach(a) + extra)));
    if (lowest > spill + 0.02) [spill, wider] = [lowest, extra];
  }
  if (spill - floor < 0.14) return { level: null, reach: tarnReach, shore: tarnReach, margin: marginFrom(tarnReach) };
  const level = Math.min(spill - 0.03, floor + 0.42);
  const reach = (angle: number) => tarnReach(angle) + wider;
  const shore = (angle: number) => {
    const far = reach(angle);
    for (let r = far * 0.3; r < far; r += 0.1) if (at(angle, r) > level) return r;
    return far;
  };
  return { level, reach, shore, margin: marginFrom(shore) };
}

function tarnGeometry(terrain: TerrainSampler, pool: Pool): BufferGeometry {
  const around = 80;
  const rings = 12;
  const position: number[] = [];
  const normal: number[] = [];
  const depth: number[] = [];
  const index: number[] = [];
  const put = (angle: number, share: number) => {
    const r = pool.reach(angle) * share;
    const x = SW_TARN_CENTER.x + Math.cos(angle) * r;
    const z = SW_TARN_CENTER.z + Math.sin(angle) * r;
    const ground = terrain.getHeight(x, z);
    position.push(x, pool.level ?? ground + FILM, z);
    normal.push(0, 1, 0);
    // The last ring is always dry, so that no edge of the mesh can show.
    const wet = pool.level === null ? 0.3 * (1 - share * share) : pool.level - ground;
    depth.push(share > 0.999 ? Math.min(0, wet) : wet);
  };
  put(0, 0);
  for (let j = 1; j <= rings; j++) for (let i = 0; i < around; i++) put((i / around) * TAU, (j / rings) ** 0.8);
  for (let i = 0; i < around; i++) {
    const k = (i + 1) % around;
    index.push(0, 1 + k, 1 + i);
    for (let j = 0; j < rings - 1; j++) {
      const a = 1 + j * around;
      const b = a + around;
      index.push(a + i, a + k, b + i, a + k, b + k, b + i);
    }
  }
  const geometry = new BufferGeometry();
  geometry.name = 'sw-tarn';
  geometry.setAttribute('position', new Float32BufferAttribute(position, 3));
  geometry.setAttribute('normal', new Float32BufferAttribute(normal, 3));
  geometry.setAttribute('depth', new Float32BufferAttribute(depth, 1));
  geometry.setIndex(index);
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return geometry;
}

const HORIZON_SCALE = 0.6;
/** The mirrored mountains end in the sky over this much of the sine of the height, under and over the skyline itself. */
export const TARN_SKYLINE = { under: 0.03, over: 0.036 } as const;
/** Half the width of the blur along the skyline, in texels of 0.7 degrees. */
const HORIZON_BLUR = 6;

/**
 * Sine of the height of the skyline in every direction, as seen from the tarn. It is smooth along the horizon: ripples turn
 * each cliff of a sharp skyline into a row of teeth, and moving water has no such teeth.
 */
function bakeHorizon(terrain: TerrainSampler, eye: number): DataTexture {
  const width = 512;
  const sharp = Array.from({ length: width }, (_, i) => {
    const angle = ((i + 0.5) / width - 0.5) * TAU;
    let steepest = 0;
    for (let r = 26; r < 680; r *= 1.055) {
      const y = terrain.getHeight(SW_TARN_CENTER.x + Math.cos(angle) * r, SW_TARN_CENTER.z + Math.sin(angle) * r) - eye;
      steepest = Math.max(steepest, y / Math.hypot(y, r));
    }
    return steepest;
  });
  const data = new Uint8Array(width * 4);
  for (let i = 0; i < width; i++) {
    let [sum, share] = [0, 0];
    for (let k = -HORIZON_BLUR; k <= HORIZON_BLUR; k++) {
      const weight = 1 + Math.cos((k / (HORIZON_BLUR + 1)) * Math.PI);
      sum += weight * sharp[(i + k + width) % width]!;
      share += weight;
    }
    data.fill(Math.round(clamp01(sum / share / HORIZON_SCALE) * 255), i * 4, i * 4 + 4);
  }
  return dataTexture(data, width, 1, 'sw-horizon', true);
}

const ARCH_BOX = { u: -21, wide: 32, high: 14 } as const;
const ARCH_PIXELS = [512, 224] as const;

/** The sculpted arch holds its open sky as 0 to 1 in place of a colour. This makes the brightness of basalt of it. */
const HERO_LIGHT = 0.035;

/** Flat picture of the arch and the headland as the tarn sees it: cover in red, brightness in green. The water mirrors it. */
function bakeArch(geometry: BufferGeometry, frame: Frame, base: number, light = 1): DataTexture {
  const [width, height] = ARCH_PIXELS;
  const data = new Uint8Array(width * height * 4);
  const near = new Float32Array(width * height).fill(-Infinity);
  const position = geometry.getAttribute('position');
  const normal = geometry.getAttribute('normal');
  const color = geometry.getAttribute('color');
  const index = geometry.getIndex()!;
  const corner = (v: number) => {
    const [x, z] = [position.getX(v) - frame.x, position.getZ(v) - frame.z];
    return {
      a: ((x * frame.dx + z * frame.dz - ARCH_BOX.u) / ARCH_BOX.wide) * width - 0.5,
      b: ((position.getY(v) - base) / ARCH_BOX.high) * height - 0.5,
      toward: -(x * THROUGH.x + z * THROUGH.z),
      light: light * color.getY(v),
    };
  };
  for (let i = 0; i < index.count; i += 3) {
    const v = index.getX(i);
    const facing = -(normal.getX(v) * THROUGH.x + normal.getZ(v) * THROUGH.z);
    if (facing <= 0 && normal.getY(v) <= 0.2) continue;
    const [p, q, r] = [v, index.getX(i + 1), index.getX(i + 2)].map(corner) as [ReturnType<typeof corner>, ReturnType<typeof corner>, ReturnType<typeof corner>];
    const area = (q.a - p.a) * (r.b - p.b) - (r.a - p.a) * (q.b - p.b);
    if (Math.abs(area) < 1e-6) continue;
    const [b0, b1] = [Math.max(0, Math.ceil(Math.min(p.b, q.b, r.b))), Math.min(height - 1, Math.floor(Math.max(p.b, q.b, r.b)))];
    const [a0, a1] = [Math.max(0, Math.ceil(Math.min(p.a, q.a, r.a))), Math.min(width - 1, Math.floor(Math.max(p.a, q.a, r.a)))];
    for (let b = b0; b <= b1; b++) {
      for (let a = a0; a <= a1; a++) {
        const s = ((a - p.a) * (r.b - p.b) - (r.a - p.a) * (b - p.b)) / area;
        const t = ((q.a - p.a) * (b - p.b) - (a - p.a) * (q.b - p.b)) / area;
        if (s < 0 || t < 0 || s + t > 1) continue;
        const toward = p.toward + s * (q.toward - p.toward) + t * (r.toward - p.toward);
        const at = b * width + a;
        if (toward <= near[at]!) continue;
        near[at] = toward;
        const light = (p.light + s * (q.light - p.light) + t * (r.light - p.light)) * (0.45 + 0.55 * Math.max(facing, normal.getY(v)));
        data.set([255, Math.round(clamp01(light * 2) * 255), 0, 255], at * 4);
      }
    }
  }
  return dataTexture(data, width, height, 'sw-arch-mirror');
}

function dataTexture(data: Uint8Array<ArrayBuffer>, width: number, height: number, name: string, repeat = false): DataTexture {
  const texture = new DataTexture(data, width, height);
  texture.name = name;
  texture.magFilter = LinearFilter;
  texture.minFilter = LinearFilter;
  texture.wrapS = repeat ? RepeatWrapping : ClampToEdgeWrapping;
  texture.needsUpdate = true;
  return texture;
}

const TARN_VERTEX = /* glsl */ `
attribute float depth;
varying vec3 vWorld;
varying float vDepth;
#include <fog_pars_vertex>
void main() {
  vWorld = position;
  vDepth = depth;
  vec4 mvPosition = viewMatrix * vec4( position, 1.0 );
  gl_Position = projectionMatrix * mvPosition;
  #include <fog_vertex>
}`;

/** Used when no live sky is given: a clear night with one soft aurora band in the north. */
const PLAIN_SKY_GLSL = /* glsl */ `
vec3 skyToward( vec3 dir, float blur ) {
  float up = max( dir.y, 0.0 );
  vec3 sky = mix( vec3( 0.0044, 0.0123, 0.0212 ), vec3( 0.0015, 0.0027, 0.0070 ), 1.0 - exp( -up * 5.2 ) );
  float band = ( up - 0.42 ) / ( 0.20 + blur );
  return sky + uAuroraLight * 0.30 * exp( -band * band ) * ( 0.55 - 0.45 * dir.z );
}`;

const tarnFragment = (liveSky: boolean, climate: boolean) => /* glsl */ `
varying vec3 vWorld;
varying float vDepth;
#include <common>
#include <fog_pars_fragment>
uniform float uClock;
uniform vec3 uAuroraLight;
uniform vec3 uDeep;
uniform sampler2D tArch;
uniform sampler2D tHorizon;
uniform vec4 uArchPlane; // middle x and z, then the direction of the span
uniform vec4 uArchBox; // first metre and width along the span, foot, height
${climate ? CLIMATE_ATMO_GLSL : ''}
${liveSky ? SKY_REFLECTION_GLSL : PLAIN_SKY_GLSL}

float starHash( vec2 p ) {
  vec3 q = fract( vec3( p.x, p.y, p.x ) * 0.1031 );
  q += dot( q, q.yzx + 33.33 );
  return fract( ( q.x + q.y ) * q.z );
}
float starsToward( vec3 dir ) {
  vec2 p = dir.xz / ( 1.0 + max( dir.y, 0.0 ) ) * 64.0;
  vec2 cell = floor( p );
  vec2 at = 0.5 + 0.5 * ( vec2( starHash( cell + 17.0 ), starHash( cell + 43.0 ) ) - 0.5 );
  // A star is never smaller than a pixel. It gets fainter instead, so that nothing flickers.
  vec2 span = fwidth( p );
  float size = clamp( max( span.x, span.y ), 0.07, 0.40 );
  float d = length( p - cell - at ) / size;
  float bright = starHash( cell );
  return step( 0.80, bright ) * ( 0.25 + 3.75 * ( bright - 0.80 ) ) * exp( -d * d * 2.0 ) * ( 0.0049 / ( size * size ) );
}
float gust( vec2 p ) {
  vec2 cell = floor( p );
  vec2 f = p - cell;
  f = f * f * ( 3.0 - 2.0 * f );
  return mix( mix( starHash( cell ), starHash( cell + vec2( 1.0, 0.0 ) ), f.x ), mix( starHash( cell + vec2( 0.0, 1.0 ) ), starHash( cell + 1.0 ), f.x ), f.y ) - 0.5;
}
/* Slope of one small wave. Waves that are smaller than a pixel fade out. */
vec2 wave( vec2 p, vec2 way, float number, float speed, float steep ) {
  float at = dot( p, way ) * number;
  return way * steep * cos( at + uClock * speed ) * ( 1.0 - smoothstep( 0.6, 2.4, fwidth( at ) ) );
}

void main() {
  if ( vDepth <= 0.0 ) discard;
  vec2 p = vWorld.xz;
  vec3 fromEye = normalize( vWorld - cameraPosition );

  // Slow breaths of wind over water that is almost glass.
  float breath = 0.5 + 0.5 * sin( p.x * 0.31 + p.y * 0.22 + uClock * 0.13 + 1.3 * sin( p.y * 0.17 - uClock * 0.07 ) );
  float wind = mix( 0.22, 1.0, breath * breath ) * smoothstep( 0.0, 0.16, vDepth );
  // Gusts bend the lines of the ripples, so that none is straight and no spacing repeats.
  vec2 bent = p + 1.3 * vec2( gust( p * 0.7 + 0.06 * uClock ), gust( p * 0.7 + 41.3 - 0.05 * uClock ) )
    + 0.34 * vec2( gust( p * 2.3 + 17.9 + 0.11 * uClock ), gust( p * 2.3 + 63.1 - 0.09 * uClock ) );
  vec2 slope = wave( bent, vec2( 0.80, 0.60 ), 5.3, 1.7, 0.0085 )
    + wave( bent, vec2( -0.31, 0.95 ), 7.9, 2.3, 0.0070 )
    + wave( bent, vec2( 0.47, 0.88 ), 13.1, 3.1, 0.0060 )
    + wave( bent, vec2( 0.93, -0.37 ), 21.7, 4.1, 0.0045 );
  slope *= 0.35 * wind;
  vec3 n = normalize( vec3( -slope.x, 1.0, -slope.y ) );
  vec3 ray = reflect( fromEye, n );
  ray.y = max( ray.y, 0.004 );
  ray = normalize( ray );

  // What the mirror shows, from far to near: sky and stars, the skyline, the arch.
  float skyline = texture2D( tHorizon, vec2( atan( ray.z, ray.x ) / 6.28318531 + 0.5, 0.5 ) ).r * ${HORIZON_SCALE.toFixed(2)};
  float open = smoothstep( skyline - ${TARN_SKYLINE.under.toFixed(3)}, skyline + ${TARN_SKYLINE.over.toFixed(3)}, ray.y );
  vec3 peaks = vec3( 0.0026, 0.0052, 0.0084 ) + uAuroraLight * vec3( 0.0010, 0.0022, 0.0024 );
  vec3 mirror = mix( peaks, skyToward( ray, 0.03 ) + vec3( 0.75, 0.86, 1.0 ) * 0.55 * starsToward( ray ), open );

  vec2 span = uArchPlane.zw;
  vec2 facing = vec2( -span.y, span.x );
  float across = dot( ray.xz, facing );
  float away = dot( uArchPlane.xy - p, facing );
  float reach = away * across > 0.0 ? away / across : 0.0;
  vec3 hit = vWorld + ray * reach;
  vec2 at = vec2( ( dot( hit.xz - uArchPlane.xy, span ) - uArchBox.x ) / uArchBox.y, ( hit.y - uArchBox.z ) / uArchBox.w );
  vec4 rock = texture2D( tArch, clamp( at, 0.0, 1.0 ) );
  float seen = rock.r * step( 0.001, reach ) * step( 0.0, at.x ) * step( at.x, 1.0 ) * step( at.y, 1.0 );
  // The thin water at the rim mirrors the low red fringe of the aurora. It printed as a neon pink line round the rocks there.
  float pink = max( min( mirror.r, mirror.b ) - mirror.g, 0.0 ) * mix( 0.80, 0.35, smoothstep( 0.05, 0.40, vDepth ) );
  mirror -= pink * vec3( 1.0, 0.25, 0.75 );
  mirror = mix( mirror, vec3( 0.0007, 0.0010, 0.0014 ) + rock.g * ( vec3( 0.046, 0.058, 0.074 ) + uAuroraLight * 0.03 ), seen );

  float facingEye = max( dot( n, -fromEye ), 0.0 );
  float fresnel = 0.02 + 0.98 * pow( 1.0 - facingEye, 5.0 );
  float path = vDepth / max( -refract( fromEye, n, 0.75 ).y, 0.25 ) + vDepth;
  vec3 clear = exp( -path * vec3( 3.4, 2.1, 1.8 ) );
  vec3 body = ( uDeep * 0.6 + uAuroraLight * vec3( 0.0012, 0.0024, 0.0030 ) ) * ( 1.0 - clear.g );
  vec3 color = mirror * fresnel + body * ( 1.0 - fresnel );
  float through = ( 1.0 - fresnel ) * dot( clear, vec3( 0.2, 0.45, 0.35 ) );

  // The edge laps a little and thins out over the wet sand.
  float lap = 0.012 * sin( p.x * 1.9 + p.y * 1.3 + uClock * 0.5 );
  float share = smoothstep( 0.0, 0.075, vDepth + lap * smoothstep( 0.0, 0.04, vDepth ) );
  gl_FragColor = vec4( color, 1.0 - through ) * share;
  // The colour already carries its cover, so the air must carry it too.
  ${climate
    ? 'if ( gl_FragColor.a > 0.0 ) gl_FragColor.rgb = gl_FragColor.a * icelandHeightFog( gl_FragColor.rgb / gl_FragColor.a, vWorld, cameraPosition, uAuroraLight );'
    : `#if defined( USE_FOG ) && defined( FOG_EXP2 )
    float haze = 1.0 - exp( -fogDensity * fogDensity * vFogDepth * vFogDepth );
    gl_FragColor.rgb = mix( gl_FragColor.rgb, fogColor * gl_FragColor.a, haze );
  #endif`}
}`;

// ---------------------------------------------------------------------------------------------
// Contact shade
// ---------------------------------------------------------------------------------------------

interface Patch {
  readonly x: number;
  readonly z: number;
  readonly along: number;
  readonly across: number;
  readonly angle: number;
  readonly dark: number;
}

const CONTACT_SHADE = new Color(0.0007, 0.0011, 0.0015);

/** Rings of the wet shore: metres from the waterline, share of the wet margin, cover. Both ends fade to nothing. */
const SHORE_SHADE = [
  [-3.6, 0, 0], [-2.7, 0, 0.3], [-1.8, 0, 0.72], [-0.9, 0, 0.9], [0, 0, 0.94], [0, 0.35, 0.94], [0, 0.7, 0.94],
  [0, 0.95, 0.92], [0, 1.1, 0.82], [0, 1.22, 0.55], [0, 1.36, 0.22], [0, 1.52, 0],
] as const;

/** Share of that cover where rocks throw real shadows. The shore is then wet, glossy black sand and no ink. */
const SOFT_SHADE = 0.5 / 0.94;

/** Share of the wet margin where its shade ends for the patches that lie on it. */
const SHORE_END = 1.7;

/** Rings of a patch: size and cover. */
const PATCH_RINGS = [[0.04, 1], [0.92, 0.85], [1.2, 0.36], [1.65, 0]] as const;
const patchWave = (a: number, x: number, z: number) => 1 + 0.16 * noise2(Math.cos(a) * 1.6 + x, Math.sin(a) * 1.6 + z);

/** Cover of a patch at a place, 0 to 1. */
function patchCover({ x, z, along, across, angle, dark }: Patch, px: number, pz: number): number {
  const [cos, sin, dx, dz] = [Math.cos(angle), Math.sin(angle), px - x, pz - z];
  const [u, w] = [(dx * cos + dz * sin) / along, (dz * cos - dx * sin) / across];
  const size = Math.hypot(u, w) / patchWave(Math.atan2(w, u), x, z);
  const i = PATCH_RINGS.findIndex(([at]) => at > size);
  if (i <= 0) return i < 0 ? 0 : dark;
  const [[a, from], [b, to]] = [PATCH_RINGS[i - 1]!, PATCH_RINGS[i]!];
  return dark * lerp(from, to, (size - a) / (b - a));
}

/**
 * Shaded, damp sand at the foot of everything, and the wet shore of the tarn. With `soft`, the cover is thin, and where
 * sheets lie on each other they do not add up.
 */
function contactGeometry(terrain: TerrainSampler, patches: readonly Patch[], pool: Pool, soft = false): BufferGeometry {
  const position: number[] = [];
  const normal: number[] = [];
  const color: number[] = [];
  const index: number[] = [];
  const put = (x: number, z: number, alpha: number, { r, g, b }: Color = CONTACT_SHADE) => {
    position.push(x, terrain.getHeight(x, z) + 0.014, z);
    normal.push(0, 1, 0);
    color.push(r, g, b, alpha);
  };
  const bridge = (first: number, rings: number, around: number) => {
    for (let r = 0; r < rings - 1; r++) {
      for (let i = 0; i < around; i++) {
        const [a, b] = [first + r * around + i, first + r * around + ((i + 1) % around)];
        index.push(a, b, a + around, b, b + around, a + around);
      }
    }
  };
  const shoreCover = (x: number, z: number) => {
    const angle = Math.atan2(z - SW_TARN_CENTER.z, x - SW_TARN_CENTER.x);
    const away = Math.hypot(x - SW_TARN_CENTER.x, z - SW_TARN_CENTER.z);
    // Past the widest wet margin around the farthest shore the cover is zero. Most patches lie there, and the search for the shore is slow.
    if (away - pool.reach(angle) > SHORE_END * (MARGIN[1] + 2 * MARGIN_STEP)) return 0;
    const out = away - pool.shore(angle);
    return SOFT_SHADE * 0.94 * smoothstep(-3.6, -1, out) * smoothstep(SHORE_END, 1, out / pool.margin(angle));
  };
  /** The cover that a patch may add at a place, so that all sheets together stay under the shade of the shore. */
  const thin = (x: number, z: number, cover: number, before: readonly Patch[]) => {
    if (!soft) return cover;
    let through = 1 - shoreCover(x, z);
    for (const patch of before) through *= 1 - SOFT_SHADE * patchCover(patch, x, z);
    return Math.min(cover * SOFT_SHADE, Math.max(0, 1 - (1 - SOFT_SHADE * 0.94) / through));
  };
  patches.forEach(({ x, z, along, across, angle, dark }, i) => {
    const before = soft ? patches.slice(0, i).filter((o) => Math.hypot(o.x - x, o.z - z) < 2 * (Math.max(o.along, o.across) + Math.max(along, across))) : [];
    const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
    const around = 12;
    const first = position.length / 3;
    for (const [size, cover] of PATCH_RINGS) {
      for (let k = 0; k < around; k++) {
        const a = (k / around) * TAU;
        const wave = size * patchWave(a, x, z);
        const [u, w] = [Math.cos(a) * along * wave, Math.sin(a) * across * wave];
        const [px, pz] = [x + u * cos - w * sin, z + u * sin + w * cos];
        put(px, pz, thin(px, pz, dark * cover, before));
      }
    }
    bridge(first, PATCH_RINGS.length, around);
  });
  // The ground shader makes the whole margin glossy, and the low moon turned that gloss into a pale band.
  // Dark wet sand covers it from under the water to where the ground is dry.
  const around = 96;
  const angles = Array.from({ length: around }, (_, i) => (i / around) * TAU);
  const shores = angles.map(pool.shore);
  const margins = angles.map(pool.margin);
  const first = position.length / 3;
  for (const [metres, part, alpha] of SHORE_SHADE) {
    angles.forEach((a, i) => {
      // The mean of the neighbours, so that no step of the outline shows.
      let wide = 0;
      for (let k = -2; k <= 2; k++) wide += margins[(i + k + around) % around]! / 5;
      const ragged = 1 + 0.12 * part * noise2(Math.cos(a) * 5 + 3, Math.sin(a) * 5 + 6);
      const reach = shores[i]! + metres + wide * part * ragged;
      put(SW_TARN_CENTER.x + Math.cos(a) * reach, SW_TARN_CENTER.z + Math.sin(a) * reach, soft ? alpha * SOFT_SHADE : alpha, WET_SAND);
    });
  }
  bridge(first, SHORE_SHADE.length, around);

  const geometry = new BufferGeometry();
  geometry.name = 'sw-contact';
  geometry.setAttribute('position', new Float32BufferAttribute(position, 3));
  geometry.setAttribute('normal', new Float32BufferAttribute(normal, 3));
  geometry.setAttribute('color', new Float32BufferAttribute(color, 4));
  geometry.setIndex(index);
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return geometry;
}

// ---------------------------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------------------------

/** The same place in the sky as the cool south-western light of the scene. It lies behind the arch for a walker on the beach. */
const MOON = new Vector3(-0.71, 0.47, 0.52).normalize();

/** Roughness of basalt under a film of water. The rock is porous, so the film is never a mirror. */
const WET_ROUGH = [0.32, 0.44] as const;

/**
 * Slopes smaller than a pixel make the rock rougher (Kaplanyan and Hill), so that no single pixel flashes. The sum is
 * in the square of alpha, which is the fourth power of the roughness.
 */
const SPECULAR_AA = /* glsl */ `
{
  vec3 swDx = dFdx( normal );
  vec3 swDy = dFdy( normal );
  float kernel = min( 0.5 * ( dot( swDx, swDx ) + dot( swDy, swDy ) ), 0.22 );
  roughnessFactor = max( roughnessFactor, 0.30 );
  roughnessFactor = sqrt( sqrt( clamp( pow4( roughnessFactor ) + kernel, 0.0, 1.0 ) ) );
}`;

/**
 * Water reflects 0.02 of the light that falls straight on it, the rock 0.04. The two lamps stand for the wide night sky,
 * so a soft shoulder holds the point that a lamp would burn into wet rock.
 */
const WET_SPECULAR = /* glsl */ `
reflectedLight.directSpecular *= mix( 1.0, 0.48, wetMask );
reflectedLight.directSpecular = reflectedLight.directSpecular / ( 1.0 + 1.8 * reflectedLight.directSpecular );`;

/** Water that climbs the rock: its height, and how far from the tarn it goes, in metres across the tarn. */
interface Soak {
  readonly level: number;
  readonly reach: number;
}

/**
 * Thin light around the edges, so that shapes stand off the night with no aurora at all. With `soak`, rock at the tarn is wet.
 */
function moonlit<T extends MeshStandardMaterial>(material: T, aurora: IUniform<Color>, rim: number, soak?: Soak): T {
  material.customProgramCacheKey = () => (soak ? 'sw-moonlit-wet' : 'sw-moonlit');
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, {
      uAuroraLight: aurora,
      uMoonDir: { value: MOON },
      uRim: { value: new Color('#8fabd0').multiplyScalar(rim) },
    });
    shader.fragmentShader = shader.fragmentShader
      .replace('void main() {', `uniform vec3 uAuroraLight;\nuniform vec3 uMoonDir;\nuniform vec3 uRim;\nvoid main() {`)
      .replace(
        '#include <emissivemap_fragment>',
        /* glsl */ `#include <emissivemap_fragment>
        float rimEdge = pow( 1.0 - saturate( dot( normal, normalize( vViewPosition ) ) ), 3.0 );
        vec3 rimLight = uAuroraLight * 0.12;
        rimLight += uRim * smoothstep( -0.25, 0.80, dot( normal, normalize( ( viewMatrix * vec4( uMoonDir, 0.0 ) ).xyz ) ) );
        totalEmissiveRadiance += ( diffuseColor.rgb + 0.006 ) * rimLight * rimEdge;`,
      );
    if (!soak) return;
    Object.assign(shader.uniforms, {
      uSoak: { value: new Vector4(SW_TARN_CENTER.x, SW_TARN_CENTER.z, soak.reach, soak.level) },
      uWetRock: { value: WET_BASALT },
    });
    // All shapes are written in world space, so the position is the place in the world.
    shader.vertexShader = shader.vertexShader
      .replace('void main() {', 'varying vec3 vRock;\nvoid main() {')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvRock = position;');
    shader.fragmentShader = shader.fragmentShader
      .replace('void main() {', 'uniform vec4 uSoak;\nuniform vec3 uWetRock;\nvarying vec3 vRock;\nvoid main() {')
      .replace(
        '#include <roughnessmap_fragment>',
        /* glsl */ `float wetMask = 0.0; // share of the rock that carries a film of water
        #include <roughnessmap_fragment>
        // The water climbs 0.6 to 1 m, higher in some joints than in others.
        float wick = 0.80 + 0.11 * sin( vRock.x * 3.1 + 1.7 * sin( vRock.z * 2.3 ) ) + 0.09 * sin( vRock.z * 7.3 - vRock.x * 5.1 );
        float soaked = 1.0 - smoothstep( wick - 0.32, wick, vRock.y - uSoak.w );
        soaked *= 1.0 - smoothstep( uSoak.z, uSoak.z + 2.5, length( ( vRock.xz - uSoak.xy ) * vec2( ${(TARN.across / TARN.along).toFixed(4)}, 1.0 ) ) );
        diffuseColor.rgb = mix( diffuseColor.rgb, uWetRock, 0.88 * soaked );
        roughnessFactor = mix( roughnessFactor, mix( ${WET_ROUGH[0].toFixed(2)}, ${WET_ROUGH[1].toFixed(2)}, clamp( roughnessFactor, 0.0, 1.0 ) ), soaked );
        wetMask = max( wetMask, soaked );`,
      )
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>${SPECULAR_AA}`)
      .replace('#include <lights_fragment_end>', `#include <lights_fragment_end>${WET_SPECULAR}`);
  };
  return material;
}

/** The cooling joints in the same places as in the mesh, for the graphics card. Heights count from the foot of the arch. */
const FRACTURE_HEAD = /* glsl */ `
uniform highp sampler2D tCracks;
uniform vec4 uArchPlace; // middle x and z, then the direction of the span
uniform float uArchFoot;
varying vec2 vShell; // 1 on the arch and 0 on loose rock, metres above the sand
varying vec3 vRockUp; // normal of the face in the world
float swHash( vec3 p ) {
  p = fract( p * 0.1031 );
  p += dot( p, p.zyx + 31.32 );
  return fract( ( p.x + p.y ) * p.z );
}
float swNoise( vec3 p ) {
  vec3 cell = floor( p );
  vec3 f = p - cell;
  f = f * f * ( 3.0 - 2.0 * f );
  vec2 o = vec2( 0.0, 1.0 );
  vec4 low = vec4( swHash( cell ), swHash( cell + o.yxx ), swHash( cell + o.xyx ), swHash( cell + o.yyx ) );
  vec4 high = vec4( swHash( cell + o.xxy ), swHash( cell + o.yxy ), swHash( cell + o.xyy ), swHash( cell + o.yyy ) );
  vec4 mid = mix( low, high, f.z );
  vec2 side = mix( mid.xz, mid.yw, f.x );
  return mix( side.x, side.y, f.y );
}
float swFbm( vec3 p ) {
  return 0.58 * swNoise( p ) + 0.28 * swNoise( p * 2.03 + 7.1 ) + 0.14 * swNoise( p * 4.1 + 3.7 );
}
float swContact( vec2 p ) {
  return 3.2 + 1.1 * ( 0.5 * sin( p.x * 0.83 + 1.3 * sin( p.y * 0.61 + 0.4 ) ) + 0.3 * sin( p.x * 1.9 - p.y * 1.4 + 2.1 ) + 0.2 * sin( p.y * 2.7 + p.x * 0.7 ) );
}
struct SwJoint {
  float edge; // metres to the nearest joint
  vec2 away; // direction from that joint to the middle of the column
  vec2 off; // place on the column, from its middle
  vec4 own; // the numbers of the column
};
SwJoint swJoint( vec2 p, float pitch ) {
  int j0 = int( floor( p.y / ( pitch * 0.866 ) + 0.5 ) );
  vec2 first = vec2( 0.0 );
  vec2 second = vec2( 0.0 );
  float d1 = 1e5;
  float d2 = 1e5;
  vec4 own = vec4( 0.5 );
  for ( int b = - 1; b <= 1; b ++ ) {
    int j = j0 + b;
    float odd = 0.5 * float( j & 1 );
    int i0 = int( floor( p.x / pitch - odd + 0.5 ) );
    for ( int a = - 1; a <= 1; a ++ ) {
      int i = i0 + a;
      vec4 site = texelFetch( tCracks, ivec2( i & ${CRACK_TILE - 1}, j & ${CRACK_TILE - 1} ), 0 );
      vec2 at = vec2( float( i ) + odd + site.x, ( float( j ) + site.y ) * 0.866 ) * pitch;
      vec2 to = p - at;
      float d = dot( to, to );
      if ( d < d1 ) { d2 = d1; second = first; d1 = d; first = at; own = site; }
      else if ( d < d2 ) { d2 = d; second = at; }
    }
  }
  vec2 between = first - second;
  float apart = max( length( between ), 0.001 );
  return SwJoint( ( d2 - d1 ) / ( 2.0 * apart ), between / apart, p - first, own );
}
`;

const FRACTURE_SURFACE = /* glsl */ `
vec3 swUp = normalize( vRockUp );
vec3 swTilt = vec3( 0.0 ); // slope of the fine relief, in the world
{
  vec2 off = vRock.xz - uArchPlace.xy;
  vec3 along = vec3( uArchPlace.z, 0.0, uArchPlace.w );
  vec3 toTarn = vec3( uArchPlace.w, 0.0, - uArchPlace.z );
  float u = dot( off, along.xz );
  float w = dot( off, toTarn.xz );
  float y = vRock.y - uArchFoot;
  float px = max( length( dFdx( vRock ) ), length( dFdy( vRock ) ) ); // metres in one pixel
  float bare = 1.0 - smoothstep( 0.05, 0.16, vColor.g ); // no joints in the snow
  float shell = step( 0.5, vShell.x );
  float level = smoothstep( 0.45, 0.80, abs( swUp.y ) );
  float broad = swFbm( vRock * 0.7 );
  float micro = swNoise( vRock * 23.0 );
  float fine = 1.0 - smoothstep( 0.012, 0.05, px );

  // Thick columns below, thin fanned ones above.
  float contact = swContact( vec2( u, w ) );
  bool upper = y > contact;
  float up = y - ${FAN.from.toFixed(1)};
  float s = u / ( 1.0 + up / ${FAN.deep.toFixed(1)} );
  if ( abs( s ) > ${(FAN.most * FAN.deep).toFixed(2)} ) s = u - sign( u ) * ${FAN.most.toFixed(1)} * up;
  vec2 place = upper
    ? vec2( s, w - 0.08 * up + 0.13 * sin( y * 0.8 + u * 0.3 ) )
    : vec2( u - 0.07 * y + 0.12 * sin( y * 0.55 + w * 0.4 ), w + 0.05 * y + 0.1 * sin( y * 0.45 + u * 0.35 ) );
  float pitch = upper ? ${CRACK_PITCH[1].toFixed(2)} : ${CRACK_PITCH[0].toFixed(2)};
  float wander = 0.05 * ( swNoise( vRock * 3.1 ) - 0.5 ) + 0.02 * ( swNoise( vRock * 11.0 ) - 0.5 );
  SwJoint joint = swJoint( place + wander, pitch );
  float size = upper ? mix( ${CRACK_DRUM[1][0].toFixed(2)}, ${CRACK_DRUM[1][1].toFixed(2)}, joint.own.w ) : mix( ${CRACK_DRUM[0][0].toFixed(2)}, ${CRACK_DRUM[0][1].toFixed(2)}, joint.own.w );
  // Cup and ball: the breaks across a column are shallow bowls.
  float bowl = 1.0 - min( dot( joint.off, joint.off ) / ( 0.3 * pitch * pitch ), 1.0 );
  float drum = ( y - 0.07 * bowl ) / size + joint.own.z * 7.0;
  float across = ( 0.5 - abs( fract( drum ) - 0.5 ) ) * size;
  // The surf wore the joints near the sand.
  float dry = smoothstep( 0.9, 2.2, vShell.y + 0.6 * ( broad - 0.5 ) );
  float cut = shell * bare * mix( 0.35, 1.0, dry );
  float wide = 0.045 + px;
  float open = 0.045 / wide;
  float standing = open * ( 1.0 - smoothstep( 0.0, wide, joint.edge ) );
  float lying = 0.7 * open * ( 1.0 - smoothstep( 0.0, wide * 0.7, across ) ) * ( 1.0 - level );
  // A joint is open in one place and closed in the next.
  float gape = smoothstep( 0.30, 0.62, swNoise( vRock * 1.9 + 4.0 ) + 0.18 );
  standing *= gape;
  lying *= gape;
  vec3 lean = upper ? vec3( 0.0, - clamp( s / ${FAN.deep.toFixed(1)}, - ${FAN.most.toFixed(1)}, ${FAN.most.toFixed(1)} ), 0.0 ) : vec3( 0.0, - 0.07, 0.0 );
  swTilt += cut * 0.85 * standing * ( joint.away.x * ( along + lean ) + joint.away.y * toTarn );
  swTilt.y += cut * 0.7 * lying * sign( fract( drum ) - 0.5 );

  // Each column broke at its own angle and has its own tone.
  float roll = swHash( vec3( floor( joint.own.xy * 512.0 ), floor( drum ) ) );
  swTilt += cut * fine * 0.10 * ( vec3( roll, fract( roll * 7.3 ), fract( roll * 3.7 ) ) - 0.5 );

  // Chisel marks: here and there the crack went forward in short steps. Each column has its own spacing, each step its own
  // place and depth, and most of the rock has none, so that no row of marks runs around a pier.
  float colFreq = mix( 19.0, 34.0, joint.own.w );
  float colY = vRock.y + 0.6 * dot( joint.off, joint.own.xy );
  float w1 = swFbm( vRock * 1.45 + vec3( joint.own.xy * 17.0, 0.0 ) );
  float w2 = swNoise( vec3( u * 1.1, colY * colFreq * 0.16 + w1 * 2.8, w * 1.1 ) );
  float patchMask = smoothstep( 0.48, 0.80, swFbm( vRock * 0.85 + vec3( joint.own.yx * 13.0, 3.1 ) ) );
  float stepAt = colY * ( colFreq / 6.28318 ) + 0.55 * w1 + 0.45 * w2 + joint.own.z * 7.0;
  float stepRoll = swHash( vec3( floor( joint.own.xy * 512.0 ), floor( stepAt ) + 31.0 ) );
  float stepIn = fract( stepAt ) - 0.45 * ( stepRoll - 0.5 );
  float stepSlope = ( smoothstep( 0.42, 0.56, stepIn ) - smoothstep( 0.56, 0.72, stepIn ) ) * smoothstep( 0.25, 0.85, fract( stepRoll * 7.7 ) );
  float striaeFade = ( 1.0 - smoothstep( 0.015, 0.06, px ) ) * smoothstep( 1.3, 2.2, vShell.y ) * ( 1.0 - level );
  float chisel = bare * patchMask * striaeFade * stepSlope;
  swTilt.y += 0.14 * ( upper ? 0.30 : 0.85 ) * mix( 0.4, 1.0, shell ) * chisel;
  // Broken tops: a bowl in one column, a ball in the next.
  float ledge = smoothstep( 0.60, 0.72, swUp.y ) * cut * fine;
  swTilt -= ledge * ( joint.own.z > 0.5 ? 0.75 : - 0.75 ) * ( joint.off.x * along + joint.off.y * toTarn ) / pitch;
  // Hackle and pits.
  vec3 grain = vRock * ( upper ? 9.0 : 13.0 );
  vec3 pits = vec3( swNoise( grain + vec3( 0.35, 0.0, 0.0 ) ), swNoise( grain + vec3( 0.0, 0.35, 0.0 ) ), swNoise( grain + vec3( 0.0, 0.0, 0.35 ) ) ) - swNoise( grain );
  swTilt += bare * fine * mix( 0.25, upper ? 0.95 : 0.55, dry ) * pits;
  swTilt -= swUp * dot( swTilt, swUp );

  float hollow = mix( 0.28, 1.0, smoothstep( 0.0, 0.09 + px, joint.edge ) );
  diffuseColor.rgb *= mix( 1.0, mix( 1.0, hollow, gape * open ), cut );
  diffuseColor.rgb *= 1.0 - 0.45 * cut * lying;
  diffuseColor.rgb *= mix( 1.0, 0.80 + 0.40 * roll, shell * bare );
  float dryRough = clamp( 0.68 + 0.16 * micro + ( upper ? 0.05 : 0.0 ) - 0.07 * chisel, 0.66, 0.90 );
  // Pale salt and lichen in the joints above the reach of the waves, and dust on the ledges.
  float salt = smoothstep( 2.5, 3.3, vShell.y ) * smoothstep( 7.0, 5.0, vShell.y ) * smoothstep( 0.52, 0.70, swFbm( vRock * 1.7 + 9.0 ) );
  salt *= bare * shell * max( 0.30, 1.0 - smoothstep( 0.02, 0.14, joint.edge ) );
  float dust = 0.35 * bare * smoothstep( 0.55, 0.85, swUp.y ) * smoothstep( 2.5, 3.2, vShell.y );
  float light = clamp( vColor.g / 0.024, 0.0, 1.2 ); // keep the baked shade
  diffuseColor.rgb = mix( diffuseColor.rgb, light * mix( vec3( 0.110, 0.112, 0.098 ), vec3( 0.140, 0.108, 0.060 ), micro ), 0.34 * salt );
  diffuseColor.rgb = mix( diffuseColor.rgb, light * vec3( 0.050, 0.046, 0.040 ), dust );
  // Black tar lichen and splash: dark and glossy from the sand up, with a ragged upper line.
  float tar = bare * smoothstep( 2.3, 0.8, vShell.y + ( broad - 0.5 ) * 1.6 ) * smoothstep( 4.4, 3.0, y );
  diffuseColor.rgb = mix( diffuseColor.rgb, min( diffuseColor.rgb * 0.48, vec3( 0.0056, 0.0065, 0.0080 ) + 0.004 * micro ), tar );
  wetMask = tar;
  roughnessFactor = mix( roughnessFactor, mix( dryRough, 0.32 + 0.14 * micro, wetMask ), bare );
}
`;

/** Broken basalt at the scale of a hand, on top of the wet, moonlit rock. */
function fractured<T extends MeshStandardMaterial>(material: T, { frame, base }: Arch, cracks: DataTexture): T {
  const moon = material.onBeforeCompile;
  material.customProgramCacheKey = () => 'sw-fractured-wet';
  material.onBeforeCompile = (shader, renderer) => {
    moon.call(material, shader, renderer);
    Object.assign(shader.uniforms, {
      tCracks: { value: cracks },
      uArchPlace: { value: new Vector4(frame.x, frame.z, frame.dx, frame.dz) },
      uArchFoot: { value: base },
    });
    shader.vertexShader = shader.vertexShader
      .replace('void main() {', 'attribute vec2 rock;\nvarying vec2 vShell;\nvarying vec3 vRockUp;\nvoid main() {')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvShell = rock;\nvRockUp = normal;');
    shader.fragmentShader = shader.fragmentShader
      .replace('void main() {', `${FRACTURE_HEAD}void main() {`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>\n${FRACTURE_SURFACE}`)
      .replace('#include <normal_fragment_maps>', '#include <normal_fragment_maps>\nnormal = normalize( normal - ( viewMatrix * vec4( swTilt, 0.0 ) ).xyz );');
  };
  return material;
}

/** Seamless grain that runs along the trunk. Every wave has a whole number of turns, so the edges meet. */
function grainTexture(seed: number): DataTexture {
  const next = random(seed);
  const [width, height] = [128, 256];
  const waves = Array.from({ length: 22 }, (_, i) => ({
    across: 3 + Math.floor(next() * (i < 8 ? 10 : 34)),
    along: Math.floor(next() * 5) - 2,
    phase: next() * TAU,
    size: i < 8 ? 1 : 0.6,
  }));
  const data = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const bend = 0.012 * Math.sin((y / height) * TAU * 2 + 1.3) + 0.007 * Math.sin((y / height) * TAU * 5);
      let sum = 0;
      for (const w of waves) sum += w.size * Math.cos(((x / width + bend) * w.across + (y / height) * w.along) * TAU + w.phase);
      const fibre = clamp01(0.5 + sum * 0.11);
      const crack = smoothstep(0.24, 0.1, fibre);
      const value = Math.round(255 * clamp01(0.72 + 0.28 * fibre - 0.42 * crack));
      data.set([value, value, value, 255], (y * width + x) * 4);
    }
  }
  const texture = dataTexture(data, width, height, 'sw-grain', true);
  texture.wrapT = RepeatWrapping;
  texture.generateMipmaps = true;
  texture.minFilter = LinearMipmapLinearFilter;
  texture.anisotropy = 4;
  return texture;
}

// ---------------------------------------------------------------------------------------------
// Ice
// ---------------------------------------------------------------------------------------------

/** A broken piece of glacier ice that surf and melt water have hollowed. Metres from the middle of its foot, at the height of the sand. */
export interface MeltForm {
  readonly seed: number;
  /** Half its length and half its width. */
  readonly long: number;
  readonly wide: number;
  /** Metres above the sand and under it. */
  readonly high: number;
  readonly deep: number;
  /** Turn of the length, from x toward z. */
  readonly turn: number;
  /** Melt cups along the body: about 2 for a shard, 3 for a block. */
  readonly cups: number;
}

export interface MeltedIce {
  /** Indexed, closed, with one shared normal for each point. */
  readonly geometry: BufferGeometry;
  /** For each point: 0 on the ridge between two melt cups, 1 in the deepest cup. */
  readonly hollow: Float32Array;
  /**
   * The broken faces of the main block, four numbers each: a plane where dot( xyz, p ) is 1, with p in half lengths of the
   * piece from its waist, and how much the face is dished. `meltBodies` hands them to the shader.
   */
  readonly faces: Float32Array;
}

/** The body is widest at this share of its height. Under it the ice draws in to its wet foot. */
const MELT_WAIST = 0.3;
/** Broken faces of the main block. The shader follows light to each of them. */
const MELT_FACES = 14;
/** Wear of the ridges between the faces: a higher number is a sharper ridge. */
const MELT_WEAR = 34;

const balls = new Map<number, { readonly points: readonly Vector3[]; readonly index: readonly number[] }>();

/** A ball of even triangles with no seam: 10 (detail + 1)² + 2 points. */
function ball(detail: number): { readonly points: readonly Vector3[]; readonly index: readonly number[] } {
  const known = balls.get(detail);
  if (known) return known;
  const source = new IcosahedronGeometry(1, detail);
  source.deleteAttribute('uv');
  source.deleteAttribute('normal');
  const welded = mergeVertices(source, 1e-5);
  const position = welded.getAttribute('position');
  const made = {
    points: Array.from({ length: position.count }, (_, i) => new Vector3().fromBufferAttribute(position, i).normalize()),
    index: Array.from(welded.getIndex()!.array),
  };
  source.dispose();
  welded.dispose();
  balls.set(detail, made);
  return made;
}

/** Fixed random numbers for one cell of space, 0 to 1. */
function cellRandom(x: number, y: number, z: number, seed: number, out: Vector3): Vector3 {
  let h = Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z, 83492791) ^ Math.imul(seed | 0, 1640531527);
  const turn = () => {
    h = Math.imul(h ^ (h >>> 15), 2246822519) + 1013904223;
    return ((h ^ (h >>> 13)) >>> 0) / 4294967296;
  };
  return out.set(turn(), turn(), turn());
}

const cellAt = new Vector3();

/**
 * Melt scallops: 0 in the middle of each cup and 1 on the ridges, where one cup meets the next at an angle. Moving water cuts
 * such cups into ice, and no smooth noise has their crisp ridges. A cup is about one unit wide.
 */
export function meltScallop(x: number, y: number, z: number, seed: number): number {
  const [i, j, k] = [Math.floor(x), Math.floor(y), Math.floor(z)];
  let near = Infinity;
  for (let a = i - 1; a <= i + 1; a++) {
    for (let b = j - 1; b <= j + 1; b++) {
      for (let c = k - 1; c <= k + 1; c++) {
        const { x: u, y: v, z: w } = cellRandom(a, b, c, seed, cellAt);
        near = Math.min(near, (a + 0.1 + 0.8 * u - x) ** 2 + (b + 0.1 + 0.8 * v - y) ** 2 + (c + 0.1 + 0.8 * w - z) ** 2);
      }
    }
  }
  return Math.min(1, near / 0.62);
}

interface BrokenFace {
  readonly n: Vector3;
  readonly d: number;
  /** Depth of the hollow in the face, as a share of `d`. */
  readonly dish: number;
}

/** Tangent of the angle from the middle of a face to the rim of its hollow. */
const DISH_WIDE = 0.85;

/**
 * A piece of broken glacier ice. Fractures give it uneven plane faces, a thin fin and a lower shoulder. Then melt water
 * hollows each face and cuts scallops into it. The hollows are smooth, and the ridges between them stay crisp but are worn.
 */
export function meltedIce({ seed, long, wide, high, deep, turn, cups }: MeltForm, detail: number): MeltedIce {
  const next = random(seed);
  const broken = (count: number, size: () => number, shift: Vector3): BrokenFace[] =>
    Array.from({ length: count }, (_, i) => {
      const y = 1 - (2 * (i + 0.5)) / count;
      const a = i * 2.39996 + next() * 1.3;
      const r = Math.sqrt(1 - y * y);
      const n = new Vector3(Math.cos(a) * r, y + (next() - 0.5) * 0.55, Math.sin(a) * r).normalize();
      return { n, d: Math.max(0.2, size() + n.dot(shift)), dish: between(next, 0.03, 0.13) };
    });
  // A coarse piece has too few points for a fin, a shoulder or a crisp ridge.
  const coarse = detail < 5;
  // Most faces lie near the surface of the block. Two in five broke off deep, so the block is cleaved and no pebble.
  const main = broken(MELT_FACES, () => (next() < (coarse ? 0.26 : 0.4) ? between(next, 0.56, 0.7) : between(next, 0.76, 1.02)), new Vector3());
  const lean = next() * TAU;
  const across = new Vector3(Math.cos(lean), between(next, -0.15, 0.15), Math.sin(lean)).normalize();
  const thin = between(next, 0.32, 0.42);
  // The two sides of the fin run together toward its top.
  const fin: BrokenFace[] = [
    ...broken(8, () => between(next, 0.86, 1.12), new Vector3(0, 0.1, 0)),
    { n: across.clone().addScaledVector(UP, 0.22).normalize(), d: thin, dish: 0.12 },
    { n: across.clone().negate().addScaledVector(UP, 0.22).normalize(), d: thin, dish: 0.12 },
  ];
  const side = next() * TAU;
  const shoulder = [
    ...broken(10, () => between(next, 0.6, 0.8), new Vector3(Math.cos(side) * 0.4, 0, Math.sin(side) * 0.4)),
    { n: new Vector3(0.25 * Math.cos(side), 1, 0.25 * Math.sin(side)).normalize(), d: between(next, 0.3, 0.42), dish: 0.1 },
  ];
  const blocks = coarse ? [main] : [main, fin, shoulder];
  const wear = coarse ? 4 : MELT_WEAR;
  const { points, index } = ball(detail);
  const hollow = new Float32Array(points.length);
  const scale = cups * 0.88;
  const body = points.map((dir, i) => {
    let [far, dished, joined] = [0, 0, 0];
    for (const block of blocks) {
      // No corner reaches farther than this, also where two faces happen to leave a gap.
      let [sum, first, cup] = [1.2 ** -wear, 0, 0];
      for (const { n, d, dish } of block) {
        const facing = n.dot(dir);
        if (facing < 0.05) continue;
        const inside = Math.max(0, 1 - (1 / (facing * facing) - 1) / DISH_WIDE ** 2);
        const near = facing / (coarse ? Math.max(0.72, d) : d * (1 - dish * inside));
        if (near > first) [first, cup] = [near, inside];
        sum += near ** wear;
      }
      const reach = sum ** (-1 / wear);
      joined += reach ** 12;
      if (reach > far) [far, dished] = [reach, cup];
    }
    const p = dir.clone().multiplyScalar(joined ** (1 / 12));
    const ridge = meltScallop(p.x * scale, p.y * scale, p.z * scale, seed);
    hollow[i] = clamp01(0.75 * (1 - ridge) + 0.35 * dished);
    return p.multiplyScalar(1 - (coarse ? 0 : 0.1) * (1 - ridge));
  });
  // Water wears the ridges themselves a little: each point goes part of the way to the middle of its neighbours.
  const [sum, count] = [body.map(() => new Vector3()), new Uint8Array(body.length)];
  for (let pass = 0; pass < (coarse ? 4 : 1); pass++) {
    for (const s of sum) s.set(0, 0, 0);
    count.fill(0);
    for (let f = 0; f < index.length; f += 3) {
      for (let k = 0; k < 3; k++) {
        const [a, b] = [index[f + k]!, index[f + ((k + 1) % 3)]!];
        sum[a]!.add(body[b]!);
        count[a]!++;
      }
    }
    body.forEach((p, i) => p.lerp(sum[i]!.divideScalar(count[i]!), coarse ? 0.5 : 0.25));
  }
  const [low, top] = [new Vector3(Infinity, Infinity, Infinity), new Vector3(-Infinity, -Infinity, -Infinity)];
  for (const p of body) {
    low.min(p);
    top.max(p);
  }
  const waist = MELT_WAIST * high;
  const [cos, sin] = [Math.cos(turn), Math.sin(turn)];
  const position = new Float32Array(body.length * 3);
  body.forEach((p, i) => {
    const u = ((2 * (p.x - low.x)) / (top.x - low.x) - 1) * long;
    const w = ((2 * (p.z - low.z)) / (top.z - low.z) - 1) * wide;
    const y = waist + (p.y > 0 ? (p.y / top.y) * (high - waist) : (p.y / -low.y) * (deep + waist));
    position.set([u * cos - w * sin, y, u * sin + w * cos], i * 3);
  });
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(position, 3));
  geometry.setIndex([...index]);
  geometry.computeVertexNormals();
  const [half, middle] = [top.clone().sub(low).multiplyScalar(0.5), top.clone().add(low).multiplyScalar(0.5)];
  const faces = new Float32Array(MELT_FACES * 4);
  main.forEach(({ n, d, dish }, i) => {
    const room = Math.max(0.12, d - n.x * middle.x - n.z * middle.z);
    faces.set([(n.x * half.x) / room, (n.y * top.y) / room, (n.z * half.z) / room, (2 * dish) / DISH_WIDE ** 2], i * 4);
  });
  return { geometry, hollow, faces };
}

/** Texels in one row of the body map: the frame of the piece, then its faces. */
const MELT_TEXELS = 2 + MELT_FACES;

/** One row for each piece: the frame that its shape fits into, and the broken faces in it. The shader follows light through them. */
export function meltBodies(forms: readonly Pick<MeltForm, 'long' | 'wide' | 'high' | 'turn'>[], faces: readonly Float32Array[], name: string): DataTexture {
  const data = new Float32Array(forms.length * MELT_TEXELS * 4);
  forms.forEach(({ long, wide, high, turn }, row) => {
    const [cos, sin, waist] = [Math.cos(turn), Math.sin(turn), MELT_WAIST * high];
    data.set([cos / long, sin / long, waist, 1 / (high - waist), -sin / wide, cos / wide, 0, 0, ...faces[row]!], row * MELT_TEXELS * 4);
  });
  const texture = new DataTexture(data, MELT_TEXELS, forms.length, RGBAFormat, FloatType);
  texture.name = name;
  texture.needsUpdate = true;
  return texture;
}

/** `leave` follows a ray in a piece of ice to the broken face where it comes out. Needs `tBodies` of `meltBodies`. */
export const MELT_EXIT_GLSL = /* glsl */ `
uniform sampler2D tBodies;
struct Exit { vec3 at; vec3 n; float far; };
Exit leave( vec3 from, vec3 ray, int row ) {
  vec4 alongX = texelFetch( tBodies, ivec2( 0, row ), 0 );
  vec4 acrossX = texelFetch( tBodies, ivec2( 1, row ), 0 );
  vec3 start = vec3( dot( from.xz, alongX.xy ), ( from.y - alongX.z ) * alongX.w, dot( from.xz, acrossX.xy ) );
  vec3 way = vec3( dot( ray.xz, alongX.xy ), ray.y * alongX.w, dot( ray.xz, acrossX.xy ) );
  float far = 4.0;
  vec4 last = vec4( 0.0, 1.0, 0.0, 0.0 );
  for ( int i = 0; i < ${MELT_FACES} * uOne; i ++ ) {
    vec4 face = texelFetch( tBodies, ivec2( 2 + i, row ), 0 );
    float toward = dot( face.xyz, way );
    if ( toward < 0.0001 ) continue;
    float reach = ( 1.0 - dot( face.xyz, start ) ) / toward;
    if ( reach < far ) { far = reach; last = face; }
  }
  // A fin or a ridge stands outside the main block. A ray in it crosses only a little ice.
  far = max( far, 0.012 );
  vec3 there = start + way * far;
  // The face is hollow, so it bends light as a lens does.
  vec3 n = normalize( last.xyz ) - last.w * ( there - last.xyz / dot( last.xyz, last.xyz ) );
  n = vec3( n.x * alongX.x + n.z * acrossX.x, n.y * alongX.w, n.x * alongX.y + n.z * acrossX.y );
  return Exit( from + ray * far, normalize( n ), far );
}
`;

/** A piece of ice at the tarn. `foot` is the height that its form counts from, `sunk` how far that lies under the sand. */
interface Chunk extends MeltForm {
  readonly x: number;
  readonly z: number;
  readonly foot: number;
  readonly sunk?: number;
  readonly size: number;
}

const ICE_DEEP = 0.36;
/** Clear melt water polish, and the slightly etched parts. */
const ICE_ROUGH = [0.18, 0.22] as const;

/** `ice` holds the row in the body map, the size, the depth in a melt cup (0 to 1) and the height of the sand. */
function iceGeometry(chunks: readonly Chunk[], fine: boolean): { tiles: { readonly geometry: BufferGeometry; readonly balls: Balls }[]; faces: Float32Array[] } {
  const faces: Float32Array[] = [];
  const parts = chunks.map((chunk, row) => {
    const { x, z, foot, size, sunk = 0 } = chunk;
    const large = size > 0.4;
    // Under detail 5 a piece has no crisp ridge and looks like a pill, so the smallest shard has 5.
    const { geometry, hollow, faces: broken } = meltedIce(chunk, fine ? (large ? 16 : size > 0.28 ? 8 : size > 0.2 ? 6 : 5) : large ? 3 : size > 0.2 ? 2 : 1);
    faces.push(broken);
    const count = hollow.length;
    const centre = new Float32Array(count * 3);
    const ice = new Float32Array(count * 4);
    hollow.forEach((cup, i) => {
      centre.set([x, foot, z], i * 3);
      ice.set([row, size, cup, foot + sunk], i * 4);
    });
    geometry.translate(x, foot, z);
    geometry.setAttribute('centre', new BufferAttribute(centre, 3));
    geometry.setAttribute('ice', new BufferAttribute(ice, 4));
    return geometry;
  });
  const geometry = mergeGeometries(parts);
  const counts = parts.map((part) => trianglesOf(part) * 3);
  parts.forEach((part) => part.dispose());
  geometry.name = 'sw-ice';
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return { tiles: tilesOfMerged(geometry, counts), faces };
}

/** The same kind of ice as on the lagoon beach: the eye looks through it to the black sand and the night behind. */
const ICE_HEAD = /* glsl */ `
varying vec3 vLocal; // metres from the foot of the block
varying vec4 vIce; // row in tBodies, size, depth in a melt cup, height of the sand
uniform vec3 uAuroraLight;
uniform vec3 uMoonDir;
${MELT_EXIT_GLSL}
vec2 facePlane( vec3 p, vec3 n ) { return abs( n.y ) > 0.6 ? p.xz : abs( n.x ) > abs( n.z ) ? p.zy : p.xy; }
float iceNoise( vec2 p, int seed ) { return tileNoise( p + 2048.0, ivec2( 8192 ), seed ); }
/* A thin, branching fracture, where the noise crosses zero. It fades when it is thinner than a pixel. */
float fracture( vec2 p, int seed ) {
  float v = iceNoise( p, seed ) + 0.45 * iceNoise( p * 2.7, seed + 1 );
  float wide = 0.06 + fwidth( v );
  return ( 1.0 - smoothstep( 0.0, wide, abs( v ) ) ) * 0.06 / wide * smoothstep( -0.25, 0.35, iceNoise( p * 0.6, seed + 2 ) );
}
`;

const ICE_SURFACE = /* glsl */ `
const vec3 CORE = vec3( 0.00304, 0.01161, 0.01938 ); // #0A1C26, black sand seen through ice
const vec3 VEIN = vec3( 0.0437, 0.2541, 0.3663 ); // #3B8AA3
const vec3 MOONLIGHT = vec3( 0.275, 0.407, 0.631 ); // #8FABD0
vec3 n0 = normalize( vFacing );
int row = int( vIce.x + 0.5 );
float size = vIce.y;
float above = vWorld.y - vIce.w;
vec2 onFace = facePlane( vWorld, n0 );
float etched = smoothstep( -0.15, 0.55, iceNoise( onFace * 6.5, 611 ) ) * ( 1.0 - 0.6 * vIce.z );

// Shallow cups, as warm water and air leave them.
float cup = iceNoise( onFace * 4.2, 613 );
vec2 slope = ( vec2( iceNoise( onFace * 4.2 + vec2( 0.08, 0.0 ), 613 ), iceNoise( onFace * 4.2 + vec2( 0.0, 0.08 ), 613 ) ) - cup ) / 0.08;
vec3 lean = abs( n0.y ) > 0.6 ? vec3( slope.x, 0.0, slope.y ) : abs( n0.x ) > abs( n0.z ) ? vec3( 0.0, slope.y, slope.x ) : vec3( slope, 0.0 );
sNormal = normalize( n0 - 0.055 * ( lean - n0 * dot( lean, n0 ) ) );
float graze = pow( 1.0 - clamp( dot( sNormal, toEye ), 0.0, 1.0 ), 5.0 );
float fresnel = 0.018 + 0.982 * graze; // index 1.31

// Bend the view into the ice, follow it to the far face, and see where it comes out.
vec3 ray = refract( -toEye, sNormal, 1.0 / 1.31 );
Exit e = leave( vLocal + ray * 0.001, ray, row );
float firstLeg = e.far;
float path = firstLeg;
vec3 away = refract( ray, -e.n, 1.31 );
if ( dot( away, away ) < 0.1 ) {
  // Total reflection: the inner face acts as a mirror, and the light tries the next face.
  vec3 turned = reflect( ray, e.n );
  e = leave( e.at + turned * 0.001, turned, row );
  path += e.far;
  away = refract( turned, -e.n, 1.31 );
  if ( dot( away, away ) < 0.1 ) away = reflect( turned, e.n );
}
vec3 sky = skyToward( normalize( vec3( away.x, abs( away.y ) + 0.02, away.z ) ), 0.05 );
sky += MOONLIGHT * 0.30 * pow( max( dot( normalize( away ), uMoonDir ), 0.0 ), 48.0 );
float glare = 0.02 + 0.98 * pow( 1.0 - min( abs( away.y ), 1.0 ), 5.0 ); // wet sand returns the sky at low angles
vec3 behind = mix( CORE * 0.09 + sky * glare * 0.5, sky * smoothstep( -0.02, 0.28, away.y ) + CORE * 0.12, smoothstep( -0.05, 0.05, away.y ) );
behind = mix( CORE * 0.07, behind, smoothstep( 0.0, 0.03 + 0.10 * size, e.at.y ) );
vec3 kept = exp( -path * vec3( 2.60, 0.95, 0.65 ) ); // basalt dust in the ice drinks more light than clean ice does

// Healed fractures hang inside at two depths. They move against the surface when the eye moves.
float vein = 0.45 * fracture( facePlane( vWorld + ray * firstLeg * 0.22, n0 ) * 5.0, 621 );
vein += 0.75 * fracture( facePlane( vWorld + ray * firstLeg * 0.60, n0 ) * 3.1 + 9.0, 631 );
vein *= 0.35 + 0.65 * fract( vIce.x * 0.618 + 0.3 );

sEmit = behind * kept * ( 1.0 - fresnel ) * ( 1.0 - 0.4 * min( vein, 1.0 ) );
// The night that scatters in the heart of the block. Faces that look up get more of it.
sEmit += CORE * ( 1.0 - kept ) * ( 0.30 + 0.95 * smoothstep( -0.10, 0.90, n0.y ) ) * ( 1.0 - 0.35 * etched );
sEmit += vein * VEIN * ( vec3( 0.045 ) + uAuroraLight * 0.032 ) * sqrt( kept );

sAlbedo = CORE;
sRough = mix( ${ICE_ROUGH[0].toFixed(2)}, ${ICE_ROUGH[1].toFixed(2)}, etched );
sGloss = fresnel / ( 0.04 + 0.96 * graze ); // the standard model assumes index 1.5
// The foot sits in a wet hollow, out of the light.
float bed = smoothstep( -0.01, 0.03 + 0.12 * size, above );
sAo = mix( 0.12, 1.0, bed );
sEmit *= mix( 0.18, 1.0, bed );
`;

/**
 * Glacier ice for this shore and for the lagoon. Light on its way through ice loses red first, then green, so a thin edge is
 * clear and the heart of a block is a deep blue-green. Needs `uOne` of NOISE_GLSL. With CLIMATE_ATMO_GLSL before it, the two
 * lobes of the aurora colour the light inside.
 */
export const GLACIER_GLSL = /* glsl */ `
const vec3 GLACIER_THIN = vec3( 0.1500, 0.7758, 1.0000 ); // #6CE4FF
const vec3 GLACIER_HALF = vec3( 1.3329, 0.6838, 0.5045 ); // from there to #38A8CC at depth 1
const vec3 GLACIER_FULL = vec3( 2.1137, 1.3199, 1.1147 ); // from there to #0F5B7B at depth 2
/* Colour of light that comes back from ice after a path. A block of common size is about 1 to 2 deep. */
vec3 glacierDepth( float tau ) {
  tau = max( tau, 0.0 );
  return GLACIER_THIN * exp( -( min( tau, 1.0 ) * GLACIER_HALF + clamp( tau - 1.0, 0.0, 1.6 ) * GLACIER_FULL ) );
}
float glacierHash( vec3 p ) {
  p = fract( p * 0.1031 );
  p += dot( p, p.zyx + 31.32 );
  return fract( ( p.x + p.y ) * p.z );
}
float glacierNoise( vec3 p ) {
  vec3 cell = floor( p );
  vec3 f = p - cell;
  f = f * f * ( 3.0 - 2.0 * f );
  vec2 o = vec2( 0.0, 1.0 );
  vec4 low = vec4( glacierHash( cell ), glacierHash( cell + o.yxx ), glacierHash( cell + o.xyx ), glacierHash( cell + o.yyx ) );
  vec4 high = vec4( glacierHash( cell + o.xxy ), glacierHash( cell + o.yxy ), glacierHash( cell + o.xyy ), glacierHash( cell + o.yyy ) );
  vec4 mid = mix( low, high, f.z );
  vec2 side = mix( mid.xz, mid.yw, f.x );
  return mix( side.x, side.y, f.y );
}
/*
 * Healed cracks (x) and clouds of trapped air (y) between the surface and the far face, on four sheets inside the block.
 * They move against the surface when the eye moves. 'scale' is one over the metres of a common crack, 'pixel' the metres
 * that one pixel covers: what is finer than that fades out. Noise that a zero would wipe out is not worked out at all.
 */
vec2 glacierInside( vec3 at, vec3 ray, float far, float scale, float pixel ) {
  vec2 seen = vec2( 0.0 );
  float grain = pixel * scale;
  for ( int i = 0; i < 4 * uOne; i ++ ) {
    float way = far * ( float( i ) + 0.35 ) * 0.25;
    vec3 p = ( at + ray * way ) * scale;
    float left = exp( -1.6 * float( i ) * 0.25 );
    float cloud = glacierNoise( p * 0.62 + 19.7 );
    if ( cloud <= 0.30 ) continue;
    // A crack is open in one place and healed in the next. Air gathers along the open ones.
    float sheet = glacierNoise( p * vec3( 1.0, 0.72, 1.0 ) + 7.3 ) + 0.34 * glacierNoise( p * 2.9 + 3.1 ) - 0.67;
    float wide = 0.045 + 1.6 * grain;
    float crack = ( 1.0 - smoothstep( 0.0, wide, abs( sheet ) ) ) * 0.034 / wide;
    seen.x = max( seen.x, crack * smoothstep( 0.30, 0.66, cloud ) * left );
    if ( cloud <= 0.52 ) continue;
    // Bubbles rose in strings while the ice was young.
    float bubble = mix( smoothstep( 0.62, 0.86, glacierNoise( p * vec3( 14.0, 3.6, 14.0 ) + 5.9 ) ), 0.22, smoothstep( 0.03, 0.12, grain ) );
    seen.y += 0.25 * smoothstep( 0.52, 0.80, cloud ) * ( 0.25 + 1.5 * bubble ) * left;
  }
  return seen;
}
/*
 * Flat fractures inside the ice, each a small mirror. One flashes when it turns the moon or a lobe of the aurora to the eye,
 * and goes dark when the eye moves on. 'scale' is one over the metres of a common fracture, 'turn' is the number of the piece.
 */
vec3 glacierSparkle( vec3 at, vec3 ray, float far, float scale, float turn, vec3 auroraLight ) {
  vec3 seen = vec3( 0.0 );
  for ( int i = 0; i < 5 * uOne; i ++ ) {
    float number = turn * 5.0 + float( i );
    vec3 m = normalize( fract( vec3( 0.7549, 0.5698, 0.3247 ) * ( number + 1.7 ) + 0.19 ) - 0.5 );
    float slant = dot( ray, m );
    // Parallel fractures of one family lie a cell apart. The ray meets the first of them.
    float gap = 1.0 / scale;
    float start = fract( dot( at, m ) * scale * sign( slant ) + 0.37 * number );
    float way = ( 1.0 - start ) * gap / max( abs( slant ), 0.05 );
    if ( way > far ) continue;
    vec3 p = at + ray * way;
    // Each fracture is a patch with a feathered rim, and it is not quite flat.
    float patchy = glacierNoise( p * scale * 1.9 + number * 3.7 );
    if ( patchy <= 0.56 ) continue;
    float cover = smoothstep( 0.56, 0.66, patchy ) * ( 1.0 - 0.6 * smoothstep( 0.70, 0.86, patchy ) );
    vec3 back = reflect( ray, normalize( m + 0.16 * ( patchy - 0.6 ) ) );
    float shine = 0.06 + 0.94 * pow( 1.0 - min( abs( slant ), 1.0 ), 3.0 ); // a film of air is a strong mirror at low angles
    #ifdef CLIMATE_ATMO
      vec2 lobes = pow( clamp( vec2( dot( back, uAuroraLobeDir0 ), dot( back, uAuroraLobeDir1 ) ), 0.0, 1.0 ), vec2( 7.0 ) );
      vec3 flash = icelandSoftCap( ( uAuroraLobeColor0 * lobes.x + uAuroraLobeColor1 * lobes.y ) * 1.4, 0.8 );
      flash += uMoonColor * 0.9 * pow( clamp( dot( back, uMoonDir ), 0.0, 1.0 ), 40.0 );
      // A small mirror in ice is silver. It keeps only a trace of the colour of the sky.
      flash = mix( vec3( 0.90, 0.98, 1.06 ) * icelandLuma( flash ), flash, 0.25 );
    #else
      vec3 flash = auroraLight * 0.20 * max( back.y, 0.0 );
    #endif
    seen += cover * shine * ( flash + 0.012 ) * mix( vec3( 1.0 ), glacierDepth( way / 0.34 ) / GLACIER_THIN, 0.6 );
  }
  return seen;
}
/*
 * Scallops that moving water cut into the ice. The first three numbers point from the middle of the nearest cup to the place,
 * in cups, and the last is 0 in the middle and 1 on the ridge. 'glacierSeam' is then how far it is to the line where two cups
 * meet, and to the point where three do. The cells beside the place come first. A cell whose nearest corner is farther than the
 * third cup so far can change nothing.
 */
vec2 glacierSeam;
vec4 glacierScallop( vec3 p ) {
  vec3 cell = floor( p );
  vec3 f = p - cell;
  vec3 side = 1.0 - 2.0 * step( f, vec3( 0.5 ) );
  vec4 near = vec4( 0.0, 0.0, 0.0, 9.0 );
  vec2 next = vec2( 9.0 );
  vec3 walk = vec3( 0.0 ); // 0, 1, 2: this cell, the one beside it, the one behind it
  float rank = 0.0;
  for ( int i = 0; i < 27 * uOne; i ++ ) {
    vec3 o = side * walk * ( 2.5 - 1.5 * walk );
    walk.x += 1.0;
    if ( walk.x > 2.0 ) { walk.x = 0.0; walk.y += 1.0; }
    if ( walk.y > 2.0 ) { walk.y = 0.0; walk.z += 1.0; }
    vec3 gap = max( max( o + 0.15 - f, f - o - 0.85 ), 0.0 );
    if ( dot( gap, gap ) * 0.999 - 0.0001 > next.y ) continue;
    vec3 other = cell + o;
    float turn = glacierHash( other );
    vec3 away = p - other - 0.15 - 0.7 * vec3( turn, fract( turn * 57.31 ), fract( turn * 811.7 ) );
    float d = dot( away, away );
    float second = max( d, near.w );
    next = vec2( min( next.x, second ), min( next.y, max( next.x, second ) ) );
    float place = dot( o, vec3( 1.0, 3.0, 9.0 ) );
    if ( d < near.w || ( d == near.w && place < rank ) ) { near = vec4( away, d ); rank = place; }
  }
  glacierSeam = 0.5 * ( next - near.w );
  return vec4( near.xyz, min( near.w / 0.62, 1.0 ) );
}
/* Light that enters the ice at a face: the plain night sky, and the aurora of the north and of the crown of the sky. */
vec3 glacierLight( vec3 n, vec3 auroraLight ) {
  vec3 light = vec3( 0.030, 0.035, 0.042 ) * ( 0.75 + 0.25 * n.y );
  #ifdef CLIMATE_ATMO
    vec2 lobes = vec2( dot( n, uAuroraLobeDir0 ), dot( n, uAuroraLobeDir1 ) ) * 0.5 + 0.5;
    lobes *= lobes;
    light += icelandSoftCap( ( uAuroraLobeColor0 * lobes.x + uAuroraLobeColor1 * lobes.y ) * 0.16, 0.22 );
    light += uMoonColor * 0.012 * smoothstep( -0.35, 0.85, dot( n, uMoonDir ) );
  #else
    light += auroraLight * 0.022;
  #endif
  return light;
}
/*
 * Light that ice full of fine air gathers on all its sides and sends back out: moonlight goes in at one side and comes out
 * at the others, so no side is black. Silver where the ice is thin, aquamarine where it is deep.
 */
vec3 glacierBody( vec3 n, vec3 eye, float tau, vec3 auroraLight ) {
  vec3 light = 1.6 * glacierLight( normalize( n + vec3( 0.0, 0.8, 0.0 ) ), auroraLight );
  light = mix( vec3( dot( light, vec3( 0.2126, 0.7152, 0.0722 ) ) ), light, 0.45 );
  #ifdef CLIMATE_ATMO
    float wrap = 0.5 + 0.5 * dot( n, uMoonDir );
    float passing = clamp( 0.5 - 0.5 * dot( eye, uMoonDir ), 0.0, 1.0 );
    light += uMoonColor * ( 0.025 + 0.110 * wrap * wrap + 0.040 * passing * passing * exp( -0.6 * max( tau, 0.0 ) ) );
  #endif
  return light * mix( vec3( 0.2016, 0.5906, 0.7913 ), vec3( 0.6240, 0.8070, 0.9050 ), exp( -0.9 * max( tau, 0.0 ) ) ); // #7CCAE6, #CFE8F4
}
`;

/** The smoothest that ice may be for the moon: wet, wave-melted glass. `GLACIER_FINISH` keeps a facet that mirrors the moon under the glow. */
export const GLACIER_ROUGH = 0.06;
/** The brightest that ice may be, moon glint and all. It is under the start of the glow, so no facet can light a lamp. */
export const GLACIER_MOST = 0.95;

/**
 * Finish for every kind of ice. The moon glint stays crisp, the whole light bends to `GLACIER_MOST`, and a pixel that is not a
 * number becomes plain dark ice. The mirrored sky keeps its shape and loses half of its colour, or the rim of the ice is pink.
 */
export const GLACIER_FINISH = /* glsl */ `
vec3 iceGlint = reflectedLight.directSpecular;
vec3 iceMirror = reflectedLight.indirectSpecular;
outgoingLight += iceGlint / ( 1.0 + 0.25 * iceGlint ) - iceGlint;
outgoingLight += 0.5 * ( vec3( dot( iceMirror, vec3( 0.2126, 0.7152, 0.0722 ) ) ) - iceMirror );
if ( any( isnan( outgoingLight ) ) || any( isinf( outgoingLight ) ) ) outgoingLight = vec3( 0.010, 0.020, 0.026 );
outgoingLight = max( outgoingLight, vec3( 0.0 ) );
float iceLight = dot( outgoingLight, vec3( 0.2126, 0.7152, 0.0722 ) );
if ( iceLight > 0.5 ) outgoingLight *= ( 0.5 + ${(GLACIER_MOST - 0.5).toFixed(2)} * ( 1.0 - exp( ( 0.5 - iceLight ) / ${(GLACIER_MOST - 0.5).toFixed(2)} ) ) ) / iceLight;
`;

/**
 * `skyToward` with a third number: the steps through each veil of the aurora. The veils are nearly all of its cost, and a piece of
 * ice bends, tints and dims what it shows of them. The rest is the same code.
 */
const GLACIER_SKY_GLSL = /* glsl */ `
vec3 glacierSky${SKY_REFLECTION_GLSL.slice(SKY_REFLECTION_GLSL.lastIndexOf('vec3 skyToward(') + 'vec3 skyToward'.length)
    .replace('float blur )', 'float blur, int steps )')
    .replace('dir.z, 12 )', 'dir.z, steps )')}${SKY_SHOWN_GLSL}
/* The sky from its picture. A device that cannot draw it, and a frame that has none yet, work the sky out. */
vec3 glacierView( vec3 dir, float blur, int steps ) {
  vec3 sky;
  if ( uSkyShown > 0.5 ) sky = skyShown( dir, blur );
  else sky = glacierSky( dir, blur, steps );
  return sky;
}
`;

/** Head for `glacierBlockSurface`. */
export const GLACIER_BLOCK_GLSL = /* glsl */ `
varying vec3 vLocal; // metres from the foot of the piece
varying vec4 vIce; // row in tBodies, size, depth in a melt cup, height of the sand
${GLACIER_GLSL}
${MELT_EXIT_GLSL}
${GLACIER_SKY_GLSL}
/* Moonlight goes round inside ice full of air, so a side that is turned away from the moon is pale too. 'bend' says how far round. */
vec3 glacierThrough( vec3 n, float bend ) {
  #ifdef CLIMATE_ATMO
    return normalize( n + bend * uMoonDir );
  #else
    return n;
  #endif
}
/*
 * The moon on the thin worn line of a ridge. The line is round, so it finds the angle to the eye a little beside the mirror
 * angle of 'n', the face under it, and nowhere else.
 */
vec3 glacierGlint( vec3 n, vec3 eye ) {
  #ifdef CLIMATE_ATMO
    return uMoonColor * smoothstep( 0.80, 0.97, dot( n, normalize( eye + uMoonDir ) ) );
  #else
    return vec3( 0.0 );
  #endif
}
`;

/** How much trapped air a piece of ice holds, and so how pale it is. */
interface Air {
  /** Where in a sheet of old snow the air starts to thin out, and where the ice is clear. */
  readonly sheet: readonly [number, number];
  /** How near to level the sheets lie, and how many cross a piece. A side that lies along a steep sheet shows no bands. */
  readonly level: number;
  readonly sheets: number;
  /** Pale light from the sheets full of air, and from the little air that the clear windows hold. */
  readonly body: number;
  readonly window: number;
  /** How far the moonlight goes round inside, and the frosty light round the outline. */
  readonly bend: number;
  readonly rim: number;
  /** Light from the healed cracks, and from the haze of fine air between them. */
  readonly crack: number;
  readonly haze: number;
  /** Moonlight that comes through from the far side: the wide glow and the sharp flash. */
  readonly lamp?: readonly [number, number];
}
/**
 * The shore pieces lie on black sand that sends no light back. Clear glass is dark there, so the pale bands, the cracks and the
 * moonlight from the far side make them ice. The left ones turn their backs to the moon.
 */
const SHORE_AIR: Air = { sheet: [0.14, 0.68], level: 0.9, sheets: 2.6, body: 0.95, window: 0.19, bend: 1.2, rim: 1.3, crack: 9, haze: 0.8, lamp: [1.6, 8] };
/** The heaps at the tarn stand higher and in more light. They keep deep, clear windows. */
const TARN_AIR: Air = { sheet: [0.1, 0.52], level: 0.55, sheets: 1.7, body: 1.2, window: 0.08, bend: 0.4, rim: 0.9, crack: 5, haze: 1.2 };

/**
 * Moonlight that enters on the far side, goes through the ice and comes out toward the eye: a wide blue glow and a sharp flash.
 * A side that is turned away from the moon has no other bright light. Thin corners flicker, so they have none.
 */
const glacierLamp = ([glow, flash]: readonly [number, number]): string => /* glsl */ `#ifdef CLIMATE_ATMO
  float lamp = pow4( clamp( dot( away, uMoonDir ), 0.0, 1.0 ) );
  behind += uMoonColor * ( ${glow.toFixed(2)} * lamp + ${flash.toFixed(2)} * pow4( lamp ) ) * clamp( tau - 0.7, 0.0, 1.0 );
#endif
`;

/** The least share of the sky behind a piece of ice that is worth working out. Less than this moves no step of an 8-bit screen. */
const SKY_LEAST = 0.002;

/**
 * Surface of a broken, water-cut piece of clear glacier ice on wet black sand. The eye looks through it: thin edges show the
 * sand and the sky behind them, and a long way through the ice turns that light blue. For the head of `GLACIER_BLOCK_GLSL`.
 */
const glacierBlockSurface = (air: Air): string => /* glsl */ `
vec3 n0 = normalize( vFacing );
int row = int( vIce.x + 0.5 );
float size = vIce.y;
float hollow = clamp( vIce.z, 0.0, 1.0 );
float above = vWorld.y - vIce.w;
float pixel = max( length( dFdx( vWorld ) ), length( dFdy( vWorld ) ) );
float small = max( size, 0.12 );
// The snow of old winters lies in the ice in tilted sheets: clear glass, and between it layers full of air. A sheet starts
// sharp, at a fracture, and fades out. Each piece has two or three of them, whatever its size.
float patchy = glacierNoise( vLocal * ( 1.2 + 2.2 / small ) + vIce.x * 5.1 );
float turn = fract( vIce.x * 0.618 + 0.3 );
vec3 across = normalize( vec3( turn - 0.5, ${air.level.toFixed(2)}, fract( turn * 7.3 ) - 0.5 ) );
float sheet = fract( dot( vLocal, across ) * ( 0.9 + ${air.sheets.toFixed(2)} / small ) + 0.9 * patchy + turn );
float airy = ( 1.0 - smoothstep( ${air.sheet[0].toFixed(2)}, ${air.sheet[1].toFixed(2)}, sheet ) ) * smoothstep( 0.0, 0.03 + 4.0 * pixel / small, sheet );
float glass = 1.0 - airy * smoothstep( 0.22, 0.50, patchy + 0.25 * ( 0.55 - hollow ) );
float grain = glacierNoise( vWorld * 13.0 + 31.0 );
float fine = 0.5; // as far as a pixel is wider than a grain
if ( pixel < 0.016 ) fine = mix( glacierNoise( vWorld * 61.0 + 11.0 ), 0.5, smoothstep( 0.005, 0.016, pixel ) );
float granular = 0.45 * grain + 0.55 * fine;
// Rime grows grain by grain on what looks up, and never on the windows. It has no outline anywhere.
float rime = dot( smoothstep( vec2( -0.10, 0.20 ), vec2( 1.00, 1.10 ), vec2( n0.y, above / max( 0.55 * size, 0.05 ) ) ), vec2( 0.55, 0.20 ) ) + 0.20 * ( 1.0 - hollow );
float frosted = 0.80 * smoothstep( 0.35, 1.05, rime + 0.9 * ( granular - 0.5 ) ) * ( 1.0 - glass );
// Small melt scallops cover the clear faces. Each is a smooth dish, and they meet along crisp ridges.
float cups = 11.0 / sqrt( small );
vec4 scallop = glacierScallop( vLocal * cups + vIce.x * 7.3 + ( grain - 0.5 ) * vec3( 1.1, -0.8, 1.0 ) );
float shown = 1.0 - smoothstep( 0.12, 0.60, pixel * cups );
float carved = ( 0.16 + 0.26 * glass ) * ( 1.0 - 0.6 * frosted ) * shown;
sNormal = normalize( n0 - carved * ( scallop.xyz - n0 * dot( scallop.xyz, n0 ) ) );
float graze = pow( 1.0 - clamp( dot( sNormal, toEye ), 0.0, 1.0 ), 5.0 );
float bare = mix( 0.018, 0.034, frosted ); // index 1.31, and a little more where air mixes in
float fresnel = bare + ( 1.0 - bare ) * graze;

// Bend the view into the ice, follow it to the broken face on the far side, and see where it comes out.
vec3 ray = refract( -toEye, sNormal, 1.0 / 1.31 );
Exit e = leave( vLocal + ray * 0.001, ray, row );
float firstLeg = e.far;
float path = firstLeg;
vec3 away = refract( ray, -e.n, 1.31 );
if ( dot( away, away ) < 0.1 ) {
  // Total reflection: the far face acts as a mirror, and the light tries the next one.
  vec3 turned = reflect( ray, e.n );
  e = leave( e.at + turned * 0.001, turned, row );
  path += e.far;
  away = refract( turned, -e.n, 1.31 );
  if ( dot( away, away ) < 0.1 ) away = reflect( turned, e.n );
}
float glare = 0.02 + 0.98 * pow( 1.0 - min( abs( away.y ), 1.0 ), 5.0 ); // wet sand returns the sky at low angles
// The wet black sand behind the piece, grain by grain, at the place where the bent view meets it.
float drop = max( e.at.y + vWorld.y - vLocal.y - vIce.w, 0.0 );
vec3 landing = vWorld - vLocal + e.at + away * drop / max( -away.y, 0.12 );
float grains = 1.0;
if ( pixel < 0.012 ) grains = mix( 0.35 + 1.5 * pow4( glacierNoise( landing * 90.0 ) + 0.22 ), 1.0, smoothstep( 0.003, 0.012, pixel ) );
vec3 sand = vec3( 0.032, 0.036, 0.042 ) * grains * glacierLight( vec3( 0.0, 1.0, 0.0 ), uAuroraLight );

// Beer and Lambert: a few centimetres of ice are clear, and each third of a metre takes red first, then green.
float tau = path / 0.34;
vec3 light = glacierLight( n0, uAuroraLight );
vec2 inside = glacierInside( vLocal + vIce.x * 3.7, ray, firstLeg, 2.6 / small, pixel );
// What shines through a window, with the colour that the path leaves of it. A little of the deep teal comes back with it.
vec3 deep = glacierDepth( tau );
float cloudy = min( inside.x + inside.y, 1.0 );
float milky = ( 1.0 - exp( -0.55 - 1.10 * tau ) ) * ( 1.0 - glass );
float bed = smoothstep( -0.01, 0.03 + 0.12 * size, above ); // the foot sits in a wet, dark hollow
// The sky behind the piece costs more than all the rest here. Thick ice, dark sand and the foot let almost nothing of it out, so
// it is worked out only where a screen can show it. Blue comes through best.
float open = smoothstep( 0.0, 0.02 + 0.06 * size, drop );
float upward = smoothstep( -0.05, 0.05, away.y );
float skyShare = mix( glare * 0.7, smoothstep( -0.02, 0.28, away.y ), upward ) * open * deep.b / GLACIER_THIN.b * ( 1.0 - 0.6 * cloudy ) * ( 1.0 - 0.8 * milky )
  * ( 1.0 - fresnel ) * ( 1.0 - 0.60 * frosted ) * mix( 0.22, 1.0, bed );
vec3 sky = vec3( 0.0 );
if ( skyShare > ${SKY_LEAST} ) sky = glacierView( normalize( vec3( away.x, abs( away.y ) + 0.02, away.z ) ), 0.04 + 0.30 * frosted, skyShare > 0.10 ? 12 : skyShare > 0.03 ? 8 : 5 );
vec3 behind = mix( sand + sky * glare * 0.7, sky * smoothstep( -0.02, 0.28, away.y ) + sand, upward );
behind = mix( 0.4 * sand, behind, open );
${air.lamp ? glacierLamp(air.lamp) : ''}sEmit = behind * deep / GLACIER_THIN * ( 1.0 - 0.6 * cloudy ) * ( 1.0 - 0.8 * milky ) + 0.16 * deep * light;
// Trapped air scatters what comes in from all sides, so these parts are pale. A window holds little of it.
sEmit += glacierBody( glacierThrough( n0, ${air.bend.toFixed(2)} ), toEye, tau, uAuroraLight ) * ( ${air.body.toFixed(2)} * milky + ${air.window.toFixed(2)} ) * ( 0.45 + 0.45 * scallop.w + 0.60 * granular );
// Light trapped by the inner faces gets out along the thin ridges and round the outline.
float rise = dot( scallop.xyz, scallop.xyz ); // brightest at the points where three dishes meet
float bevel = dot( smoothstep( vec2( 0.45, 0.60 ), vec2( 0.62, 0.92 ), vec2( rise ) ), vec2( 0.35, 0.65 ) ) * smoothstep( 0.30, 0.60, fine + 0.5 * grain - 0.4 * hollow ) * shown;
// The worn line on a ridge is about a pixel wide, and only a few points on it are flat enough to flash: most of them where three
// dishes meet. Far away the points would run together, so there are none.
float wide = 0.016 + 0.95 * pixel * cups;
float seam = 1.0 - smoothstep( 0.0, wide, glacierSeam.x );
float spark = ( 0.03 * seam * seam + 1.0 - smoothstep( 0.2 * wide, wide, glacierSeam.y ) ) * smoothstep( 0.55, 0.65, 0.35 * fine + 0.65 * grain ) * ( 1.0 - smoothstep( 0.05, 0.13, pixel * cups ) );
float outline = 1.0 - clamp( dot( n0, toEye ), 0.0, 1.0 );
outline *= outline * outline;
sEmit += ( 1.10 * bevel + ${air.rim.toFixed(2)} * outline ) * glacierBody( sNormal, toEye, 0.15, uAuroraLight );
sEmit += ( 4.0 * spark + 0.5 * outline * outline ) * glacierGlint( n0, toEye );
// Open cracks stand bright in the dark glass.
sEmit += light * ( ${air.crack.toFixed(2)} * inside.x * glacierDepth( 0.10 * tau ) + ${air.haze.toFixed(2)} * inside.y * mix( vec3( 0.80, 0.90, 0.95 ), GLACIER_THIN, 0.35 ) );
sEmit += 1.8 * glacierSparkle( vLocal, ray, firstLeg, 3.4 / small, vIce.x, uAuroraLight );
sEmit *= ( 1.0 - fresnel ) * ( 1.0 - 0.60 * frosted );

// Frost scatters at the surface and is as bright as snow. Clear ice has no colour there. Air inside does not dull it: the skin
// over a milky band is as wet and smooth as the glass.
sAlbedo = mix( vec3( 0.003, 0.006, 0.008 ), vec3( 0.58, 0.67, 0.74 ) * ( 0.55 + 0.45 * granular ), frosted );
sRough = mix( ${GLACIER_ROUGH.toFixed(2)} + 0.03 * grain, mix( 0.32, 0.48, granular ), frosted );
// Ice that turns within a pixel gets a little rougher (Kaplanyan and Hill), so that no far ridge flashes.
vec3 turnX = dFdx( sNormal );
vec3 turnY = dFdy( sNormal );
sRough = sqrt( sqrt( pow4( max( sRough, ${GLACIER_ROUGH.toFixed(2)} ) ) + min( 0.5 * ( dot( turnX, turnX ) + dot( turnY, turnY ) ), 0.012 ) ) );
sGloss = mix( fresnel / ( 0.04 + 0.96 * graze ), 1.0, frosted ); // the standard model assumes index 1.5
sAo = mix( 0.14, 1.0, bed );
sEmit *= mix( 0.22, 1.0, bed );
// The skin of the ice mirrors a few hundredths of the sky. The code that asks for it comes after this.
#define skyToward( dir, blur ) glacierView( dir, blur, 6 )
`;
/** The pieces that the lagoon left on the shore. */
export const GLACIER_BLOCK_SURFACE = glacierBlockSurface(SHORE_AIR);
/** The heaps of broken ice at the tarn. */
export const GLACIER_TARN_SURFACE = glacierBlockSurface(TARN_AIR);

// ---------------------------------------------------------------------------------------------
// The place in scanned rock
// ---------------------------------------------------------------------------------------------

interface Way {
  readonly x: number;
  readonly z: number;
}

/** A place on the south beach where the winter storms left rock, cobbles and lyme grass. */
export interface StormPocket extends Way {
  /** Reach of the pocket along the shore, in metres. */
  readonly wide: number;
  /** Radii of the rocks that lie half in the sand, the largest first. */
  readonly rocks: readonly number[];
  /** Cobbles and tufts of grass, which `IcelandProps` lays. */
  readonly cobbles: number;
  readonly tufts: number;
}

/**
 * From the start they lead the eye south: the near ones stand left and right of the open sand, the next ones follow the banks
 * of the meltwater, and the last ones gather at the driftwood and the ribs before the stacks. The filmed ways stay free.
 */
export const STORM_POCKETS: readonly StormPocket[] = [
  { x: -2.6, z: 50.1, wide: 1.5, rocks: [0.52, 0.3, 0.22, 0.17, 0.13], cobbles: 34, tufts: 2 },
  { x: 4.4, z: 49.5, wide: 1.1, rocks: [0.34, 0.2, 0.15, 0.12], cobbles: 26, tufts: 0 },
  { x: -7.2, z: 49.4, wide: 1.4, rocks: [0.44, 0.34, 0.2, 0.14], cobbles: 26, tufts: 2 },
  { x: 12.9, z: 51.8, wide: 1.5, rocks: [0.6, 0.36, 0.26, 0.18, 0.13], cobbles: 26, tufts: 3 },
  { x: 14.6, z: 57.2, wide: 1.8, rocks: [0.72, 0.5, 0.33, 0.24, 0.18, 0.14], cobbles: 26, tufts: 5 },
  { x: 5.3, z: 58.4, wide: 1.5, rocks: [0.55, 0.38, 0.27, 0.2, 0.15], cobbles: 24, tufts: 3 },
  { x: 0.2, z: 59.6, wide: 1.9, rocks: [0.78, 0.46, 0.34, 0.24, 0.17], cobbles: 22, tufts: 6 },
  { x: -3.6, z: 58.9, wide: 1.3, rocks: [0.4, 0.28, 0.18], cobbles: 14, tufts: 5 },
  { x: 3.2, z: 65.4, wide: 2.2, rocks: [0.95, 0.62, 0.44, 0.3, 0.22], cobbles: 16, tufts: 6 },
  { x: 18.4, z: 63.6, wide: 2.4, rocks: [1.05, 0.7, 0.5, 0.34, 0.24], cobbles: 14, tufts: 6 },
  { x: -2.4, z: 71.5, wide: 2.6, rocks: [1.1, 0.75, 0.5, 0.36], cobbles: 8, tufts: 5 },
  { x: 10.6, z: 74.4, wide: 2.6, rocks: [1.2, 0.8, 0.55, 0.4], cobbles: 0, tufts: 5 },
  { x: -11.4, z: 60.2, wide: 1.6, rocks: [0.5, 0.34, 0.22], cobbles: 10, tufts: 4 },
];

/** The ways that people walk and that the films follow: from the shore over the near sand, past the tarn and through the arch. */
const WAYS: readonly (readonly Way[])[] = [
  [[8.6, 46.6], [8.4, 50.3], [7.1, 53.2], [2.4, 55.1], [-11.5, 52], [-48.8, 60.4], [-58.3, 67.9], [-63.7, 75.3], [-64.1, 78.35], [-65.2, 80.6], [-67.6, 85.5], [-69.6, 89.6]],
  [[-37.5, 64.6], [-48.8, 60.4]],
  [[2, 44.86], [2.4, 40.7], [0.2, 42.4], [-5.4, 46.2], [-14, 43.4]],
  [[SW_ARCH_VANTAGE.x, SW_ARCH_VANTAGE.z], [-63.7, 75.3]],
].map((line) => line.map(([x, z]) => ({ x: x!, z: z! })));

/** Metres to the nearest of the ways. */
function toWay(x: number, z: number): number {
  let least = Infinity;
  for (const line of WAYS) {
    for (let i = 1; i < line.length; i++) {
      const [a, b] = [line[i - 1]!, line[i]!];
      const [dx, dz] = [b.x - a.x, b.z - a.z];
      const t = clamp01(((x - a.x) * dx + (z - a.z) * dz) / (dx * dx + dz * dz));
      least = Math.min(least, Math.hypot(x - a.x - dx * t, z - a.z - dz * t));
    }
  }
  return least;
}

/** The largest circle that may stop a walker at a place: it leaves every way free, and 4.7 m between the piers. */
function roomAt(x: number, z: number): number {
  const ahead = (x - ARCH.x) * THROUGH.x + (z - ARCH.z) * THROUGH.z;
  const aside = Math.abs((x - ARCH.x) * THROUGH.z - (z - ARCH.z) * THROUGH.x) / Math.hypot(THROUGH.x, THROUGH.z);
  return Math.min(toWay(x, z) - 0.6, ahead > -8 && ahead < 10 ? aside - (PIER.at - PIER.radius) - 0.02 : Infinity);
}

/** The crest of the spur that the arch grows out of, from the arch to its western end. */
const SPUR = [[-83, 71.2], [-90.5, 67.5], [-101, 62], [-112, 56.5], [-121, 52]] as const;
/** Shells for its steep side over the lagoon beach: model, scale, turn. */
const SPUR_SHELLS = [['cliff_wall_b', 0.78, 0], ['rock_face_a', 1.25, 0], ['cliff_wall_a', 0.62, 0], ['cliff_wall_b', 0.7, Math.PI], ['rock_face_b', 1.5, 0]] as const;

/** Smaller ones that close the brow above them. */
const SPUR_BROW = [['cliff_wall_b', 0.5, 0], ['rock_face_a', 0.85, 0], ['cliff_wall_b', 0.56, Math.PI], ['rock_face_a', 0.95, Math.PI]] as const;

/** Rock of the storm pockets, in turn. */
const POCKET_ROCKS = ['boulder_a', 'rock_moss_b', 'boulder_a', 'rock_moss_b', 'rock_moss_a'] as const;

/** Boulders by weight, for rubble. Their radius is about one metre. */
const RUBBLE = ['boulder_a', 'rock_moss_a', 'boulder_a', 'rock_moss_b', 'boulder_a'] as const;
const RUBBLE_RADIUS: Readonly<Record<string, number>> = { boulder_a: 0.97, rock_moss_a: 1.28, rock_moss_b: 0.93 };

/** Rocks at the back of the piers: metres from the middle of the way, metres toward the tarn, radius. */
const BACK_TOES = [
  [4.5, -2.9, 0.5], [5.3, -3.4, 0.66], [6.3, -3.2, 0.58], [7.3, -2.7, 0.74], [3.85, -3, 0.32], [4.7, -3.9, 0.34], [5.9, -4.2, 0.4], [7, -3.9, 0.46], [8.2, -2, 0.55],
  [4.2, -3.6, 0.2], [5.2, -4.5, 0.22], [6.6, -4.7, 0.24], [7.8, -3.6, 0.28],
] as const;

/** Metres that the sculpted arch stands higher than its anchor. The vault then shows as much sky as the walk promises. */
const ARCH_LIFT = 0.3;
/** Metres of rock for one UV unit of the arch. A walker comes within a step of its piers, so its cracks are finer than on the stacks. */
const ARCH_UV = 1.2;

/** Where a walker stands close to the arch, in its own frame: metres along the span, and height. Its edges are cut finer there. */
const CHIPPED = { from: -9.5, to: 9.5, high: 8.5, cut: 0.25 } as const;

/**
 * The near mesh of the arch with its piers weathered. The kit cuts each column with one straight edge from foot to vault, up
 * to 4 m long. Here every long edge gets points, then frost and surf take bites out of the edges and pit the faces. Rock only
 * goes away, so the passage and the sky in the opening can grow but never shrink. The far mesh stays as it is.
 */
function weatheredArch(assets: AssetKit): Form {
  const [source, far] = assets.get('basalt_arch_hero').geometries as [BufferGeometry, BufferGeometry | undefined];
  const names = Object.keys(source.attributes).filter((name) => name !== 'tangent');
  const columns = names.map((name) => {
    const attribute = source.getAttribute(name);
    const { itemSize, count } = attribute;
    return { name, itemSize, data: Array.from({ length: count * itemSize }, (_, i) => attribute.getComponent(Math.floor(i / itemSize), i % itemSize)) };
  });
  const place = columns.find(({ name }) => name === 'position')!.data;
  const facing = columns.find(({ name }) => name === 'normal')!.data;
  const middles = new Map<number, number>();
  const halfway = (a: number, b: number): number => {
    const key = Math.min(a, b) * 0x4000000 + Math.max(a, b);
    let made = middles.get(key);
    if (made === undefined) {
      made = place.length / 3;
      for (const { data, itemSize } of columns) for (let k = 0; k < itemSize; k++) data.push((data[a * itemSize + k]! + data[b * itemSize + k]!) / 2);
      middles.set(key, made);
    }
    return made;
  };
  const near = (v: number) => place[v * 3]! > CHIPPED.from && place[v * 3]! < CHIPPED.to && place[v * 3 + 1]! < CHIPPED.high;
  /** Length of an edge that needs a point in its middle, else 0. Both of its triangles find the same, so no crack opens. */
  const long = (a: number, b: number) => {
    const length = Math.hypot(place[a * 3]! - place[b * 3]!, place[a * 3 + 1]! - place[b * 3 + 1]!, place[a * 3 + 2]! - place[b * 3 + 2]!);
    return length > CHIPPED.cut && near(a) && near(b) ? length : 0;
  };
  const index: number[] = [];
  const open: [number, number, number][] = [];
  const own = source.getIndex()!;
  for (let i = 0; i < own.count; i += 3) open.push([own.getX(i), own.getX(i + 1), own.getX(i + 2)]);
  for (let face = open.pop(); face; face = open.pop()) {
    const [a, b, c] = face;
    const [ab, bc, ca] = [long(a, b), long(b, c), long(c, a)];
    const most = Math.max(ab, bc, ca);
    if (most === 0) index.push(a, b, c);
    else if (ab === most) open.push([a, halfway(a, b), c], [halfway(a, b), b, c]);
    else if (bc === most) open.push([a, b, halfway(b, c)], [a, halfway(b, c), c]);
    else open.push([a, b, halfway(c, a)], [halfway(c, a), b, c]);
  }

  // Points at one place move together. Where their faces meet at an angle, the mean of the normals is short: that is an edge.
  const same = new Map<string, Vector3>();
  const count = place.length / 3;
  const keys = Array.from({ length: count }, (_, v) => {
    const key = `${Math.round(place[v * 3]! * 2000)},${Math.round(place[v * 3 + 1]! * 2000)},${Math.round(place[v * 3 + 2]! * 2000)}`;
    const mean = same.get(key);
    const normal = new Vector3().fromArray(facing, v * 3);
    if (mean) mean.add(normal.normalize());
    else same.set(key, normal.normalize());
    return key;
  });
  const uses = new Map<string, number>();
  for (const key of keys) uses.set(key, (uses.get(key) ?? 0) + 1);
  const moves = new Map<string, Vector3>();
  for (let v = 0; v < count; v++) {
    const key = keys[v]!;
    if (moves.has(key)) continue;
    const mean = same.get(key)!.clone().divideScalar(uses.get(key)!);
    const sharp = smoothstep(0.03, 0.22, 1 - mean.length());
    const [x, y, z] = [place[v * 3]!, place[v * 3 + 1]!, place[v * 3 + 2]!];
    const here = smoothstep(CHIPPED.from, CHIPPED.from + 1.5, x) * smoothstep(CHIPPED.to, CHIPPED.to - 1.5, x) * smoothstep(CHIPPED.high, CHIPPED.high - 1.5, y);
    const bite = smoothstep(-0.05, 0.42, noise3(x * 1.3 + 5, y * 1.15, z * 1.3) + 0.6 * noise3(x * 3.1, y * 2.7 + 9, z * 3.1));
    const pit = 0.5 + 0.5 * noise3(x * 2.3 + 17, y * 2.3, z * 2.3);
    moves.set(key, mean.normalize().multiplyScalar(-here * (sharp * (0.04 + 0.2 * bite) + 0.07 * pit)));
  }
  for (let v = 0; v < count; v++) moves.get(keys[v]!)!.toArray(facing, v * 3);
  for (let i = 0; i < place.length; i++) place[i]! += facing[i]!;

  const geometry = new BufferGeometry();
  for (const { name, itemSize, data } of columns) geometry.setAttribute(name, new Float32BufferAttribute(data, itemSize));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return far ? [geometry, far.clone()] : [geometry];
}

interface Scans {
  readonly assets: AssetKit;
  readonly pbr: PbrTextureSet;
}

interface Dressed {
  readonly dressing: Dressing;
  readonly piers: LandmarkZone[];
  readonly zones: LandmarkZone[];
  readonly shells: readonly PressedShell[];
  readonly frame: Frame;
  /** Height of the sand in the way through the arch. */
  readonly base: number;
  /** The coarse arch in the world, for the mirror of the tarn. The caller frees it. */
  readonly mirror: BufferGeometry;
  /** Lays a scanned cobble on the shore of the tarn. */
  readonly cobble: LayCobble;
  /** The shapes of the stones on the floor of the arch. */
  readonly floor: ReadonlySet<BufferGeometry>;
}

/** Sets the arch, the cliffs of the spur, rubble, ribs, sea-stacks and driftwood from the kit. */
function dressLandmark(terrain: TerrainSampler, { assets }: Scans, seed: number, patches: Patch[], waterLevel: number): Dressed {
  const { exact, drawn } = dressingGround(terrain);
  const dressing = new Dressing(assets);
  const floor = new Set<BufferGeometry>();
  const next = random(seed);
  const frame = frameAt(ARCH.x, ARCH.z, THROUGH.z, -THROUGH.x);
  const zones: LandmarkZone[] = [];
  const piers = [-1, 1].map((side): LandmarkZone => {
    const [x, z] = spot(frame, side * PIER.at, 0);
    return { x, z, radius: PIER.radius };
  });
  const block = (x: number, z: number, radius: number) => {
    if (![...piers, ...zones].some((o) => Math.hypot(o.x - x, o.z - z) + radius <= o.radius)) zones.push({ x, z, radius });
  };
  /** Circles along everything that stands higher than a step. */
  const fence = (shown: readonly Shown[], most: number, least = 0.3) => {
    // Places near the knots of a grid come first. The circles then lie side by side, and few are needed.
    const step = most * 1.5;
    const off = ({ p }: Shown) => Math.hypot(p.x / step - Math.round(p.x / step), p.z / step - Math.round(p.z / step));
    blockWalker([...shown].sort((a, b) => off(a) - off(b)), exact, zones, block, (x, z) => Math.min(roomAt(x, z), most + BODY_RADIUS), least);
  };

  /** Broken forms of the tall and of the low pipes. */
  const high = [11, 23, 37, 41].map((form) => brokenPipes(assets, 'basalt_columns_a', form));
  const low = [5, 17, 29].map((form) => brokenPipes(assets, 'basalt_columns_b', form));

  // The arch.
  const pose = placeSouthwestArch(terrain);
  pose.position.y += ARCH_LIFT;
  pose.matrix.setPosition(pose.position);
  const base = pose.position.y - ARCH_LIFT;
  dressing.add('basalt_arch_hero', pose.matrix, weatheredArch(assets));
  const arch = assets.get('basalt_arch_hero').geometries;
  const mirror = (arch[1] ?? arch[0]!).clone().applyMatrix4(pose.matrix);
  zones.push(...piers);
  fence(shownOf(assets, 'basalt_arch_hero', pose.matrix, exact).shown, 0.6, 0.12);
  zones.splice(0, piers.length);
  for (const { x, z, radius } of piers) patches.push({ x, z, along: radius * 0.95, across: radius * 0.95, angle: 0, dark: 0.7 });
  for (const [u, w] of [[-9, 3.6], [-12.4, 3.6], [-15.6, 3.3], [-9, -3.6], [-12.4, -3.6], [-15.6, -3], [7.6, 1.8]] as const) {
    const [x, z] = spot(frame, u, w);
    patches.push({ x, z, along: 1.9, across: 1.5, angle: u, dark: 0.55 });
  }

  // The steep side of the spur. Each shell takes the best of a few places near its turn.
  const shells: PressedShell[] = [];
  const crest = SPUR.map(([x, z]) => ({ x, z }));
  const lengths = crest.slice(1).map((p, i) => Math.hypot(p.x - crest[i]!.x, p.z - crest[i]!.z));
  const total = lengths.reduce((sum, l) => sum + l, 0);
  const onCrest = (s: number): { x: number; z: number; nx: number; nz: number } => {
    let i = 0;
    while (i < lengths.length - 1 && s > lengths[i]!) s -= lengths[i++]!;
    const [a, b, l] = [crest[i]!, crest[i + 1]!, lengths[i]!];
    // The lagoon is north of the spur.
    return { x: lerp(a.x, b.x, s / l), z: lerp(a.z, b.z, s / l), nx: -(b.z - a.z) / l, nz: (b.x - a.x) / l };
  };
  for (const [list, start, downs, step] of [[SPUR_SHELLS, 1.5, [1.8, 2.8, 3.8, 4.8], 0.54], [SPUR_BROW, 0, [0.6, 1.2, 1.8], 0.72]] as const) {
    for (let s = start, i = 0; s < total; i++) {
      const [name, scale, turn] = list[i % list.length]!;
      let best: PressedShell | null = null;
      for (const along of [-1.2, 0, 1.2]) {
        const at = onCrest(Math.min(total, Math.max(0, s + along)));
        for (const down of downs) {
          for (const lean of [0.3, 0.6, 0.9]) {
            const shell = pressShell(assets, drawn, name, at.x + at.nx * down, at.z + at.nz * down, scale, { lean, roll: turn, relief: name === 'cliff_wall_b' ? 1.15 : 1.6 });
            if (shell.buried && (!best || shell.out > best.out)) best = shell;
          }
        }
      }
      best &&= settleShell(assets, terrain, best);
      if (best && best.out > 0.2) {
        shells.push(best);
        dressing.add(name, best.matrix);
        fence(best.shown, 0.6);
      }
      s += assets.get(name).entries[0]!.press!.halfWidth * 2 * scale * step;
    }
  }

  /** A loose rock on the ground. Gives false where it would touch a way, lie in the arch, or lie in its neighbour. */
  const loose: { x: number; z: number; radius: number }[] = [];
  const small = new Map<string, Form>();
  const boulder = (x: number, z: number, radius: number, name: string = RUBBLE[Math.floor(next() * RUBBLE.length)]!, close = 0.62, sunk = 0): boolean => {
    if (roomAt(x, z) < radius + BODY_RADIUS + 0.04 || loose.some((o) => Math.hypot(o.x - x, o.z - z) < close * (o.radius + radius))) return false;
    const place = dressing.rest(drawn, name, x, z, radius / RUBBLE_RADIUS[name]!, { yaw: next() * TAU });
    if (place.unevenness > radius * 0.9) return false;
    const form = radius < 0.2 ? (small.get(name) ?? small.set(name, screeOf(assets, name)).get(name)!) : undefined;
    settleRock(assets, terrain, name, place.matrix, form).elements[13]! -= sunk;
    dressing.add(name, place.matrix, form, form && 60);
    loose.push({ x, z, radius });
    const { shown } = shownOf(assets, name, place.matrix, exact);
    if (shown.some(({ up }) => up > 0.35)) block(x, z, Math.max(...shown.map(({ p }) => Math.hypot(p.x - x, p.z - z))) + BODY_RADIUS);
    if (radius > 0.45) patches.push({ x, z, along: radius * 1.05, across: radius * 0.95, angle: 0, dark: 0.5 });
    return true;
  };
  const scatter = (count: number, piece: () => boolean) => {
    for (let tries = count * 8; tries > 0 && count > 0; tries--) if (piece()) count -= 1;
  };
  const inRock = (u: number, w: number) => {
    const [x, z] = spot(frame, u, w);
    const ground = exact.getHeight(x, z) - base;
    return rockDepth(u, w, ground + 0.7, ground);
  };
  /** At the arch, `u` metres along the span and `w` metres toward the tarn. */
  const atArch = (u: number, w: number, radius: number, name?: string) => inRock(u, w) < 0.35 * radius && boulder(...spot(frame, u, w), radius, name);
  // Two blocks side by side before each pier. A walker who goes straight at the pier stops between them.
  for (const [u, w, radius] of [[4.75, 3.95, 0.95], [6.3, 3.9, 0.9], [7.9, 3.7, 0.8], [8.6, 0.4, 0.85], [-4.75, 3.95, 0.92], [-6.3, 4, 0.95], [-8.1, 4.2, 0.85], [-4.7, -4.2, 0.78], [4.9, -4.1, 0.7]] as const) atArch(u, w, radius);
  // Fallen blocks lie on each other against the inner face of both piers, and leave the whole way free.
  const inner = [
    [3.5, 3.2, 0.42], [3.45, 2.1, 0.36], [3.6, 1, 0.46], [3.4, -0.1, 0.34], [3.55, -1.2, 0.44], [3.5, -2.3, 0.38], [3.7, -3.3, 0.5],
    [4.2, 2.6, 0.62], [4.3, 0.4, 0.6], [4.2, -1.9, 0.64],
  ] as const;
  for (const side of [-1, 1]) for (const [u, w, radius] of inner) if (inRock(side * u, w) < 1.1 * radius) boulder(...spot(frame, side * u, w), radius, undefined, 0.42);
  // More of them nestle against the side that looks away from the tarn, where the walker comes out and turns around.
  for (const side of [-1, 1]) for (const [u, w, radius] of BACK_TOES) if (inRock(side * u, w) < 1.1 * radius) boulder(...spot(frame, side * u, w), radius, undefined, 0.4, 0.12 * radius);
  const toe = (): [number, number] => {
    const t = next();
    return [between(next, 3.6, 9.4) - 0.6 * t, -2.6 + 7.6 * t + (next() - 0.5) * 1.4];
  };
  const foot = (): [number, number] => {
    const t = next();
    return [-3.8 - 10 * t + (next() - 0.5), 3 + 2.8 * next()];
  };
  const scree = (): [number, number] => {
    const at = next() * 3.9;
    const i = Math.floor(at);
    const [a, b] = [HEADLAND[i]!, HEADLAND[i + 1]!];
    const flank = next() < 0.62 ? 1 : -1;
    return [lerp(a[0], b[0], at - i), lerp(a[1], b[1], at - i) + flank * lerp(a[3], b[3], at - i) * (1 + 0.6 * next() ** 1.5)];
  };
  for (const [count, where, low, high] of [[13, toe, 0.34, 0.74], [11, foot, 0.3, 0.72], [16, scree, 0.35, 0.95], [18, toe, 0.14, 0.3], [18, foot, 0.12, 0.28], [10, scree, 0.14, 0.3]] as const) {
    scatter(count, () => atArch(...where(), between(next, low, high)));
  }
  // Low organ pipes that broke out of the headland, and scree at the foot of the spur.
  for (const [u, w, size] of [[-11.2, 5.4, 0.3], [-15.5, 5.2, 0.36], [-13, -5.2, 0.34], [9.6, -2.6, 0.24]] as const) {
    const [x, z] = spot(frame, u, w);
    if (roomAt(x, z) < 5.1 * size + BODY_RADIUS) continue;
    const place = dressing.rest(drawn, 'basalt_columns_b', x, z, size, { yaw: next() * TAU });
    const form = low[loose.length % low.length]!;
    dressing.add('basalt_columns_b', place.matrix, form);
    loose.push({ x, z, radius: 3.2 * size });
    fence(shownOf(assets, 'basalt_columns_b', place.matrix, exact, Infinity, form).shown, 0.4);
  }
  scatter(22, () => {
    const at = onCrest(next() * total);
    const down = between(next, 5.4, 8.6);
    return boulder(at.x + at.nx * down, at.z + at.nz * down, lerp(0.22, 0.95, next() ** 2));
  });

  // Ribs of columns in the sand. A walker steps over the ends and goes around the crest.
  for (const [i, [x, z, along, , height, turn]] of RIBS.entries()) {
    const size = Math.min(along / 4.4, height / 1.45);
    if (toWay(x, z) < 5.1 * size + BODY_RADIUS) continue;
    const place = dressing.restAlong(drawn, 'basalt_columns_b', x, z, size, -Math.atan2(DYKES.z, DYKES.x) - turn, { maxTilt: 0.3 });
    const form = low[i % low.length]!;
    dressing.add('basalt_columns_b', place.matrix, form);
    loose.push({ x, z, radius: along * 0.5 });
    fence(shownOf(assets, 'basalt_columns_b', place.matrix, exact, Infinity, form).shown, 0.4);
    patches.push({ x, z, along: 4.9 * size, across: 2.7 * size, angle: -place.yaw, dark: 0.6 });
    // Pieces that fell off it lie against both flanks, so that it rises out of rubble and not out of clean sand.
    for (let k = 0; k < 11; k++) {
      const [angle, out] = [next() * TAU, between(next, 0.85, 1.25)];
      const [u, w] = [Math.cos(angle) * out * 4.4 * size, Math.sin(angle) * out * 2.5 * size];
      const [cos, sin] = [Math.cos(place.yaw), Math.sin(place.yaw)];
      boulder(x + u * cos + w * sin, z - u * sin + w * cos, between(next, 0.14, k < 4 ? 0.62 : 0.34), undefined, 0.45);
    }
  }

  // Driftwood: a trunk where a log lay, and a branch beside each second one.
  LOGS.forEach(({ x, z, angle, length }, i) => {
    const lay = (name: string, px: number, pz: number, size: number, yaw: number) => {
      const place = dressing.restAlong(drawn, name, px, pz, size, yaw, { maxTilt: 0.35 });
      bedWood(assets, drawn, name, place.matrix, name === 'driftwood_branch');
      dressing.add(name, place.matrix);
      const long = (name === 'driftwood_trunk' ? 2.03 : 1.04) * size;
      fence(shownOf(assets, name, place.matrix, exact).shown, 0.22, 0.35);
      patches.push({ x: px, z: pz, along: long, across: long * 0.24, angle: -place.yaw, dark: 0.55 });
    };
    const size = length / 4.04;
    lay('driftwood_trunk', x, z, size, -angle);
    if (i % 2 === 1) return;
    const [away, side] = [1.15 * size, i % 4 === 0 ? 1 : -1];
    const [px, pz] = [x - Math.sin(angle) * away * side, z + Math.cos(angle) * away * side];
    if (toWay(px, pz) > 2.2) lay('driftwood_branch', px, pz, between(next, 0.95, 1.4), next() * TAU);
  });

  const cushion = (x: number, z: number, size: number) => {
    const place = dressing.rest(drawn, 'moss_cushion', x, z, size, { yaw: next() * TAU, maxTilt: 0.6 });
    if (roomAt(x, z) > 0.5 && place.unevenness < 0.4) dressing.add('moss_cushion', settleRock(assets, terrain, 'moss_cushion', place.matrix));
  };

  // Sea-stacks: tall pipes in the middle, lower ones that lean on them on all sides, and fallen rock, scree and moss around the foot.
  STACKS.forEach(([x, z, along, across, height, angle], i) => {
    const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
    const at = (u: number, w: number): [number, number] => [x + cos * u * along - sin * w * across, z + sin * u * along + cos * w * across];
    STACK_PARTS.forEach(([u, w, share, breadth], k) => {
      const [px, pz] = at(u, w);
      // The pipes of the kit are 7.15 m high and 9.3 m wide. A stack is slender or broad, so the height is stretched.
      const wide = (along / 4.66) * breadth;
      const place = dressing.rest(drawn, 'basalt_columns_a', px, pz, wide, { yaw: -angle + i + k * 2.1, maxTilt: k === 0 ? 0.1 : 0.22 });
      place.matrix.scale(tall.set(1, (height * share) / (7.15 * wide), 1));
      const form = high[(i + k) % high.length]!;
      dressing.add('basalt_columns_a', place.matrix, form);
      fence(shownOf(assets, 'basalt_columns_a', place.matrix, exact, Infinity, form).shown, 1.1);
    });
    const rim = (out: number): [number, number] => {
      const a = next() * TAU;
      return at(Math.cos(a) * out, Math.sin(a) * out);
    };
    const large = 0.45 + 0.09 * height;
    // A skirt of the largest blocks leans on the pipes, halfway up their feet, and smaller talus runs out from it.
    scatter(Math.round(1.7 * (along + across)), () => boulder(...rim(between(next, 0.8, 1.02)), large * between(next, 0.9, 1.6), undefined, 0.42));
    scatter(Math.round(1.5 * (along + across)), () => boulder(...rim(between(next, 1, 1.24)), large * between(next, 0.55, 1.15), undefined, 0.5));
    scatter(Math.round(2.4 * (along + across)), () => boulder(...rim(between(next, 1.1, 1.55)), between(next, 0.14, 0.42)));
    for (let k = 0; k < along; k++) cushion(...rim(between(next, 1.1, 1.45)), between(next, 0.7, 1.5));
    patches.push({ x, z, along: along * 1.05, across: across * 1.08, angle, dark: 0.55 });
  });

  // The old windbreak: a horseshoe of field stones, highest at the back, with low broken pipes against its outer side.
  {
    const { x, z, radius, gap } = SHELTER;
    const gapAt = Math.atan2(SW_TARN_CENTER.z - z, SW_TARN_CENTER.x - x);
    const sweep = TAU - 2 * gap;
    const spotOn = (t: number, r: number): [number, number] => [x + Math.cos(gapAt + gap + sweep * t) * r, z + Math.sin(gapAt + gap + sweep * t) * r];
    const heap = (name: string, t: number, out: number, size: number, yaw: number, lift = 1, form?: Form) => {
      const [px, pz] = spotOn(t, radius + out);
      const place = dressing.rest(drawn, name, px, pz, size, { yaw, maxTilt: 0.35 });
      place.matrix.scale(tall.set(1, lift, 1));
      dressing.add(name, settleRock(assets, terrain, name, place.matrix), form);
      fence(shownOf(assets, name, place.matrix, exact, Infinity, form).shown, 0.5);
      patches.push({ x: px, z: pz, along: 0.8, across: 0.65, angle: -place.yaw, dark: 0.5 });
    };
    for (let s = 0.3, k = 0; s < sweep * radius - 0.2; k++) {
      const t = s / (sweep * radius);
      const back = Math.sin(Math.PI * t) ** 0.8;
      const wide = lerp(0.42, 0.88, back) * between(next, 0.85, 1.1);
      const name = SHELTER_ROCKS[k % SHELTER_ROCKS.length]!;
      heap(name, t, between(next, -0.12, 0.2), wide / RUBBLE_RADIUS[name]!, next() * TAU, lerp(1, 1.35, back));
      s += wide * 1.25;
    }
    for (const [k, [t, size, lift]] of ([[0.3, 0.2, 1.7], [0.52, 0.25, 2], [0.72, 0.18, 1.5]] as const).entries()) heap('basalt_columns_b', t, 0.95, size, Math.PI / 2 - gapAt - gap - sweep * t, lift, low[k]);
    for (let k = 0; k < 9; k++) boulder(...spotOn(next(), radius + between(next, 1.4, 2.6)), between(next, 0.14, 0.36));
    for (let k = 0; k < 4; k++) cushion(...spotOn(between(next, 0.15, 0.85), radius + between(next, 1.1, 1.8)), between(next, 0.6, 1.1));
  }

  // The storm berm between the start and the stacks. Each pocket has half-buried rock for its heart, on the wet way to the south.
  for (const [i, { x, z, wide, rocks }] of STORM_POCKETS.entries()) {
    const lay = random(seed + 4100 + i * 19);
    rocks.forEach((radius, k) => {
      const [angle, out] = [lay() * TAU, k === 0 ? 0 : wide * between(lay, 0.45, 1)];
      const [px, pz] = [x + Math.cos(angle) * out, z + Math.sin(angle) * out * 0.7];
      boulder(px, pz, radius, POCKET_ROCKS[(i + k) % POCKET_ROCKS.length]!, 0.5, radius * between(lay, 0.18, 0.42));
      if (radius > 0.2 && radius <= 0.45) patches.push({ x: px, z: pz, along: radius * 1.2, across: radius, angle, dark: 0.5 });
    });
    // Smaller stones gather around them, thick in the middle and thin outside.
    for (let k = 0; k < 7 + 4 * wide; k++) {
      const [angle, out, radius] = [lay() * TAU, wide * 1.7 * lay() ** 0.8, between(lay, 0.07, 0.2)];
      boulder(x + Math.cos(angle) * out, z + Math.sin(angle) * out * 0.6, radius, undefined, 0.7, 0.3 * radius);
    }
    for (let k = 0; k < rocks.length / 3; k++) {
      const [angle, out] = [lay() * TAU, wide * between(lay, 0.4, 0.9)];
      cushion(x + Math.cos(angle) * out, z + Math.sin(angle) * out * 0.7, between(lay, 0.35, 0.75));
    }
  }

  // The floor before the arch, in it and behind it: shingle that storms washed together, cobbles, and weathered slabs that lead
  // up to the way. All are lower than a step, so they need no circle. The way itself and the space between the piers stay bare.
  {
    const lay = random(seed + 6100);
    const stones = floorStones(seed + 6101);
    for (const geometry of [...stones.slabs, ...stones.clasts].flat()) floor.add(geometry);
    const slabs: { x: number; z: number; radius: number }[] = [];
    const eyes = [SW_ARCH_VANTAGE, SW_ARCH_THROUGH_VANTAGE, SW_ARCH_APPROACH_VANTAGE];
    for (let k = 0; k < 9000; k++) {
      const [ahead, aside, kind] = [between(lay, -23, 12), between(lay, -11, 11), lay()];
      const slab = kind > 0.95;
      const radius = slab ? between(lay, 0.24, 0.56) : kind > 0.6 ? between(lay, 0.08, 0.2) : between(lay, 0.035, 0.08);
      const [x, z] = [ARCH.x + THROUGH.x * ahead + THROUGH.z * aside, ARCH.z + THROUGH.z * ahead - THROUGH.x * aside];
      const bed = 0.5 + 0.5 * noise2(x * 0.36 + 7, z * 0.36) + 0.3 * noise2(x * 1.1, z * 1.1 + 19);
      if (lay() > 1.5 * bed - 0.4 || toWay(x, z) < 0.62 + radius || (ahead > -8 && ahead < 10 && Math.abs(aside) < 2.4 + radius)) continue;
      if (terrain.getHeight(x, z) < waterLevel + 0.01 || eyes.some((eye) => Math.hypot(eye.x - x, eye.z - z) < 0.9 + radius)) continue;
      if ([...slabs, ...loose].some((o) => Math.hypot(o.x - x, o.z - z) < 0.8 * o.radius + (slab ? 0.8 : 0.5) * radius)) continue;
      const forms = slab ? stones.slabs : stones.clasts;
      const form = forms[Math.floor(lay() * forms.length)]!;
      const high = slab ? between(lay, 0.05, 0.1) : Math.min(0.1, radius * between(lay, 0.5, 0.85));
      const matrix = bedStone(terrain, form, x, z, radius, high, lay() * TAU);
      if (!matrix) continue;
      dressing.add(FLOOR_ROCK, matrix, form, FLOOR_REACH);
      if (slab) slabs.push({ x, z, radius });
    }
  }

  const cobble: LayCobble = (x, z, size, lay) => {
    const name = RUBBLE[Math.floor(lay() * RUBBLE.length)]!;
    dressing.add(name, settleRock(assets, terrain, name, dressing.rest(drawn, name, x, z, size / RUBBLE_RADIUS[name]!, { yaw: lay() * TAU }).matrix));
  };
  return { dressing, piers, zones, shells, frame, base, mirror, cobble, floor };
}

/** Multiplies the roughness map of the floor stones, which starts at 0.78, so that every part of them is fully matt. */
const FLOOR_ROUGH = 1.6;

const tall = new Vector3();
const SHELTER_ROCKS = ['rock_moss_a', 'boulder_a', 'rock_moss_b', 'boulder_a'] as const;
/** Clusters of pipes in a sea-stack: place as a share of its half length and half width, share of its height, and breadth. The outer ones are low. */
const STACK_PARTS = [
  [0, 0, 1, 0.74], [0.36, 0.2, 0.76, 0.56], [-0.38, -0.14, 0.62, 0.56], [0.06, 0.6, 0.44, 0.46], [-0.08, -0.62, 0.38, 0.46], [0.72, -0.12, 0.34, 0.44], [-0.74, 0.18, 0.25, 0.42],
] as const;

/** Metres to the coarse mesh, and to where nothing is drawn. */
const bandsOf = (name: string) =>
  name === 'basalt_arch_hero' ? { fine: 45, first: 0 } as const
  : name === 'basalt_columns_a' ? { fine: 30 }
  : name.startsWith('cliff') || name.startsWith('rock_face') ? { fine: 22 }
  : name.startsWith('driftwood') ? { fine: 14, reach: 110 }
  : name === 'moss_cushion' ? { fine: 9, reach: 80 }
  : { fine: 9, reach: 130 };

// ---------------------------------------------------------------------------------------------
// The assembled place
// ---------------------------------------------------------------------------------------------

function writeRibs(writer: Writer, terrain: TerrainSampler, seed: number, patches: Patch[]): LandmarkZone[] {
  const zones: LandmarkZone[] = [];
  RIBS.forEach(([x, z, along, across, height, turn], i) => {
    const next = random(seed + i * 31);
    const angle = Math.atan2(DYKES.z, DYKES.x) + turn;
    const frame = frameAt(x, z, Math.cos(angle), Math.sin(angle));
    const pitch = 0.5;
    const columns = writeColumns(writer, terrain, next, {
      frame,
      reach: [along * 1.1, across * 1.3],
      pitch,
      drum: [1.6, 2.2],
      joint: 0,
      break: 0.62,
      snow: 0.5,
      form(u, w) {
        const d = Math.hypot(u / along, w / across) + 0.24 * noise2(u * 0.9 + i * 9, w * 1.3);
        if (d > 1) return null;
        // A broken crest line, high near one end, that sinks into the sand at both.
        const line = 1 - 0.75 * Math.abs(u / along + 0.25) ** 1.7;
        return { top: Math.max(0.12, height * line * (1 - 0.45 * d * d) * (1 + 0.55 * noise2(u * 1.3 + 40, w * 1.6 + i))) };
      },
      // The whole rib leans, as a tilted dyke does.
      bend: (_u, _w, y) => [0.1 * Math.max(0, y), 0.34 * Math.max(0, y)],
    });
    for (const c of columns) if (c.rise > 0.5) zones.push({ x: c.x, z: c.z, radius: pitch * 0.6 + BODY_RADIUS });
    patches.push({ x, z, along: along * 1.02, across: across * 1.25, angle, dark: 0.72 });
  });
  return zones;
}

function writeStacks(writer: Writer, terrain: TerrainSampler, seed: number, patches: Patch[]): LandmarkZone[] {
  const zones: LandmarkZone[] = [];
  STACKS.forEach(([x, z, along, across, height, angle], i) => {
    const next = random(seed + i * 17);
    const pitch = height > 9 ? 2.2 : 1.9;
    const columns = writeColumns(writer, terrain, next, {
      frame: frameAt(x, z, Math.cos(angle), Math.sin(angle)),
      reach: [along * 1.1, across * 1.15],
      pitch,
      drum: [4, 7.5],
      joint: 0,
      break: 0.75,
      snow: 0.7,
      form(u, w) {
        const d = Math.hypot(u / along, w / across) + 0.2 * noise2(u * 0.32 + i * 7, w * 0.4);
        if (d > 1) return null;
        const peak = Math.exp(-((u / along + 0.3) ** 2) * 2.6);
        const crag = 1 + 0.42 * noise2(u * 0.55 + i * 5, w * 0.6 + 3);
        return { top: Math.max(0.6, height * (0.34 + 0.66 * peak) * (1 - 0.72 * d ** 2.6) * crag) };
      },
      bend: (u, _w, y) => [0.05 * Math.max(0, y) * Math.sin(u * 0.5 + i), 0.035 * Math.max(0, y)],
    });
    for (const c of columns) if (c.rise > 0.45) zones.push({ x: c.x, z: c.z, radius: pitch * 0.6 + BODY_RADIUS });
    patches.push({ x, z, along: along * 1.05, across: across * 1.08, angle, dark: 0.62 });
  });
  return zones;
}

/** A dry-stone windbreak that fell in at one place. Its gap faces the tarn, and old snow lies along the inside. */
function writeShelter(writer: Writer, terrain: TerrainSampler, seed: number, patches: Patch[]): LandmarkZone[] {
  const next = random(seed);
  const { x, z, radius, gap } = SHELTER;
  const gapAt = Math.atan2(SW_TARN_CENTER.z - z, SW_TARN_CENTER.x - x);
  const sweep = TAU - 2 * gap;
  const spot = (t: number, r: number): [number, number] => {
    const angle = gapAt + gap + sweep * t;
    const wide = r + 0.2 * noise2(t * 4 + 12, 5);
    return [x + Math.cos(angle) * wide, z + Math.sin(angle) * wide];
  };
  // Highest on the far side from the gap. One end stands, the other has slumped.
  const wall = (t: number) =>
    lerp(0.55, 1.74, smoothstep(0, 0.3, t) * smoothstep(1.04, 0.72, t)) - 0.5 * Math.exp(-(((t - 0.7) / 0.05) ** 2)) + 0.1 * noise2(t * 17, 2);
  const course = 0.285;
  const length = sweep * radius;
  for (let k = 0; k * course < 1.8; k++) {
    let s = -next() * 0.45;
    while (s < length) {
      const long = lerp(0.34, 1.05, next() ** 1.4);
      const t = (s + long / 2) / length;
      s += long * 0.97;
      if (t < 0 || t > 1 || (k + 0.7) * course > wall(t)) continue;
      const [px, pz] = spot(t, radius - k * 0.012);
      const ground = terrain.getHeight(px, pz);
      const deep = k === 0 ? 0.42 : 0;
      const half = (course * 1.12 + deep) / 2;
      const angle = gapAt + gap + sweep * t + Math.PI / 2 + (next() - 0.5) * 0.16;
      const top = (k + 1.6) * course > wall(t);
      writer.loft(
        lumpRings(next, {
          x: px, z: pz, y: ground + k * course - deep + half, size: [long * 0.5, half, between(next, 0.3, 0.4)],
          turn: angle, sides: 7, rings: top ? STONE_RINGS : SLAB_RINGS, rough: 0.3,
        }),
        { shade: stoneShade(between(next, 0.4, 1), ground, top ? 0.32 : 0, 0.55) },
      );
    }
  }
  // Rubble and earth in the heart of the wall. No light comes through the joints.
  const heart = Array.from({ length: 33 }, (_, i) => {
    const t = lerp(0.02, 0.98, i / 32);
    const [ix, iz] = spot(t, radius - 0.13);
    const [ox, oz] = spot(t, radius + 0.13);
    const [low, high] = [Math.min(terrain.getHeight(ix, iz), terrain.getHeight(ox, oz)) - 0.4, Math.max(0.12, wall(t) - 0.42)];
    const top = terrain.getHeight(...spot(t, radius)) + high;
    return [new Vector3(ix, low, iz), new Vector3(ox, low, oz), new Vector3(ox, top, oz), new Vector3(ix, top, iz)];
  });
  writer.loft(heart, { shade: (_p, _n, target) => basalt(0, target) });

  // Wind-packed snow in the lee, along the inside of the high part.
  const snowSteps = 26;
  const drift = Array.from({ length: snowSteps }, (_, i) => {
    const t = lerp(0.2, 0.66, i / (snowSteps - 1));
    const body = Math.sin((i / (snowSteps - 1)) * Math.PI) ** 0.6;
    const inner = radius - 0.28;
    const wide = 0.12 + 1.05 * body * (0.85 + 0.35 * noise2(t * 11, 9));
    const high = 0.05 + 0.62 * body * (0.85 + 0.3 * noise2(t * 9 + 4, 2));
    const section = [[0, -0.32], [0, 1], [0.16, 0.88], [0.34, 0.6], [0.56, 0.32], [0.8, 0.12], [1, 0.0], [1.06, -0.32]] as const;
    return section.map(([out, up]) => {
      const [px, pz] = spot(t, inner - out * wide);
      const flute = up > 0.05 ? 0.05 * body * noise2(px * 4.5, pz * 1.6) : 0;
      return new Vector3(px, terrain.getHeight(px, pz) + (up > 0 ? up * high - 0.02 + flute : up - 0.02), pz);
    });
  });
  writer.loft(drift, {
    smooth: { around: 2, metres: 1 },
    shade: (p, n, target) => {
      const above = p.y - terrain.getHeight(p.x, p.z);
      tint2.lerpColors(SNOW_SHADE, SNOW, clamp01(0.35 + 0.65 * n.y + 0.35 * noise2(p.x * 3, p.z * 1.2)));
      basalt(0.6, target).lerp(tint2, smoothstep(0.0, 0.14, above + 0.04 * noise2(p.x * 5, p.z * 5)));
    },
  });

  // Stones that fell outward from the broken part.
  for (let k = 0; k < 9; k++) {
    const t = k < 6 ? 0.7 + (next() - 0.5) * 0.16 : between(next, -0.02, 0.1);
    const [px, pz] = spot(t, radius + between(next, 0.55, 1.5));
    const half = between(next, 0.1, 0.19);
    const ground = terrain.getHeight(px, pz);
    writer.loft(
      lumpRings(next, {
        x: px, z: pz, y: ground + half - 0.32, size: [between(next, 0.2, 0.36), half + 0.16, between(next, 0.16, 0.28)],
        turn: next() * TAU, sides: 6, rings: STONE_RINGS, rough: 0.45,
      }),
      { shade: stoneShade(between(next, 0.5, 1), ground, 0.15, 0.4) },
    );
  }

  const zones: LandmarkZone[] = [];
  const count = 24;
  for (let i = 0; i <= count; i++) {
    const [px, pz] = spot(i / count, radius);
    zones.push({ x: px, z: pz, radius: 0.42 + BODY_RADIUS });
    if (i % 2 === 0) patches.push({ x: px, z: pz, along: 0.75, across: 0.62, angle: gapAt + gap + (sweep * i) / count + Math.PI / 2, dark: 0.5 });
  }
  return zones;
}

const tint2 = new Color();

type LayCobble = (x: number, z: number, size: number, lay: Random) => void;

/** A round cobble of the plain set. */
const loftCobble = (stone: Writer, terrain: TerrainSampler): LayCobble => (x, z, size, lay) => {
  const ground = terrain.getHeight(x, z);
  const deep = 0.42;
  const lump: Lump = {
    x, z, y: ground + (size * 1.1 - deep) / 2, size: [size * 1.15, (size * 1.1 + deep) / 2, size * 0.9],
    turn: lay() * TAU, sides: 8, rings: [[-1, 0.8], [0.25, 1], [0.75, 0.82], [1, 0.42]], rough: 0.16,
  };
  const tone = between(lay, 0.35, 0.95);
  stone.loft(lumpRings(lay, lump), { smooth: { around: 1, metres: 0.6 }, shade: stoneShade(tone, ground - 0.1, size > 0.2 ? 0.1 : 0) });
};

/** Broken glacier ice that melted out of the shore, and the round stones between it, which `cobble` lays. */
function writeShore(ice: Chunk[], cobble: LayCobble, terrain: TerrainSampler, seed: number, pool: Pool, patches: Patch[], shards: number): LandmarkZone[] {
  const next = random(seed + 50);
  const zones: LandmarkZone[] = [];
  const place = (angle: number, out: number): [number, number] => {
    const r = pool.shore(angle) + out;
    return [SW_TARN_CENTER.x + Math.cos(angle) * r, SW_TARN_CENTER.z + Math.sin(angle) * r];
  };
  // Angle on the shore (0 = east, 90° = south), size, metres out of the water.
  const chunks = [[-0.35, 0.62, 0.15], [0.05, 0.4, -0.35], [0.75, 0.78, 0.1], [1.25, 0.46, -0.3], [-1.75, 0.7, 0.05], [-2.2, 0.42, -0.35]] as const;
  for (const [angle, size, out] of chunks) {
    const [x, z] = place(angle, out);
    if (onPassage(x, z)) continue;
    // One low block, and pieces that broke from one side of it. The other side stays bare.
    const parts = size > 0.6 ? 4 : 3;
    const first = next() * TAU;
    for (let k = 0; k < parts; k++) {
      const share = k === 0 ? 1 : lerp(0.46, 0.28, (k - 1) / (parts - 1)) * between(next, 0.8, 1.2);
      const way = first + (next() + next() - 1) * 1.5;
      const away = k === 0 ? 0 : size * between(next, 0.62, 0.8 + 0.16 * k);
      const [px, pz] = [x + Math.cos(way) * away, z + Math.sin(way) * away];
      if (onPassage(px, pz)) continue;
      const half = size * share * 0.66;
      // The lowest sand under the block, so that it is bedded on a slope too.
      let foot = terrain.getHeight(px, pz);
      for (let i = 0; i < 8; i++) foot = Math.min(foot, terrain.getHeight(px + Math.cos((i / 8) * TAU) * half * 1.4, pz + Math.sin((i / 8) * TAU) * half * 1.4));
      const turn = next() * TAU;
      ice.push({
        x: px, z: pz, foot, size: size * share, seed: 700 + ice.length * 17 + seed % 97, turn, cups: k === 0 ? 3 : 2.2,
        long: half, wide: half * between(next, 0.66, 0.88), high: size * share * between(next, 0.46, 0.7), deep: ICE_DEEP,
      });
    }
    patches.push({ x, z, along: size * 0.7, across: size * 0.58, angle, dark: 0.7 });
    if (size > 0.45) zones.push({ x, z, radius: size * 0.75 + BODY_RADIUS });
  }
  // Larger pieces broke where they stranded: each lies in a tight, uneven heap of its own shards, all to one side, and the
  // shore between two heaps is bare. A third of the shards is half under the sand.
  const drive = random(seed + 77);
  for (let k = 0; k < shards;) {
    const [angle] = chunks[Math.floor(drive() * chunks.length)]!;
    const [cx, cz] = place(angle + (drive() + drive() - 1) * 0.62, between(drive, -0.12, 1.1) * between(drive, 0.4, 1));
    const [lead, fall] = [between(drive, 0.15, 0.34), drive() * TAU];
    const count = 1 + Math.floor(drive() ** 1.4 * 7);
    let out = 0;
    for (let j = 0; j < count && k < shards; j++, k++) {
      const size = j === 0 ? lead : Math.max(0.055, lead * between(drive, 0.2, 0.72) * (1 - 0.06 * j));
      const way = fall + (drive() + drive() - 1) * 1.7;
      if (j > 0) out = lead * (0.45 + 1.9 * drive() ** 1.6) + 0.4 * size;
      const [x, z] = [cx + Math.cos(way) * out, cz + Math.sin(way) * out];
      if (onPassage(x, z)) continue;
      // Splinters, slabs and lumps: no two have the same proportions.
      const [long, wide, high] = [between(drive, 0.5, 1.05), between(drive, 0.26, 0.62), between(drive, 0.34, 0.76)];
      const sunk = drive() < 0.36 ? size * high * between(drive, 0.25, 0.5) : 0;
      ice.push({
        x, z, foot: terrain.getHeight(x, z) - sunk, sunk, size, seed: 2300 + k * 13 + seed % 97, turn: drive() * TAU, cups: 1.6,
        long: size * long, wide: size * wide, high: size * high, deep: 0.06,
      });
    }
  }
  const lay = random(COBBLE_SEED + seed);
  for (let k = 0; k < 34; k++) {
    // Cobbles lie in groups, not in an even ring.
    const group = [-0.9, 0.45, 1.05, 2.1, -1.95][k % 5]!;
    const [x, z] = place(group + (lay() + lay() - 1) * 0.42, (lay() + lay() - 0.9) * 0.9);
    if (onPassage(x, z)) continue;
    const size = 0.09 + 0.24 * lay() ** 2;
    cobble(x, z, size, lay);
  }
  return zones;
}

export function createSouthwestLandmark(terrain: TerrainSampler, options: SouthwestLandmarkOptions = {}): SouthwestLandmarkHandle {
  const seed = options.seed ?? 7319;
  const pool = findPool(terrain);
  const waterLevel = pool.level ?? terrain.getHeight(SW_TARN_CENTER.x, SW_TARN_CENTER.z) + FILM;
  const patches: Patch[] = [];

  const { assets, pbr, climate } = options;
  const scanned = assets && pbr ? dressLandmark(terrain, { assets, pbr }, seed + 900, patches, waterLevel) : null;
  const drawnArch = scanned ? null : createArch(terrain, seed + 1, patches);
  const { frame, base, piers } = (scanned ?? drawnArch)!;
  const shelterWriter = new Writer();
  const ribWriter = new Writer();
  const stackWriter = new Writer();
  const woodWriter = new Writer();
  const chunks: Chunk[] = [];
  const secondary = [
    ...(scanned ?? drawnArch)!.zones,
    ...(scanned ? [] : [
      ...writeRibs(ribWriter, terrain, seed + 100, patches),
      ...writeStacks(stackWriter, terrain, seed + 200, patches),
    ]),
    ...(scanned ? [] : writeShelter(shelterWriter, terrain, seed + 300, patches)),
    ...writeShore(chunks, scanned ? scanned.cobble : loftCobble(shelterWriter, terrain), terrain, seed + 400, pool, patches, scanned ? 40 : 0),
    ...(scanned ? [] : LOGS.flatMap((log, i) => {
      patches.push({ x: log.x, z: log.z, along: log.length * 0.5, across: log.girth * 1.35, angle: log.angle, dark: 0.62 });
      return writeLog(woodWriter, terrain, seed + 500 + i * 7, log);
    })),
  ];

  // Each piece of ice has its own wet hollow in the sand.
  if (scanned) for (const { x, z, long, wide, turn, size } of chunks) if (size < 0.4 && size > 0.165) patches.push({ x, z, along: long * 1.1, across: wide * 1.1, angle: turn, dark: 0.7 });

  const aurora: IUniform<Color> = { value: new Color(0, 0, 0) };
  const clock: IUniform<number> = { value: 0 };

  const basaltRock = (name: string) => {
    const material = moonlit(new MeshStandardMaterial({ name, vertexColors: true, metalness: 0, roughness: 0.78 }), aurora, 1.5, { level: waterLevel, reach: TARN.across + 3 });
    if (options.rock?.normalMap) {
      material.normalMap = options.rock.normalMap;
      material.normalScale.setScalar(options.rock.normalScale ?? 1);
      if (options.packedNormals) material.defines!.USE_PACKED_NORMALMAP = '';
    }
    if (options.rock?.roughnessMap) {
      material.roughnessMap = options.rock.roughnessMap;
      material.roughness = 1;
    }
    return material;
  };
  const shards = iceGeometry(chunks, scanned !== null);
  const bodies = meltBodies(chunks, shards.faces, 'sw-ice-bodies');
  const iceUniforms = { ...options.sky, uAuroraLight: aurora, tBodies: { value: bodies } };
  const iceVertex = { vertexHead: 'attribute vec3 centre;\nattribute vec4 ice;\nvarying vec3 vLocal;\nvarying vec4 vIce;', displace: 'vLocal = position - centre;\nvIce = ice;' };
  // Without a live sky the ice mirrors black, which suits it.
  const ice = scanned
    ? natureMaterial({
      name: 'sw-glacier-ice',
      ...(climate ? { climate } : {}),
      uniforms: iceUniforms,
      ...iceVertex,
      head: `uniform vec3 uAuroraLight;\n${GLACIER_BLOCK_GLSL}`,
      surface: GLACIER_TARN_SURFACE,
      finish: GLACIER_FINISH,
    })
    : natureMaterial({
      name: 'sw-ice',
      uniforms: { ...iceUniforms, uMoonDir: { value: MOON } },
      parameters: { roughness: ICE_ROUGH[0] },
      ...iceVertex,
      head: ICE_HEAD,
      surface: ICE_SURFACE,
      finish: GLACIER_FINISH,
    });

  const archMirror = scanned ? bakeArch(scanned.mirror, frame, base, HERO_LIGHT) : bakeArch(drawnArch!.geometry, frame, base);
  scanned?.mirror.dispose();
  const horizon = bakeHorizon(terrain, waterLevel);
  const water = new ShaderMaterial({
    name: 'sw-tarn',
    uniforms: {
      ...UniformsUtils.clone(UniformsLib.fog),
      ...options.sky,
      ...climate,
      uClock: clock,
      uAuroraLight: aurora,
      uDeep: { value: new Color('#061118') },
      tArch: { value: archMirror },
      tHorizon: { value: horizon },
      uArchPlane: { value: new Vector4(frame.x, frame.z, frame.dx, frame.dz) },
      uArchBox: { value: new Vector4(ARCH_BOX.u, ARCH_BOX.wide, base, ARCH_BOX.high) },
    },
    vertexShader: TARN_VERTEX,
    fragmentShader: tarnFragment(options.sky !== undefined, climate !== undefined),
    transparent: true,
    premultipliedAlpha: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -2,
    fog: true, // for a scene with fog. With `climate` the shader has the air of the valley and reads no scene fog.
  });
  const shade = new MeshBasicMaterial({
    name: 'sw-contact',
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    fog: false,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -4,
  });

  const group = new Group();
  group.name = 'southwest-landmark';
  const own = { drawCalls: 0, triangles: 0 };
  const textures: Texture[] = [archMirror, horizon, bodies];
  const materials: Material[] = [ice, water, shade];
  /** Small things stay out of the lagoon mirror. Solid ones throw shadows, and what does so stays on layer 0. */
  const add = (geometry: BufferGeometry, material: Material, detail: boolean, order = 0) => {
    const mesh = new Mesh(geometry, material);
    mesh.name = geometry.name;
    mesh.matrixAutoUpdate = false;
    mesh.renderOrder = order;
    if (detail) mesh.layers.set(DETAIL_LAYER);
    mesh.castShadow = mesh.receiveShadow = scanned !== null && !detail;
    group.add(mesh);
    own.drawCalls += 1;
    own.triangles += geometry.getIndex()!.count / 3;
    return mesh;
  };
  if (drawnArch) {
    const cracks = new DataTexture(drawnArch.pattern, CRACK_TILE, CRACK_TILE, RGBAFormat, FloatType);
    cracks.name = 'sw-cracks';
    cracks.needsUpdate = true;
    const archRock = fractured(basaltRock('sw-arch'), drawnArch, cracks);
    const grain = grainTexture(seed + 9);
    const wood = moonlit(
      new MeshStandardMaterial({ name: 'sw-driftwood', vertexColors: true, metalness: 0, roughness: 0.82, map: grain, bumpMap: grain, bumpScale: 0.6 }),
      aurora, 0.9,
    );
    const rock = basaltRock('sw-basalt');
    materials.push(rock, archRock, wood);
    textures.push(cracks, grain);
    add(drawnArch.geometry, archRock, false);
    add(stackWriter.build('sw-stacks'), rock, false);
    add(ribWriter.build('sw-ribs'), rock, true);
    add(woodWriter.build('sw-driftwood'), wood, true);
    add(shelterWriter.build('sw-shelter'), rock, true);
  }
  add(contactGeometry(terrain, patches, pool, scanned !== null), shade, true, 1);
  add(tarnGeometry(terrain, pool), water, true, 5);
  for (const { geometry, balls } of shards.tiles) cullByCopy(add(geometry, ice, !scanned), balls);
  const geometries = (group.children as Mesh[]).map((mesh) => mesh.geometry);
  if (scanned && assets && pbr) {
    const weather = { ...(climate ? { climate } : {}), auroraLight: aurora };
    // Spray and the wash of the tarn blacken the feet of both piers.
    const splash = { x: SW_TARN_CENTER.x, z: SW_TARN_CENTER.z, reach: 21, level: Math.max(waterLevel, base) + 0.55 };
    group.add(...scanned.dressing.build('sw', (name) => {
      if (name === 'basalt_columns_a') return createBasaltMaterial(pbr, { ...weather, name: `sw-${name}`, snow: 0.5, ash: 0.5 });
      if (name === 'basalt_arch_hero') return createBasaltMaterial(pbr, { ...weather, name: `sw-${name}`, snow: 0.3, ash: 0.4, splash, uvMetres: ARCH_UV, relief: 1.25 });
      if (name.startsWith('basalt_')) return createBasaltMaterial(pbr, { ...weather, name: `sw-${name}`, snow: 0.3, ash: 0.4, splash });
      return createScanMaterial(assets, name, { ...weather, name: `sw-${name}`, ...(name.startsWith('driftwood') || name === 'moss_cushion' ? { snow: 0, ash: 0 } : { snow: 0.35, ash: 0.35 }), splash });
    }, bandsOf));
    // The floor stones are dry and matt, not damp like the piers. They lie flat, low and against the moon, on the soft edge of
    // the shadow of the arch, and that edge is a fine pattern of lit and dark pixels. A damp top mirrors the moon to the eye forty
    // times as bright as the shade beside it, and drew this pattern as a grid of white dots. The program is the same.
    const stone = createBasaltMaterial(pbr, { ...weather, name: `sw-${FLOOR_ROCK}-floor`, snow: 0, ash: 0.4 });
    stone.roughness = FLOOR_ROUGH;
    materials.push(stone);
    for (const mesh of scanned.dressing.meshes) if (scanned.floor.has(mesh.geometry)) mesh.material = stone;
  }

  let live = true;
  return {
    group,
    stats: {
      get drawCalls() { return own.drawCalls + (scanned?.dressing.stats().drawCalls ?? 0); },
      get triangles() { return own.triangles + (scanned?.dressing.stats().triangles ?? 0); },
    },
    getObstacleZones: () => piers.map((zone) => ({ ...zone })),
    getSecondaryObstacleZones: () => secondary.map((zone) => ({ ...zone })),
    update(elapsed, auroraColor, auroraIntensity, eye) {
      clock.value = elapsed;
      // The same strength as the aurora light of the other surfaces.
      aurora.value.copy(auroraColor).multiplyScalar(clamp01(auroraIntensity) * 2.2);
      if (eye) scanned?.dressing.update(eye);
    },
    dispose() {
      if (!live) return;
      live = false;
      group.removeFromParent();
      group.clear();
      scanned?.dressing.dispose();
      for (const resource of [...geometries, ...materials, ...textures]) resource.dispose();
    },
  };
}
