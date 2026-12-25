import {
  BufferAttribute,
  BufferGeometry,
  DynamicDrawUsage,
  Group,
  InstancedMesh,
  LOD,
  type Material,
  Matrix4,
  Mesh,
  type MeshStandardMaterial,
  type Object3D,
  Quaternion,
  Sphere,
  type Texture,
  Vector3,
} from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { TerrainSampler } from './types';

/*
 * The scanned and sculpted meshes of public/models (tools/build_meshes.py), and the two ways to set them on the land:
 * loose things rest on it, shells are pressed into it. Metres, +Y up, the front of a mesh looks along +Z.
 */

type Ground = Pick<TerrainSampler, 'getHeight'>;

export interface AssetEntry {
  readonly name: string;
  readonly path: string;
  /** All levels of detail of one asset have the same group. */
  readonly group: string;
  readonly lod: number;
  readonly kind: 'cliff' | 'boulder' | 'driftwood' | 'flora' | 'basalt';
  /** How it goes on the land: `restOnTerrain`, `pressIntoCliff`, or one fixed place. */
  readonly place: 'rest' | 'press' | 'fixed';
  readonly triangles: number;
  readonly vertices: number;
  readonly bounds: { readonly min: readonly number[]; readonly max: readonly number[] };
  readonly bytes: number;
  readonly sha256: string;
  readonly textures: 'embedded' | 'none';
  /** The mesh that holds the textures for this one. */
  readonly materialFrom?: string;
  readonly anchor: string;
  readonly source: string;
  readonly license: string;
  readonly rest?: { readonly radiusX: number; readonly radiusZ: number; readonly sink: number };
  readonly press?: { readonly radius: number; readonly halfWidth: number; readonly height: number };
  /** Radians that a scanned shell leaned back from upright before its rim was laid on the XY plane. */
  readonly leanBack?: number;
  /** Metres for one UV unit. Only on the sculpted basalt, which takes tiling rock maps. */
  readonly uvMetres?: number;
  readonly passage?: { readonly halfWidth: number; readonly height: number };
}

export interface AssetManifest {
  readonly version: number;
  readonly totalBytes: number;
  readonly assets: readonly AssetEntry[];
}

/** One asset with its levels of detail, finest first. The kit owns the geometry and the material. */
export interface KitAsset {
  readonly name: string;
  readonly entries: readonly AssetEntry[];
  readonly geometries: readonly BufferGeometry[];
  /** The material of the finest level. All levels share its UVs. */
  readonly material: Material;
  /** A new object that changes its mesh with distance: `distances[i]` is where level i + 1 begins. */
  createLod(distances?: readonly number[], material?: Material): LOD;
}

export interface AssetKit {
  readonly manifest: AssetManifest;
  readonly names: readonly string[];
  get(name: string): KitAsset;
  dispose(): void;
}

const shaded = <T extends Mesh>(mesh: T): T => {
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
};

const texturesOf = (material: Material): Texture[] => {
  const { map, normalMap, roughnessMap, metalnessMap, aoMap } = material as MeshStandardMaterial;
  return [...new Set([map, normalMap, roughnessMap, metalnessMap, aoMap])].filter((t): t is Texture => !!t);
};

function release(geometry: BufferGeometry, material: Material): void {
  geometry.dispose();
  for (const texture of texturesOf(material)) {
    texture.dispose();
    // GLTFLoader decodes to bitmaps, which hold memory of their own.
    (texture.image as { close?: () => void } | undefined)?.close?.();
  }
  material.dispose();
}

export async function loadAssetKit(baseUrl = './models/'): Promise<AssetKit> {
  const base = baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  const answer = await fetch(`${base}manifest.json`);
  if (!answer.ok) throw new Error(`Model list ${base}manifest.json: ${answer.status}`);
  const manifest = (await answer.json()) as AssetManifest;

  const loader = new GLTFLoader();
  const results = await Promise.allSettled(
    manifest.assets.map(async (entry) => {
      const { scene } = await loader.loadAsync(base + entry.path);
      const mesh = scene.getObjectByProperty('isMesh', true) as Mesh<BufferGeometry, Material> | undefined;
      if (!mesh) throw new Error(`${entry.path} has no mesh`);
      mesh.geometry.name = entry.name;
      return { entry, geometry: mesh.geometry, material: mesh.material };
    }),
  );
  const loaded = results.flatMap((r) => (r.status === 'fulfilled' ? [r.value] : []));
  const failed = results.find((r) => r.status === 'rejected');
  if (failed) {
    for (const { geometry, material } of loaded) release(geometry, material);
    throw failed.reason;
  }

  const assets = new Map<string, KitAsset>();
  for (const name of new Set(manifest.assets.map((e) => e.group))) {
    const levels = loaded.filter((l) => l.entry.group === name).sort((a, b) => a.entry.lod - b.entry.lod);
    const geometries = levels.map((l) => l.geometry);
    const material = levels[0]!.material;
    for (const texture of texturesOf(material)) texture.anisotropy = 8;
    assets.set(name, {
      name,
      entries: levels.map((l) => l.entry),
      geometries,
      material,
      createLod(distances = [45], own = material) {
        const lod = new LOD();
        lod.name = name;
        geometries.forEach((geometry, i) => {
          const from = i === 0 ? 0 : distances[i - 1];
          if (from !== undefined) lod.addLevel(shaded(new Mesh(geometry, own)), from, 0.08);
        });
        return lod;
      },
    });
  }

  return {
    manifest,
    names: [...assets.keys()],
    get(name) {
      const asset = assets.get(name);
      if (!asset) throw new Error(`No model "${name}". There are: ${[...assets.keys()].join(', ')}`);
      return asset;
    },
    dispose: () => loaded.forEach((l) => release(l.geometry, l.material)),
  };
}

// ---------------------------------------------------------------------------------------------
// Placement
// ---------------------------------------------------------------------------------------------

export interface Pose {
  readonly position: Vector3;
  readonly quaternion: Quaternion;
  /** `position`, `quaternion` and the `scale` option in one. */
  readonly matrix: Matrix4;
}

export interface RestPose extends Pose {
  /** Turn about the up axis that won, before the tilt. */
  readonly yaw: number;
  /** How far the ground under the footprint differs from a plane. A large value means a bad place. */
  readonly unevenness: number;
}

export interface PressPose extends Pose {
  /** Way out of the rock. */
  readonly normal: Vector3;
  /** Rise over run of the slope under the shell. Below about 0.8 a cliff looks wrong. */
  readonly slope: number;
}

const TAU = Math.PI * 2;
const BEARINGS = 9;
const UP = new Vector3(0, 1, 0);

/** A turn that depends on the place alone, so that the same land always gets the same rocks. */
const turnAt = (x: number, z: number): number => {
  const h = Math.sin(x * 127.1 + z * 311.7) * 43758.5453;
  return (h - Math.floor(h)) * TAU;
};

/** Even steps from -1 to 1, both ends included. */
const steps = (count: number) => Array.from({ length: count }, (_, i) => (i / (count - 1)) * 2 - 1);

/** Steps close enough together, for a side of this length, to see the bumps that a walker sees. */
const closeSteps = (metres: number, apart: number) => steps(Math.min(41, Math.max(9, Math.ceil(metres / apart) + 1)));

/** The plane that fits best: middle height and the rise along both axes. The points must lie evenly around the middle. */
function fitPlane(points: readonly (readonly [a: number, b: number, y: number])[]): [middle: number, alongA: number, alongB: number] {
  let [sum, aa, bb, ay, by] = [0, 0, 0, 0, 0];
  for (const [a, b, y] of points) {
    sum += y;
    aa += a * a;
    bb += b * b;
    ay += a * y;
    by += b * y;
  }
  return [sum / points.length, ay / aa, by / bb];
}

const poseOf = (position: Vector3, quaternion: Quaternion, scale: number): Pose => ({
  position,
  quaternion,
  matrix: new Matrix4().compose(position, quaternion, new Vector3(scale, scale, scale)),
});

export interface RestOptions {
  /** First of the nine bearings, radians. Left out, it comes from the place. */
  yaw?: number;
  /** Radians. A loose thing on a steeper slope stays this flat and digs its uphill side in. */
  maxTilt?: number;
  /** Goes into `matrix` alone. The radii are metres in the world. */
  scale?: number;
}

/**
 * Lays a loose thing (boulder, driftwood, ledge) on the ground. Nine bearings are tried. The one with the flattest bed
 * wins, and among equal ones that where the long side lies across the slope. The thing tilts with its bed, then goes
 * down until no point of its underside, corners included, stands clear of the ground, and by `sinkRatio` of the smaller
 * radius more. The mesh must have the lowest point of its footprint at its origin.
 */
export function restOnTerrain(
  terrain: Ground, x: number, z: number, radiusX: number, radiusZ: number, sinkRatio: number,
  { yaw: first = turnAt(x, z), maxTilt = 0.75, scale = 1 }: RestOptions = {},
): RestPose {
  const grid = steps(7).flatMap((a) => steps(7).map((b) => [a * radiusX, b * radiusZ] as const));
  let best = { cost: Infinity, yaw: 0, a: 0, b: 0, middle: 0, unevenness: 0 };
  for (let i = 0; i < BEARINGS; i++) {
    const yaw = first + (i / BEARINGS) * TAU;
    const [c, s] = [Math.cos(yaw), Math.sin(yaw)];
    const bed = grid.map(([a, b]) => [a, b, terrain.getHeight(x + a * c + b * s, z - a * s + b * c)] as const);
    const [middle, a, b] = fitPlane(bed);
    const off = bed.map(([p, q, y]) => y - middle - a * p - b * q);
    const unevenness = Math.max(...off) - Math.min(...off);
    const cost = unevenness + 0.35 * Math.abs(radiusX >= radiusZ ? a * radiusX : b * radiusZ);
    if (cost < best.cost) best = { cost, yaw, a, b, middle, unevenness };
  }

  const steep = Math.hypot(best.a, best.b);
  const share = steep > Math.tan(maxTilt) ? Math.tan(maxTilt) / steep : 1;
  const turn = new Quaternion().setFromAxisAngle(UP, best.yaw);
  const up = new Vector3(-best.a * share, 1, -best.b * share).normalize().applyQuaternion(turn);
  const quaternion = new Quaternion().setFromUnitVectors(UP, up).multiply(turn);

  // The tilt moves the corners, so the gap is measured where they really are. The finer grid also sees between them.
  let gap = -Infinity;
  const at = new Vector3();
  const inner = closeSteps(radiusZ * 2, 0.2);
  for (const a of closeSteps(radiusX * 2, 0.2)) {
    for (const b of inner) {
      at.set(a * radiusX, 0, b * radiusZ).applyQuaternion(quaternion);
      gap = Math.max(gap, best.middle + at.y - terrain.getHeight(x + at.x, z + at.z));
    }
  }
  const position = new Vector3(x, best.middle - gap - Math.max(0, sinkRatio) * Math.min(radiusX, radiusZ), z);
  return { ...poseOf(position, quaternion, scale), yaw: best.yaw, unevenness: best.unevenness };
}

export interface PressOptions {
  /** Half the width and the full height of the shell, metres in the world. Left out, both come from `radius`. */
  halfWidth?: number;
  height?: number;
  /** 1 lies back on the slope. 0 stands upright, as a wall that the slope runs into. */
  lean?: number;
  /** Radians about the way out of the rock, so that copies of one shell do not look alike. */
  roll?: number;
  scale?: number;
}

/**
 * Presses a shell (scanned cliff, organ pipes) into a steep slope. (x, z) is where the middle of the shell goes. The
 * front looks out of the rock, down the steepest way. Then the shell goes back into the slope until its whole z = 0
 * plane, where the rim lies, is at least `embedDepth` under the ground, so no edge and no back side can show.
 * The mesh must have the middle of its lower edge at its origin.
 */
export function pressIntoCliff(
  terrain: Ground, x: number, z: number, embedDepth: number, radius: number,
  { halfWidth = radius, height = radius * 2, lean = 1, roll = 0, scale = 1 }: PressOptions = {},
): PressPose {
  // The slope at large, from two rings of bearings. One steep stone under the middle must not turn the whole cliff.
  const rings = [0.5, 1].flatMap((share) =>
    Array.from({ length: BEARINGS }, (_, i) => {
      const angle = (i / BEARINGS) * TAU;
      const [a, b] = [Math.cos(angle) * radius * share, Math.sin(angle) * radius * share];
      return [a, b, terrain.getHeight(x + a, z + b)] as const;
    }),
  );
  const [, riseX, riseZ] = fitPlane(rings);
  const slope = Math.hypot(riseX, riseZ);
  const downhill = slope > 1e-6 ? new Vector3(-riseX / slope, 0, -riseZ / slope) : new Vector3(0, 0, 1);

  const tilt = Math.atan(slope); // 0 on flat ground, a quarter turn on a wall
  const back = (Math.PI / 2 - tilt) * Math.min(1, Math.max(0, lean));
  const front = downhill.clone().multiplyScalar(Math.cos(back)).addScaledVector(UP, Math.sin(back));
  const across = new Vector3().crossVectors(UP, downhill);
  const upward = new Vector3().crossVectors(front, across);
  const quaternion = new Quaternion()
    .setFromAxisAngle(front, roll)
    .multiply(new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(across, upward, front)));

  const rows = closeSteps(height, 0.5);
  const plane = closeSteps(halfWidth * 2, 0.5).flatMap((a) =>
    rows.map((b) => new Vector3(a * halfWidth, (b * height) / 2, 0).applyQuaternion(quaternion)),
  );
  const flat = Math.cos(tilt);
  const middle = new Vector3(x, terrain.getHeight(x, z), z);
  /** Metres that the shallowest point of the plane still lacks, square to the slope. */
  const lack = () => {
    let most = -Infinity;
    for (const p of plane) {
      const depth = (terrain.getHeight(middle.x + p.x, middle.z + p.z) - middle.y - p.y) * flat;
      most = Math.max(most, embedDepth - depth);
    }
    return most;
  };
  let missing = lack();
  for (let i = 0; i < 24 && missing > 1e-3; i++) {
    const before = missing;
    middle.addScaledVector(front, -missing);
    missing = lack();
    // Over a sharp crest the back of the hill comes nearer. From there the only way into the rock is down.
    if (missing > before * 0.9) break;
  }
  if (missing > 0) middle.y -= missing / flat;

  const position = middle.addScaledVector(new Vector3(0, 1, 0).applyQuaternion(quaternion), -height / 2);
  return { ...poseOf(position, quaternion, scale), normal: front, slope };
}

/** The place of `basalt_arch_hero`: the same middle and the same way through as the arch of SouthwestLandmark.ts. */
export const SW_ARCH_ANCHOR = { x: -65.2, z: 80.6, yaw: -Math.atan2(0.4384, 0.8988) } as const;

/** Stands the arch with its y = 0 on the highest sand in the passage, 6 m along the span and 4 m along the way. */
export function placeSouthwestArch(terrain: Ground): Pose {
  const { x, z, yaw } = SW_ARCH_ANCHOR;
  const quaternion = new Quaternion().setFromAxisAngle(UP, yaw);
  let base = -Infinity;
  const at = new Vector3();
  for (let u = -3; u <= 3; u++) {
    for (let w = -2; w <= 2; w++) {
      at.set(u, 0, w).applyQuaternion(quaternion);
      base = Math.max(base, terrain.getHeight(x + at.x, z + at.z));
    }
  }
  return poseOf(new Vector3(x, base, z), quaternion, 1);
}

// ---------------------------------------------------------------------------------------------
// Many copies
// ---------------------------------------------------------------------------------------------

/**
 * One draw call holds many copies, but a camera can only skip a whole call. A stock that lies all over the land is thus cut
 * into tiles. The chance that a tile is in view grows with its radius, so a cut saves triangles times metres of radius. It is
 * made only where it saves more than this, because each tile is one more draw call, and one more in each shadow map.
 */
const TILE_WORTH = 500_000;
/** The same for small things that only the main camera draws, in no mirror and no shadow map. */
export const DETAIL_TILE_WORTH = 200_000;

/** Cuts things into tiles over the land: the numbers of the things in each tile. Each thing is in exactly one, and keeps its order. */
export function tilesOf(places: readonly { readonly x: number; readonly z: number }[], triangles: (i: number) => number, worth = TILE_WORTH): number[][] {
  /** For each count of things from the front: their triangles times the radius of the box around them. */
  const costs = (mine: readonly number[]) => {
    let [x0, x1, z0, z1, sum] = [Infinity, -Infinity, Infinity, -Infinity, 0];
    return mine.map((i) => {
      const { x, z } = places[i]!;
      [x0, x1, z0, z1, sum] = [Math.min(x0, x), Math.max(x1, x), Math.min(z0, z), Math.max(z1, z), sum + triangles(i)];
      return (sum * Math.hypot(x1 - x0, z1 - z0)) / 2;
    });
  };
  const cut = (mine: number[]): number[][] => {
    let [most, best] = [worth, null as number[][] | null];
    for (const axis of ['x', 'z'] as const) {
      const line = [...mine].sort((a, b) => places[a]![axis] - places[b]![axis] || a - b);
      const [front, back] = [costs(line), costs([...line].reverse())];
      for (let k = 1; k < line.length; k++) {
        const saved = front.at(-1)! - front[k - 1]! - back[line.length - k - 1]!;
        if (saved > most) [most, best] = [saved, [line.slice(0, k), line.slice(k)]];
      }
    }
    return best ? best.flatMap(cut) : [mine.sort((a, b) => a - b)];
  };
  return cut(places.map((_, i) => i));
}

/** The number of triangles in a mesh. */
export const trianglesOf = (geometry: BufferGeometry): number => (geometry.getIndex() ?? geometry.getAttribute('position')).count / 3;

/** A sphere around all of these spheres. */
function sphereAround(balls: readonly Sphere[]): Sphere {
  const [low, high] = [new Vector3(Infinity, Infinity, Infinity), new Vector3(-Infinity, -Infinity, -Infinity)];
  const at = new Vector3();
  for (const { center, radius } of balls) {
    low.min(at.copy(center).subScalar(radius));
    high.max(at.copy(center).addScalar(radius));
  }
  const center = low.add(high).multiplyScalar(0.5);
  return new Sphere(center, balls.reduce((most, ball) => Math.max(most, center.distanceTo(ball.center) + ball.radius), 0));
}

/** The sphere for culling: it holds every copy of each of these shapes, whichever of them is drawn at the moment. */
export function sphereOfCopies(geometries: readonly BufferGeometry[], matrices: readonly Matrix4[]): Sphere {
  return sphereAround(geometries.flatMap((geometry) => {
    if (!geometry.boundingSphere) geometry.computeBoundingSphere();
    return matrices.map((m) => geometry.boundingSphere!.clone().applyMatrix4(m));
  }));
}

/** Balls as x, y, z and radius, four numbers for each copy that a mesh draws now. */
export type Balls = Float64Array;

const ballsOf = new WeakMap<Object3D, Balls>();
const ball = new Sphere();
const IDENTITY = new Matrix4();
/** Room for rounding: the graphics card works with fewer digits. A share of the radius, and metres. */
const BALL_ROOM = [1.0001, 0.001] as const;

/** The ball around each copy, whichever of these shapes it has at the moment. `sway` is how far a shader moves its corners. */
export function ballsOfCopies(geometries: readonly BufferGeometry[], matrices: readonly Matrix4[], sway = 0): Balls {
  return Float64Array.from(matrices.flatMap((matrix) => {
    const { center, radius } = sphereOfCopies(geometries, [matrix]);
    return [center.x, center.y, center.z, radius + sway];
  }));
}

/** The balls of these copies only, in this order. */
export const someBalls = (balls: Balls, which: readonly number[]): Balls => Float64Array.from(which.flatMap((i) => [...balls.subarray(i * 4, i * 4 + 4)]));

/** The balls of the copies that this mesh draws now, if it is one of `cullByCopy`. */
export const copyBalls = (mesh: Object3D): Balls | undefined => ballsOf.get(mesh);

/**
 * Lets a camera skip a mesh when no copy in it is in view. One sphere around copies that lie along a shore is mostly empty
 * land, and a view that only met this land drew them all. Nothing in view is lost. Call it again when the copies change.
 */
export function cullByCopy<T extends Mesh>(mesh: T, balls: Balls): T {
  if (!ballsOf.has(mesh)) {
    mesh.intersectsFrustum = (frustum) => {
      if (!frustum.intersectsObject(mesh)) return false;
      const own = ballsOf.get(mesh)!;
      const moved = !mesh.matrixWorld.equals(IDENTITY);
      for (let i = 0; i < own.length; i += 4) {
        ball.center.set(own[i]!, own[i + 1]!, own[i + 2]!);
        ball.radius = own[i + 3]! * BALL_ROOM[0] + BALL_ROOM[1];
        if (frustum.intersectsSphere(moved ? ball.applyMatrix4(mesh.matrixWorld) : ball)) return true;
      }
      return false;
    };
  }
  ballsOf.set(mesh, balls);
  return mesh;
}

/** The copies of one stock, cut into tiles. Most copies are far away, so the coarsest of its shapes says what a copy costs. */
export function tilesOfCopies(shapes: readonly BufferGeometry[], matrices: readonly Matrix4[], worth = TILE_WORTH): number[][] {
  const triangles = trianglesOf(shapes.at(-1)!);
  return tilesOf(matrices.map(({ elements: m }) => ({ x: m[12]!, z: m[14]! })), () => triangles, worth);
}

/**
 * Cuts one merged mesh into tiles. `counts` has the number of corners in the index of each merged part, in their order. The
 * tiles share the buffers of the corners, so only their indices are new. `balls` has one ball for each part in a tile.
 */
export function tilesOfMerged(merged: BufferGeometry, counts: readonly number[]): { geometry: BufferGeometry; balls: Balls }[] {
  const index = merged.getIndex();
  const position = merged.getAttribute('position');
  let from = 0;
  const parts = counts.map((count) => {
    const corners = Array.from({ length: count }, (_, k) => (index ? index.getX(from + k) : from + k));
    from += count;
    const ball = new Sphere().setFromPoints(corners.map((v) => new Vector3().fromBufferAttribute(position, v)));
    return { corners, ball };
  });
  const tiles = tilesOf(parts.map(({ ball }) => ball.center), (i) => counts[i]! / 3);
  const balls = Float64Array.from(parts.flatMap(({ ball: { center, radius } }) => [center.x, center.y, center.z, radius]));
  if (tiles.length === 1) return [{ geometry: merged, balls }];
  return tiles.map((tile) => {
    const geometry = new BufferGeometry();
    geometry.name = merged.name;
    for (const [name, attribute] of Object.entries(merged.attributes)) geometry.setAttribute(name, attribute);
    const corners = tile.flatMap((i) => parts[i]!.corners);
    geometry.setIndex(new BufferAttribute(position.count > 65535 ? new Uint32Array(corners) : new Uint16Array(corners), 1));
    geometry.boundingSphere = sphereAround(tile.map((i) => parts[i]!.ball));
    return { geometry, balls: someBalls(balls, tile) };
  });
}

interface LodTile {
  readonly near: InstancedMesh;
  readonly far?: InstancedMesh;
}

export interface InstancedLod extends LodTile {
  /** Add this to the scene. */
  readonly group: Group;
  /** All tiles. `near` and `far` are the meshes of the first one, which is the only one for a small stock. */
  readonly tiles: readonly LodTile[];
  /** Gives each copy the mesh for its distance. Writes to the graphics card only when a copy changes. */
  update(eye: Vector3): void;
  /** Frees the instance buffers. Geometry and material stay with their owner. */
  dispose(): void;
}

/** Copies of one asset in at most two draw calls for each tile of the land. Without `lod1` all copies stay on the fine mesh. */
export function createInstancedLod(
  lod0: BufferGeometry, lod1: BufferGeometry | undefined, matrices: readonly Matrix4[], material: Material | Material[], distance = 45,
): InstancedLod {
  const group = new Group();
  const shapes = lod1 ? [lod0, lod1] : [lod0];
  const tiles = tilesOfCopies(shapes, matrices).map((mine) => {
    const own = mine.map((i) => matrices[i]!);
    const sphere = sphereOfCopies(shapes, own);
    const balls = ballsOfCopies(shapes, own);
    const make = (geometry: BufferGeometry, level: number) => {
      const mesh = shaded(new InstancedMesh(geometry, material, own.length));
      mesh.name = `${lod0.name || 'instances'}-${level}`;
      if (lod1) mesh.instanceMatrix.setUsage(DynamicDrawUsage);
      mesh.boundingSphere = sphere.clone();
      group.add(mesh);
      return mesh;
    };
    const near = make(lod0, 0);
    const far = lod1 && make(lod1, 1);

    const places = own.map((m) => new Vector3().setFromMatrixPosition(m));
    const isFar = own.map(() => false);
    const write = () => {
      const count = [0, 0];
      own.forEach((m, i) => (isFar[i] ? far! : near).setMatrixAt(count[isFar[i] ? 1 : 0]!++, m));
      [near, far].forEach((mesh, level) => {
        if (!mesh) return;
        mesh.count = count[level]!;
        cullByCopy(mesh, someBalls(balls, own.flatMap((_, i) => (isFar[i] === (level === 1) ? [i] : []))));
        mesh.visible = mesh.count > 0;
        mesh.instanceMatrix.needsUpdate = true;
      });
    };
    write();
    const update = (eye: Vector3) => {
      let changed = false;
      places.forEach((place, i) => {
        // A little slack, so that a walker at the limit does not make a rock flicker between its two shapes.
        const next = place.distanceTo(eye) > distance * (isFar[i] ? 0.94 : 1.06);
        if (next === isFar[i]) return;
        isFar[i] = next;
        changed = true;
      });
      if (changed) write();
    };
    return { near, ...(far ? { far } : {}), update };
  });

  const { near, far } = tiles[0]!;
  return {
    group,
    near,
    ...(far ? { far } : {}),
    tiles,
    update(eye) {
      if (lod1) for (const tile of tiles) tile.update(eye);
    },
    dispose() {
      for (const tile of tiles) {
        tile.near.dispose();
        tile.far?.dispose();
      }
    },
  };
}
