import { type BufferGeometry, Group, InstancedMesh, Matrix4, MeshStandardMaterial, Quaternion, Vector3 } from 'three';
import type { AssetKit } from './AssetKit';
import type { Obstacle } from './IcelandTerrain';
import {
  brokenPipes, buildBasaltClusterGeometry, buildErraticBoulderGeometry, createBasaltMaterial, createScanMaterial, Dressing, dressingGround,
  type DressingInputs, type Form, inValleyAir,
} from './RidgeAssets';
import type { TerrainSampler } from './types';

/*
 * Worn outcrops of the old lava flow close every gap between the cliffs, the sea-stacks and the deep water. A walker meets
 * rock at the end of the land and never the bare backstops of `IcelandTerrain`. The places come from a search for the
 * shortest line around the walk, so no rock stands on a way or before a view, and without any one of them there is a gap.
 */

/** `columns` is a row of broken organ pipes, 10 m long. `moss` is one weathered block. */
export interface BoundaryRock {
  readonly kind: 'columns' | 'moss';
  readonly x: number;
  readonly z: number;
  /** Turn about the up axis. The long side of a row lies along (cos, -sin). */
  readonly yaw: number;
  /** Metres from the ground in its middle to its crown. */
  readonly high: number;
  /** Stretch along and across. */
  readonly long: number;
  readonly deep: number;
  /** Which broken crown it has. The last one is a mirror picture of the first. */
  readonly form: number;
}

type Row = readonly [x: number, z: number, yaw: number, high: number, long: number, deep: number, form: number];
const columns = (...[x, z, yaw, high, long, deep, form]: Row): BoundaryRock => ({ kind: 'columns', x, z, yaw, high, long, deep, form });
const moss = (x: number, z: number, yaw: number, high: number, wide: number): BoundaryRock => ({ kind: 'moss', x, z, yaw, high, long: wide, deep: wide, form: 0 });

export const BOUNDARY_ROCKS: readonly BoundaryRock[] = [
  // From the deep water at the headland to the cliff under the overlook.
  columns(122.8, -12.2, -0.93, 2.5, 1.06, 0.84, 0),
  columns(127.7, -7.3, -0.66, 2.9, 1.0, 0.88, 1),
  columns(132.6, -2.4, -0.87, 2.4, 1.08, 0.8, 2),
  columns(137.6, 2.6, -0.7, 3.1, 1.02, 0.83, 0),
  columns(142.5, 7.5, -0.84, 2.6, 1.05, 0.83, 1),
  // From the ridge to the sea-stacks, behind the dunes. The line bends, and no two rows stand at the same step or angle: a straight one
  // reads as a fence. A row may not move far, because the rows on both sides of it must not close its place without it.
  moss(99.9, 107.2, -2.1, 2.4, 1.14),
  moss(98.6, 107.7, 0.7, 2.25, 1.18),
  columns(92.8, 108.8, 0.14, 2.7, 1.02, 0.86, 2),
  columns(87.6, 108.6, 3.08, 2.35, 1.09, 0.8, 0),
  columns(79.7, 109.2, -0.44, 3.2, 1, 0.93, 1),
  columns(74.5, 109.2, 2.86, 2.55, 1.05, 0.84, 1),
  columns(67.7, 110.8, 2.82, 2.9, 0.99, 0.9, 2),
  columns(63.2, 111.2, -0.12, 2.3, 1.08, 0.79, 0),
  columns(55.4, 110.5, 0.06, 3.3, 1.03, 0.95, 2),
  columns(50.4, 109.3, -3.04, 2.75, 1, 0.83, 1),
  columns(44.4, 108.5, 0.18, 2.4, 1.1, 0.88, 0),
  columns(38.8, 108.1, 2.86, 3.05, 1.02, 0.8, 0),
  columns(31.9, 108.7, 0.03, 2.5, 1.05, 0.9, 1),
  // From the sea-stacks to the back of the arch. The ground falls toward the walker here, so low rocks still stand
  // over a walker, and their crowns stay under the skyline of every view through the arch.
  columns(-21.9, 99, 3.04, 2.5, 1.04, 0.85, 0),
  columns(-27.6, 98.4, 2.63, 2.3, 1.0, 0.82, 0),
  columns(-31.8, 94.2, 2.3, 2.2, 1.06, 0.86, 0),
  columns(-35.9, 90.1, 2.44, 2.4, 1.02, 0.82, 1),
  // A log of the storm beach ends between these blocks and the next row, at (-49.6, 88.4), and lies clear of both.
  moss(-45.3, 87.95, -2.4, 2.25, 1.14),
  moss(-46.85, 88.4, 0.4, 2.4, 1.2),
  moss(-47.85, 89.2, 1.9, 2.25, 1.15),
  columns(-53.25, 94.9, -2.2, 2.35, 1, 0.84, 2),
  columns(-56.7, 97.7, -2.44, 2.3, 1.06, 0.82, 1),
  columns(-62.1, 101.8, 0.44, 2.3, 1.03, 0.86, 0),
  columns(-67.3, 103, -3.04, 2.25, 1.05, 0.82, 2),
  columns(-74, 103, 2.7, 2.1, 1.02, 0.84, 0),
  columns(-78.7, 98.3, 2.42, 2.1, 1.06, 0.82, 2),
  columns(-82.7, 93.3, 2.04 + Math.PI, 2.1, 1.0, 0.86, 1),
  columns(-84, 87.2, 1.63, 2.1, 1.04, 0.82, 1),
  columns(-84, 80.5, 1.25, 2.3, 1.02, 0.85, 0),
  // From the headland in the south-west to the basalt stacks on the western shore.
  columns(-102, 47.7, 1.5, 2.7, 1.03, 0.86, 1),
  columns(-102, 41.2, 1.68, 2.4, 1.06, 0.82, 2),
  columns(-102, 34.6, 1.47, 2.9, 1.0, 0.87, 0),
  columns(-101.3, 28.3, 1.12, 2.5, 1.04, 0.84, 1),
  // From the stacks to the deep water.
  moss(-93, 7, 1.2, 2.4, 1.2),
  moss(-93.2, 5.6, -0.6, 2.25, 1.14),
  moss(-93.2, 4.2, 2.6, 2.5, 1.18),
  moss(-92.7, 2.9, 0.3, 2.3, 1.15),
];

/** Three circles for a row of pipes, in metres along it, and their radius. One circle for a block. All hold the body of the walker. */
const ROW = { along: [-3.2, 0, 3.2], radius: 2.3 } as const;
const BLOCK_RADIUS = 1.25;

/** The circles that stop the walker at one rock. */
export function rockZones({ kind, x, z, yaw }: BoundaryRock): Obstacle[] {
  if (kind === 'moss') return [{ x, z, radius: BLOCK_RADIUS }];
  return ROW.along.map((along) => ({ x: x + Math.cos(yaw) * along, z: z - Math.sin(yaw) * along, radius: ROW.radius }));
}

export const boundaryZones = (rocks: readonly BoundaryRock[] = BOUNDARY_ROCKS): Obstacle[] => rocks.flatMap(rockZones);

const UP = new Vector3(0, 1, 0);
const ROW_MODEL = 'basalt_columns_b';
const BLOCK_MODEL = 'rock_moss_a';
/** The pipes of the kit go on for 0.7 m under their foot. This much of it stays in the ground at the lowest side. */
const ROOT = 0.35;

/** The same rock in a mirror. A copy with a negative scale would turn its faces inside out. */
function mirrored(form: Form): Form {
  return form.map((source) => {
    const geometry = source.clone();
    for (const name of ['position', 'normal']) {
      const attribute = geometry.getAttribute(name);
      for (let i = 0; i < attribute.count; i++) attribute.setX(i, -attribute.getX(i));
    }
    const index = geometry.getIndex()!;
    for (let i = 0; i < index.count; i += 3) {
      const last = index.getX(i + 2);
      index.setX(i + 2, index.getX(i + 1));
      index.setX(i + 1, last);
    }
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    return geometry;
  });
}

/** Stands a shape on the ground, plumb, with its foot under the lowest ground around it and its crown at `rock.high`. */
function stand(ground: Pick<TerrainSampler, 'getHeight'>, rock: BoundaryRock, geometry: BufferGeometry, root: number): Matrix4 {
  const { x, z, yaw, high, long, deep } = rock;
  if (!geometry.boundingBox) geometry.computeBoundingBox();
  const { min, max } = geometry.boundingBox!;
  const [cos, sin] = [Math.cos(yaw), Math.sin(yaw)];
  let low = Infinity;
  for (let i = 0; i <= 8; i++) {
    for (let j = 0; j <= 4; j++) {
      const [a, b] = [(min.x + ((max.x - min.x) * i) / 8) * long, (min.z + ((max.z - min.z) * j) / 4) * deep];
      low = Math.min(low, ground.getHeight(x + cos * a + sin * b, z - sin * a + cos * b));
    }
  }
  const middle = ground.getHeight(x, z);
  const foot = Math.min(middle, low + root);
  return new Matrix4().compose(new Vector3(x, foot, z), new Quaternion().setFromAxisAngle(UP, yaw), new Vector3(long, (middle + high - foot) / max.y, deep));
}

export interface BoundaryRocksHandle {
  readonly group: Group;
  /** Gives each rock the mesh for its distance from the eye. */
  update(eye: Vector3): void;
  dispose(): void;
}

/** The rocks as things to see. Their circles are in the layout. Without the scanned set, plain columns and boulders stand there. */
export function createBoundaryRocks(terrain: Pick<TerrainSampler, 'getHeight'>, inputs: DressingInputs = {}, rocks: readonly BoundaryRock[] = BOUNDARY_ROCKS): BoundaryRocksHandle {
  const group = new Group();
  group.name = 'boundary-rocks';
  const { assets, pbr, climate, auroraLight } = inputs;
  const ground = dressingGround(terrain).drawn;
  const air = { ...(climate && { climate }), ...(auroraLight && { auroraLight }) };
  if (!assets || !pbr) {
    const plain = plainRocks(ground, air, rocks);
    group.add(...plain.meshes);
    return { group, update() {}, dispose: () => (plain.dispose(), group.clear()) };
  }

  const dressing = new Dressing(assets);
  const forms = crowns(assets);
  for (const rock of rocks) {
    if (rock.kind === 'moss') dressing.add(BLOCK_MODEL, stand(ground, rock, assets.get(BLOCK_MODEL).geometries[0]!, -0.12));
    else dressing.add(ROW_MODEL, stand(ground, rock, forms[rock.form]![0]!, ROOT), forms[rock.form]!);
  }
  const weather = { ...air, snow: 0.6, ash: 0.55 };
  group.add(...dressing.build(
    'boundary',
    (name) => (name === ROW_MODEL ? createBasaltMaterial(pbr, { ...weather, name: `boundary-${name}` }) : createScanMaterial(assets, name, { ...weather, name: `boundary-${name}` })),
    (name) => ({ fine: name === ROW_MODEL ? 18 : 8 }),
  ));
  return {
    group,
    update: (eye) => dressing.update(eye),
    dispose() {
      dressing.dispose();
      group.clear();
    },
  };
}

/** Two broken crowns, and the first one in a mirror. */
function crowns(assets: AssetKit): Form[] {
  const [first, second] = [brokenPipes(assets, ROW_MODEL, 7), brokenPipes(assets, ROW_MODEL, 31)];
  return [first, second, mirrored(first)];
}

function plainRocks(ground: Pick<TerrainSampler, 'getHeight'>, air: Pick<DressingInputs, 'climate' | 'auroraLight'>, rocks: readonly BoundaryRock[]) {
  const material = new MeshStandardMaterial({ name: 'boundary-plain', vertexColors: true, metalness: 0, roughness: 0.8 });
  if (air.climate) inValleyAir(material, air.climate, air.auroraLight);
  const shapes = { columns: buildBasaltClusterGeometry({ seed: 71, columns: 9 }), moss: buildErraticBoulderGeometry({ seed: 72 }) };
  const meshes = (['columns', 'moss'] as const).map((kind) => {
    const geometry = shapes[kind];
    geometry.computeBoundingBox();
    const { min, max } = geometry.boundingBox!;
    const wide = Math.min(max.x, -min.x, max.z, -min.z);
    // Each circle gets one cluster of its own.
    const matrices = rocks.filter((rock) => rock.kind === kind).flatMap((rock) => rockZones(rock).map(({ x, z, radius }) =>
      stand(ground, { ...rock, x, z, long: radius / wide, deep: radius / wide }, geometry, -0.1)));
    const mesh = new InstancedMesh(geometry, material, matrices.length);
    mesh.name = `boundary-plain-${kind}`;
    mesh.castShadow = mesh.receiveShadow = true;
    matrices.forEach((matrix, i) => mesh.setMatrixAt(i, matrix));
    mesh.computeBoundingSphere();
    return mesh;
  });
  return {
    meshes,
    dispose() {
      for (const mesh of meshes) {
        mesh.dispose();
        mesh.geometry.dispose();
      }
      material.dispose();
    },
  };
}
