import {
  Box3,
  BufferAttribute,
  type BufferGeometry,
  DataTexture,
  FloatType,
  Group,
  type IUniform,
  LinearFilter,
  LinearMipmapLinearFilter,
  LOD,
  type Matrix4,
  Mesh,
  type MeshStandardMaterial,
  NoColorSpace,
  RGBAFormat,
  Texture,
  Vector3,
  Vector4,
} from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { ClimateUniforms } from '../engine/LightTransport';
import { SKY_REFLECTION_GLSL } from './AuroraSky';
import { CYCLE } from './auroraTimeline';
import { type IcelandTerrain, mountainHeight } from './IcelandTerrain';
import { natureMaterial } from './natureMaterial';
import { smoothstep } from './noise';
import { type PbrTextureSet, TERRAIN_LAYERS } from './PbrTextures';
import { LAYER_GAIN } from './TerrainMesh';

/*
 * Six real mountains of Iceland around the basin, from 2 m satellite relief (tools/build_mountains.py, CC-BY 4.0).
 * The meshes carry the outline. All relief, each gully, fan and lava bed comes from two maps for each mountain:
 *
 *   gnorm   rg x and z of the WORLD normal, b open sky, a 1 where the moon shines and 0 in the shadow of the mountain
 *   geo     r gullies, g talus and scree, b shelves of lava beds, a shelter from the west-north-west wind
 *
 * The normals, the moon shadow and the heights are baked for one place in the world, so never move or turn a mesh.
 * The mountains stand on the plain without the painted peaks of IcelandTerrain. `suppressMask` says how much of those
 * goes, and `heightUnderMassifs` is the ground that is left.
 */

export interface MassifFile {
  readonly file: string;
  readonly bytes: number;
  readonly sha256: string;
}
export interface MassifLod extends MassifFile {
  readonly triangles: number;
  readonly vertices: number;
}
export interface MassifMap extends MassifFile {
  readonly size: readonly [number, number];
}
export interface MassifEntry {
  readonly name: string;
  readonly landform: string;
  readonly reference: string;
  readonly source: { readonly tiles: readonly string[]; readonly centre: { readonly lat: number; readonly lon: number } };
  /** Middle of the mesh in the world. The heights of the mesh are world heights, so y is 0. */
  readonly position: readonly [number, number, number];
  readonly rotationY: number;
  /** Metres across and deep. */
  readonly size: readonly [number, number];
  readonly top: number;
  readonly skirt: number;
  /** Snow line in metres, strength of lava beds, snow in gullies, bareness of the scree. */
  readonly uMassifStyle: readonly [number, number, number, number];
  readonly lods: readonly MassifLod[];
  readonly gnorm: MassifMap;
  readonly geo: MassifMap;
}
export interface MassifManifest {
  readonly version: 1;
  readonly source: { readonly dataset: string; readonly license: string; readonly licenseUrl: string; readonly attribution: string };
  /** The moon that the shadows are baked for: MOON_DIRECTION of LightTransport. */
  readonly moonDirection: readonly [number, number, number];
  readonly wind: readonly [number, number];
  readonly bytes: number;
  readonly massifs: readonly MassifEntry[];
}

export interface LoadedMassif {
  readonly entry: MassifEntry;
  /** From fine to coarse. */
  readonly geometries: readonly BufferGeometry[];
  readonly gnorm: Texture;
  readonly geo: Texture;
}
export interface LoadedMassifs {
  readonly manifest: MassifManifest;
  readonly massifs: readonly LoadedMassif[];
  /** Fetches the maps again. Needed after a restored WebGL context: no copy stays in main memory. */
  reload(): Promise<void>;
  dispose(): void;
}

const MANIFEST = 'mountains_manifest.json';
/** Maps decoded at the same time. One of 4096 x 2048 takes 32 MB. */
const PARALLEL = 3;

async function get(url: string): Promise<Response> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Mountains ${url}: HTTP ${response.status}`);
  return response;
}

function dataMap(name: string): Texture {
  const texture = new Texture();
  texture.name = name;
  texture.colorSpace = NoColorSpace;
  texture.magFilter = LinearFilter;
  texture.minFilter = LinearMipmapLinearFilter;
  texture.anisotropy = 8; // Three.js lowers it to what the device has
  texture.flipY = false; // the first row is v = 0, as in glTF
  texture.premultiplyAlpha = false;
  // The picture is on the graphics card now. The decoded copy would keep up to 32 MB.
  texture.onUpdate = () => (texture.image as ImageBitmap | null)?.close?.();
  return texture;
}

/** Alpha holds data, not coverage, so the bitmap is decoded without a multiplication by it. */
async function fill(texture: Texture, url: string, [width, height]: readonly [number, number], unwanted: () => boolean): Promise<void> {
  const bitmap = await createImageBitmap(await (await get(url)).blob(), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
  if (unwanted()) return bitmap.close(); // freed while this one was on its way
  if (bitmap.width !== width || bitmap.height !== height) {
    bitmap.close();
    throw new Error(`Mountains ${url}: ${bitmap.width}x${bitmap.height}, expected ${width}x${height}`);
  }
  texture.image = bitmap;
  texture.needsUpdate = true;
}

async function eachOf<T>(items: readonly T[], work: (item: T) => Promise<void>): Promise<void> {
  let next = 0;
  const run = async (): Promise<void> => {
    for (let item = items[next++]; item !== undefined; item = items[next++]) await work(item);
  };
  const results = await Promise.allSettled(Array.from({ length: PARALLEL }, () => run().catch((error: unknown) => {
    next = items.length;
    throw error;
  })));
  for (const result of results) if (result.status === 'rejected') throw result.reason;
}

async function readGeometry(loader: GLTFLoader, url: string): Promise<BufferGeometry> {
  const { scene } = await loader.parseAsync(await (await get(url)).arrayBuffer(), '');
  let found: BufferGeometry | null = null;
  scene.traverse((node) => {
    if (node instanceof Mesh) found = node.geometry as BufferGeometry;
  });
  if (!found) throw new Error(`Mountains ${url}: no mesh`);
  return found;
}

/** Loads the manifest, every mesh and every map. If one file fails, everything is freed and the promise rejects. */
export async function loadMountainMassifs(baseUrl = `${import.meta.env.BASE_URL}mountains/`): Promise<LoadedMassifs> {
  const base = baseUrl === '' || baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  const manifest = (await (await get(base + MANIFEST)).json()) as MassifManifest;
  if (manifest.version !== 1) throw new Error(`Mountains: version ${String(manifest.version)} is unknown`);
  const loader = new GLTFLoader();
  const massifs = manifest.massifs.map((entry) => ({
    entry,
    geometries: [] as BufferGeometry[],
    gnorm: dataMap(`${entry.name}-gnorm`),
    geo: dataMap(`${entry.name}-geo`),
  }));
  let disposed = false;
  const dispose = (): void => {
    disposed = true;
    for (const { geometries, gnorm, geo } of massifs) {
      for (const geometry of geometries) geometry.dispose();
      for (const texture of [gnorm, geo]) {
        texture.dispose();
        (texture.image as ImageBitmap | null)?.close?.();
      }
    }
  };
  const maps = massifs.flatMap(({ entry, gnorm, geo }) => [[gnorm, entry.gnorm], [geo, entry.geo]] as const);
  const reload = (): Promise<void> => eachOf(maps, async ([texture, { file, size }]) => {
    if (!disposed) await fill(texture, base + file, size, () => disposed);
  });
  try {
    await Promise.all([
      reload(),
      ...massifs.map(async ({ entry, geometries }) => {
        geometries.push(...(await Promise.all(entry.lods.map(({ file }) => readGeometry(loader, base + file)))));
      }),
    ]);
  } catch (error) {
    dispose();
    throw error;
  }
  return { manifest, massifs, reload, dispose };
}

// ---------------------------------------------------------------------------------------------------------
// The ground under them

/** No painted peak of IcelandTerrain is nearer to (0, -30) than this. */
const PEAKS_FROM = 225;
/** Share of the painted peaks that goes between the massifs. The rest stays as low, dark foothills. */
const BETWEEN = 0.8;
const FEATHER = 60; // metres past the rim of a massif

export type SuppressMask = (x: number, z: number) => number;

/** How much of the painted mountains goes at a place: 0 in the basin, 1 under a massif, 0.8 between them. */
export function createSuppressMask({ massifs }: Pick<MassifManifest, 'massifs'>): SuppressMask {
  const boxes = massifs.map(({ position, rotationY, size }) => ({
    x: position[0], z: position[2], cos: Math.cos(rotationY), sin: Math.sin(rotationY), wide: size[0] / 2, deep: size[1] / 2,
  }));
  return (x, z) => {
    let share = BETWEEN;
    for (const box of boxes) {
      const [dx, dz] = [x - box.x, z - box.z];
      const across = Math.max(0, Math.abs(dx * box.cos - dz * box.sin) - box.wide);
      const along = Math.max(0, Math.abs(dx * box.sin + dz * box.cos) - box.deep);
      share = Math.max(share, BETWEEN + (1 - BETWEEN) * smoothstep(FEATHER, 0, Math.hypot(across, along)));
    }
    return share * smoothstep(PEAKS_FROM - 25, PEAKS_FROM, Math.hypot(x, z + 30));
  };
}

/** The ground with the painted peaks, and the erosion that was baked into them, taken down by `mask`. */
export function heightUnderMassifs(terrain: IcelandTerrain, mask: SuppressMask, x: number, z: number): number {
  const height = terrain.getHeight(x, z);
  const share = mask(x, z);
  if (share <= 0) return height;
  const peak = mountainHeight(x, z);
  // The erosion of the peaks goes with them. Where there is no peak, the carved ground stays.
  const carved = (terrain.eroded?.sampleDeltaHeight(x, z) ?? 0) * smoothstep(0, 6, peak);
  return height - share * (peak + carved);
}

// ---------------------------------------------------------------------------------------------------------
// Rock, scree and snow

/**
 * Looks that hold the light of the veils: around the horizon, and how far a look goes out for its height. A flank turns a
 * look by a quarter of its normal, so the way out is 0.75 to 1.25.
 */
const VEIL_LOOKS = { around: 256, lengths: 8, from: 0.75, to: 1.25 } as const;
const veilLength = (j: number) => VEIL_LOOKS.from + ((VEIL_LOOKS.to - VEIL_LOOKS.from) * j) / (VEIL_LOOKS.lengths - 1);
/** The last column is the first one again. */
const VEIL_COLUMNS = VEIL_LOOKS.around + 1;
/** Seconds of the cycle after which a look is too old to be seen, and looks that every frame renews. */
const VEIL_AGE = 1;
const VEIL_EACH = 6;
/** Height of each look over its way along the ground. */
const VEIL_RISE = 0.36;

/** The numbers of a constant in the shader of the sky, so that both always tell of the same veils. */
function skyNumbers(name: string): number[] {
  const found = new RegExp(`const (?:float|vec[34]) ${name}(?:\\[ \\d+ \\])? = ([^;]+);`).exec(SKY_REFLECTION_GLSL);
  if (!found) throw new Error(`The sky has no ${name}`);
  return [...found[1]!.replace(/vec[34](?:\[ \d+ \])?/g, '').matchAll(/-?\d+(?:\.\d+)?/g)].map(Number);
}

const TAU = 6.28318531;
/** Four long steps from 90 to 290 km. */
const VEIL_KM = [0, 0.25, 0.5, 0.75, 1].map((f) => 90 + 200 * f * (0.4 + 0.6 * f));

/**
 * The aurora over a mountain, as its snow sees it: the great veils of the sky in one soft look, with no ribbon and no
 * ray. It takes the paths, folds and colours of the veils from the sky itself, so rose snow lies under rose light and
 * green snow under green light, at every second of the cycle.
 *
 * The light depends on the way of a look alone, so the processor works it out for a few hundred of them and the vertices
 * read between those. The loop over all veils in the vertex stage made the graphics driver build a very long program.
 */
export class MassifVeils {
  readonly texture: DataTexture;
  readonly uniforms: { readonly tMassifVeils: IUniform<DataTexture> };
  private readonly light = new Float32Array(VEIL_COLUMNS * VEIL_LOOKS.lengths * 4);
  /** `uTime`, `uEnergy` and `uCrimson` of each column when it was made. */
  private readonly made = new Float64Array(VEIL_LOOKS.around * 3).fill(NaN);
  private next = 0;
  private stale = true;
  /** What does not change with time, for each look, veil and step: reach, x, the still part of d, and both folds as sine and cosine. */
  private readonly still: Float64Array;
  private readonly path = skyNumbers('VEIL_PATH');
  private readonly body = skyNumbers('VEIL_BODY');
  private readonly tone = skyNumbers('VEIL_TONE');
  private readonly colours = ['MAGENTA', 'ROSE', 'GREEN', 'TEAL', 'VIOLET'].map(skyNumbers) as [number[], number[], number[], number[], number[]];

  constructor(private readonly sky: Record<string, IUniform>) {
    const { around, lengths } = VEIL_LOOKS;
    const { path, body } = this;
    const fold = skyNumbers('VEIL_FOLD');
    const [earth, lean] = [skyNumbers('EARTH')[0]!, skyNumbers('LEAN')[0]!];
    const still: number[] = [];
    for (let i = 0; i < around; i++) {
      for (let j = 0; j < lengths; j++) {
        const angle = (i / around - 0.5) * TAU;
        const wide = veilLength(j);
        const all = Math.hypot(wide, VEIL_RISE);
        const [east, rise, south] = [(Math.cos(angle) * wide) / all, VEIL_RISE / all, (Math.sin(angle) * wide) / all];
        for (let v = 0; v < path.length; v += 4) {
          const own = body[v + 3]!;
          for (const km of VEIL_KM) {
            const reach = (2 * km) / (rise + Math.sqrt(rise * rise + (2 * km * (1 - rise * rise)) / earth));
            const x = east * reach;
            const thick = 2.2 * path[v + 3]!;
            const [a, b] = [(TAU * x) / fold[v]! + 1.7 * own, (TAU * x) / fold[v + 2]! + 2.3 * own];
            const [big, small] = [fold[v + 1]! / (1 + (x * x) / 360000) / thick, fold[v + 3]! / (1 + (x * x) / 36000) / thick];
            still.push(
              reach, x, (south * reach - km * lean - path[v]! - path[v + 1]! * x + (60 * x * x) / (x * x + 360000)) / thick,
              big * Math.sin(a), big * Math.cos(a), small * Math.sin(b), small * Math.cos(b),
            );
          }
        }
      }
    }
    this.still = new Float64Array(still);
    this.texture = new DataTexture(this.light, VEIL_COLUMNS, lengths, RGBAFormat, FloatType); // nearest, so every device can read it
    this.texture.name = 'massif-veils';
    this.uniforms = { tMassifVeils: { value: this.texture } };
    this.update();
  }

  /** The next `update` makes every look for its own moment. After a jump in time, however short, the light then depends on the time alone. */
  invalidate(): void {
    this.stale = true;
  }

  /**
   * Call once for each frame. The veils take 210 s for their cycle, so a few columns in turn are enough. After a jump, or
   * when the aurora comes on, all of them are made at once. The switch itself is `uAuroraLight` in the shader.
   */
  update(): void {
    const { around } = VEIL_LOOKS;
    const all = this.stale;
    if (all) this.next = 0; // the turns start again too, so the steps after a jump are also the same each time
    this.stale = false;
    const [time, energy, crimson] = [this.sky.uTime!.value as number, this.sky.uEnergy!.value as number, this.sky.uCrimson!.value as number];
    let changed = false;
    for (let i = 0; i < around; i++) {
      const own = all || (i - this.next + around) % around < VEIL_EACH;
      const [t, e, c] = [this.made[i * 3]!, this.made[i * 3 + 1]!, this.made[i * 3 + 2]!];
      if (own ? t === time && e === energy && c === crimson : Math.min(Math.abs(time - t), CYCLE - Math.abs(time - t)) <= VEIL_AGE && Math.abs(energy - e) <= 0.01 && Math.abs(crimson - c) <= 0.02) continue;
      this.column(i, time, energy, crimson);
      this.made.set([time, energy, crimson], i * 3);
      changed = true;
    }
    this.next = (this.next + VEIL_EACH) % around;
    if (changed) this.texture.needsUpdate = true;
  }

  dispose(): void {
    this.texture.dispose();
  }

  private column(i: number, time: number, energy: number, crimson: number): void {
    const { still, path, body, tone, light } = this;
    const power = smoothstep(0.06, 0.74, energy);
    const t = (TAU * time) / CYCLE;
    const storm = 0.35 + 0.65 * smoothstep(0.36, 0.6, energy);
    const [sin1, cos1, sin2, cos2] = [Math.sin(t), Math.cos(t), Math.sin(2 * t), Math.cos(2 * t)];
    for (let j = 0; j < VEIL_LOOKS.lengths; j++) {
      const wide = veilLength(j);
      const rise2 = (VEIL_RISE * VEIL_RISE) / (wide * wide + VEIL_RISE * VEIL_RISE);
      const thin = 1 / Math.sqrt(rise2 + 0.045);
      let green = 0;
      let teal = 0;
      let violet = 0;
      let rose = 0;
      let at = (i * VEIL_LOOKS.lengths + j) * (path.length / 4) * VEIL_KM.length * 7;
      for (let v = 0; power > 0 && v < path.length; v += 4) {
        const own = body[v + 3]!;
        const travel = (path[v + 2]! * Math.sin(t + own)) / (2.2 * path[v + 3]!);
        let x0 = 0;
        let d0 = 0;
        let th0 = 0;
        for (let s = 0; s < VEIL_KM.length; s++, at += 7) {
          const x = still[at + 1]!;
          const d = still[at + 2]! - travel - still[at + 3]! * cos1 - still[at + 4]! * sin1 - still[at + 5]! * cos2 + still[at + 6]! * sin2;
          const th = Math.tanh(d);
          if (s > 0) {
            const gap = d - d0;
            // Between two steps the light of a layer is summed exactly.
            const dense = Math.abs(gap) > 0.02 ? (th - th0) / gap : 1 - th * th;
            if (dense > 0.01) {
              const [km0, km] = [VEIL_KM[s - 1]!, VEIL_KM[s]!];
              // `veilParts` of the sky, without its third value.
              const along = 0.5 * (x + x0);
              const pack = 5 + 0.026 * still[at]! + 0.6 * Math.abs(x - x0) * Math.min(1, 2 / (Math.abs(gap) + 0.01));
              const even = 1 - smoothstep(0.12, 0.75, pack / 170);
              const a = along / 41 + 1.3 * Math.sin(along / 97 + t + own);
              const part = smoothstep(-0.75, 0.75, even * (0.6 * Math.sin(0.62 * a + 3.1 * own + t) + 0.4 * Math.sin(a - 2 * t + own)));
              const blush = 0.5 + 0.5 * even * (0.6 * Math.sin(0.381966 * a + 5.3 * own - t) + 0.4 * Math.sin(0.763932 * a + 1.9 * own + t));
              const cold = 1 - smoothstep(0.24, 0.76, blush);
              const h = Math.max(0.5 * (km + km0) - body[v]!, 0);
              const lit = ((dense * (km - km0) * thin) / 46) * body[v + 1]! * (0.3 + 0.84 * part * part);
              green += lit * tone[v]! * Math.exp(-h / 21) * (0.4 + 0.88 * cold);
              teal += lit * tone[v]! * smoothstep(4, 46, h) * Math.exp(-h / 44) * (0.06 + 1.1 * cold);
              violet += lit * tone[v + 1]! * smoothstep(52, 175, h) * Math.exp(-h / 200);
              rose += lit * tone[v + 2]! * storm * smoothstep(14, 66, h) * Math.exp(-h / 120) * (1.4 - 1.34 * cold);
            }
          }
          x0 = x;
          d0 = d;
          th0 = th;
        }
      }
      const row = j * VEIL_COLUMNS;
      this.colour(power * green, power * teal, power * violet, power * rose, crimson, (row + i) * 4);
      if (i === 0) light.copyWithin((row + VEIL_LOOKS.around) * 4, row * 4, (row + 1) * 4);
    }
  }

  /** `plasmaColor` of the sky for a dull surface, which sees no bright cores (`sharp` is 0 there), then the light as snow takes it. */
  private colour(x: number, y: number, z: number, w: number, crimson: number, at: number): void {
    const [MAGENTA, ROSE, GREEN, TEAL, VIOLET] = this.colours;
    const cold = 1.2 * x + 1.1 * y;
    const warm = 1.25 * w + 0.3 * z;
    const lean = warm / (cold + warm + 0.0001);
    const keepCold = 1 - smoothstep(0.1, 0.78, lean);
    const keepWarm = smoothstep(0.18, 0.82, lean);
    const redder = 0.3 + 0.7 * crimson;
    const c = [0, 1, 2].map((k) =>
      (GREEN[k]! * x * 1.25 + TEAL[k]! * y * 1.1) * keepCold + (MAGENTA[k]! + (ROSE[k]! - MAGENTA[k]!) * redder) * w * 1.35 * keepWarm
      + VIOLET[k]! * z * 0.8 * (1 - 0.8 * keepCold) * (1 - 0.55 * keepWarm) + (cold + warm) * keepCold * keepWarm * (k === 2 ? 1.05 : 0.1));
    // Thin light far from a curtain falls back to the night.
    const night = 0.3 + 0.7 * smoothstep(0, 0.75, x + y + z + w);
    const bright = night / (1 + (1.45 + (1.2 - 1.45) * keepCold) * night * Math.max(...c));
    const [r, g, b] = c.map((v) => 0.9 * v * bright) as [number, number, number];
    // The violet tips of the towers stand over every rose sheet, so rose light falls on snow as orchid.
    const orchid = b + 0.7 * r;
    const grey = 0.2126 * r + 0.7152 * g + 0.0722 * orchid;
    this.light.set([r + 0.18 * (grey - r), g + 0.18 * (grey - g), orchid + 0.18 * (grey - orchid), 1], at);
  }
}

/** Reads the light of the veils between the looks that `MassifVeils` made. One look for each vertex is enough for light this soft. */
export const MASSIF_SKY_GLSL = /* glsl */ `
uniform highp sampler2D tMassifVeils;
vec3 veilsOver( vec2 away ) {
  vec2 look = vec2( ( atan( away.y, away.x ) / ${TAU} + 0.5 ) * ${VEIL_LOOKS.around.toFixed(1)}, ( length( away ) - ${VEIL_LOOKS.from} ) * ${((VEIL_LOOKS.lengths - 1) / (VEIL_LOOKS.to - VEIL_LOOKS.from)).toFixed(1)} );
  vec2 low = clamp( floor( look ), vec2( 0.0 ), vec2( ${(VEIL_LOOKS.around - 1).toFixed(1)}, ${(VEIL_LOOKS.lengths - 2).toFixed(1)} ) );
  vec2 share = clamp( look - low, 0.0, 1.0 );
  ivec2 at = ivec2( low.x, low.y );
  vec3 near = mix( texelFetch( tMassifVeils, at, 0 ).xyz, texelFetch( tMassifVeils, at + ivec2( 1, 0 ), 0 ).xyz, share.x );
  vec3 far = mix( texelFetch( tMassifVeils, at + ivec2( 0, 1 ), 0 ).xyz, texelFetch( tMassifVeils, at + ivec2( 1, 1 ), 0 ).xyz, share.x );
  return mix( near, far, share.y );
}
/*
 * Light for snow at a place that looks along 'normal'. It comes from the sky that stands over the mountain for a walker
 * in the basin, and each flank turns that look a little to its own side. It is 0 with the aurora off.
 */
vec3 massifSky( vec3 at, vec3 normal, vec3 auroraLight ) {
  float lamp = dot( auroraLight, vec3( 0.2126, 0.7152, 0.0722 ) );
  if ( lamp <= 0.0 ) return vec3( 0.0 );
  vec2 away = normalize( at.xz - vec2( 0.0, -30.0 ) ) + 0.25 * normal.xz;
  return min( 1.0, 0.7 * lamp ) * veilsOver( away );
}
`;

const L = TERRAIN_LAYERS;
const gain = (layer: number) => LAYER_GAIN[layer]!.toFixed(2);

/** The scanned layers, read and stacked by height in the same way as on the ground (LAYERS_GLSL in TerrainMesh). */
const MASSIF_HEAD = /* glsl */ `
uniform vec3 uAuroraLight;
uniform vec3 uAuroraDir;
uniform highp sampler2DArray tAlbedoHeightArray;
uniform highp sampler2DArray tNormalRoughAoArray;
uniform sampler2D tMassifNormal;
uniform sampler2D tMassifGeology;
uniform vec4 uMassifStyle; // snow line in metres, lava beds, snow in gullies, bare scree
varying vec2 vMassifUv;
varying float vAbove; // metres over the plain
varying vec3 vVeils; // colour of the aurora over this place, 0 with the aurora off
float snow = 0.0;
float rock = 0.0;
float moonOpen = 1.0; // 0 in the shadow that the mountain throws on itself
vec3 snowColor = vec3( 0.0 );
float hollow = 0.0; // share of the sky that near walls hide

float field( vec2 p, int seed ) { return tileNoise( p + 512.0, ivec2( 4096 ), seed ); }

/* Colour, height 0 to 1, what the relief adds to the world normal, roughness and AO. */
struct Layer { vec3 c; float h; vec3 n; float r; float o; };
void layerTexel( int layer, float gain, vec2 uv, vec2 dx, vec2 dy, out vec4 a, out vec4 n ) {
  a = textureGrad( tAlbedoHeightArray, vec3( uv, float( layer ) ), dx, dy );
  n = textureGrad( tNormalRoughAoArray, vec3( uv, float( layer ) ), dx, dy );
  if ( gain > 1.0 ) {
    a.rgb *= gain;
    a.rgb /= 1.0 + max( 0.0, dot( a.rgb, vec3( 0.2126, 0.7152, 0.0722 ) ) - 0.050 ) / 0.080;
  }
  n.xy = n.xy * 2.0 - 1.0;
  n.xy /= max( sqrt( max( 0.0, 1.0 - dot( n.xy, n.xy ) ) ), 0.25 );
}
/* A second copy, three times wider and turned by 21 degrees, breaks the tile. The higher of the two shows. */
Layer layerAt( int layer, float gain, vec2 uv, vec2 dx, vec2 dy, float wide ) {
  vec4 a;
  vec4 n;
  layerTexel( layer, gain, uv, dx, dy, a, n );
  if ( wide > 0.02 ) {
    const mat2 WIDE = mat2( 0.31, 0.12, -0.12, 0.31 );
    vec4 a2;
    vec4 n2;
    layerTexel( layer, gain, WIDE * uv + 0.37, WIDE * dx, WIDE * dy, a2, n2 );
    n2.xy = n2.xy * WIDE / 0.33242;
    float k = smoothstep( 0.30, 0.70, wide + 0.55 * ( a2.a - a.a ) * min( 1.0, 3.0 * wide ) );
    a = mix( a, a2, k );
    n = mix( n, n2, k );
  }
  return Layer( a.rgb, a.a, vec3( n.x, 0.0, n.y ), n.z, n.w );
}
/* How much of a layer covers the one below. It fills the low places first, and the tall ones stand out to the last. */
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
/* Bare basalt on the three world planes, 'scale' tiles in a metre. */
Layer cliffAt( vec3 p, vec3 dx, vec3 dy, vec3 n, float scale ) {
  vec3 w = pow( abs( n ), vec3( 5.0 ) );
  w /= w.x + w.y + w.z;
  w = max( w - 0.02, 0.0 );
  w /= w.x + w.y + w.z;
  p *= scale;
  dx *= scale;
  dy *= scale;
  Layer sum = Layer( vec3( 0.0 ), 0.0, vec3( 0.0 ), 0.0, 0.0 );
  if ( w.x > 0.0 ) {
    Layer l = layerAt( ${L.BASALT_CLIFF}, ${gain(L.BASALT_CLIFF)}, p.zy, dx.zy, dy.zy, 0.0 );
    sum.c += w.x * l.c; sum.h += w.x * l.h; sum.r += w.x * l.r; sum.o += w.x * l.o;
    sum.n += w.x * vec3( 0.0, l.n.z, l.n.x );
  }
  if ( w.y > 0.0 ) {
    Layer l = layerAt( ${L.BASALT_CLIFF}, ${gain(L.BASALT_CLIFF)}, p.xz + 0.71, dx.xz, dy.xz, 0.0 );
    sum.c += w.y * l.c; sum.h += w.y * l.h; sum.r += w.y * l.r; sum.o += w.y * l.o;
    sum.n += w.y * l.n;
  }
  if ( w.z > 0.0 ) {
    Layer l = layerAt( ${L.BASALT_CLIFF}, ${gain(L.BASALT_CLIFF)}, p.xy + 0.43, dx.xy, dy.xy, 0.0 );
    sum.c += w.z * l.c; sum.h += w.z * l.h; sum.r += w.z * l.r; sum.o += w.z * l.o;
    sum.n += w.z * vec3( l.n.x, l.n.z, 0.0 );
  }
  return sum;
}
`;

const MASSIF_SURFACE = /* glsl */ `
vec3 dx = dFdx( vWorld );
vec3 dy = dFdy( vWorld );
vec2 p = vWorld.xz;
vec4 baked = texture2D( tMassifNormal, vMassifUv );
vec4 geology = texture2D( tMassifGeology, vMassifUv );
float gully = geology.r;
float talus = geology.g;
float shelf = geology.b;
float lee = geology.a;
moonOpen = baked.a;
vec2 lean = baked.rg * 2.0 - 1.0;
vec3 base = normalize( vec3( lean.x, sqrt( max( 0.02, 1.0 - dot( lean, lean ) ) ), lean.y ) );
float n1 = field( p * 0.055, 311 ) + 0.5 * field( p * 0.17, 312 );
float n2 = field( p * 0.019, 313 );
// The foot: it sinks into the gravel of the plain over about 12 m, higher here and lower there, and gets flatter.
float toe = 1.0 - smoothstep( 0.0, 11.0, vAbove - 1.0 - 4.0 * n1 - 6.0 * n2 );
float gravel = toe;
// The foot would still show as a line, so fans of dark scree, 6 m higher or lower, climb to 18 m. They are ground, not
// light: nothing here may read the aurora. They end below 30 m, where the height over the plain stops counting.
float tongue = field( p * 0.031, 319 ) + 0.5 * n1;
float apron = 1.0 - smoothstep( 0.0, 14.0, vAbove - 4.0 - min( 6.0 * n2 + 6.0 * tongue, 12.0 ) );
toe = max( toe, apron );
base = normalize( base + vec3( 0.0, 1.1 * toe, 0.0 ) );
float crag = 1.0 - smoothstep( 0.62, 0.85, base.y );

// 1. Bare rock with joints of 1 m and faces of 10 to 30 m, and dark fans of scree where loose stone comes to rest.
Layer s = cliffAt( vWorld, dx, dy, base, 1.0 / 9.0 );
Layer face = cliffAt( vWorld + 37.0, dx, dy, base, 1.0 / 34.0 );
s.c *= mix( 0.42, 1.65, smoothstep( 0.25, 0.75, face.h ) );
s.h = mix( s.h, face.h, 0.5 );
s.n = 1.5 * s.n + 2.4 * face.n;
s.o *= mix( 0.45, 1.0, smoothstep( 0.20, 0.55, s.h ) );
// Beds of lava, a little tilted: charcoal gabbro and rusty basalt by turns, and each has a lip.
float dip = vWorld.y + 0.10 * p.x - 0.07 * p.y + 9.0 * n2 + 4.0 * n1;
float along = p.x + p.y;
float bed = field( vec2( dip * 0.13, along * 0.012 ), 314 ) * ( 0.5 + 0.5 * smoothstep( -0.3, 0.4, n2 ) );
s.c *= mix( vec3( 1.0 ), mix( vec3( 0.55, 0.60, 0.68 ), vec3( 1.50, 1.12, 0.82 ), smoothstep( -0.35, 0.45, bed ) ), 0.25 + 0.55 * crag );
s.n.y += 1.2 * bed * crag;
// The broken edge of a lava bed stands in its own shade.
float riser = uMassifStyle.y * ( 1.0 - shelf ) * ( 1.0 - smoothstep( 0.45, 0.72, base.y ) );
s.c *= 1.0 - 0.22 * riser;
float fan = clamp( talus * ( 1.15 * smoothstep( 0.45, 0.66, base.y ) + 0.35 * n1 ), 0.0, 1.0 );
if ( fan > 0.02 ) {
  Layer l = layerAt( ${L.BASALT_SCREE}, ${gain(L.BASALT_SCREE)}, p * 0.2 + 0.31, dx.xz * 0.2, dy.xz * 0.2, 0.40 );
  // Lobes of coarse stone, 5 to 20 m wide, show where a single stone is smaller than a pixel.
  Layer lobe = layerAt( ${L.BASALT_SHINGLE}, ${gain(L.BASALT_SHINGLE)}, p / 23.0 + 0.13, dx.xz / 23.0, dy.xz / 23.0, 0.40 );
  l.c *= mix( 0.45, 1.70, smoothstep( 0.30, 0.70, lobe.h ) ) * ( 1.0 + 0.25 * n1 + 0.25 * n2 );
  l.c *= mix( vec3( 0.72, 0.78, 0.86 ), vec3( 1.50, 1.05, 0.72 ), smoothstep( -0.1, 0.7, n2 + 0.5 * n1 + 0.3 * ( lobe.h - 0.5 ) ) );
  l.n = 1.5 * l.n + 2.8 * lobe.n;
  l.h = mix( l.h, lobe.h, 0.5 );
  l.o *= mix( 0.6, 1.0, smoothstep( 0.20, 0.60, l.h ) );
  mixIn( s, l, overShare( s.h, l.h, fan ) );
}
s.c *= mix( 1.22, 0.55, smoothstep( 0.15, 0.60, gully ) );
// Pushed sideways with the height, so that nothing at the foot runs down the slope in long streaks.
const vec2 PUSH = vec2( 1.3, -0.9 );
vec2 q = p + vWorld.y * PUSH;
if ( toe > 0.01 ) {
  vec2 qx = dx.xz + dx.y * PUSH;
  vec2 qy = dy.xz + dy.y * PUSH;
  Layer l = layerAt( ${L.BASALT_SHINGLE}, ${gain(L.BASALT_SHINGLE)}, q * 0.22, qx * 0.22, qy * 0.22, 0.40 );
  Layer lobe = layerAt( ${L.BASALT_SHINGLE}, ${gain(L.BASALT_SHINGLE)}, q / 23.0 + 0.13, qx / 23.0, qy / 23.0, 0.40 );
  l.c *= mix( 0.5, 1.5, smoothstep( 0.30, 0.70, lobe.h ) ) * ( 1.0 + 0.3 * n1 );
  l.n = 1.3 * l.n + 1.8 * lobe.n;
  l.h = mix( l.h, lobe.h, 0.5 );
  mixIn( s, l, overShare( s.h, l.h, 0.95 * toe ) );
}

// 2. Snow has seven reasons to lie: height, slope, gullies, shelves of lava, shelter from the wind, ledges and drifts.
float broken = normalize( base + 0.55 * s.n ).y;
float high = smoothstep( uMassifStyle.x - 34.0, uMassifStyle.x + 44.0, vWorld.y + 13.0 * n1 + 16.0 * n2 + 18.0 * ( lee - 0.45 ) );
float lies = 0.62 * smoothstep( 0.44, 0.74, base.y ) + 0.38 * smoothstep( 0.45, 0.85, broken );
float hold = high * ( 1.15 * lies - 0.10 + 0.30 * ( lee - 0.4 ) );
hold += uMassifStyle.z * gully * smoothstep( uMassifStyle.x - 62.0, uMassifStyle.x + 4.0, vWorld.y ) * ( 0.25 + 0.60 * smoothstep( 0.30, 0.60, base.y ) )
  * mix( 0.25, 1.10, max( high, smoothstep( -0.35, 0.35, field( p * 0.075, 315 ) + 0.6 * n1 ) ) ); // in pieces, not as one long hair
hold += 0.70 * uMassifStyle.y * shelf * smoothstep( uMassifStyle.x - 60.0, uMassifStyle.x, vWorld.y );
// The fans at the foot stay bare. Only the chutes that cut them carry snow.
hold -= 0.55 * uMassifStyle.w * talus * ( 1.0 - high ) * ( 1.0 - 0.6 * gully );
// Drifts of the plain climb the foot of the slope.
if ( toe > 0.01 ) {
  float drift = field( q * 0.05, 316 ) + 0.5 * field( q * 0.17, 317 ) + 0.8 * ( 0.5 - s.h );
  hold = max( hold, 0.62 * gravel * smoothstep( 0.0, 0.5, drift - max( vAbove, 0.0 ) / 10.0 ) );
  // On the fans lie thin, uneven tongues of snow with grit in it. They fade out upwards, and long stretches have none.
  // A mountain of bare scree has the fewest.
  float bare = uMassifStyle.w;
  float thin = apron * smoothstep( mix( -0.65, -0.35, bare ), mix( 0.25, 0.45, bare ), n2 + 0.6 * tongue );
  thin *= smoothstep( 0.0, 0.8, drift + mix( 0.48, 0.26, bare ) - max( vAbove - 6.0 * tongue, 0.0 ) / 16.0 );
  hold = max( hold, mix( 0.60, 0.50, bare ) * thin );
}
// Ledges of the lava beds, 1 to 2 m high. They go before they are thinner than a pixel.
float ledge = crag * smoothstep( uMassifStyle.x - 60.0, uMassifStyle.x - 5.0, vWorld.y ) * ( 1.0 - smoothstep( 0.35, 0.90, 0.42 * fwidth( dip ) ) );
if ( ledge > 0.01 ) hold += 0.50 * ledge * smoothstep( 0.15, 0.60, field( vec2( dip * 0.42, along * 0.05 ), 318 ) + 0.8 * ( s.h - 0.4 ) );
// Low places in the rock fill first.
hold += 0.32 * ( 0.5 - s.h ) * smoothstep( 0.05, 0.30, hold ) + 0.12 * n1 * high;
hold = clamp( hold, 0.0, 1.0 );
if ( hold > 0.01 ) {
  Layer l = layerAt( ${L.ARCTIC_SNOW}, ${gain(L.ARCTIC_SNOW)}, p / 7.0, dx.xz / 7.0, dy.xz / 7.0, 0.35 );
  // Thin snow has ash and grit in it.
  l.c *= mix( vec3( 0.70, 0.75, 0.82 ), vec3( 0.95, 0.96, 0.98 ), smoothstep( 0.35, 0.80, hold ) );
  l.n = 0.5 * l.n + 0.20 * s.n;
  snowColor = l.c;
  snow = overShare( s.h, l.h, hold );
  float dust = smoothstep( 0.12, 0.42, hold ) * ( 1.0 - snow ) * smoothstep( 0.35, 0.75, 1.0 - s.h );
  s.c = mix( s.c, snowColor, 0.28 * dust );
  mixIn( s, l, snow );
}
rock = 1.0 - snow;

sAlbedo = max( s.c, vec3( 0.0004 ) );
sNormal = normalize( base + s.n * mix( 0.95, 0.55, snow ) );
sAo = clamp( s.o, 0.0, 1.0 );
// A hollow has light from its own walls too, so it never gets less than 0.42 of the light of an open slope.
hollow = 1.0 - baked.b;
sOpen = baked.b + 0.42 * hollow * hollow;
// Relief finer than a pixel spreads a highlight (Kaplanyan and Hill).
vec3 turnX = dFdx( sNormal );
vec3 turnY = dFdy( sNormal );
sRough = clamp( sqrt( s.r * s.r + min( 0.5 * ( dot( turnX, turnX ) + dot( turnY, turnY ) ), 0.22 ) ), 0.35, 1.0 );
`;

/** The cascades end 240 m from the eye, so the shadow of each mountain on itself comes from its map. */
const MASSIF_FINISH = /* glsl */ `
vec3 gleam = reflectedLight.directSpecular;
outgoingLight -= ( 1.0 - moonOpen ) * reflectedLight.directDiffuse + gleam;
outgoingLight += moonOpen * gleam / ( 1.0 + 1.6 * gleam );
float moonlit = moonOpen * natureKeyShadow();
outgoingLight += snow * icelandSnowScatter( snowColor, sNormal, toEye, moonlit );
outgoingLight += rock * icelandBasaltRim( sNormal, toEye, sRough, moonlit );
// Moonlight that the snow around a hollow throws into its bare walls. Low down there is less snow to do so.
vec3 bounce = 0.60 * rock * hollow * uMoonColor * mix( 0.35, 1.0, smoothstep( uMassifStyle.x - 62.0, uMassifStyle.x + 4.0, vWorld.y ) );
/*
 * Glow of the aurora from its side of the sky, green from the curtains and violet from their fringe a quarter turn
 * away. The baked sky has it too, but far too even to show the shape of a snow slope. uAuroraLight is 0 with the
 * aurora off, and then all of this is 0.
 */
float curtain = 0.5 + 0.5 * dot( sNormal, uAuroraDir );
float fringe = 0.5 + 0.5 * dot( sNormal, normalize( vec3( -uAuroraDir.z, 1.1, uAuroraDir.x ) ) );
vec3 glow = uAuroraLight * vec3( 0.012, 0.175, 0.080 ) * curtain * curtain;
glow += luminance( uAuroraLight ) * min( uMagenta, 1.0 ) * vec3( 0.110, 0.020, 0.130 ) * fringe * fringe;
bounce += sOpen * mix( 0.35, 1.0, snow ) * glow;
// Snow takes the colours that stand over it. Bare rock takes none of this, so the cliffs stay dark. A face that the
// mountain hides from the moon sees less of the sky too, and the foot keeps the light of the plain beside it.
bounce += 2.7 * snow * sOpen * ( 0.5 + 0.5 * sNormal.y ) * mix( 0.55, 1.0, moonOpen ) * ( 1.0 - 0.6 * toe ) * vVeils;
outgoingLight += sAo * sAlbedo * RECIPROCAL_PI * bounce;
`;

/** Distance from the eye to the middle of a massif in metres where the coarse mesh takes over. */
export const MASSIF_LOD_DISTANCE = 720;

export function createMassifMaterial(
  { entry, gnorm, geo }: Pick<LoadedMassif, 'entry' | 'gnorm' | 'geo'>,
  pbr: PbrTextureSet,
  climate: ClimateUniforms,
  shared: Record<string, IUniform>,
  veils = new MassifVeils(shared),
): MeshStandardMaterial {
  const material = natureMaterial({
    name: 'iceland-massif',
    climate,
    uniforms: {
      ...shared,
      ...veils.uniforms,
      tAlbedoHeightArray: { value: pbr.albedoHeightArray },
      tNormalRoughAoArray: { value: pbr.normalRoughAoArray },
      tMassifNormal: { value: gnorm },
      tMassifGeology: { value: geo },
      uMassifStyle: { value: new Vector4(...entry.uMassifStyle) },
    },
    vertexHead: `
attribute float aAbove;
varying vec2 vMassifUv;
varying float vAbove;
varying vec3 vVeils;
uniform vec3 uAuroraLight;
${MASSIF_SKY_GLSL}`,
    displace: `
vMassifUv = uv;
vAbove = aAbove;
vVeils = massifSky( ( modelMatrix * vec4( transformed, 1.0 ) ).xyz, normalize( mat3( modelMatrix ) * objectNormal ), uAuroraLight );`,
    head: MASSIF_HEAD,
    surface: MASSIF_SURFACE,
    finish: MASSIF_FINISH,
  });
  return material;
}

/** Metres over the plain where the foot of a mountain has ended for certain. */
const FOOT = 30;
/** The plain under the mountains is nowhere higher than this. */
const HIGHEST_PLAIN = 45;

/** The ground between the corners of an 8 m grid. A look at the ground is slow, and each mesh has 6 000 to 37 000 vertices. */
export function coarseGround(ground: (x: number, z: number) => number, step = 8): (x: number, z: number) => number {
  const corners = new Map<number, number>();
  const corner = (i: number, j: number): number => {
    const key = (i + 32768) * 65536 + j + 32768;
    let height = corners.get(key);
    if (height === undefined) corners.set(key, (height = ground(i * step, j * step)));
    return height;
  };
  return (x, z) => {
    const [i, j] = [Math.floor(x / step), Math.floor(z / step)];
    const [u, v] = [x / step - i, z / step - j];
    return (corner(i, j) * (1 - u) + corner(i + 1, j) * u) * (1 - v) + (corner(i, j + 1) * (1 - u) + corner(i + 1, j + 1) * u) * v;
  };
}

/** Gives each vertex its metres over the plain, from -20 to 30. The shader blends the foot into the gravel with it. */
export function addHeightAbove(geometry: BufferGeometry, world: Matrix4, ground: (x: number, z: number) => number): void {
  const position = geometry.getAttribute('position') as BufferAttribute;
  const above = new Float32Array(position.count);
  const at = new Vector3();
  for (let i = 0; i < above.length; i++) {
    at.fromBufferAttribute(position, i).applyMatrix4(world);
    above[i] = at.y > HIGHEST_PLAIN + FOOT ? FOOT : Math.min(FOOT, Math.max(-20, at.y - ground(at.x, at.z)));
  }
  geometry.setAttribute('aAbove', new BufferAttribute(above, 1));
}

export interface MountainMassifsHandle {
  readonly group: Group;
  /** Picks the meshes for this eye and renews the light of the veils. The lagoon mirror then shows the same as the picture. */
  update(eye: { readonly x: number; readonly y: number; readonly z: number }): void;
  /** Call it when time jumps. The next `update` then renews all of the light, not its share of one frame. */
  invalidate(): void;
  /** Frees the materials, the meshes and the maps. */
  dispose(): void;
  readonly suppressMask: SuppressMask;
  /** The ground under and between the massifs. */
  groundHeight(x: number, z: number): number;
}

/**
 * Sets the massifs on the horizon, on layer 0, so the lagoon mirror shows them too. `shared` needs the live sky
 * uniforms, `uClock` and `uAuroraLight`, as `createGround` does.
 */
export function createMountainMassifsGroup(
  loaded: LoadedMassifs,
  pbr: PbrTextureSet,
  climate: ClimateUniforms,
  shared: Record<string, IUniform>,
  terrain: IcelandTerrain,
): MountainMassifsHandle {
  const group = new Group();
  group.name = 'mountain-massifs';
  const suppressMask = createSuppressMask(loaded.manifest);
  const groundHeight = (x: number, z: number): number => heightUnderMassifs(terrain, suppressMask, x, z);
  const plain = coarseGround(groundHeight);
  const veils = new MassifVeils(shared);
  const materials: MeshStandardMaterial[] = [];
  const middles: { lod: LOD; middle: Vector3 }[] = [];
  for (const massif of loaded.massifs) {
    const { entry, geometries } = massif;
    const material = createMassifMaterial(massif, pbr, climate, shared, veils);
    materials.push(material);
    const lod = new LOD();
    lod.name = entry.name;
    lod.autoUpdate = false;
    lod.position.fromArray(entry.position);
    lod.rotation.y = entry.rotationY;
    geometries.forEach((geometry, i) => {
      const mesh = new Mesh(geometry, material);
      mesh.name = `${entry.name}-lod${i}`;
      mesh.castShadow = false; // the last cascade ends before the horizon, and the maps hold the shadow
      mesh.receiveShadow = true;
      mesh.matrixAutoUpdate = false;
      mesh.visible = i === 0;
      lod.addLevel(mesh, i * MASSIF_LOD_DISTANCE);
    });
    lod.updateMatrix();
    for (const geometry of geometries) addHeightAbove(geometry, lod.matrix, plain);
    lod.matrixAutoUpdate = false;
    group.add(lod);
    middles.push({ lod, middle: new Box3().setFromBufferAttribute(geometries[0]!.getAttribute('position') as never).getCenter(new Vector3()).applyMatrix4(lod.matrix) });
  }
  group.updateMatrixWorld(true);
  return {
    group,
    suppressMask,
    groundHeight,
    invalidate: () => veils.invalidate(),
    update(eye) {
      veils.update();
      for (const { lod, middle } of middles) {
        const away = Math.hypot(middle.x - eye.x, middle.y - eye.y, middle.z - eye.z);
        const fine = lod.levels[0]!.object.visible;
        // 40 m between the two ways, so that no step to and fro makes it flicker.
        const near = away < MASSIF_LOD_DISTANCE + (fine ? 20 : -20);
        lod.levels.forEach(({ object }, i) => (object.visible = near ? i === 0 : i === Math.min(1, lod.levels.length - 1)));
      }
    },
    dispose() {
      group.removeFromParent();
      group.clear();
      for (const material of materials) material.dispose();
      veils.dispose();
      loaded.dispose();
    },
  };
}
