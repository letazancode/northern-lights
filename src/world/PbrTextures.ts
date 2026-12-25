import {
  type ColorSpace,
  DataArrayTexture,
  DataTexture,
  LinearFilter,
  LinearMipmapLinearFilter,
  type MagnificationTextureFilter,
  type MinificationTextureFilter,
  NoColorSpace,
  RepeatWrapping,
  SRGBColorSpace,
  Texture,
  Vector3,
  type WebGLRenderer,
} from 'three';

/*
 * Scanned surface maps from public/tex, made by tools/build_pbr_textures.py. manifest.json there has the measured values.
 *
 *   albedoHeightArray    rgb albedo (sRGB, decoded by the sampler), a height 0..1 for height blending
 *   normalRoughAoArray   rg normal XY, b roughness, a cavity AO
 *   microRelief          rg normal XY, b roughness change (0.5 is none), a AO of the grain
 *   prop maps            map (rgb, height in a), normalMap (OpenGL), and one ORM map: r AO, g roughness, b height
 *
 * Normal XY: n.xy = texel.rg * 2.0 - 1.0; n.z = sqrt( max( 0.0, 1.0 - dot( n.xy, n.xy ) ) ).
 * Images are stored flipped, so v runs up the image and +Y in the normals is +v, the usual Three.js convention.
 */

/** Layer index in both terrain arrays. */
export const TERRAIN_LAYERS = {
  BLACK_SAND: 0,
  BASALT_SHINGLE: 1,
  BASALT_CLIFF: 2,
  BASALT_SCREE: 3,
  ARCTIC_SNOW: 4,
  TUNDRA_MOSS: 5,
} as const;
export type TerrainLayer = (typeof TERRAIN_LAYERS)[keyof typeof TERRAIN_LAYERS];

/** File stems, by layer index. */
export const TERRAIN_LAYER_NAMES = ['black_sand', 'basalt_shingle', 'basalt_cliff', 'basalt_scree', 'arctic_snow', 'tundra_moss'] as const;

/** Width of one repeat on the ground in metres, by layer index. */
export const TERRAIN_TILE_METRES = [2.4, 3, 5, 3.6, 4, 1.4] as const;

export const MICRO_RELIEF_TILE_METRES = 2;
export const PBR_TEXTURE_SIZE = 2048;

export type PbrPropName = 'basalt' | 'shingle' | 'driftwood' | 'moss';

const PROPS: Record<PbrPropName, { readonly stem: string; readonly tileMetres: number }> = {
  basalt: { stem: 'basalt_cliff', tileMetres: 5 },
  shingle: { stem: 'basalt_shingle', tileMetres: 3 },
  driftwood: { stem: 'driftwood', tileMetres: 1 },
  moss: { stem: 'tundra_moss', tileMetres: 1.4 },
};
const PROP_NAMES = Object.keys(PROPS) as PbrPropName[];

export interface PbrPropTextures {
  /**
   * Spread into MeshStandardMaterial or MeshPhysicalMaterial. roughnessMap and aoMap are the same ORM texture.
   * Never use that texture as metalnessMap: its blue channel is height. Never set alphaTest or transparent: the alpha of
   * map is height too.
   */
  readonly maps: {
    readonly map: Texture;
    readonly normalMap: Texture;
    readonly roughnessMap: Texture;
    readonly aoMap: Texture;
  };
  readonly tileMetres: number;
}

export interface PbrTextureSet {
  readonly albedoHeightArray: DataArrayTexture;
  readonly normalRoughAoArray: DataArrayTexture;
  readonly microRelief: Texture;
  readonly props: Readonly<Record<PbrPropName, PbrPropTextures>>;
  /** True for the flat stand-ins of createFallbackPbrTextures. */
  readonly fallback: boolean;
  /** Fetches and uploads all maps again. Needed after a restored WebGL context: no copy stays in main memory. */
  reload(): Promise<void>;
  /** Frees all GPU textures. */
  dispose(): void;
}

function configure<T extends Texture>(texture: T, name: string, colorSpace: ColorSpace, anisotropy: number): T {
  texture.name = name;
  texture.colorSpace = colorSpace;
  texture.wrapS = texture.wrapT = RepeatWrapping;
  texture.magFilter = LinearFilter as MagnificationTextureFilter;
  texture.minFilter = LinearMipmapLinearFilter as MinificationTextureFilter;
  texture.generateMipmaps = true;
  texture.anisotropy = anisotropy;
  texture.flipY = false;
  texture.premultiplyAlpha = false;
  return texture;
}

/** Marks a texture as storage only: Three.js allocates it and its mipmap levels, and the pixels come from copies. */
function storageOnly<T extends Texture>(texture: T): T {
  texture.source.dataReady = false;
  texture.mipmapsAutoUpdate = false;
  texture.needsUpdate = true;
  return texture;
}

/** One image and the textures it goes to. */
interface Job {
  readonly file: string;
  readonly targets: readonly { readonly texture: Texture; readonly layer?: number }[];
}

/**
 * Alpha holds height or AO, not coverage. A 2D canvas multiplies colour by alpha and loses the colour of low ground, so
 * the bitmap is decoded without that step and goes straight to WebGL.
 */
async function decode(url: string): Promise<ImageBitmap> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Texture ${url}: HTTP ${response.status}`);
  return createImageBitmap(await response.blob(), {
    premultiplyAlpha: 'none',
    colorSpaceConversion: 'none',
    imageOrientation: 'flipY',
  });
}

/** Images decoded at the same time. A decoded 2048 image takes 16 MB, so the whole set is never in memory at once. */
const PARALLEL = 3;

async function run(renderer: WebGLRenderer, jobs: readonly Job[], base: string, stopped: () => boolean): Promise<void> {
  // The last image of each texture also builds its mipmaps.
  const missing = new Map<Texture, number>();
  for (const { targets } of jobs) for (const { texture } of targets) missing.set(texture, (missing.get(texture) ?? 0) + 1);
  const position = new Vector3();
  let next = 0;
  let failed = false;
  const work = async (): Promise<void> => {
    for (let job = jobs[next++]; job && !failed && !stopped(); job = jobs[next++]) {
      const bitmap = await decode(base + job.file);
      const source = new Texture(bitmap);
      try {
        if (stopped() || failed) return;
        for (const { texture, layer } of job.targets) {
          const { width, height } = texture.image as { width: number; height: number };
          if (bitmap.width !== width || bitmap.height !== height) {
            throw new Error(`Texture ${job.file}: ${bitmap.width}x${bitmap.height}, expected ${width}x${height}`);
          }
          const left = missing.get(texture)! - 1;
          missing.set(texture, left);
          // Allocate first, so that the allocation never sees mipmapsAutoUpdate switched on.
          renderer.initTexture(texture);
          texture.mipmapsAutoUpdate = left === 0;
          renderer.copyTextureToTexture(source, texture, null, position.set(0, 0, layer ?? 0));
          texture.mipmapsAutoUpdate = false;
        }
      } finally {
        source.dispose();
        bitmap.close();
      }
    }
  };
  const results = await Promise.allSettled(
    Array.from({ length: PARALLEL }, () =>
      work().catch((error: unknown) => {
        failed = true;
        throw error;
      }),
    ),
  );
  for (const result of results) if (result.status === 'rejected') throw result.reason;
}

function makeSet(
  parts: Pick<PbrTextureSet, 'albedoHeightArray' | 'normalRoughAoArray' | 'microRelief' | 'props' | 'fallback'>,
  reload: () => Promise<void>,
  onDispose: () => void,
): PbrTextureSet {
  return {
    ...parts,
    reload,
    dispose: () => {
      onDispose();
      const all = new Set<Texture>([parts.albedoHeightArray, parts.normalRoughAoArray, parts.microRelief]);
      for (const { maps } of Object.values(parts.props)) for (const texture of Object.values(maps)) all.add(texture);
      for (const texture of all) texture.dispose();
    },
  };
}

function propTextures(name: PbrPropName, map: Texture, normalMap: Texture, orm: Texture): PbrPropTextures {
  return { maps: { map, normalMap, roughnessMap: orm, aoMap: orm }, tileMetres: PROPS[name].tileMetres };
}

/** Pixel size of the prop maps that are not 2048. */
export const PBR_PROP_SIZES: Readonly<Record<PbrPropName, { readonly normal: number; readonly orm: number }>> = {
  basalt: { normal: 1024, orm: 1024 },
  shingle: { normal: 1024, orm: 1024 },
  driftwood: { normal: 2048, orm: 1024 },
  moss: { normal: 1024, orm: 1024 },
};

/**
 * Loads every map and uploads it. Resolves when all pixels are on the graphics card. If one file fails, everything is
 * freed and the promise rejects.
 */
export async function loadPbrTextures(renderer: WebGLRenderer, baseUrl = `${import.meta.env.BASE_URL}tex/`): Promise<PbrTextureSet> {
  const base = baseUrl === '' || baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`;
  const anisotropy = Math.min(12, renderer.capabilities.getMaxAnisotropy());
  const size = PBR_TEXTURE_SIZE;
  const array = (name: string, colorSpace: ColorSpace): DataArrayTexture =>
    storageOnly(configure(new DataArrayTexture(null, size, size, TERRAIN_LAYER_NAMES.length), name, colorSpace, anisotropy));
  const flat = (name: string, colorSpace: ColorSpace, side: number): Texture =>
    storageOnly(configure(new Texture({ width: side, height: side } as unknown as HTMLImageElement), name, colorSpace, anisotropy));

  const albedoHeightArray = array('pbr-albedo-height', SRGBColorSpace);
  const normalRoughAoArray = array('pbr-normal-rough-ao', NoColorSpace);
  const microRelief = flat('pbr-micro-relief', NoColorSpace, size);
  const props = Object.fromEntries(
    PROP_NAMES.map((name) => [
      name,
      propTextures(
        name,
        flat(`pbr-${name}-map`, SRGBColorSpace, size),
        flat(`pbr-${name}-normal`, NoColorSpace, PBR_PROP_SIZES[name].normal),
        flat(`pbr-${name}-orm`, NoColorSpace, PBR_PROP_SIZES[name].orm),
      ),
    ]),
  ) as Record<PbrPropName, PbrPropTextures>;

  const jobs: Job[] = [];
  const albedoProp = new Map(PROP_NAMES.map((name) => [PROPS[name].stem, props[name].maps.map]));
  TERRAIN_LAYER_NAMES.forEach((stem, layer) => {
    const prop = albedoProp.get(stem);
    jobs.push({ file: `${stem}_ah.webp`, targets: [{ texture: albedoHeightArray, layer }, ...(prop ? [{ texture: prop }] : [])] });
    jobs.push({ file: `${stem}_nrao.webp`, targets: [{ texture: normalRoughAoArray, layer }] });
  });
  jobs.push({ file: 'micro_relief.webp', targets: [{ texture: microRelief }] });
  jobs.push({ file: 'driftwood_ah.webp', targets: [{ texture: props.driftwood.maps.map }] });
  for (const name of PROP_NAMES) {
    jobs.push({ file: `${PROPS[name].stem}_nor.webp`, targets: [{ texture: props[name].maps.normalMap }] });
    jobs.push({ file: `${PROPS[name].stem}_orm.webp`, targets: [{ texture: props[name].maps.roughnessMap }] });
  }

  let disposed = false;
  const upload = (): Promise<void> => run(renderer, jobs, base, () => disposed);
  const set = makeSet({ albedoHeightArray, normalRoughAoArray, microRelief, props, fallback: false }, upload, () => {
    disposed = true;
  });
  try {
    await upload();
  } catch (error) {
    set.dispose();
    throw error;
  }
  return set;
}

/** Typical texel of each layer: albedo in sRGB bytes, roughness 0..1. */
const TYPICAL: readonly (readonly [number, number, number, number])[] = [
  [21, 25, 31, 0.84],
  [32, 37, 44, 0.79],
  [30, 35, 42, 0.85],
  [35, 40, 47, 0.87],
  [217, 224, 232, 0.55],
  [45, 53, 36, 0.93],
];
const DRIFTWOOD: readonly [number, number, number, number] = [90, 96, 104, 0.89];

/** Flat one-colour maps with the same layout. They need no image decoder, network or WebGL: for tests and as a stand-in. */
export function createFallbackPbrTextures(side = 4): PbrTextureSet {
  const texels = side * side;
  const plain = (r: number, g: number, b: number, a: number): Uint8Array<ArrayBuffer> => {
    const data = new Uint8Array(texels * 4);
    for (let i = 0; i < data.length; i += 4) data.set([r, g, b, a], i);
    return data;
  };
  const array = (name: string, colorSpace: ColorSpace, layer: (index: number) => Uint8Array): DataArrayTexture => {
    const data = new Uint8Array(texels * 4 * TERRAIN_LAYER_NAMES.length);
    TERRAIN_LAYER_NAMES.forEach((_, index) => data.set(layer(index), index * texels * 4));
    const texture = configure(new DataArrayTexture(data, side, side, TERRAIN_LAYER_NAMES.length), name, colorSpace, 1);
    texture.needsUpdate = true;
    return texture;
  };
  const flat = (name: string, colorSpace: ColorSpace, r: number, g: number, b: number, a: number): Texture => {
    const texture = configure(new DataTexture(plain(r, g, b, a), side, side), name, colorSpace, 1);
    texture.needsUpdate = true;
    return texture;
  };
  const props = Object.fromEntries(
    PROP_NAMES.map((name) => {
      const layer = (TERRAIN_LAYER_NAMES as readonly string[]).indexOf(PROPS[name].stem);
      const [r, g, b, rough] = TYPICAL[layer] ?? DRIFTWOOD;
      return [
        name,
        propTextures(
          name,
          flat(`fallback-${name}-map`, SRGBColorSpace, r, g, b, 128),
          flat(`fallback-${name}-normal`, NoColorSpace, 128, 128, 255, 255),
          flat(`fallback-${name}-orm`, NoColorSpace, 255, Math.round(rough * 255), 128, 255),
        ),
      ];
    }),
  ) as Record<PbrPropName, PbrPropTextures>;
  return makeSet(
    {
      albedoHeightArray: array('fallback-albedo-height', SRGBColorSpace, (i) => plain(TYPICAL[i]![0], TYPICAL[i]![1], TYPICAL[i]![2], 128)),
      normalRoughAoArray: array('fallback-normal-rough-ao', NoColorSpace, (i) => plain(128, 128, Math.round(TYPICAL[i]![3] * 255), 255)),
      microRelief: flat('fallback-micro-relief', NoColorSpace, 128, 128, 128, 255),
      props,
      fallback: true,
    },
    async () => {},
    () => {},
  );
}
