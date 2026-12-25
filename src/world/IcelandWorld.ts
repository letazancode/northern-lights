import {
  type BufferGeometry,
  Color,
  type DataTexture,
  DirectionalLight,
  FogExp2,
  Group,
  HalfFloatType,
  HemisphereLight,
  type IUniform,
  type Mesh,
  type MeshStandardMaterial,
  type Object3D,
  type PerspectiveCamera,
  type Scene,
  Vector3,
  type WebGLRenderer,
  WebGLRenderTarget,
} from 'three';
import { IcelandAudio, type Vec3 } from '../audio/IcelandAudio';
import { groundAurora, type LightTransport, MOON_DIRECTION, NEAR_SHADOW_LAYER } from '../engine/LightTransport';
import type { Quality } from '../engine/quality';
import { type ArcticAtmosphereHandle, createArcticAtmosphere } from './ArcticAtmosphere';
import type { AssetKit } from './AssetKit';
import { AuroraSky } from './AuroraSky';
import { auroraPhase } from './auroraTimeline';
import { type BoundaryRocksHandle, createBoundaryRocks } from './BoundaryRocks';
import type { ErodedTerrainData } from './ErodedTerrainData';
import { IcelandProps } from './IcelandProps';
import { HEADLAND, IcelandTerrain, OVERLOOK } from './IcelandTerrain';
import { DETAIL_LAYER, LagoonWater } from './LagoonWater';
import {
  createLayout,
  type Layout,
  onShore,
  RIDGE_ASCENT_VANTAGE,
  RIDGE_CLEFT_START_VANTAGE,
  RIDGE_OVERLOOK_VANTAGE,
  RIDGE_RETURN_WAYPOINTS,
  RIDGE_WAYPOINTS,
} from './layout';
import { createMountainMassifsGroup, type LoadedMassifs, type MountainMassifsHandle } from './MountainMassifs';
import { clamp01, lerp } from './noise';
import type { PbrTextureSet } from './PbrTextures';
import { createTextures, type ProceduralTextures } from './ProceduralTextures';
import {
  type DressingInputs, finish, finishInTurns, pageTurn, type RidgeAssetsHandle, type RidgeAssetsOptions, ridgeSteps, type Steps, within,
} from './RidgeAssets';
import {
  createSouthwestLandmark,
  SW_ARCH_APPROACH_VANTAGE,
  SW_ARCH_THROUGH_VANTAGE,
  SW_ARCH_VANTAGE,
  type SouthwestLandmarkHandle,
  type SouthwestLandmarkOptions,
} from './SouthwestLandmark';
import { bakeErosion, type ErosionMaps } from './TerrainErosion';
import { bakeContacts, buildGrid, createGround, createMountainAretesMesh } from './TerrainMesh';
import type { AuroraPhase, Footstep, IcelandWorld, PlayerState, TerrainSampler, VantagePoint } from './types';

/**
 * Ground, collision and the landmark in the south-west. Needs no renderer, so tests use it too.
 * The layout counts the solid parts of the landmark as obstacles. The passage through its arch stays open.
 * `eroded` is in every height from the start, because everything placed here stands on those heights.
 */
export const createTerrain = (options: TerrainInputs = {}): TerrainParts => finish(terrainSteps(options));

type TerrainInputs = SouthwestLandmarkOptions & { eroded?: ErodedTerrainData };
interface TerrainParts {
  readonly terrain: IcelandTerrain;
  readonly layout: Layout;
  readonly southwest: SouthwestLandmarkHandle;
}

function* terrainSteps({ eroded, ...options }: TerrainInputs): Steps<TerrainParts> {
  const terrain = new IcelandTerrain(eroded);
  yield 0.02;
  const beach = createLayout(terrain);
  yield 0.15;
  const southwest = createSouthwestLandmark(terrain, options);
  const layout: Layout = {
    ...beach,
    obstacles: [...beach.obstacles, ...southwest.getObstacleZones(), ...southwest.getSecondaryObstacleZones()],
  };
  terrain.setObstacles(layout.obstacles);
  return { terrain, layout, southwest };
}

/** The largest rock plus the same free lane that the way up has. */
const WAY_DOWN_CLEARANCE = 4.8;

function onWayDown(x: number, z: number): boolean {
  return RIDGE_RETURN_WAYPOINTS.slice(1).some((end, i) => {
    const start = RIDGE_RETURN_WAYPOINTS[i]!;
    const dx = end.x - start.x;
    const dz = end.z - start.z;
    const t = clamp01(((x - start.x) * dx + (z - start.z) * dz) / (dx * dx + dz * dz));
    return Math.hypot(x - start.x - dx * t, z - start.z - dz * t) < WAY_DOWN_CLEARANCE;
  });
}

/**
 * The rim in front of the overlook. No rock stands between the walker and the lagoon.
 * It starts 2 m behind the overlook, so the rock gate of the cleft, 9 to 22 m behind it, keeps its place.
 */
function inOverlookView(x: number, z: number): boolean {
  const dx = x - OVERLOOK.x;
  const dz = z - OVERLOOK.z;
  const ahead = dx * OVERLOOK.aheadX + dz * OVERLOOK.aheadZ;
  const across = Math.abs(dx * OVERLOOK.aheadZ - dz * OVERLOOK.aheadX);
  return ahead > -2 && ahead < 26 && across < 2.0 + 0.28 * Math.max(0, ahead);
}

type RidgeInputs = Pick<RidgeAssetsOptions, 'density' | 'textures' | keyof DressingInputs>;

/** Puts the landmarks along the ridge and makes their rocks solid. */
export const placeRidge = (terrain: IcelandTerrain, layout: Layout, options: RidgeInputs = {}): RidgeAssetsHandle =>
  finish(placeRidgeSteps(terrain, layout, options));

/** `placeRidge` with a turn for the page every few milliseconds. `onStep` gets the share that is done. */
export const placeRidgeAsync = (
  terrain: IcelandTerrain, layout: Layout, options: RidgeInputs = {}, onStep?: (share: number) => void,
): Promise<RidgeAssetsHandle> => finishInTurns(placeRidgeSteps(terrain, layout, options), onStep);

function* placeRidgeSteps(terrain: IcelandTerrain, layout: Layout, options: RidgeInputs): Steps<RidgeAssetsHandle> {
  // The assets keep only the way up free. They never stand on wet ground, so the way down and the view
  // from the overlook are wet to them.
  const site: TerrainSampler = {
    getHeight: (x, z) => terrain.getHeight(x, z),
    getNormal: (x, z, target) => terrain.getNormal(x, z, target),
    getSurfaceType: (x, z) => (onWayDown(x, z) || inOverlookView(x, z) ? 'wet-sand' : terrain.getSurfaceType(x, z)),
    getWaterDepth: (x, z) => terrain.getWaterDepth(x, z),
    isWalkable: (x, z) => terrain.isWalkable(x, z),
  };
  const ridge = yield* ridgeSteps(site, { ...options, waypoints: RIDGE_WAYPOINTS });
  terrain.setObstacles([...layout.obstacles, ...ridge.getObstacleZones()]);
  return ridge;
}

/** Where the lagoon laps at the black sand, about 30 m apart, for the sound of the water. */
export const SHORELINE_ANCHORS: readonly Vec3[] = [-78, -52, -26, 0, 26, 52, 78].map((x) => [x, 0.15, onShore(x, 0)]);

const START_X = 2;
const TIDAL_X = 8.6;

/** The first entry is the start. New views go to the end, so that pictures of older builds keep their match. */
export const VANTAGE_POINTS: readonly [VantagePoint, ...VantagePoint[]] = [
  { name: 'shoreline-start', x: START_X, z: onShore(START_X, 11.5), yaw: 0.1, pitch: 0.05 },
  { name: 'tidal-edge', x: TIDAL_X, z: onShore(TIDAL_X, 7.4), yaw: 0.42, pitch: -0.1 },
  { name: 'basalt-point', x: HEADLAND.x - 2, z: HEADLAND.z - 1, yaw: 0.92, pitch: 0.02 },
  { name: 'sky-corona', x: START_X, z: onShore(START_X, 11.5), yaw: Math.PI, pitch: 1.15 },
  RIDGE_ASCENT_VANTAGE,
  RIDGE_OVERLOOK_VANTAGE,
  SW_ARCH_VANTAGE,
  SW_ARCH_APPROACH_VANTAGE,
  SW_ARCH_THROUGH_VANTAGE,
  RIDGE_CLEFT_START_VANTAGE,
];

const HEMISPHERE = { quiet: new Color('#304a67'), active: new Color('#466870'), ground: new Color('#0a0f13') };
const FOG = { quiet: new Color('#0d1c25'), active: new Color('#0e2a2a') };

/**
 * Strength of the image based light. The baked skies are true to scale, and dark basalt would be black in the
 * shade under them. A quiet sky gets no more than an aurora: its bake is already lifted (`NIGHT_DOME` in
 * LightTransport), and a stronger fill washes out the shadows of the moon.
 */
export const ENVIRONMENT_INTENSITY = { quiet: 2.4, active: 2.4 } as const;

/** Everything that is loaded or made before the world. Without a part, the world makes its own simpler one. */
export interface IcelandWorldInputs {
  /** Baked erosion for the heights and the ground. The world disposes of it. */
  readonly eroded?: ErodedTerrainData;
  /** Scanned surface maps. The world disposes of them. */
  readonly pbr?: PbrTextureSet;
  /** Scanned models. They show only together with `pbr`. The world disposes of them. */
  readonly assets?: AssetKit;
  /**
   * The six real mountains. They show only together with `pbr` and `light`, in place of the painted peaks and their
   * crests. The world disposes of them.
   */
  readonly massifs?: LoadedMassifs;
  /** Takes the place of the lamps and the fog. The engine keeps it. */
  readonly light?: LightTransport;
  /** False where `ScreenSpaceFX` draws the mist. */
  readonly mist?: boolean;
  /**
   * Where the world will stand. With it and `light`, the slowest shaders start as soon as their materials are there, so the driver builds
   * them beside the rest of the world and not after it.
   */
  readonly view?: WorldView;
}

export interface WorldView {
  readonly scene: Scene;
  readonly camera: PerspectiveCamera;
}

/**
 * Starts every program of `part`, for the lights and the environment of `scene` and for the kind of target that the frames will use. The
 * driver builds them beside the page. The flush sends them off now: the page can work on for seconds before it draws anything.
 */
function startPrograms(renderer: WebGLRenderer, part: Object3D, { scene, camera }: WorldView): void {
  const target = new WebGLRenderTarget(1, 1, { type: HalfFloatType });
  const before = renderer.getRenderTarget();
  try {
    renderer.setRenderTarget(target);
    renderer.compile(part, camera, scene);
    renderer.getContext().flush();
  } finally {
    renderer.setRenderTarget(before);
    target.dispose();
  }
}

/** Told how much of the world stands, from 0 to 1, and what comes now. */
export type WorldProgress = (fraction: number, label: string) => void;

/** What the loader says, each from its share of the work. The shares follow the measured times. */
const STAGES = [
  { from: 0, label: 'Shaping volcanic shoreline…' },
  { from: 0.045, label: 'Carving basalt arch & cliffs…' },
  { from: 0.22, label: 'Sculpting glacier ice & lagoon…' },
  { from: 0.46, label: 'Placing basalt ridge & boulders…' },
  { from: 0.98, label: 'Awakening northern lights…' },
] as const;

interface SharedLight {
  uClock: IUniform<number>;
  uAuroraLight: IUniform<Color>;
  uAuroraDir: IUniform<Vector3>;
}

/** Everything that takes long to make. */
interface WorldParts extends Omit<TerrainParts, 'layout'> {
  readonly textures: ProceduralTextures;
  readonly erosion: ErosionMaps | null;
  readonly contacts: DataTexture;
  readonly sky: AuroraSky;
  readonly shared: SharedLight;
  readonly water: LagoonWater;
  readonly props: IcelandProps;
  readonly ridge: RidgeAssetsHandle;
  readonly boundary: BoundaryRocksHandle;
  readonly ground: ReturnType<typeof createGround>;
  readonly massifs: MountainMassifsHandle | null;
  readonly aretes: Mesh<BufferGeometry, MeshStandardMaterial> | null;
}

/** Makes the parts of the world. The yields are the shares of `STAGES`. */
function* worldSteps(renderer: WebGLRenderer, quality: Quality, inputs: IcelandWorldInputs): Steps<WorldParts> {
  const { eroded, pbr, assets, light, view } = inputs;
  const climate = light?.uniforms;
  // Without float targets there is no environment, and the world adds a lamp later. Programs from before it would all be made twice.
  const startEarly = (part: Object3D) => light?.environment && view && startPrograms(renderer, part, view);
  const textures = createTextures(renderer, quality.textureSize);
  yield 0.01;
  const sky = new AuroraSky(quality.auroraSteps);
  // No roughness maps: three.js reads roughness from green, and these maps keep it in blue.
  const rock = { normalMap: textures.rock.detail, normalScale: 0.4 };
  const shared: SharedLight = {
    uClock: { value: 0 },
    uAuroraLight: { value: new Color() },
    uAuroraDir: { value: sky.auroraDirection },
  };
  const dressing: DressingInputs = {
    ...(assets && { assets }),
    ...(pbr && { pbr }),
    ...(climate && { climate, auroraLight: shared.uAuroraLight }),
  };
  yield 0.02;
  const { terrain, layout, southwest } = yield* within(terrainSteps({
    ...dressing,
    ...(eroded && { eroded }),
    sky: sky.uniforms,
    rock,
    packedNormals: true,
  }), 0.02, 0.21);
  startEarly(southwest.group);
  yield 0.21;
  const boundary = createBoundaryRocks(terrain, dressing);
  yield 0.215;
  const erosion = eroded ? null : bakeErosion(renderer, quality.erosionSize);
  const contacts = bakeContacts(layout.contacts);
  yield 0.22;

  const surroundings = { ...sky.uniforms, ...shared };
  const massifs = inputs.massifs && pbr && climate ? createMountainMassifsGroup(inputs.massifs, pbr, climate, surroundings, terrain) : null;
  yield 0.23;
  const grid = buildGrid(terrain, quality.gridSpacing, massifs ?? undefined);
  yield 0.36;
  const water = new LagoonWater(
    grid.water,
    textures.ripples,
    sky.uniforms,
    shared,
    layout.bergs.map((b) => ({ x: b.x, z: b.z, radius: b.width * 0.43 })),
    { ...(climate && { climate }) },
  );
  const ground = createGround(
    grid.ground,
    pbr ? null : textures,
    erosion,
    contacts,
    water.mirror,
    surroundings,
    { ...(eroded && { eroded }), ...(pbr && { pbr }), ...(climate && { climate }) },
  );
  startEarly(ground.group); // the slowest of all
  yield 0.365;
  const aretes = pbr && climate && !massifs ? createMountainAretesMesh(terrain, pbr, climate, surroundings) : null;
  yield 0.37;
  const props = new IcelandProps(layout, textures, surroundings, quality.cobbles, { ...dressing, terrain });
  startEarly(props.root);
  yield 0.46;
  const ridge = yield* within(placeRidgeSteps(terrain, layout, {
    ...dressing,
    density: quality.name === 'high' ? 1 : 0.65,
    textures: {
      rock,
      snow: { normalMap: textures.snow.detail, normalScale: 0.35 },
    },
  }), 0.46, 0.97);
  for (const { material } of ridge.group.children as Mesh<BufferGeometry, MeshStandardMaterial>[]) {
    // These maps hold only x and y of the normal. This makes three.js work out z. Scanned maps hold all three.
    const map = material.normalMap;
    if (map && (map === rock.normalMap || map === textures.snow.detail)) material.defines!.USE_PACKED_NORMALMAP = '';
  }
  return { terrain, southwest, textures, erosion, contacts, sky, shared, water, props, ridge, boundary, ground, massifs, aretes };
}

export class IcelandWorldImpl implements IcelandWorld {
  readonly root = new Group();
  /** How often `create` let the page have a turn. */
  buildTurns = 0;

  private readonly terrain: IcelandTerrain;
  private readonly textures: ProceduralTextures;
  /** Null with baked erosion data. */
  private readonly erosion: ErosionMaps | null;
  private readonly contacts: DataTexture;
  private readonly sky: AuroraSky;
  private readonly water: LagoonWater;
  private readonly props: IcelandProps;
  private readonly ridge: RidgeAssetsHandle;
  private readonly southwest: SouthwestLandmarkHandle;
  /** The rocks that end the walk. */
  private readonly boundary: BoundaryRocksHandle;
  private readonly atmosphere: ArcticAtmosphereHandle;
  private readonly audio: IcelandAudio;
  private readonly ground: WorldParts['ground'];
  /** The real mountains, or null where the painted peaks stand. */
  private readonly massifs: MountainMassifsHandle | null;
  /** Sharp crests on the painted peaks. They need the scanned maps. */
  private readonly aretes: Mesh<BufferGeometry, MeshStandardMaterial> | null;

  // Lamps and fog for a world without `LightTransport`. With it, none of them is in the scene.
  private readonly hemisphere = new HemisphereLight(0xffffff, HEMISPHERE.ground, 1);
  private readonly auroraFill = new DirectionalLight(0xffffff, 1);
  /** Cool night light from the south-west. Low enough to rake across the ribs of the northern peaks. */
  private readonly skylight = new DirectionalLight('#8fabd0', 1);
  /** Thin slate-silver light from behind the north-east. It draws the western cliffs, the southern hills and the dunes. */
  private readonly rimLight = new DirectionalLight('#a3b8cf', 1);
  private readonly fog = new FogExp2(0, 0.00098);
  private readonly shared: SharedLight;
  /** The colour of the aurora as snow, ice and rock show it: much paler than in the sky. */
  private readonly groundLight = new Color();
  private elapsed = 0;
  /** The last one seen, so that the mist can follow the aurora switch while time stands still. */
  private player: PlayerState | null = null;
  /** The eye that the meshes were picked for. */
  private readonly pickedFor = new Vector3(NaN, NaN, NaN);
  private reducedMotion = false;

  /** `parts` come from `create`. Left out, the constructor makes them itself, all at once. */
  constructor(
    renderer: WebGLRenderer, quality: Quality, private readonly inputs: IcelandWorldInputs = {}, parts: WorldParts = finish(worldSteps(renderer, quality, inputs)),
  ) {
    const { light, mist } = inputs;
    this.terrain = parts.terrain;
    this.textures = parts.textures;
    this.erosion = parts.erosion;
    this.contacts = parts.contacts;
    this.sky = parts.sky;
    this.water = parts.water;
    this.props = parts.props;
    this.ridge = parts.ridge;
    this.southwest = parts.southwest;
    this.boundary = parts.boundary;
    this.ground = parts.ground;
    this.massifs = parts.massifs;
    this.aretes = parts.aretes;
    this.shared = parts.shared;
    this.atmosphere = createArcticAtmosphere(this.terrain, { mist: mist ?? true });
    this.audio = new IcelandAudio({
      shorelineAnchors: [...SHORELINE_ANCHORS],
      icebergAnchors: this.props.getIcebergPositions(),
    });

    this.skylight.position.set(-0.71, 0.47, 0.52);
    this.rimLight.position.set(0.8, 0.4, -0.44);
    this.root.add(
      this.ground.group,
      this.props.root,
      this.ridge.group,
      this.southwest.group,
      this.boundary.group,
      this.water.mesh,
      this.sky.root,
      this.atmosphere.group,
    );
    if (this.massifs) this.root.add(this.massifs.group);
    if (this.aretes) this.root.add(this.aretes);
    if (!light) this.root.add(this.hemisphere, this.auroraFill, this.skylight, this.rimLight);
    // Without float targets there is no image based light, and all shade would be black.
    else if (!light.environment) this.root.add(this.hemisphere);
    this.light(0);
    // With `light`, the programs depend on the scene that the world goes into. `compile` makes them there.
    if (!light) this.water.prepare(renderer, this.root, this.fog);
  }

  /**
   * The same world as from the constructor, made in turns with the page, so that the loader keeps moving. `onProgress` gets
   * 0 first and 1 last, and never goes back.
   */
  static async create(renderer: WebGLRenderer, quality: Quality, inputs: IcelandWorldInputs = {}, onProgress?: WorldProgress): Promise<IcelandWorldImpl> {
    let done = 0;
    let turns = 2; // the first and the last
    const report = (share: number) => {
      done = Math.max(done, share);
      onProgress?.(done, STAGES.filter(({ from }) => done >= from).at(-1)!.label);
    };
    report(0);
    await pageTurn();
    const parts = await finishInTurns(worldSteps(renderer, quality, inputs), (share) => {
      turns++;
      report(share);
    });
    report(STAGES.at(-1)!.from);
    await pageTurn();
    const world = new IcelandWorldImpl(renderer, quality, inputs, parts);
    world.buildTurns = turns;
    report(1);
    return world;
  }

  /**
   * Call it once, when the world is in the scene. It asks for new shadow maps and starts every program that is not on its way yet.
   */
  compile(renderer: WebGLRenderer, scene: Scene, camera: PerspectiveCamera): void {
    const { light } = this.inputs;
    if (!light) return; // made in the constructor
    light.shadows.invalidate();
    this.dressScene(scene, camera);
    startPrograms(renderer, scene, { scene, camera });
  }

  update(dt: number, elapsed: number, player: PlayerState): void {
    this.elapsed = elapsed;
    this.player = player;
    if (dt === 0) this.massifs?.invalidate(); // a jump to another time, not a step of the clock
    this.light(elapsed);
    this.audio.update(dt, elapsed, player, this.getAuroraPhase());
  }

  /** Makes the long sounds ahead of the first click. It starts no audio. */
  prepareAudio(): void {
    this.audio.prepare();
  }

  onFootstep(step: Footstep): void {
    this.audio.onFootstep(step);
  }

  setActive(active: boolean): void {
    this.audio.setActive(active);
  }

  /** How well the waking player hears: 0 is muffled, 1 is the full sound. */
  setAwakeningClarity(clarity: number): void {
    this.audio.setAwakeningClarity(clarity);
  }

  setMuted(muted: boolean): void {
    this.audio.setMuted(muted);
  }

  /** Slows the mist and the ice dust. The aurora keeps its real, slow pace. */
  setReducedMotion(reduced: boolean): void {
    this.reducedMotion = reduced;
  }

  /** Hides the aurora and all of its light at once, also while time stands still. The cycle keeps its place. */
  setAuroraEnabled(enabled: boolean): void {
    this.sky.setEnabled(enabled);
    this.inputs.light?.setAuroraEnabled(enabled);
    this.light(this.elapsed);
  }

  isAuroraEnabled(): boolean {
    return this.sky.isEnabled();
  }

  /** Pixels of the lagoon mirror. Cheap to call before every draw. */
  setReflectionSize(width: number, height: number): void {
    this.water.setReflectionSize(width, height);
  }

  getReflectionBufferSize(): [width: number, height: number] {
    return this.water.getReflectionBufferSize();
  }

  onBeforeRender(renderer: WebGLRenderer, scene: Scene, camera: PerspectiveCamera): void {
    this.dressScene(scene, camera);
    this.sky.setPixelRatio(renderer.getPixelRatio());
    // Every mesh for its distance first. The shadow maps and the mirror draw the meshes that are picked now, and after a
    // teleport no `update` comes before this picture.
    this.massifs?.update(camera.position);
    if (this.player && !this.player.eye.equals(this.pickedFor)) this.updateDressing();
    // Before the mirror, because the first picture of a frame also draws the shadow maps.
    this.inputs.light?.update(camera, MOON_DIRECTION, this.sky.state);
    this.water.renderMirror(renderer, scene, camera);
  }

  getTerrainSampler(): TerrainSampler {
    return this.terrain;
  }

  getVantagePoints(): readonly [VantagePoint, ...VantagePoint[]] {
    return VANTAGE_POINTS;
  }

  getAuroraPhase(): AuroraPhase {
    const phase = auroraPhase(this.elapsed);
    return this.sky.isEnabled() ? phase : { ...phase, intensity: 0 };
  }

  dispose(): void {
    this.audio.dispose();
    this.atmosphere.dispose();
    this.southwest.dispose();
    this.boundary.dispose();
    this.ridge.dispose();
    this.ground.group.children.forEach((mesh) => (mesh as unknown as { geometry: { dispose(): void } }).geometry.dispose());
    for (const material of this.ground.materials) material.dispose();
    this.aretes?.geometry.dispose();
    this.aretes?.material.dispose();
    if (this.massifs) this.massifs.dispose();
    else this.inputs.massifs?.dispose();
    this.props.dispose();
    this.water.dispose();
    this.sky.dispose();
    this.erosion?.dispose();
    this.inputs.assets?.dispose();
    this.inputs.pbr?.dispose();
    this.inputs.eroded?.dispose();
    this.textures.dispose();
    this.contacts.dispose();
    this.root.clear();
  }

  /** Air and image light of the scene. `LightTransport` brings the picture, and its height fog replaces the scene fog. */
  private dressScene(scene: Scene, camera: PerspectiveCamera): void {
    camera.layers.enable(DETAIL_LAYER);
    camera.layers.enable(NEAR_SHADOW_LAYER);
    scene.fog = this.inputs.light ? null : this.fog;
    if (!this.inputs.light) return;
    scene.environmentIntensity = lerp(ENVIRONMENT_INTENSITY.quiet, ENVIRONMENT_INTENSITY.active, this.sky.auroraIntensity);
  }

  /** Rocks and plants for where the eye is now, in the light of now. */
  private updateDressing(): void {
    const eye = this.player?.eye;
    if (eye) this.pickedFor.copy(eye);
    this.ridge.update(this.elapsed, this.getAuroraPhase().intensity, eye);
    this.southwest.update(this.elapsed, this.groundLight, this.sky.auroraIntensity, eye);
    if (!eye) return;
    this.props.update(eye);
    this.boundary.update(eye);
  }

  /** The aurora is the main lamp. Everything on the ground follows it. */
  private light(elapsed: number): void {
    const { sky, shared } = this;
    sky.update(elapsed);
    const power = sky.auroraIntensity;
    shared.uClock.value = elapsed;
    const groundLight = groundAurora(this.groundLight.copy(sky.auroraLightColor));
    shared.uAuroraLight.value.copy(groundLight).multiplyScalar(power * 2.2);
    this.hemisphere.color.lerpColors(HEMISPHERE.quiet, HEMISPHERE.active, power);
    this.hemisphere.intensity = 2.9 + 0.1 * power;
    this.auroraFill.color.copy(groundLight);
    this.auroraFill.intensity = 1.25 * power;
    this.auroraFill.position.copy(sky.auroraDirection);
    // A quiet sky leaves the shapes to these two, so they rise a little as the aurora sinks.
    this.skylight.intensity = 1.95 - 0.1 * power;
    this.rimLight.intensity = 0.95 - 0.35 * power;
    this.fog.color.lerpColors(FOG.quiet, FOG.active, power);

    const phase = this.getAuroraPhase();
    this.updateDressing();
    if (this.player) this.atmosphere.update(elapsed, this.player, phase, this.reducedMotion);
  }
}
