import {
  BackSide,
  BoxGeometry,
  Color,
  CubeCamera,
  DirectionalLight,
  Group,
  HemisphereLight,
  type IUniform,
  MathUtils,
  Mesh,
  NoBlending,
  PCFShadowMap,
  type PerspectiveCamera,
  PMREMGenerator,
  Scene,
  ShaderChunk,
  ShaderMaterial,
  Vector3,
  Vector4,
  type WebGLCubeRenderTarget,
  type WebGLRenderer,
} from 'three';
import { SKY_REFLECTION_GLSL, type SkyUniforms } from '../world/AuroraSky';
import { type AuroraState, createAuroraState, CURTAINS, evaluateAurora, MAGNETIC_DIP } from '../world/auroraTimeline';
import type { Quality } from './quality';

const { clamp, smoothstep, degToRad } = MathUtils;

/*
 * One light transport for the whole scene: a moon with cascaded shadows, image based light from the night
 * sky and the aurora, a faint fill for deep shade, and one block of shader code for air, snow and rock.
 */

/** Height of the moon. Low enough to rake over ripples, cobbles and the ribs of the cliffs. */
export const MOON_ELEVATION = degToRad(20);
/** Unit direction toward the moon, in the south-west as the old night light was. */
export const MOON_DIRECTION: Readonly<Vector3> = new Vector3(-0.71, 0, 0.52)
  .normalize()
  .multiplyScalar(Math.cos(MOON_ELEVATION))
  .setY(Math.sin(MOON_ELEVATION));
export const MOON_COLOR = '#9db8dc';
export const MOON_INTENSITY = 2.6;

/**
 * Light of the whole night sky, and of dark ground from below. It casts no shadow, so it also reaches the cleft, the
 * vault of the arch and the stream beds. With the baked sky, moonlit level ground stays 3.5 to 5 times as bright as
 * its shade. Much more of it washes the moonlight out.
 */
export const NIGHT_FILL = { sky: '#4c6b96', ground: '#1c2633', intensity: 0.42 } as const;

// ---------------------------------------------------------------------------------------------------------
// Cascaded shadows

/** Far end of each cascade in metres from the eye. */
export const CASCADE_SPLITS = [22, 78, 240] as const;
const CASCADES = CASCADE_SPLITS.length;
/** Share of the half width of a map that is fully used. The rest, about 15%, fades in a straight line into the next cascade. */
const FULL_COVER = 0.83;
const COVER_END = 0.98;
/** A cascade moves in steps of this many texels. The far ones then stay as they are for many frames. */
const SNAP_TEXELS = [1, 16, 24] as const;
/**
 * Small rocks that throw a shadow into the first cascade only. Put such a mesh on this layer alone, and only when its
 * shadow is smaller than a texel of the second cascade. The main view shows this layer. The lagoon mirror does not.
 */
export const NEAR_SHADOW_LAYER = 2;
/** An eye that moves further than this in one frame, in metres, was put there. A walker makes 0.2 m at most. */
const JUMP = 1;
/** Width of the soft edge of a shadow in metres, and its limits in texels. Below 2.4 the texels show as stairs. */
const PENUMBRA = 0.085;
const SOFT_TEXELS = [2.4, 3.2] as const;
/** Samples of the soft edge in the first map and in the two far ones. Each one is a blend of four texels. The five of Three.js leave stairs in a wide edge. */
const SHADOW_TAPS = [12, 8] as const;
/** How far toward the moon a rock can stand and still throw its shadow into view, in metres. */
const CASTER_REACH = 420;
/**
 * A shadow gets softer with the distance to the rock that throws it. The arch throws its outline 20 m over the sand,
 * and with the edge of a pebble each block in it was a square tooth. Up to `near` metres an edge keeps PENUMBRA. From
 * there to `far` it grows to `widen` times that. Only the first cascade needs it: the texels of the others are as wide.
 */
const FAR_SHADOW = { near: 3, far: 15, widen: 4.1, taps: 8 } as const;
/** Pairs of samples for what stays of the crisp shade in the shadow of a far rock. With `taps` that is 20 samples at most. */
const CRISP_PAIRS = 6;
/** Metres of depth in the first map, near enough: the reach, and the map itself, which is 45 to 65 m deep. */
const FIRST_DEPTH = CASTER_REACH + 60;

/**
 * Three.js lights every surface with each of its directional lights. The three cascades are one moon, so only
 * the first of them carries light, and its shadow comes from the sharpest map that covers the point.
 * This works in every built-in material, and in materials that change those through `onBeforeCompile`.
 */
const KEY_SHADOW_GLSL = /* glsl */ `
#if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS == ${CASCADES}
	float icelandCover( vec4 coord ) {
		vec3 p = coord.xyz / coord.w;
		vec2 e = abs( p.xy * 2.0 - 1.0 );
		return p.z > 1.0 ? 0.0 : clamp( ( ${COVER_END.toFixed(2)} - max( e.x, e.y ) ) / ${(COVER_END - FULL_COVER).toFixed(2)}, 0.0, 1.0 );
	}
	/* A surface that takes the mean of each block of 2 x 2 pixels sets this. Its four pixels then turn the disc by even quarters. */
	bool icelandEvenTurn = false;
	#if defined( SHADOWMAP_TYPE_PCF )
		float icelandFarShade( sampler2DShadow map, vec3 p, int i, float turn, vec2 reach, float metre ) {
			float away = ${FAR_SHADOW.near.toFixed(1)} + ${(FAR_SHADOW.far - FAR_SHADOW.near).toFixed(1)} * sqrt( ( float( i ) + 0.5 ) / ${FAR_SHADOW.taps.toFixed(1)} );
			return 1.0 - texture( map, vec3( p.xy + vogelDiskSample( i, ${FAR_SHADOW.taps}, turn ) * reach * ${FAR_SHADOW.widen.toFixed(1)}, p.z + metre * away ) );
		}
		/* The place in the map with its bias, the turn of the disc and its reach. Each function takes them once. */
		vec3 icelandShadowPlace( DirectionalLightShadow light, vec4 coord, out float turn, out vec2 reach ) {
			vec3 p = coord.xyz / coord.w;
			#ifdef USE_REVERSED_DEPTH_BUFFER
				p.z -= light.shadowBias;
			#else
				p.z += light.shadowBias;
			#endif
			/* With noise, the mean of each block had other turns than the next, and a soft edge on snow showed a fine hatch. */
			vec2 odd = mod( floor( gl_FragCoord.xy ), 2.0 );
			turn = 6.28318531 * ( icelandEvenTurn ? 0.5 * odd.x + 0.25 * odd.y : interleavedGradientNoise( gl_FragCoord.xy ) );
			reach = light.shadowRadius / light.shadowMapSize;
			return p;
		}
		/* The first map: an even disc, turned in every pixel, so that a wide edge becomes a smooth slope and never stairs. */
		float icelandNearShadow( sampler2DShadow map, DirectionalLightShadow light, vec4 coord ) {
			#ifdef USE_REVERSED_DEPTH_BUFFER
				const float METRE = ${(1 / FIRST_DEPTH).toFixed(7)}; // one metre toward the moon
			#else
				const float METRE = -${(1 / FIRST_DEPTH).toFixed(7)};
			#endif
			float turn;
			vec2 reach;
			vec3 p = icelandShadowPlace( light, coord, turn, reach );
			// Shade of far rocks. A tap further out counts only rocks further away, so the edge widens without a step.
			float far = 0.0;
			for ( int i = 1; i < ${FAR_SHADOW.taps}; i += 2 ) far += icelandFarShade( map, p, i, turn, reach, METRE );
			float open = 0.0;
			if ( far > 0.0 ) {
				for ( int i = 0; i < ${FAR_SHADOW.taps}; i += 2 ) far += icelandFarShade( map, p, i, turn, reach, METRE );
				far /= ${FAR_SHADOW.taps.toFixed(1)};
				if ( far <= 0.999 ) {
					// What stays of the crisp shade: all of it near the rock, and less and less as the wide one takes over.
					float near = 0.0;
					for ( int i = 0; i < ${CRISP_PAIRS}; i ++ ) {
						vec2 at = p.xy + vogelDiskSample( i, ${CRISP_PAIRS}, turn ) * reach;
						near += max( texture( map, vec3( at, p.z + METRE * ( ${(2 * FAR_SHADOW.near + 1).toFixed(1)} + ${((FAR_SHADOW.far - FAR_SHADOW.near) / CRISP_PAIRS).toFixed(3)} * ( float( i ) + 0.5 ) ) ) ) - texture( map, vec3( at, p.z ) ), 0.0 );
					}
					open = 1.0 - min( 1.0, far + near / ${CRISP_PAIRS.toFixed(1)} );
				}
			} else {
				for ( int i = 0; i < ${SHADOW_TAPS[0]}; i ++ ) open += texture( map, vec3( p.xy + vogelDiskSample( i, ${SHADOW_TAPS[0]}, turn ) * reach, p.z ) );
				open /= ${SHADOW_TAPS[0].toFixed(1)};
			}
			return mix( 1.0, open, light.shadowIntensity );
		}
		/* The two far maps: the same disc, and no look for far rocks. */
		float icelandFarCascadeShadow( sampler2DShadow map, DirectionalLightShadow light, vec4 coord ) {
			float turn;
			vec2 reach;
			vec3 p = icelandShadowPlace( light, coord, turn, reach );
			float open = 0.0;
			for ( int i = 0; i < ${SHADOW_TAPS[1]}; i ++ ) open += texture( map, vec3( p.xy + vogelDiskSample( i, ${SHADOW_TAPS[1]}, turn ) * reach, p.z ) );
			return mix( 1.0, open / ${SHADOW_TAPS[1].toFixed(1)}, light.shadowIntensity );
		}
	#else
		#define icelandNearShadow( map, light, coord ) getShadow( map, light.shadowMapSize, light.shadowIntensity, light.shadowBias, light.shadowRadius, coord )
		#define icelandFarCascadeShadow( map, light, coord ) icelandNearShadow( map, light, coord )
	#endif
	/* The shadow at this pixel once the lamp has asked for it. A finish then reads it here and does not sum it again. */
	bool icelandKeyKnown = false;
	float icelandKeyOpen = 1.0;
	float icelandKeyShadow() {
		float open = 0.0;
		float rest = 1.0;
${CASCADE_SPLITS.map(
  (_, i) => /* glsl */ `
		if ( rest > 0.001 ) {
			float share = rest * icelandCover( vDirectionalShadowCoord[ ${i} ] );
			if ( share > 0.0 ) open += share * ${i === 0 ? 'icelandNearShadow' : 'icelandFarCascadeShadow'}( directionalShadowMap[ ${i} ], directionalLightShadows[ ${i} ], vDirectionalShadowCoord[ ${i} ] );
			rest -= share;
		}`,
).join('')}
		icelandKeyOpen = open + rest;
		return icelandKeyOpen;
	}
#endif
`;

const CALL = 'RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );';

/** Adds the cascades to the shader library of Three.js. Safe to call again. Call it before any material compiles. */
export function installCascadeShader(chunks = ShaderChunk as Record<string, string>): void {
  if (chunks.shadowmap_pars_fragment!.includes('icelandKeyShadow')) return;
  const lights = chunks.lights_fragment_begin!;
  const start = lights.indexOf('getDirectionalLightInfo( directionalLight, directLight );');
  const test = lights.indexOf('#if defined( USE_SHADOWMAP )', start);
  const end = lights.indexOf(CALL, test);
  if (start < 0 || test < 0 || end < 0) throw new Error('This version of Three.js has other light shader code. Update installCascadeShader');
  const original = lights.slice(test, end + CALL.length);
  const cascaded = /* glsl */ `
		#if defined( USE_SHADOWMAP ) && ( NUM_DIR_LIGHT_SHADOWS == ${CASCADES} ) && ( UNROLLED_LOOP_INDEX < ${CASCADES} )
			#if UNROLLED_LOOP_INDEX == 0
				directLight.color *= ( directLight.visible && receiveShadow ) ? icelandKeyShadow() : 1.0;
				icelandKeyKnown = true;
				${CALL}
			#endif
		#else
			${original}
		#endif`;
  chunks.lights_fragment_begin = lights.slice(0, test) + cascaded + lights.slice(end + CALL.length);
  chunks.shadowmap_pars_fragment += KEY_SHADOW_GLSL;
}

/** Smallest sphere around the part of the view between two distances: how far ahead its middle is, and its radius. */
export function sliceSphere(near: number, far: number, fov: number, aspect: number): { ahead: number; radius: number } {
  const up = Math.tan(degToRad(fov) / 2);
  const spread = up * up * (1 + aspect * aspect);
  const ahead = Math.min(far, ((near + far) / 2) * (1 + spread));
  return { ahead, radius: Math.sqrt((far - ahead) ** 2 + far * far * spread) };
}

export interface CascadeOptions {
  /** Edge of each shadow map in pixels. */
  readonly mapSize?: number;
  /** In metres. See CASTER_REACH. */
  readonly casterReach?: number;
}

/**
 * The moon. Three shadow maps follow the eye, each on its own fixed grid, so no shadow edge crawls while walking.
 * A map is drawn again only when it moved. The nearest is drawn in every frame, for things that sway.
 *
 * In a fast turn both far maps move in the same frame, and to draw both is a stall. While `live` is true, one of them
 * then waits for the next frame, and never longer. It waits only while the map that is there still fully covers its
 * part of the new view. Its texels lie on the same grid, so the shadows in that part are the same as without the wait.
 *
 * No other directional light may cast shadows. All maps are drawn by the first `render` of a frame, which can be
 * the lagoon mirror, so everything that casts must be visible there too.
 */
export class CascadeShadowRig {
  readonly root = new Group();
  readonly lights: readonly DirectionalLight[];
  /** True only for frames of the live clock. Without it every map that moved is drawn at once, as stills need. */
  live = false;

  private readonly casterReach: number;
  private readonly placed = CASCADE_SPLITS.map(() => new Vector3(NaN, NaN, NaN));
  private readonly sizes = CASCADE_SPLITS.map(() => 0);
  private readonly wanted = CASCADE_SPLITS.map(() => ({ place: new Vector3(), half: 0, moved: false }));
  private readonly lastEye = new Vector3(NaN, NaN, NaN);
  /** The far cascade that waited in the last frame, or null. It goes first now. */
  private waited: 1 | 2 | null = null;
  private readonly toMoon = new Vector3(NaN, NaN, NaN);
  private stale = true;

  constructor(
    private readonly renderer: WebGLRenderer,
    { mapSize = 2048, casterReach = CASTER_REACH }: CascadeOptions = {},
  ) {
    installCascadeShader();
    this.casterReach = casterReach;
    renderer.shadowMap.enabled = true;
    // The soft filter. PCFSoftShadowMap was merged into it, and setting that name now gives hard edges in
    // every material that compiles before the first shadow pass.
    renderer.shadowMap.type = PCFShadowMap;
    renderer.shadowMap.autoUpdate = false;
    this.lights = CASCADE_SPLITS.map((far, i) => {
      const light = new DirectionalLight(MOON_COLOR, i === 0 ? MOON_INTENSITY : 0);
      light.name = `moon-${far}m`;
      light.castShadow = true;
      light.shadow.autoUpdate = false;
      light.shadow.camera.near = 0;
      // Things on every layer throw shadows, also those that the lagoon mirror leaves out.
      light.shadow.camera.layers.enableAll();
      if (i > 0) light.shadow.camera.layers.disable(NEAR_SHADOW_LAYER);
      this.root.add(light, light.target);
      return light;
    });
    this.setMapSize(mapSize);
    renderer.domElement.addEventListener('webglcontextrestored', this.invalidate);
  }

  get mapSize(): number {
    return this.lights[0]!.shadow.mapSize.x;
  }

  setMapSize(size: number): void {
    for (const { shadow } of this.lights) shadow.mapSize.set(size, size);
    this.stale = true;
  }

  /** Graphics memory of the maps: 24-bit depth, and the colour that Three.js adds to each. */
  get estimatedBytes(): number {
    return CASCADES * this.mapSize ** 2 * 8;
  }

  /** Draws all maps again in the next frame. For new rocks and trees, and after a lost graphics context. */
  readonly invalidate = (): void => {
    this.stale = true;
  };

  update(camera: PerspectiveCamera, keyDir: Readonly<Vector3>): void {
    camera.updateMatrixWorld();
    toward.copy(keyDir).normalize();
    if (toward.distanceToSquared(this.toMoon) > 1e-10) {
      this.toMoon.copy(toward);
      this.stale = true;
    }
    // The same axes as the shadow camera gets from lookAt.
    side.set(0, 1, 0).cross(toward).normalize();
    above.crossVectors(toward, side);
    eye.setFromMatrixPosition(camera.matrixWorld);
    camera.getWorldDirection(ahead);
    const rise = Math.asin(clamp(toward.y, 0.05, 1));

    this.wanted.forEach((want, i) => {
      const { ahead: reach, radius } = sliceSphere(i === 0 ? camera.near : CASCADE_SPLITS[i - 1]!, CASCADE_SPLITS[i]!, camera.fov, camera.aspect);
      // A step moves the middle by up to half its length, and the sphere must stay inside the full cover.
      want.half = Math.ceil((radius / (FULL_COVER - SNAP_TEXELS[i]! / this.mapSize)) * 8) / 8;
      const step = this.stepOf(i, want.half);
      middle.copy(eye).addScaledVector(ahead, reach);
      want.place.set(Math.round(middle.dot(side) / step), Math.round(middle.dot(above) / step), Math.round(middle.dot(toward) / step));
      want.moved = this.stale || want.half !== this.sizes[i] || !want.place.equals(this.placed[i]!);
    });

    let waits: 1 | 2 | null = null;
    if (this.live && !this.stale && this.wanted[1]!.moved && this.wanted[2]!.moved && eye.distanceTo(this.lastEye) <= JUMP) {
      // The one that waited last time cannot wait again.
      if (this.waited !== 2 && this.stillCovers(2, camera)) waits = 2;
      else if (this.waited !== 1 && this.stillCovers(1, camera)) waits = 1;
    }
    this.waited = waits;
    this.lastEye.copy(eye);

    this.lights.forEach((light, i) => {
      const { shadow } = light;
      const { place, half, moved } = this.wanted[i]!;
      if (moved && i !== waits) {
        this.placed[i]!.copy(place);
        this.sizes[i] = half;
        const texel = (2 * half) / this.mapSize;
        const step = this.stepOf(i, half);
        light.target.position
          .set(0, 0, 0)
          .addScaledVector(side, place.x * step)
          .addScaledVector(above, place.y * step)
          .addScaledVector(toward, place.z * step);
        light.position.copy(light.target.position).addScaledVector(toward, half + this.casterReach);
        light.updateMatrixWorld();
        light.target.updateMatrixWorld();
        const view = shadow.camera;
        view.left = view.bottom = -half;
        view.right = view.top = half;
        view.far = 2 * half + this.casterReach;
        view.updateProjectionMatrix();
        shadow.radius = clamp(PENUMBRA / texel, ...SOFT_TEXELS);
        // Level ground is almost edge-on to a low moon. This lift is what the filter needs to clear it there.
        shadow.normalBias = texel * (0.5 + shadow.radius) * Math.cos(rise);
        shadow.bias = (-0.3 * texel) / view.far;
        shadow.needsUpdate = true;
      }
      if (i === 0) shadow.needsUpdate = true;
    });
    this.stale = false;
    this.renderer.shadowMap.needsUpdate = true;
  }

  /** Metres between two places of a map. */
  private stepOf(i: number, half: number): number {
    return ((2 * half) / this.mapSize) * SNAP_TEXELS[i]!;
  }

  /**
   * Whether the map of cascade `i`, where it is now, still holds its whole part of this view at full strength. That part
   * is convex, so its eight corners tell. Uses the axes that `update` has just set.
   */
  private stillCovers(i: number, camera: PerspectiveCamera): boolean {
    const half = this.sizes[i]!;
    if (half !== this.wanted[i]!.half) return false;
    const step = this.stepOf(i, half);
    const place = this.placed[i]!;
    const up = Math.tan(degToRad(camera.fov) / 2);
    for (const depth of [CASCADE_SPLITS[i - 1]!, CASCADE_SPLITS[i]!]) {
      for (let k = 0; k < 4; k++) {
        corner.set((k & 1 ? 1 : -1) * up * camera.aspect * depth, (k & 2 ? 1 : -1) * up * depth, -depth).applyMatrix4(camera.matrixWorld);
        const across = Math.abs(corner.dot(side) - place.x * step);
        const along = Math.abs(corner.dot(above) - place.y * step);
        // In depth the map has no soft end, and as much room toward the moon as every caster needs.
        if (Math.max(across, along) > FULL_COVER * half || Math.abs(corner.dot(toward) - place.z * step) > half) return false;
      }
    }
    return true;
  }

  dispose(): void {
    this.renderer.domElement.removeEventListener('webglcontextrestored', this.invalidate);
    for (const light of this.lights) light.dispose();
    this.root.removeFromParent();
    this.root.clear();
  }
}

const toward = new Vector3();
const side = new Vector3();
const above = new Vector3();
const eye = new Vector3();
const ahead = new Vector3();
const middle = new Vector3();
const corner = new Vector3();

// ---------------------------------------------------------------------------------------------------------
// Aurora as two broad lamps

export type ClimateUniforms = Record<
  | 'uAuroraLobeDir0'
  | 'uAuroraLobeDir1'
  | 'uAuroraLobeColor0'
  | 'uAuroraLobeColor1'
  | 'uSkyBounceColor'
  | 'uMoonDir'
  | 'uMoonColor'
  | 'uMistShape',
  IUniform
>;

/** Density of the valley mist per metre at its base, the height over which it thins, its base, and the haze per metre. */
export const VALLEY_MIST = { density: 0.001, height: 40, base: 0, haze: 0.0005 } as const;

const ZENITH = new Color('#050914').multiplyScalar(1.15);
const HORIZON = new Color('#12282f').multiplyScalar(0.95);

/**
 * The aurora as it falls on things. Its lines are so pure that snow and pale wood turn to mint under them, but an eye
 * in the dark sees such light almost white. `blend` goes toward `white`, then `saturation` is the most that is left,
 * and `strength` keeps the baked aurora under the moon. The great veils light the ground 3.3 times as much as the thin
 * curtains did. With 0.24 and a saturation of 0.4, snow looked the same with and without an aurora. With 0.34, moonlit
 * level snow is still twice as bright as its shade in the strongest storm, and about 3.6 times without an aurora: more
 * strength would wash the moonlight out. The aurora in the sky does not use any of this.
 */
export const GROUND_AURORA = { white: '#b8d4d8', blend: 0.6, saturation: 0.57, strength: 0.32 } as const;

const luma = ({ r, g, b }: Color): number => 0.2126 * r + 0.7152 * g + 0.0722 * b;
const PALE = new Color(GROUND_AURORA.white);
PALE.multiplyScalar(1 / luma(PALE));

/** Changes the colour in place and keeps its brightness. GROUND_AURORA_GLSL has the same sum. */
export function groundAurora(color: Color): Color {
  const light = luma(color);
  color.lerp(paler.copy(PALE).multiplyScalar(light), GROUND_AURORA.blend);
  const high = Math.max(color.r, color.g, color.b);
  const spread = high - Math.min(color.r, color.g, color.b);
  const most = GROUND_AURORA.saturation;
  const cut = clamp((spread - most * high) / Math.max(spread + most * (light - high), 1e-6), 0, 1);
  return color.lerp(paler.setRGB(light, light, light), cut);
}
const paler = new Color();

const GROUND_AURORA_GLSL = /* glsl */ `
vec3 groundAurora( vec3 c ) {
  float light = dot( c, vec3( 0.2126, 0.7152, 0.0722 ) );
  c = mix( c, light * vec3( ${PALE.toArray().map((v) => v.toFixed(5)).join(', ')} ), ${GROUND_AURORA.blend.toFixed(3)} );
  float high = max( c.r, max( c.g, c.b ) );
  float spread = high - min( c.r, min( c.g, c.b ) );
  const float MOST = ${GROUND_AURORA.saturation.toFixed(3)};
  return mix( c, vec3( light ), clamp( ( spread - MOST * high ) / max( spread + MOST * ( light - high ), 0.000001 ), 0.0, 1.0 ) );
}
`;

export const createClimateUniforms = (): ClimateUniforms => ({
  uAuroraLobeDir0: { value: new Vector3(0, 0.45, -0.89) },
  uAuroraLobeDir1: { value: new Vector3(0, 0.97, 0.24) },
  uAuroraLobeColor0: { value: new Color(0) },
  uAuroraLobeColor1: { value: new Color(0) },
  uSkyBounceColor: { value: new Color() },
  uMoonDir: { value: MOON_DIRECTION.clone() },
  uMoonColor: { value: new Color(MOON_COLOR).multiplyScalar(MOON_INTENSITY) },
  uMistShape: { value: new Vector4(VALLEY_MIST.density, 1 / VALLEY_MIST.height, VALLEY_MIST.base, VALLEY_MIST.haze) },
});

/**
 * Splits the sheets into the northern sky and the sky overhead. Every sheet moves smoothly between the two, so no
 * light jumps. Lobe colours are irradiance, as the colours of lights are in Three.js.
 */
export function updateAuroraLobes(uniforms: ClimateUniforms, state: AuroraState, enabled: boolean): void {
  const north = uniforms.uAuroraLobeDir0.value as Vector3;
  const over = uniforms.uAuroraLobeDir1.value as Vector3;
  north.set(0, 0.0045, -0.0089);
  over.set(0, 0.0097, 0.0024);
  let northern = 0;
  let overhead = 0;
  for (let i = 0; i < CURTAINS; i++) {
    const gain = state.look[i * 4 + 2]!;
    if (gain <= 0) continue;
    sheet.set(state.look[i * 4]! * 0.4, 128, state.shape[i * 4]! + 128 / Math.tan(MAGNETIC_DIP)).normalize();
    const weight = gain * (0.25 + 0.75 * sheet.y * sheet.y);
    const share = smoothstep(-sheet.z, -0.1, 0.7);
    north.addScaledVector(sheet, weight * share);
    over.addScaledVector(sheet, weight * (1 - share));
    northern += weight * share;
    overhead += weight * (1 - share);
  }
  north.normalize();
  over.normalize();
  const on = enabled ? 1 : 0;
  const glow = uniforms.uAuroraLobeColor0.value as Color;
  const crown = uniforms.uAuroraLobeColor1.value as Color;
  glow.setRGB(0.3, 0.86, 0.6).lerp(CYAN, 0.35).multiplyScalar(on * 1.1 * Math.min(1, northern));
  crown
    .setRGB(0.34, 0.86, 0.58)
    .lerp(VIOLET, 0.28 * state.magenta)
    .lerp(RUBY, 0.08 * state.crimson)
    .multiplyScalar(on * 1.1 * Math.min(1, overhead + 0.45 * state.corona));
  groundAurora(glow);
  groundAurora(crown);
  (uniforms.uSkyBounceColor.value as Color)
    .copy(HORIZON)
    .lerp(ZENITH, 0.38)
    .add(tint.copy(glow).add(crown).multiplyScalar(0.012));
}

const sheet = new Vector3();
const tint = new Color();
const CYAN = new Color(0.12, 0.62, 0.66);
const VIOLET = new Color(0.6, 0.16, 0.74);
const RUBY = new Color(0.6, 0.06, 0.12);

// ---------------------------------------------------------------------------------------------------------
// Image based light

/** The skies that are baked once, and the second of the aurora cycle that each one shows. */
export const ENVIRONMENT_STATES = [
  { name: 'aurora-off', time: null },
  { name: 'arc', time: 20 },
  { name: 'curtains', time: 92 },
  { name: 'corona', time: 166 },
] as const;

/** Share of each baked sky in the light of this moment. The shares are never negative and sum to 1. */
export function environmentWeights(state: AuroraState, enabled: boolean): [off: number, arc: number, curtains: number, corona: number] {
  if (!enabled) return [1, 0, 0, 0];
  const present = clamp(state.energy / 0.34, 0, 1);
  const corona = clamp(state.corona, 0, 1);
  const curtains = smoothstep(state.energy, 0.42, 0.64) * (1 - corona);
  return [1 - present, present * (1 - corona - curtains), present * curtains, present * corona];
}

/**
 * What a dark-adapted eye takes from the plain sky, more than the picture shows. `sky` is a share of the clear sky.
 * `band` is pale indigo light low in the sky all around, which thins with height: walls and hollows in the shade of
 * the moon live on it. `ground` is sand with old snow in its hollows, as seen from under an overhang.
 */
export const NIGHT_DOME = { sky: 1.6, band: [0.019, 0.0205, 0.0265], thin: 3, ground: [0.085, 0.09, 0.1] } as const;
const vec3Code = (v: readonly number[]) => `vec3( ${v.map((n) => n.toFixed(5)).join(', ')} )`;

/** Vertex stage for the inside of a box around the origin. */
export const ENVIRONMENT_VERTEX = /* glsl */ `
varying vec3 vRay;
void main() {
  vRay = position;
  gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
}
`;

/** Night sky, aurora, a ring of moonlit mountains and black sand, as light sources for every surface. */
export const ENVIRONMENT_FRAGMENT = /* glsl */ `
varying vec3 vRay;
uniform vec3 uMoonDir;
uniform vec3 uMoonColor;
uniform vec3 uAuroraLobeDir1;
uniform vec3 uAuroraLobeColor0;
uniform vec3 uAuroraLobeColor1;
${SKY_REFLECTION_GLSL}
${GROUND_AURORA_GLSL}
const float FILL = ${NIGHT_DOME.sky.toFixed(3)};
const vec3 BAND = ${vec3Code(NIGHT_DOME.band)};
void main() {
  vec3 dir = normalize( vRay );
  float around = atan( dir.z, dir.x );
  float ridge = 0.125 + 0.050 * sin( 2.0 * around + 1.3 ) + 0.032 * sin( 5.0 * around + 0.4 ) + 0.018 * sin( 11.0 * around + 2.0 ) + 0.009 * sin( 23.0 * around );
  float up = max( dir.y, 0.0 );
  vec3 plain = clearSky( up );
  vec3 glow = max( skyToward( vec3( dir.x, up, dir.z ), 0.05 ) - plain, vec3( 0.0 ) );
  // Magenta lower borders gather around the crown of a substorm.
  glow += MAGENTA * uMagenta * uEnergy * 0.16 * pow( max( dot( dir, uAuroraLobeDir1 ), 0.0 ), 7.0 );
  vec3 sky = plain * FILL + BAND * exp( -${NIGHT_DOME.thin.toFixed(1)} * up ) + groundAurora( glow ) * ${GROUND_AURORA.strength.toFixed(3)};
  // Air lit around the moon. The disc itself is the directional light and stays out of this picture.
  float glare = max( dot( dir, uMoonDir ), 0.0 );
  sky += uMoonColor * ( 0.0050 * pow( glare, 5.0 ) + 0.018 * pow( glare, 48.0 ) );

  vec3 ambient = 3.14159 * FILL * 0.55 * mix( uHorizon, uZenith, 0.38 ) + 1.2 * BAND + ${(0.42 * GROUND_AURORA.strength).toFixed(3)} * ( uAuroraLobeColor0 + uAuroraLobeColor1 );
  // Each mountain turns its face to the viewer.
  vec3 face = normalize( vec3( -dir.x, 0.62, -dir.z ) );
  float height = clamp( dir.y / ridge, 0.0, 1.0 );
  float snow = smoothstep( 0.22, 0.85, height + 0.22 * sin( 31.0 * around + 9.0 * height ) + 0.12 * sin( 67.0 * around ) );
  vec3 slope = mix( vec3( 0.036, 0.038, 0.042 ), vec3( 0.46, 0.50, 0.55 ), snow );
  slope *= 0.31831 * ( uMoonColor * max( dot( face, uMoonDir ), 0.0 ) + ambient );
  slope = mix( slope, plain + 0.6 * BAND, 0.35 );
  vec3 sand = ${vec3Code(NIGHT_DOME.ground)} * 0.31831 * ( uMoonColor * uMoonDir.y + ambient );

  vec3 color = mix( slope, sky, smoothstep( ridge - 0.012, ridge + 0.012, dir.y ) );
  color = mix( sand, color, smoothstep( -0.05, 0.015, dir.y ) );
  gl_FragColor = vec4( min( color, vec3( 24.0 ) ), 1.0 );
}
`;

/** Filtering is a sum, so a mix of filtered skies is the filtered mix. Each level of roughness is mixed by itself. */
export const ENVIRONMENT_MIX_FRAGMENT = /* glsl */ `
varying vec3 vRay;
uniform samplerCube uSky0;
uniform samplerCube uSky1;
uniform samplerCube uSky2;
uniform samplerCube uSky3;
uniform vec4 uShare;
uniform float uLevel;
void main() {
  vec3 color = vec3( 0.0 );
  if ( uShare.x > 0.0 ) color += uShare.x * textureLod( uSky0, vRay, uLevel ).rgb;
  if ( uShare.y > 0.0 ) color += uShare.y * textureLod( uSky1, vRay, uLevel ).rgb;
  if ( uShare.z > 0.0 ) color += uShare.z * textureLod( uSky2, vRay, uLevel ).rgb;
  if ( uShare.w > 0.0 ) color += uShare.w * textureLod( uSky3, vRay, uLevel ).rgb;
  gl_FragColor = vec4( color, 1.0 );
}
`;

/** A smaller change than this in every share is not worth a new mix. */
const MIX_STEP = 0.012;

/**
 * `scene.environment` for physical materials. Four skies are baked with the GGX filter of Three.js when the scene
 * starts. After that a mix of them costs 36 small draws, and only while the aurora changes.
 */
export class AuroraEnvironmentIBL {
  private readonly skies: WebGLCubeRenderTarget[] = [];
  private mixed: WebGLCubeRenderTarget | null = null;
  private readonly shown = new Vector4(NaN, NaN, NaN, NaN);
  private readonly wanted = new Vector4(1, 0, 0, 0);
  private readonly box = new BoxGeometry(5, 5, 5);
  private readonly climate = createClimateUniforms();
  private readonly skyUniforms: SkyUniforms = {
    uTime: { value: 0 },
    uShape: { value: Array.from({ length: CURTAINS }, () => new Vector4()) },
    uLook: { value: Array.from({ length: CURTAINS }, () => new Vector4()) },
    uEnergy: { value: 0 },
    uMagenta: { value: 0 },
    uCrimson: { value: 0 },
    uCorona: { value: 0 },
    uZenith: { value: ZENITH },
    uHorizon: { value: HORIZON },
  };
  private readonly dome = new ShaderMaterial({
    name: 'aurora-environment',
    uniforms: { ...this.skyUniforms, ...this.climate },
    vertexShader: ENVIRONMENT_VERTEX,
    fragmentShader: ENVIRONMENT_FRAGMENT,
    side: BackSide,
    depthWrite: false,
  });
  private readonly mixer = new ShaderMaterial({
    name: 'aurora-environment-mix',
    uniforms: {
      uSky0: { value: null },
      uSky1: { value: null },
      uSky2: { value: null },
      uSky3: { value: null },
      uShare: { value: this.shown },
      uLevel: { value: 0 },
    },
    vertexShader: ENVIRONMENT_VERTEX,
    fragmentShader: ENVIRONMENT_MIX_FRAGMENT,
    side: BackSide,
    blending: NoBlending,
    depthTest: false,
    depthWrite: false,
  });
  private readonly room = new Scene();
  private readonly walls = new Mesh(this.box, this.dome);
  private readonly cube = new CubeCamera(1, 10, null as unknown as WebGLCubeRenderTarget);

  constructor(
    private readonly renderer: WebGLRenderer,
    private readonly scene: Scene,
  ) {
    this.walls.frustumCulled = false;
    this.room.add(this.walls);
    this.bake();
    renderer.domElement.addEventListener('webglcontextrestored', this.bake);
  }

  /** Bakes all skies. Runs again after a lost graphics context, because that empties every texture. */
  readonly bake = (): void => {
    this.release();
    const generator = new PMREMGenerator(this.renderer);
    this.walls.material = this.dome;
    const state = createAuroraState();
    for (const { time } of ENVIRONMENT_STATES) {
      this.pose(evaluateAurora(time ?? 0, state), time !== null);
      this.skies.push(generator.fromScene(this.room, 0, 1, 10));
    }
    // One more of the same kind holds the mix.
    this.mixed = generator.fromScene(this.room, 0, 1, 10);
    generator.dispose();
    this.skies.forEach((sky, i) => (this.mixer.uniforms[`uSky${i}`]!.value = sky.texture));
    this.shown.set(NaN, NaN, NaN, NaN);
    this.scene.environment = this.mixed.texture;
    this.mix();
  };

  /** Follows the aurora. Off and on take effect at once. */
  update(state: AuroraState, enabled: boolean): void {
    this.wanted.set(...environmentWeights(state, enabled));
    this.mix();
  }

  /** Graphics memory of the baked skies and the mix. */
  get estimatedBytes(): number {
    return [...this.skies, this.mixed].reduce((sum, sky) => sum + (sky ? sky.width ** 2 * 6 * 8 * (4 / 3) : 0), 0);
  }

  dispose(): void {
    this.renderer.domElement.removeEventListener('webglcontextrestored', this.bake);
    if (this.mixed && this.scene.environment === this.mixed.texture) this.scene.environment = null;
    this.release();
    this.box.dispose();
    this.dome.dispose();
    this.mixer.dispose();
  }

  private release(): void {
    for (const sky of this.skies) sky.dispose();
    this.skies.length = 0;
    this.mixed?.dispose();
    this.mixed = null;
  }

  private pose(state: AuroraState, on: boolean): void {
    const { skyUniforms, climate } = this;
    const share = on ? 1 : 0;
    updateAuroraLobes(climate, state, on);
    skyUniforms.uTime.value = state.time;
    skyUniforms.uEnergy.value = state.energy * share;
    skyUniforms.uMagenta.value = state.magenta * share;
    skyUniforms.uCrimson.value = state.crimson * share;
    skyUniforms.uCorona.value = state.corona * share;
    for (let i = 0; i < CURTAINS; i++) {
      (skyUniforms.uShape.value[i] as Vector4).fromArray(state.shape, i * 4);
      const look = (skyUniforms.uLook.value[i] as Vector4).fromArray(state.look, i * 4);
      look.z *= share;
    }
  }

  private mix(): void {
    const { shown, wanted, mixed, cube, walls } = this;
    if (!mixed) return;
    const change = Math.max(...wanted.toArray().map((share, i) => Math.abs(share - shown.getComponent(i))));
    // The first comparison is with NaN, which is never small.
    if (change < MIX_STEP) return;
    shown.copy(wanted);
    walls.material = this.mixer;
    cube.renderTarget = mixed;
    const levels = mixed.texture.mipmaps!.length;
    for (let level = 0; level < levels; level++) {
      this.mixer.uniforms.uLevel!.value = level;
      cube.activeMipmapLevel = level;
      const size = mixed.width >> level;
      mixed.viewport.set(0, 0, size, size);
      cube.update(this.renderer, this.room);
    }
    mixed.viewport.set(0, 0, mixed.width, mixed.height);
  }
}

// ---------------------------------------------------------------------------------------------------------
// Shared shader code

/**
 * Air, snow and rock for the ground, cliffs, columns and water. Give the material all `ClimateUniforms` too.
 * It adds only light and air that Three.js does not have, so it goes after its lighting. Colours are linear.
 *
 * `icelandHeightFog` replaces `scene.fog` and `aerial`. Using it with either of them counts the air twice.
 */
export const CLIMATE_ATMO_GLSL = /* glsl */ `
#ifndef CLIMATE_ATMO
#define CLIMATE_ATMO
uniform vec3 uAuroraLobeDir0;
uniform vec3 uAuroraLobeDir1;
uniform vec3 uAuroraLobeColor0;
uniform vec3 uAuroraLobeColor1;
uniform vec3 uSkyBounceColor;
uniform vec3 uMoonDir;
uniform vec3 uMoonColor;
uniform vec4 uMistShape; // density per metre at the base, 1 / height, base, haze per metre

float icelandLuma( vec3 c ) { return dot( c, vec3( 0.2126, 0.7152, 0.0722 ) ); }
/* Keeps the hue and bends the strength, so that the result never passes 'most'. */
vec3 icelandSoftCap( vec3 c, float most ) {
  c = max( c, vec3( 0.0 ) );
  return c / ( 1.0 + icelandLuma( c ) / most );
}
float icelandPhase( float mu, float g ) {
  float g2 = g * g;
  return 0.0795775 * ( 1.0 - g2 ) / pow( max( 1.0 + g2 - 2.0 * g * mu, 0.0001 ), 1.5 );
}
/* Exact depth of air that thins with height, along a straight line between two heights. */
float icelandMistDepth( float from, float to, float len ) {
  float h0 = max( from - uMistShape.z, 0.0 ) * uMistShape.y;
  float h1 = max( to - uMistShape.z, 0.0 ) * uMistShape.y;
  float k = h1 - h0;
  float mean = abs( k ) < 0.02 ? exp( -h0 ) * ( 1.0 - 0.5 * k ) : ( exp( -h0 ) - exp( -h1 ) ) / k;
  return uMistShape.x * mean * len;
}
/*
 * Cold valley air. The foot of a wall fades before its crest, and near things stay clear.
 * 'auroraLight' is colour times strength at the ground, as in uAuroraLight.
 */
vec3 icelandHeightFog( vec3 color, vec3 worldPos, vec3 cameraPos, vec3 auroraLight ) {
  vec3 sight = worldPos - cameraPos;
  float len = max( length( sight ), 0.001 );
  vec3 dir = sight / len;
  // Air scatters blue out of the path first.
  vec3 haze = uMistShape.w * vec3( 0.72, 1.0, 1.42 ) * len;
  float mist = icelandMistDepth( cameraPos.y, worldPos.y, len ) * mix( 0.35, 1.0, smoothstep( 10.0, 160.0, len ) );
  vec3 through = exp( -( haze + mist ) );
  float toMoon = dot( dir, uMoonDir );
  vec3 air = uSkyBounceColor * 0.80;
  air += uMoonColor * ( 0.0016 + 0.0100 * icelandPhase( toMoon, 0.55 ) );
  air += auroraLight * vec3( 0.0010, 0.0024, 0.0023 ) * ( 0.7 + 0.6 * max( dot( dir, uAuroraLobeDir0 ), 0.0 ) );
  return color * through + air * ( 1.0 - through );
}
/*
 * Light travels a short way inside snow, so the line between light and shade is wide, soft and blue. Under an
 * aurora it has a breath of green. Gives light to add. 'shadow' is the moon's shadow, 1 in the open.
 */
vec3 icelandSnowScatter( vec3 albedo, vec3 normal, vec3 toEye, float shadow ) {
  float snow = smoothstep( 0.35, 0.68, min( albedo.r, albedo.b ) );
  if ( snow <= 0.0 ) return vec3( 0.0 );
  float lit = dot( normal, uMoonDir );
  float band = smoothstep( -0.45, 0.05, lit ) * ( 1.0 - smoothstep( 0.05, 0.75, lit ) );
  // Thin crests glow when the moon stands behind them.
  float behind = pow( max( -dot( toEye, uMoonDir ), 0.0 ), 3.0 );
  vec3 deep = uMoonColor * vec3( 0.026, 0.047, 0.074 ) * band * ( 1.0 + 0.8 * behind ) * shadow;
  vec2 lobes = vec2( dot( normal, uAuroraLobeDir0 ), dot( normal, uAuroraLobeDir1 ) ) * 0.5 + 0.5;
  lobes *= lobes;
  deep += ( uAuroraLobeColor0 * lobes.x + uAuroraLobeColor1 * lobes.y ) * vec3( 0.022, 0.027, 0.026 );
  return icelandSoftCap( albedo * deep * snow, 0.22 );
}
/*
 * Low moonlight that catches the edges of dark basalt. Gives light to add. It is capped far below white, so wet
 * edges stay rock and never turn into hot spots.
 */
vec3 icelandBasaltRim( vec3 normal, vec3 toEye, float roughness, float shadow ) {
  float facing = clamp( dot( normal, toEye ), 0.0, 1.0 );
  float edge = 1.0 - facing;
  edge *= edge * edge;
  float graze = smoothstep( 0.0, 0.30, dot( normal, uMoonDir ) ) * ( 0.35 + 0.65 * ( 0.5 - 0.5 * dot( toEye, uMoonDir ) ) );
  float polish = 1.0 - 0.65 * clamp( roughness, 0.0, 1.0 );
  vec3 rim = uMoonColor * ( 0.055 * graze * shadow );
  rim += uAuroraLobeColor0 * ( 0.030 * max( dot( normal, uAuroraLobeDir0 ), 0.0 ) );
  rim += uAuroraLobeColor1 * ( 0.030 * max( dot( normal, uAuroraLobeDir1 ), 0.0 ) );
  return icelandSoftCap( rim * edge * polish, 0.12 );
}
#endif
`;

// ---------------------------------------------------------------------------------------------------------

/** Edge of each shadow map. Weak and software devices get a quarter of the pixels. */
export const shadowMapSize = (quality: Pick<Quality, 'name'>, maxTextureSize = Infinity): number =>
  Math.min(quality.name === 'high' ? 2048 : 1024, maxTextureSize);

/**
 * Owns the moon, its shadows, the image based light and the night fill. It replaces the flat hemisphere light, the night light and
 * the aurora fill of the world. Create it before any material compiles, and call `update` once in every frame.
 */
export class LightTransport {
  readonly shadows: CascadeShadowRig;
  /** Null where the device cannot draw to float targets. */
  readonly environment: AuroraEnvironmentIBL | null;
  /** In the scene only with `environment`. Without it the world has a stronger lamp of this kind. */
  readonly fill = new HemisphereLight(NIGHT_FILL.sky, NIGHT_FILL.ground, NIGHT_FILL.intensity);
  /** For every material that uses CLIMATE_ATMO_GLSL, and for `ScreenSpaceFX`. */
  readonly uniforms = createClimateUniforms();
  private readonly state = createAuroraState();
  private enabled = true;

  constructor(renderer: WebGLRenderer, scene: Scene, quality: Pick<Quality, 'name'>, options: Omit<CascadeOptions, 'mapSize'> = {}) {
    this.shadows = new CascadeShadowRig(renderer, { ...options, mapSize: shadowMapSize(quality, renderer.capabilities.maxTextureSize) });
    scene.add(this.shadows.root);
    const { extensions } = renderer;
    const float = extensions.has('EXT_color_buffer_float') || extensions.has('EXT_color_buffer_half_float');
    this.environment = float ? new AuroraEnvironmentIBL(renderer, scene) : null;
    this.fill.name = 'night-fill';
    if (this.environment) scene.add(this.fill);
    this.apply();
  }

  /**
   * `keyDir` is MOON_DIRECTION, the moon that the baked skies show too. `auroraState` is `AuroraSky.state`, which
   * goes on while the aurora is hidden.
   */
  update(camera: PerspectiveCamera, keyDir: Readonly<Vector3>, auroraState: AuroraState): void {
    const { state } = this;
    state.time = auroraState.time;
    state.energy = auroraState.energy;
    state.magenta = auroraState.magenta;
    state.crimson = auroraState.crimson;
    state.corona = auroraState.corona;
    state.shape.set(auroraState.shape);
    state.look.set(auroraState.look);
    (this.uniforms.uMoonDir.value as Vector3).copy(keyDir).normalize();
    this.shadows.update(camera, keyDir);
    this.apply();
  }

  /** Takes all aurora light away or gives it back at once. The moon, its shadows and the night fill never change. */
  setAuroraEnabled(enabled: boolean): void {
    this.enabled = enabled;
    this.apply();
  }

  isAuroraEnabled(): boolean {
    return this.enabled;
  }

  get estimatedBytes(): number {
    return this.shadows.estimatedBytes + (this.environment?.estimatedBytes ?? 0);
  }

  dispose(): void {
    this.shadows.dispose();
    this.environment?.dispose();
    this.fill.removeFromParent();
    this.fill.dispose();
  }

  private apply(): void {
    updateAuroraLobes(this.uniforms, this.state, this.enabled);
    this.environment?.update(this.state, this.enabled);
  }
}
