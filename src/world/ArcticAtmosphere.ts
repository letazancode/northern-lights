import {
  AdditiveBlending,
  BufferAttribute,
  BufferGeometry,
  Color,
  DoubleSide,
  Group,
  type IUniform,
  Mesh,
  NormalBlending,
  Points,
  ShaderMaterial,
  Vector2,
  Vector3,
  Vector4,
} from 'three';
import { LOOP_UNIFORM, NOISE_GLSL } from './glsl';
import { DETAIL_LAYER } from './LagoonWater';
import { clamp01, lerp, random, smoothstep } from './noise';
import type { AuroraPhase, PlayerState, TerrainSampler } from './types';

/*
 * Cold air in two layers: thin mist veils that skim the lagoon, and ice dust around the player.
 *
 * All motion is a pure function of elapsed time, so a time seek gives the same picture.
 * No speed ever depends on the player. `speed(height) * elapsed` would throw the dust across the
 * view on a climb, because late in a visit a small change of speed is a large change of place.
 * Each mote keeps its own constant speed instead, and height decides which motes are visible.
 */

/** Combined opacity of all mist veils in one line of sight, not of each veil. */
export const MIST_PEAK_OPACITY = 0.14;
export const MOTE_PEAK_OPACITY = 0.24;
export const REDUCED_MOTION_PACE = 0.15;
/** World height range of the mist, including its slow billow. */
export const MIST_HEIGHT = { min: 0.4, max: 5 } as const;
/** Box of dust around the player, in metres. */
export const MOTE_VOLUME = { x: 38, y: 14, z: 38 } as const;
/** Feet heights where the shore air ends and the full ridge wind starts. The audio uses the same. */
export const CALM_HEIGHT = 2;
export const EXPOSED_HEIGHT = 26;

const MAX_MOTES = 600;
/** The eye sits low in the box, because dust under the ground is wasted. */
const MOTE_LIFT = 3.5;
/** Seconds of travel that one streak shows. */
const SHUTTER = 0.02;
const BILLOW = 0.3;

const VEILS = [0.1, 0.2, 0.32, 0.46, 0.61, 0.77, 0.92] as const; // share of the way across the water
const VEIL_SEGMENTS = 48;
const VEIL_BANDS = 4;
const VEIL_REACH = 16; // metres from the low front edge to the high back edge
/** Each veil gets the share that makes the whole stack reach the peak and no more. */
const VEIL_OPACITY = 1 - (1 - MIST_PEAK_OPACITY) ** (1 / VEILS.length);

const MIST_COLOR = { quiet: new Color('#0C1824'), aurora: new Color('#2B6E5C') };
const MOTE_COLOR = { moon: new Color('#9FB6D6'), aurora: new Color('#5FE0A6') };

export interface ArcticAtmosphereOptions {
  /** The direction the wind blows to. The default is the same as for the ridge snow drifts. */
  windDirection?: { readonly x: number; readonly z: number };
  /** Number of ice motes, up to 600. */
  moteCount?: number;
  seed?: number;
  /** False leaves out the mist veils, where `ScreenSpaceFX` already draws the mist. The ice dust stays. Default true. */
  mist?: boolean;
  /** Used when `update` does not say. */
  reducedMotion?: boolean;
}

export interface ArcticAtmosphereHandle {
  readonly group: Group;
  readonly stats: { drawCalls: number; mistQuads: number; moteCount: number };
  update(elapsed: number, player: PlayerState, aurora: AuroraPhase, reducedMotion?: boolean): void;
  dispose(): void;
}

/** 0 in sheltered shore air, 1 in the full katabatic wind on the ridge. */
export const windExposure = (feetHeight: number) => smoothstep(CALM_HEIGHT, EXPOSED_HEIGHT, feetHeight);

/** Time as the wind feels it. It runs ahead and falls back in gusts, but never runs backward. */
export const windClock = (seconds: number) =>
  seconds + 0.9 * Math.sin(seconds * 0.31) + 0.5 * Math.sin(seconds * 0.73 + 1.7);

const MIST_VERTEX = /* glsl */ `
attribute float cover;
attribute vec3 veil; // along 0 to 1, front to back 0 to 1, veil number
uniform float uElapsed;
uniform float uPace;
varying vec3 vWorld;
varying vec3 vNormal;
varying vec3 vVeil;
varying float vCover;
void main() {
  // The group stays at the origin, so positions are already in the world.
  vWorld = position;
  float t = uElapsed * uPace;
  vWorld.y += ${BILLOW.toFixed(2)} * sin( position.x * 0.031 + position.z * 0.017 - t * 0.11 + veil.z * 2.4 );
  vNormal = normal;
  vVeil = veil;
  vCover = cover;
  gl_Position = projectionMatrix * viewMatrix * vec4( vWorld, 1.0 );
}`;

/* Functions with only float arguments are also run by the unit tests. */
const MIST_FRAGMENT = /* glsl */ `
uniform vec3 uMistColor;
uniform float uVeilOpacity;
uniform vec2 uWind;
uniform float uWindClock;
varying vec3 vWorld;
varying vec3 vNormal;
varying vec3 vVeil;
varying float vCover;
${NOISE_GLSL}
float valueNoise( vec2 p ) {
  vec2 whole = floor( p );
  vec2 f = p - whole;
  ivec2 i = ivec2( whole );
  f = f * f * ( 3.0 - 2.0 * f );
  return mix(
    mix( hash12( i ), hash12( i + ivec2( 1, 0 ) ), f.x ),
    mix( hash12( i + ivec2( 0, 1 ) ), hash12( i + ivec2( 1, 1 ) ), f.x ),
    f.y );
}
float mistFbm( vec2 p ) {
  float sum = 0.0;
  float amp = 0.5333333;
  for ( int i = 0; i < 4 * uOne; i ++ ) {
    sum += amp * valueNoise( p );
    p = mat2( 1.6, 1.2, -1.2, 1.6 ) * p + 17.3;
    amp *= 0.5;
  }
  return sum;
}
float mistNear( float dist ) { return smoothstep( 8.0, 28.0, dist ); }
float mistBand( float across ) { return smoothstep( 0.0, 0.35, across ) * ( 1.0 - smoothstep( 0.45, 1.0, across ) ); }
float mistFacing( float facing ) { return smoothstep( 0.02, 0.16, abs( facing ) ); }
float mistCloud( float density ) { return smoothstep( 0.4, 0.72, density ); }
void main() {
  vec3 toEye = cameraPosition - vWorld;
  float dist = length( toEye );
  // A veil seen edge-on would show as a line, so it fades there.
  float shape = vCover * mistNear( dist ) * mistBand( vVeil.y ) * mistFacing( dot( normalize( vNormal ), toEye / dist ) );
  if ( shape < 0.004 ) discard;

  // Long wisps that lie along the wind and travel with it.
  vec2 p = vec2( dot( vWorld.xz, uWind ), dot( vWorld.xz, vec2( -uWind.y, uWind.x ) ) );
  vec2 wisp = vec2( ( p.x - 0.42 * uWindClock ) / 34.0, p.y / 13.0 ) + vVeil.z * 7.7;
  float fold = valueNoise( vec2( p.x - 0.2 * uWindClock, p.y ) / 52.0 + vVeil.z * 3.1 );
  float cloud = mistCloud( mistFbm( wisp + 1.3 * fold ) );

  gl_FragColor = vec4( uMistColor, uVeilOpacity * clamp( shape * cloud, 0.0, 1.0 ) );
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

const MOTE_VERTEX = /* glsl */ `
attribute vec4 mote; // wind rank, size in metres, phase, heading offset
uniform float uElapsed;
uniform float uPace;
uniform float uWindClock;
uniform float uExposure;
uniform float uViewHeight;
uniform vec2 uWind;
uniform vec3 uCentre;
uniform vec3 uVolume;
varying float vLight;
varying float vStretch;
varying vec2 vAxis;

float moteSpeed( float rank ) { return mix( 0.14, 3.8, rank * rank ); }
/* The shore shows only the slow motes. Higher up the fast ones join and the slow ones thin out. */
float moteShow( float rank, float exposure ) {
  float reach = mix( 0.32, 1.0, exposure );
  float joined = 1.0 - smoothstep( reach - 0.12, reach + 0.12, rank );
  return joined * mix( 1.0, 0.25 + 0.75 * smoothstep( 0.0, 0.45, rank ), exposure );
}
/* Repeats in space, so a mote stays still in the world while the player walks past it. */
float moteWrap( float at, float centre, float size ) { return centre + mod( at - centre + 0.5 * size, size ) - 0.5 * size; }
/* Hidden before the jump from one side of the box to the other. */
float moteEdge( float reach ) { return 1.0 - smoothstep( 0.7, 0.98, reach ); }
float moteNear( float dist ) { return smoothstep( 0.8, 1.8, dist ); }
/* A slow turn of a crystal, far below three flashes per second. */
float moteGlint( float t, float phase ) {
  float turn = 0.5 + 0.5 * sin( t * ( 0.7 + 1.5 * phase ) + phase * 40.0 );
  return 0.45 + 0.55 * turn * turn * turn;
}

void main() {
  float t = uElapsed * uPace;
  float phase = mote.z * 6.2831853;
  float speed = moteSpeed( mote.x );
  float c = cos( mote.w );
  float s = sin( mote.w );
  vec2 heading = vec2( uWind.x * c - uWind.y * s, uWind.x * s + uWind.y * c );
  vec3 velocity = vec3( heading.x * speed, -0.05 - 0.08 * mote.z, heading.y * speed );

  vec3 at = position + velocity * uWindClock;
  at += vec3( 0.22, 0.14, 0.22 ) * sin( t * vec3( 0.41, 0.53, 0.37 ) + phase * vec3( 1.0, 2.0, 3.0 ) );
  at = vec3(
    moteWrap( at.x, uCentre.x, uVolume.x ),
    moteWrap( at.y, uCentre.y, uVolume.y ),
    moteWrap( at.z, uCentre.z, uVolume.z ) );
  vec3 reach = abs( at - uCentre ) / ( 0.5 * uVolume );

  vec4 view = viewMatrix * vec4( at, 1.0 );
  gl_Position = projectionMatrix * view;

  float perMetre = projectionMatrix[ 1 ][ 1 ] * uViewHeight * 0.5 / max( -view.z, 0.1 );
  float smallest = max( 1.5, uViewHeight / 700.0 );
  float wide = clamp( mote.y * perMetre, smallest, smallest * 4.0 );
  // Travel during the shutter time. Fast motes become streaks, slow ones stay round.
  vec2 sweep = ( viewMatrix * vec4( velocity, 0.0 ) ).xy * ${SHUTTER.toFixed(3)} * uPace * perMetre;
  float travel = length( sweep );
  vAxis = travel > 0.001 ? sweep / travel : vec2( 1.0, 0.0 );
  float longest = wide + min( travel, wide * 5.0 );
  vStretch = longest / wide;
  gl_PointSize = longest;

  // A mote smaller than a pixel gets dimmer, and a streak spreads its light.
  float coverage = min( 1.0, mote.y * perMetre / smallest ) / sqrt( vStretch );
  vLight = coverage * moteShow( mote.x, uExposure ) * moteNear( length( view.xyz ) )
    * moteEdge( max( reach.x, max( reach.y, reach.z ) ) ) * moteGlint( t, mote.z );
}`;

const MOTE_FRAGMENT = /* glsl */ `
uniform vec3 uMoteColor;
uniform float uMoteOpacity;
varying float vLight;
varying float vStretch;
varying vec2 vAxis;
void main() {
  vec2 p = vec2( gl_PointCoord.x, 1.0 - gl_PointCoord.y ) * 2.0 - 1.0;
  vec2 q = vec2( dot( p, vAxis ), dot( p, vec2( -vAxis.y, vAxis.x ) ) * vStretch );
  float core = max( 0.0, 1.0 - dot( q, q ) );
  gl_FragColor = vec4( uMoteColor, uMoteOpacity * clamp( vLight * core * core, 0.0, 1.0 ) );
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`;

export function createArcticAtmosphere(
  terrain: TerrainSampler,
  options: ArcticAtmosphereOptions = {},
): ArcticAtmosphereHandle {
  const { windDirection = { x: 0.8, z: 0.6 }, moteCount = 520, seed = 7411, mist: withMist = true } = options;
  const count = Math.round(Math.min(MAX_MOTES, Math.max(0, moteCount)));

  // Both layers hold the same objects, so one gust moves the mist and the dust.
  const shared = {
    uElapsed: { value: 0 },
    uPace: { value: 1 },
    uWindClock: { value: windClock(0) },
    uWind: { value: new Vector2(windDirection.x, windDirection.z).normalize() },
  } satisfies Record<string, IUniform>;
  const mistUniforms = {
    ...shared,
    ...LOOP_UNIFORM,
    uMistColor: { value: new Color().copy(MIST_COLOR.quiet) },
    uVeilOpacity: { value: VEIL_OPACITY },
  };
  const moteUniforms = {
    ...shared,
    uExposure: { value: 0 },
    uViewHeight: { value: 1080 },
    uCentre: { value: new Vector3() },
    uVolume: { value: new Vector3(MOTE_VOLUME.x, MOTE_VOLUME.y, MOTE_VOLUME.z) },
    uMoteColor: { value: new Color().copy(MOTE_COLOR.moon) },
    uMoteOpacity: { value: 0 },
  };

  const veils = withMist ? buildVeils(terrain, seed) : { geometry: new BufferGeometry(), quads: 0 };
  const mist = new Mesh(
    veils.geometry,
    new ShaderMaterial({
      name: 'lagoon-mist',
      uniforms: mistUniforms,
      vertexShader: MIST_VERTEX,
      fragmentShader: MIST_FRAGMENT,
      transparent: true,
      depthWrite: false,
      blending: NormalBlending,
      side: DoubleSide,
      forceSinglePass: true, // two-sided glass would otherwise cost a second draw call
    }),
  );
  mist.name = 'lagoon-mist';
  mist.renderOrder = 6; // after the water

  const motes = new Points(
    buildMotes(count, seed),
    new ShaderMaterial({
      name: 'ice-motes',
      uniforms: moteUniforms,
      vertexShader: MOTE_VERTEX,
      fragmentShader: MOTE_FRAGMENT,
      transparent: true,
      depthWrite: false,
      blending: AdditiveBlending, // dust adds light and never hides a silhouette
    }),
  );
  motes.name = 'ice-motes';
  motes.renderOrder = 7;
  motes.frustumCulled = false; // the shader places the points
  motes.onBeforeRender = (renderer) => {
    moteUniforms.uViewHeight.value = renderer.getCurrentViewport(viewport).w;
  };

  const group = new Group();
  group.name = 'arctic-atmosphere';
  const layers = [...(veils.quads > 0 ? [mist] : []), ...(count > 0 ? [motes] : [])];
  for (const layer of layers) {
    layer.layers.set(DETAIL_LAYER); // main view only, so the lagoon mirror stays clear
    layer.matrixAutoUpdate = false;
    group.add(layer);
  }

  return {
    group,
    stats: { drawCalls: layers.length, mistQuads: veils.quads, moteCount: count },
    update(elapsed, player, aurora, reducedMotion = options.reducedMotion ?? false) {
      const pace = reducedMotion ? REDUCED_MOTION_PACE : 1;
      const power = clamp01(aurora.intensity);
      const exposure = windExposure(player.feet.y);
      shared.uElapsed.value = elapsed;
      shared.uPace.value = pace;
      shared.uWindClock.value = windClock(elapsed * pace);
      mistUniforms.uMistColor.value.lerpColors(MIST_COLOR.quiet, MIST_COLOR.aurora, power * 0.65);
      moteUniforms.uExposure.value = exposure;
      moteUniforms.uCentre.value.copy(player.eye).y += MOTE_LIFT;
      moteUniforms.uMoteColor.value.lerpColors(MOTE_COLOR.moon, MOTE_COLOR.aurora, power * 0.55);
      moteUniforms.uMoteOpacity.value = MOTE_PEAK_OPACITY * lerp(0.6, 1, exposure);
    },
    dispose() {
      group.removeFromParent();
      group.clear();
      for (const { geometry, material } of [mist, motes]) {
        geometry.dispose();
        material.dispose();
      }
    },
  };
}

const viewport = new Vector4();

/** Box around the open water, found from the ground itself. Null when there is none. */
function findWater(terrain: TerrainSampler): { x: number; z: number; rx: number; rz: number } | null {
  const reach = 280;
  const step = 8;
  let [west, east, north, south] = [Infinity, -Infinity, Infinity, -Infinity];
  for (let x = -reach; x <= reach; x += step) {
    for (let z = -reach; z <= reach; z += step) {
      if (terrain.getWaterDepth(x, z) < 0.25) continue;
      west = Math.min(west, x);
      east = Math.max(east, x);
      north = Math.min(north, z);
      south = Math.max(south, z);
    }
  }
  if (east <= west || south <= north) return null;
  return { x: (west + east) / 2, z: (north + south) / 2, rx: (east - west) / 2, rz: (south - north) / 2 };
}

/**
 * Long veils from west to east, one behind the other. Each is low at its south edge and rises to
 * the north, so it shows its face both from the beach and from the ridge.
 */
function buildVeils(terrain: TerrainSampler, seed: number): { geometry: BufferGeometry; quads: number } {
  const geometry = new BufferGeometry();
  const water = findWater(terrain);
  if (!water) return { geometry, quads: 0 };

  const next = random(seed);
  const position: number[] = [];
  const cover: number[] = [];
  const veil: number[] = [];
  const index: number[] = [];
  const low = MIST_HEIGHT.min + BILLOW;
  const high = MIST_HEIGHT.max - BILLOW;
  VEILS.forEach((share, number) => {
    const middle = water.z + water.rz * (1 - 2 * share);
    const half = water.rx * Math.sqrt(1 - (1 - 2 * share) ** 2);
    const phase = next() * Math.PI * 2;
    const top = lerp(high * 0.72, high, next());
    const first = cover.length;
    for (let i = 0; i <= VEIL_SEGMENTS; i++) {
      const u = i / VEIL_SEGMENTS;
      const x = water.x + half * (u * 2 - 1);
      const bend = 5 * Math.sin(x * 0.019 + phase) + 2 * Math.sin(x * 0.047 + phase * 2.3);
      const crest = top * (0.86 + 0.14 * Math.sin(x * 0.028 + phase * 1.7));
      for (let j = 0; j <= VEIL_BANDS; j++) {
        const v = j / VEIL_BANDS;
        const z = middle + bend + VEIL_REACH * (0.5 - v);
        position.push(x, lerp(low, crest, v ** 0.8), z);
        veil.push(u, v, number);
        // Thin toward the rim of the lagoon, and none over the shallows or the land.
        const rim = Math.hypot((x - water.x) / water.rx, (z - water.z) / water.rz);
        cover.push(smoothstep(0.25, 2, terrain.getWaterDepth(x, z)) * (1 - smoothstep(0.8, 1.05, rim)));
      }
    }
    const row = VEIL_BANDS + 1;
    for (let i = 0; i < VEIL_SEGMENTS; i++) {
      for (let j = 0; j < VEIL_BANDS; j++) {
        const a = first + i * row + j;
        const corners = [a, a + 1, a + row, a + row + 1] as const;
        if (corners.every((c) => cover[c] === 0)) continue;
        index.push(corners[0], corners[2], corners[1], corners[1], corners[2], corners[3]);
      }
    }
  });
  geometry.setAttribute('position', new BufferAttribute(new Float32Array(position), 3));
  geometry.setAttribute('cover', new BufferAttribute(new Float32Array(cover), 1));
  geometry.setAttribute('veil', new BufferAttribute(new Float32Array(veil), 3));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  geometry.computeBoundingSphere();
  geometry.boundingSphere!.radius += BILLOW;
  return { geometry, quads: index.length / 6 };
}

function buildMotes(count: number, seed: number): BufferGeometry {
  const next = random(seed + 1);
  const position = new Float32Array(count * 3);
  const mote = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    position.set([next() * MOTE_VOLUME.x, next() * MOTE_VOLUME.y, next() * MOTE_VOLUME.z], i * 3);
    // Even ranks: the share of visible motes then depends on height and not on luck.
    mote.set([(i + 0.5) / count, lerp(0.007, 0.018, next() ** 2), next(), (next() - 0.5) * 0.22], i * 4);
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new BufferAttribute(position, 3));
  geometry.setAttribute('mote', new BufferAttribute(mote, 4));
  return geometry;
}
