import {
  AddEquation,
  BackSide,
  BufferAttribute,
  BufferGeometry,
  Color,
  CustomBlending,
  DataTexture,
  DataUtils,
  DoubleSide,
  GLSL3,
  Group,
  HalfFloatType,
  InstancedBufferGeometry,
  type IUniform,
  LinearFilter,
  Mesh,
  OneFactor,
  OneMinusSrcAlphaFactor,
  Points,
  RedFormat,
  ShaderMaterial,
  SphereGeometry,
  Vector3,
  Vector4,
  type WebGLRenderer,
  WebGLRenderTarget,
} from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import {
  type AuroraState,
  createAuroraState,
  CURTAINS,
  CYCLE,
  type CurtainPlan,
  evaluateAurora,
  MAGNETIC_DIP,
  PLANS,
} from './auroraTimeline';
import { LOOP_UNIFORM, NOISE_GLSL } from './glsl';
import { random, smoothstep } from './noise';

const SEGMENTS = 1500;
/** Faint stars over the whole sky, and more inside the Milky Way. The bright stars of NAMED come on top. */
const STARS = 6200;
const GALAXY_STARS = 4300;

/*
 * The real winter sky over south Iceland, some hours after midnight: Orion and Sirius stand low in the
 * south-west, the Plough stands high, and the Milky Way climbs from the south over the west to the north.
 */
const LATITUDE = (64.05 * Math.PI) / 180;
const STAR_CLOCK = (129 * Math.PI) / 180;

/** Star map place (right ascension and declination in degrees) as a direction here. +X is east, +Z is south. */
function skyPlace(ascension: number, declination: number): Vector3 {
  const hour = STAR_CLOCK - (ascension * Math.PI) / 180;
  const dec = (declination * Math.PI) / 180;
  const north = Math.sin(dec) * Math.cos(LATITUDE) - Math.cos(dec) * Math.cos(hour) * Math.sin(LATITUDE);
  const up = Math.sin(dec) * Math.sin(LATITUDE) + Math.cos(dec) * Math.cos(hour) * Math.cos(LATITUDE);
  return new Vector3(-Math.cos(dec) * Math.sin(hour), up, -north);
}

const GALAXY_POLE = skyPlace(192.859, 27.128);
/** The highest point of the Milky Way. Longitude starts here, so its seam lies under the ground. */
const GALAXY_TOP = new Vector3(0, 1, 0).addScaledVector(GALAXY_POLE, -GALAXY_POLE.y).normalize();
const GALAXY_SIDE = new Vector3().crossVectors(GALAXY_POLE, GALAXY_TOP);

/** Linear star colours by heat: blue-white, white, warm white, amber. */
const STAR_TINTS = ['#b8d4ff', '#eef4ff', '#fff0d8', '#ffd4a3'].map((hex) => new Color(hex));
/** Bright stars: right ascension, declination, magnitude, tint. */
const NAMED: readonly (readonly [number, number, number, number])[] = [
  [101.287, -16.716, -1.46, 0], [114.825, 5.225, 0.34, 1], // Sirius, Procyon
  [88.793, 7.407, 0.5, 3], [78.634, -8.202, 0.13, 0], [81.283, 6.35, 1.64, 0], [84.053, -1.202, 1.69, 0], // Orion
  [85.19, -1.943, 1.77, 0], [83.002, -0.299, 2.23, 0], [86.939, -9.67, 2.06, 0],
  [68.98, 16.509, 0.86, 3], [81.573, 28.608, 1.65, 0], [79.172, 45.998, 0.08, 2], // Aldebaran, Elnath, Capella
  [116.329, 28.026, 1.14, 3], [113.65, 31.888, 1.58, 1], [99.428, 16.399, 1.92, 1], [152.093, 11.967, 1.35, 0], // Twins, Regulus
  [56.871, 24.105, 2.87, 0], [57.291, 24.053, 3.62, 0], [56.219, 24.113, 3.7, 0], [56.457, 24.368, 3.87, 0], // Pleiades
  [56.582, 23.948, 4.17, 0], [56.302, 24.467, 4.29, 0],
  [165.932, 61.751, 1.79, 3], [165.46, 56.382, 2.37, 1], [178.458, 53.695, 2.44, 1], [183.857, 57.033, 3.31, 1], // the Plough
  [193.507, 55.96, 1.77, 1], [200.981, 54.925, 2.04, 1], [206.885, 49.313, 1.86, 0],
  [37.955, 89.264, 1.98, 2], [222.676, 74.156, 2.08, 3], // Polaris, Kochab
  [10.127, 56.537, 2.24, 3], [2.295, 59.15, 2.27, 2], [14.177, 60.717, 2.47, 0], [21.454, 60.235, 2.68, 1], [28.599, 63.67, 3.37, 0], // Cassiopeia
  [51.081, 49.861, 1.79, 2], [47.042, 40.956, 2.12, 0], [310.358, 45.28, 1.25, 1], [279.235, 38.784, 0.03, 0], // Perseus, Deneb, Vega
  [213.915, 19.182, -0.05, 3], // Arcturus
];
const vec3Code = (v: Vector3) => `vec3( ${v.toArray().map((n) => n.toFixed(6)).join(', ')} )`;

/** Night sky and aurora values shared with ice, wet rock and water, so that all reflect one sky. */
export type SkyUniforms = Record<
  'uTime' | 'uShape' | 'uLook' | 'uEnergy' | 'uMagenta' | 'uCrimson' | 'uCorona' | 'uZenith' | 'uHorizon',
  IUniform
> & {
  /** The sky as ice sees it, for `skyShown` of SKY_SHOWN_GLSL, and 1 while that picture is true. Without them each look sums the sky itself. */
  readonly tSkyShown?: IUniform;
  readonly uSkyShown?: IUniform<number>;
};

/** One constant for each sheet, written into the shader from the plans. */
const table = (type: 'float' | 'vec4', name: string, pick: (plan: CurtainPlan, i: number) => readonly number[]) => {
  const rows = PLANS.map((plan, i) => `${type}( ${pick(plan, i).map((v) => v.toFixed(4)).join(', ')} )`);
  return `const ${type} ${name}[ ${CURTAINS} ] = ${type}[ ${CURTAINS} ]( ${rows.join(', ')} );`;
};
const PHASES = random(7640);

/**
 * The great veils: curtains of plasma that fill the sky from behind the northern peaks to past the zenith. Each one is a
 * thin bright ribbon, with fine rays and a sharp lower rim, inside a soft body tens of kilometres thick that has rays of its
 * own. The sheets of the timeline hang between them. Ribbon and body are both integrated exactly along the ray, so no step
 * can show.
 */
interface VeilPlan {
  /** Kilometres south of the viewer, slope to the east, slow travel in km, half thickness of the body in km. */
  readonly path: readonly [z: number, tilt: number, travel: number, width: number];
  /** Two broad folds: length and height in km. */
  readonly fold: readonly [number, number, number, number];
  /** Lower edge in km, strength, width of a pillar cell in km, phase. */
  readonly body: readonly [hem: number, gain: number, pillar: number, phase: number];
  /** How much green, violet and rose light it has, and whole breaths in each cycle. */
  readonly tone: readonly [green: number, violet: number, rose: number, breaths: number];
}
const VEILS: readonly VeilPlan[] = [
  // Behind the peaks, almost on the horizon: its foot stands 3 to 6 degrees high, so no dark gap is left there.
  { path: [-790, 0.04, 24, 44], fold: [940, 58, 410, 20], body: [96, 1.0, 47, 2.2], tone: [1.1, 0.7, 0.55, 2] },
  // Far north, low over the peaks: a wide emerald arc with violet towers on it.
  { path: [-455, 0.05, 26, 30], fold: [760, 62, 290, 24], body: [97, 1.0, 34, 0.7], tone: [1.0, 0.85, 0.7, 3] },
  // The great rose sheet, from the north-east down to the north-west.
  { path: [-285, 0.2, 30, 25], fold: [610, 54, 233, 22], body: [101, 1.0, 27, 2.9], tone: [0.7, 0.8, 1.25, 2] },
  // Emerald and turquoise, high in the north.
  { path: [-150, -0.17, 24, 20], fold: [530, 44, 187, 18], body: [96, 0.95, 23, 4.4], tone: [1.1, 0.6, 0.5, 4] },
  // Over the head: the roof of the cathedral.
  { path: [-30, 0.3, 22, 24], fold: [470, 40, 171, 16], body: [104, 0.8, 25, 1.6], tone: [0.7, 1.0, 1.0, 3] },
  // Crosses the sky from the south-west to the north-east, so the east and the west have towers too.
  { path: [40, -0.85, 34, 27], fold: [690, 50, 251, 19], body: [99, 0.85, 29, 5.3], tone: [0.9, 0.9, 0.7, 2] },
  // The southern sky: one veil high in it, one low over the sea.
  { path: [170, 0.12, 28, 34], fold: [640, 52, 219, 20], body: [102, 1.18, 36, 3.7], tone: [0.8, 0.95, 0.9, 5] },
  { path: [440, -0.08, 30, 36], fold: [720, 50, 263, 20], body: [98, 1.12, 46, 0.2], tone: [1.0, 0.9, 0.8, 3] },
];
const veilTable = (name: string, pick: (veil: VeilPlan) => readonly number[]) =>
  `const vec4 ${name}[ ${VEILS.length} ] = vec4[ ${VEILS.length} ]( ${VEILS.map((v) => `vec4( ${pick(v).map((n) => n.toFixed(4)).join(', ')} )`).join(', ')} );`;

/*
 * Every use of uTime below is a whole number of turns or noise cells in each cycle, or a circle that
 * closes once in each cycle. So second 210 is second 0.
 *
 * With 'map' the soft bodies of the veils come from the map below, through 'veilMap'. Reflections have no texture and go
 * without it. Tests run this code as JavaScript, so it has no preprocessor branches.
 */
const SKY_BASE = /* glsl */ `
#define SHEETS ${CURTAINS}
#define TAU 6.28318531
#define CYCLE ${CYCLE.toFixed(1)}
uniform float uTime;
uniform vec4 uShape[ SHEETS ]; // z, tilt, bow, lit half length
uniform vec4 uLook[ SHEETS ]; // centre, fold, gain, ray contrast
uniform float uEnergy;
uniform float uMagenta;
uniform float uCrimson;
uniform float uCorona;
uniform vec3 uZenith;
uniform vec3 uHorizon;
const vec3 FIELD = vec3( 0.0, ${Math.sin(MAGNETIC_DIP).toFixed(6)}, ${Math.cos(MAGNETIC_DIP).toFixed(6)} );
const float LEAN = ${(1 / Math.tan(MAGNETIC_DIP)).toFixed(6)};
const float EARTH = 6371.0; // radius in km
// Purer than the target colours, because the tone curve softens strong light toward white.
const vec3 GREEN = vec3( 0.004, 0.900, 0.170 ); // oxygen, 557.7 nm
const vec3 TEAL = vec3( 0.003, 0.680, 0.520 );
const vec3 MAGENTA = vec3( 1.000, 0.012, 0.420 ); // nitrogen under the lower edge
const vec3 ORCHID = vec3( 0.420, 0.030, 0.840 );
const vec3 VIOLET = vec3( 0.190, 0.030, 0.780 ); // ray tips
const vec3 RUBY = vec3( 0.500, 0.012, 0.075 ); // high oxygen, 630 nm
const vec3 ROSE = vec3( 1.000, 0.008, 0.170 ); // crimson pillars of a great storm
const vec3 GALAXY_POLE = ${vec3Code(GALAXY_POLE)};
const vec3 GALAXY_TOP = ${vec3Code(GALAXY_TOP)};
const vec3 GALAXY_SIDE = ${vec3Code(GALAXY_SIDE)};
/* South position of a sheet's foot at x kilometres east, without folds. */
float sheetLine( int i, float x ) {
  float across = x - uLook[ i ].x;
  return uShape[ i ].x + uShape[ i ].y * across - uShape[ i ].z * ( x * x ) / 360000.0;
}
/* Light left at x kilometres east: 1 in the middle, then 0 with no edge at both ends of the lit part. */
float sheetSpan( int i, float x ) {
  float d = ( x - uLook[ i ].x ) / uShape[ i ].w;
  float e = max( 0.0, 1.0 - d * d );
  return e * e;
}
/* Look along dir to a height above the curved Earth, then follow the field line down to the ground. */
vec2 skyFoot( vec3 dir, float km ) {
  float up = max( dir.y, 0.0 );
  float reach = 2.0 * km / ( up + sqrt( up * up + 2.0 * km * ( 1.0 - up * up ) / EARTH ) );
  return dir.xz * reach - vec2( 0.0, km * LEAN );
}
${table('vec4', 'KNOT', (p) => p.knot)}
${table('vec4', 'SURGE', (p) => p.surge)}
/* Like smoothstep, but its bend is also 0 at both ends, so the eye finds no line where a fade begins or stops. */
float melt( float a, float b, float x ) {
  float f = clamp( ( x - a ) / ( b - a ), 0.0, 1.0 );
  return f * f * f * ( f * ( f * 6.0 - 15.0 ) + 10.0 );
}
/*
 * Long bright knots and dark breaks along a sheet, 0 to 1. Slow. The three waves have no common length
 * (1, the golden ratio, e), and a slow warp moves them, so the breaks never stand at equal distances.
 */
float sheetKnot( int i, float x ) {
  float t = TAU * uTime / CYCLE;
  vec4 k = KNOT[ i ];
  float y = ( x - uLook[ i ].x ) / ( 1.27 * k.x );
  y += 0.75 * sin( 0.381966 * y - t + 1.7 * k.w ) + 1.4 * sin( 0.236068 * y + 3.1 * k.w );
  float sum = 0.275 * sin( y + k.y * t + k.w ) + 0.200 * sin( 1.618034 * y + k.z * t + 2.1 * k.w ) + 0.085 * sin( 2.718282 * y - k.y * t + 4.3 * k.w );
  return smoothstep( -0.50, 0.50, sum );
}
/*
 * One ripple of light that races along a sheet for 4 to 7 seconds, steeper in front than in its long tail. Then
 * the next one starts in another place. It is dark at its start and its end, so nothing jumps.
 */
float sheetSurge( int i, float x ) {
  float t = TAU * uTime / CYCLE;
  vec4 r = SURGE[ i ];
  float clock = r.x * t / TAU + r.y;
  float n = mod( floor( clock ), r.x );
  float age = ( clock - floor( clock ) ) / 0.56;
  if ( age >= 1.0 ) return 0.0;
  float own = fract( 0.618034 * n + 0.377 * float( i ) );
  float head = uLook[ i ].x + uShape[ i ].w * ( 0.9 * own - 0.45 ) + r.z * ( age - 0.5 ) * 0.56 * CYCLE / r.x;
  float d = ( x - head ) * sign( r.z );
  d /= d > 0.0 ? 20.0 : 30.0;
  float swell = sin( 0.5 * TAU * age );
  return r.w * swell * swell * exp( -d * d );
}
/* The same knots and ripples for soft light: the glow around a sheet and its image in ice and wet rock. */
float sheetGlow( int i, float x ) {
  return 0.14 + 1.75 * pow( sheetKnot( i, x ), 1.8 ) + 1.1 * sheetSurge( i, x );
}
/* Kilometres of x in one degree of view, for soft light 128 km up over the ground point ( x, z ). */
float glowPack( float x, float z ) {
  float far = x * x + z * z;
  return 0.01745 * abs( x ) * sqrt( ( far + 16384.0 ) / ( far + 1.0 ) ) * sqrt( far + 16384.0 ) / 128.0;
}
/* The same glow as the eye sees it. Low in the east and west the knots would stack into level bars: they melt. */
float sheetGlowSeen( int i, float x, float pack ) {
  float melted = melt( 0.10, 0.75, pack / KNOT[ i ].x );
  return melted < 1.0 ? mix( sheetGlow( i, x ), 0.80, melted ) : 0.80;
}
vec3 clearSky( float up ) {
  float t = 1.0 - exp( -max( up, 0.0 ) * 4.4 );
  return mix( uHorizon, uZenith, t );
}
/* Always 0, but the compiler cannot see it. So Direct3D keeps the loops as loops and builds the shader fast. */
float skyZero() { return min( uCorona, 0.0 ); }
/* Small hash and smooth noise, 0 to 1. Water and rock take this block without the other noise functions. */
float skyHash( ivec2 p ) {
  uvec2 q = uvec2( p ) * uvec2( 1597334673U, 3812015801U );
  uint n = ( q.x ^ q.y ) * 1597334673U;
  n ^= n >> 15U;
  return float( ( n * 2246822519U ) >> 8U ) / 16777216.0;
}
float skyGrain( float x, float y, int seed ) {
  vec2 c = floor( vec2( x, y ) );
  vec2 f = vec2( x, y ) - c;
  f = f * f * ( 3.0 - 2.0 * f );
  ivec2 at = ivec2( c ) + seed * ivec2( 131, 57 );
  vec2 west = vec2( skyHash( at ), skyHash( at + ivec2( 0, 1 ) ) );
  vec2 side = mix( west, vec2( skyHash( at + ivec2( 1, 0 ) ), skyHash( at + 1 ) ), f.x );
  return mix( side.x, side.y, f.y );
}
float skyClouds( float x, float y, int seed, float detail ) {
  float sum = 0.0;
  float amp = 0.5;
  float all = 0.0;
  for ( float o = 0.0; o < detail; o += 1.0 ) {
    sum += amp * skyGrain( x, y, seed );
    all += amp;
    amp *= 0.55;
    // Each layer is turned, so that no grid shows.
    float turned = 1.62 * x - 1.26 * y + 3.7;
    y = 1.26 * x + 1.62 * y + 3.7;
    x = turned;
  }
  return sum / all;
}
${veilTable('VEIL_PATH', (v) => v.path)}
${veilTable('VEIL_FOLD', (v) => v.fold)}
${veilTable('VEIL_BODY', (v) => v.body)}
${veilTable('VEIL_TONE', (v) => v.tone)}
/* South position of the middle of a veil at x kilometres east. */
float veilLine( int v, float x ) {
  float t = TAU * uTime / CYCLE;
  float own = VEIL_BODY[ v ].w;
  // Far folds are seen along the veil and would stack into teeth, so they flatten with distance.
  return VEIL_PATH[ v ].x + VEIL_PATH[ v ].y * x + VEIL_PATH[ v ].z * sin( t + own ) - 60.0 * x * x / ( x * x + 360000.0 )
    + VEIL_FOLD[ v ].y / ( 1.0 + x * x / 360000.0 ) * sin( TAU * x / VEIL_FOLD[ v ].x + t + 1.7 * own )
    + VEIL_FOLD[ v ].w / ( 1.0 + x * x / 36000.0 ) * sin( TAU * x / VEIL_FOLD[ v ].z - 2.0 * t + 2.3 * own );
}
/*
 * What a veil has once for each look: its slope to the east, its place without folds, and the phases of both folds. So the
 * steps along the look add no phases.
 */
vec4 veilWaves( int v ) {
  float t = TAU * uTime / CYCLE;
  float own = VEIL_BODY[ v ].w;
  return vec4( VEIL_PATH[ v ].y, VEIL_PATH[ v ].x + VEIL_PATH[ v ].z * sin( t + own ) - 60.0, t + 1.7 * own, 2.3 * own - 2.0 * t );
}
/* 'veilLine' from those values. 'fold' is VEIL_FOLD. */
float veilTrack( vec4 waves, vec4 fold, float x ) {
  float far = x * x;
  return waves.y + waves.x * x + 360000.0 / ( far + 360000.0 ) * ( 60.0 + fold.y * sin( TAU / fold.x * x + waves.z ) )
    + 36000.0 / ( far + 36000.0 ) * fold.w * sin( TAU / fold.z * x + waves.w );
}
/* The same place (x), its slope: km south for each km east (y), and how fast its folds turn that slope, per km (z). */
vec3 veilFoot( vec4 waves, vec4 fold, float x ) {
  float turn1 = TAU / fold.x;
  float turn2 = TAU / fold.z;
  float near1 = 1.0 / ( x * x + 360000.0 );
  float near2 = 1.0 / ( x * x + 36000.0 );
  float flat1 = 360000.0 * near1;
  float a = turn1 * x + waves.z;
  float b = turn2 * x + waves.w;
  float high1 = fold.y * flat1;
  float high2 = 36000.0 * fold.w * near2;
  float wide = high1 * sin( a );
  float tight = high2 * sin( b );
  return vec3(
    waves.y + waves.x * x + 60.0 * flat1 + wide + tight,
    waves.x + turn1 * high1 * cos( a ) + turn2 * high2 * cos( b ) - 2.0 * x * ( near1 * ( 60.0 * flat1 + wide ) + near2 * tight ),
    -turn1 * turn1 * wide - turn2 * turn2 * tight );
}
/* Smooth 1D noise, 0 to 1: one thread for each cell. */
float skyThread( float x, int seed ) {
  float c = floor( x );
  float f = x - c;
  int a = int( c );
  return mix( skyHash( ivec2( a, seed ) ), skyHash( ivec2( a + 1, seed ) ), f * f * ( 3.0 - 2.0 * f ) );
}
/* Degrees of sky in one pixel. The dome measures it. A rough mirror sets it higher, so it sees no threads. */
float skyPixel = 0.05;
/* Light of the brightest threads in the last ray through the veils. 'plasma' sets it, and 'plasmaColor' turns it white. */
float skyCore = 0.0;
/* How much of a pattern the eye can still part: 1 when a cell is wider than about 4 pixels, 0 at about 1.6. */
float threadSeen( float cell, float px ) { return 1.0 - smoothstep( 0.24, 0.62, px / cell ); }
/*
 * Pillars along a veil, 0 to 1: feathered columns 8 to 25 km wide. 'pack' is how many km of veil stand in one degree
 * of view. What would get narrower than the eye can part goes to its mean. 'slide' and 'row' are the place of the pattern now.
 */
float veilColumn( int v, float x, float pack, float slide, float row ) {
  float cell = VEIL_BODY[ v ].z;
  float melted = smoothstep( 0.40, 1.10, pack / cell );
  return melted < 1.0 ? mix( skyGrain( x / cell + slide, row, 141 + v ), 0.5, melted ) : 0.5;
}
/* The same columns with narrower ones on them, for the ribbon. */
float veilPillar( int v, float x, float pack, float slide, float row ) {
  float t = TAU * uTime / CYCLE;
  float cell = VEIL_BODY[ v ].z;
  float own = VEIL_BODY[ v ].w;
  float mid = skyGrain( x / ( 0.37 * cell ) - 3.0 * sin( t + 2.0 * own ), 9.0 + 2.1 * sin( t + own ), 151 + v );
  mid = mix( mid, 0.5, smoothstep( 0.45, 1.20, pack / cell ) );
  return smoothstep( 0.20, 0.80, 0.48 * veilColumn( v, x, pack, slide, row ) + 0.52 * mid );
}
/*
 * Fine rays on a ribbon, about 0.2 to 2.5 with a mean near 1: threads of 1.5 to 3.5 km and of 0.5 to 1.5 km. They
 * slide against each other and come in groups, with calm silk between the groups, so no even comb can form. 'px' is
 * the km of ribbon in one pixel, at the slant of the ribbon there: each layer goes to its mean before it gets thinner.
 */
float veilSilk( int v, float x, float px ) {
  float t = TAU * uTime / CYCLE;
  float own = VEIL_BODY[ v ].w;
  // Two waves with no common measure stretch some threads and crowd others, so no size of thread stands at even steps.
  x += 9.0 * sin( x / 31.0 + 3.0 * own + t ) + 2.0 * sin( x / 8.9 - 5.0 * own );
  float group = smoothstep( 0.22, 0.72, skyThread( x / 21.0 + 2.0 * sin( t + 3.0 * own ), 171 + v ) );
  float cloth = skyThread( x / 2.90 + 7.0 * sin( t + own ), 181 + v );
  float hair = skyThread( x / 1.23 - 15.0 * sin( t - own ), 191 + v );
  float fine = threadSeen( 2.90, px );
  cloth = mix( 0.5, cloth, fine );
  hair = mix( 0.5, hair, threadSeen( 1.23, px ) );
  float ray = 0.64 * cloth + 0.36 * hair;
  // Where a ribbon runs away from the eye its threads crowd together. Wider ones take over there, one after the other.
  float cord = threadSeen( 6.30, px );
  if ( fine < 1.0 ) {
    ray += 0.62 * cord * ( 1.0 - fine ) * ( skyThread( x / 6.30 - 3.0 * sin( t + 2.0 * own ), 201 + v ) - 0.5 );
    ray += 0.62 * threadSeen( 15.1, px ) * ( 1.0 - cord ) * ( skyThread( x / 15.1 + sin( t + 4.0 * own ), 211 + v ) - 0.5 );
  }
  return mix( 0.70 + 0.60 * ray, 0.10 + 3.40 * ray * ray, 0.30 + 0.70 * group );
}
/*
 * One layer with density 1 / cosh( d )^2 between two points of a ray, where d runs evenly from a to b. x: mean density.
 * y: the place of the middle of that light, 0 to 1. Both change smoothly with a and b, also where the ray runs along
 * the layer and b - a goes through 0. A place that jumps there draws the edge of each step on the sky as a ring.
 */
vec2 layerStep( float a, float b ) {
  float gap = b - a;
  float mean_ = 0.5 * ( a + b );
  if ( abs( gap ) < 0.06 ) {
    float th = tanh( mean_ );
    return vec2( 1.0 - th * th, 0.5 - gap * th / 6.0 );
  }
  // tanh and its integral, ln( cosh ), from one power for each end.
  float ea = exp( -2.0 * abs( a ) );
  float eb = exp( -2.0 * abs( b ) );
  float ta = ( 1.0 - ea ) / ( 1.0 + ea );
  float tb = ( 1.0 - eb ) / ( 1.0 + eb );
  float sum = ( b < 0.0 ? -tb : tb ) - ( a < 0.0 ? -ta : ta );
  // Far outside the layer there is no light, and the middle of nothing is the middle of the step.
  float middle = abs( sum ) > 0.0002 ? ( ( abs( b ) * tb - abs( b ) - abs( a ) * ta + abs( a ) + log( ( 1.0 + ea ) / ( 1.0 + eb ) ) ) / sum - a ) / gap : ( mean_ * gap > 0.0 ? 0.0 : 1.0 );
  return vec2( sum / gap, clamp( middle, 0.0, 1.0 ) );
}
/* The mean density alone. */
float layerMean( float a, float b ) {
  float gap = b - a;
  float th = tanh( 0.5 * ( a + b ) );
  return abs( gap ) < 0.06 ? 1.0 - th * th : ( tanh( b ) - tanh( a ) ) / gap;
}
/* Where a veil turns from bright to dark (x), from green to rose (y), and how its lower edge climbs and dips (z). */
vec3 veilParts( float along, float own, float t, float pack ) {
  // Waves whose lengths have no common measure never repeat, and cost much less than noise.
  float even = 1.0 - smoothstep( 0.12, 0.75, pack / 170.0 );
  float a = along / 41.0 + 1.3 * sin( along / 97.0 + t + own );
  float part = smoothstep( -0.75, 0.75, even * ( 0.6 * sin( 0.62 * a + 3.1 * own + t ) + 0.4 * sin( a - 2.0 * t + own ) ) );
  float blush = 0.5 + 0.5 * even * ( 0.6 * sin( 0.381966 * a + 5.3 * own - t ) + 0.4 * sin( 0.763932 * a + 1.9 * own + t ) );
  float dip = 0.65 * sin( 1.0 * a + 2.3 * own - t ) + 0.35 * sin( 1.618034 * a + own + 2.0 * t );
  return vec3( part, 1.0 - smoothstep( 0.24, 0.76, blush ), dip * ( 1.0 - smoothstep( 0.10, 0.55, pack / 95.0 ) ) );
}
/*
 * Rays of the crown: long streaks that all point at the magnetic zenith, as field lines do when you stand under them.
 * 'column' counts the streaks around the zenith and closes after 'count' of them. 'far' runs outward.
 */
float crownStreak( float column, float far, int count, int seed ) {
  float c = floor( column );
  float f = column - c;
  int a = int( c );
  a -= a >= 2 * count ? 2 * count : a >= count ? count : 0;
  ivec2 two = ivec2( a, a + 1 == count ? 0 : a + 1 );
  vec2 y = far + 9.0 * vec2( skyHash( ivec2( two.x, seed ) ), skyHash( ivec2( two.y, seed ) ) );
  vec2 at = floor( y );
  y -= at;
  y = y * y * ( 3.0 - 2.0 * y );
  ivec2 from = ivec2( at );
  two = seed + 7 + two * 31;
  vec2 low = vec2( skyHash( ivec2( from.x, two.x ) ), skyHash( ivec2( from.y, two.y ) ) );
  vec2 ray = mix( low, vec2( skyHash( ivec2( from.x + 1, two.x ) ), skyHash( ivec2( from.y + 1, two.y ) ) ), y );
  return mix( ray.x, ray.y, f * f * ( 3.0 - 2.0 * f ) );
}
/*
 * Rays in the soft body of a veil, about 0.2 to 2.7 with a mean near 1. A field line is a line in the sky to the magnetic
 * zenith, from each side, so 'turn' (around the zenith) alone tells the rays apart: they stand in every direction and also
 * in a veil that is seen along its length. 'px' is the turn in one pixel. 'far' runs along a ray.
 * Even cells around the zenith make a comb. So three waves with no common measure first stretch and squeeze the turn,
 * from an eighth of its size to nearly twice, and each veil has its own waves, its own seed and its own number of cells.
 * The rays stand in bundles, with wide calm light between them.
 * Three sizes of streak and then the bundles, in one loop. Four copies of that code made Direct3D build the
 * ground more than twice as long. BEAM_STREAK is count, cells along a ray, share and seed.
 * x: that light. y: the streaks alone, 0 to 1, without the bundles. The brightest of them carry the white threads.
 */
const vec4 BEAM_STREAK[ 4 ] = vec4[ 4 ]( vec4( 127.0, 2.3, 0.30, 311.0 ), vec4( 353.0, 1.9, 0.38, 331.0 ), vec4( 947.0, 2.6, 0.32, 353.0 ), vec4( 29.0, 1.3, 0.0, 373.0 ) );
vec2 veilBeam( int v, float turn, float far, float px ) {
  float t = TAU * uTime / CYCLE;
  float own = VEIL_BODY[ v ].w;
  float a = TAU * turn;
  float slide = turn + 1.0 + 0.0051 * sin( 7.0 * a + 3.0 * own + t ) + 0.0027 * sin( 19.0 * a - 5.0 * own - t ) + 0.0011 * sin( 47.0 * a + 8.0 * own + 2.0 * t );
  float ray = 0.0;
  float calm = 0.0;
  for ( int i = 0; i < 4 + int( skyZero() ); i ++ ) {
    vec4 k = BEAM_STREAK[ i ];
    float count = k.x + 6.0 * float( v );
    float seen = threadSeen( 1.0, 1.8 * count * px );
    // The last ones are the bundles.
    if ( seen > 0.0 || i == 3 ) calm = crownStreak( slide * count, k.y * far + 0.5 * sin( t + k.w ), int( count ), int( k.w ) + v );
    ray += k.z * mix( 0.5, calm, seen );
  }
  return vec2( mix( 1.0, 5.40 * ray * ray * ( 0.30 + 0.80 * ray ), smoothstep( 0.22, 0.62, calm ) ), ray );
}
/* The quiet arc is mostly green. Rose comes with the storm. */
float veilStorm() { return 0.35 + 0.65 * smoothstep( 0.36, 0.60, uEnergy ); }
/* One part of the way along a look: between 'low' and 'high' km, where the look goes 'lead' km south of a veil in each km of ground. */
vec2 veilRange( float lead, float low, float high, float reach0, float reach1 ) {
  float a = low / lead;
  float b = high / lead;
  return vec2( max( min( a, b ), reach0 ), min( max( a, b ), reach1 ) );
}
/*
 * The first and the last step (x, y) that can find light of a veil, when that light ends 'loose' km from its middle. The
 * folds, the bow and the curve of the Earth move a veil only so far, and all steps outside of that are empty. x > y: none.
 * Asks twice: for the greatest folds first, then for the fold that stands in the place found.
 */
vec2 veilSteps( vec4 waves, vec4 fold, vec4 look, vec2 ends, float loose, float shake, float steps ) {
  float lead = look.z - look.y * LEAN - waves.x * look.x;
  lead = lead < 0.0 ? min( lead, -0.00001 ) : max( lead, 0.00001 );
  float sink = 0.5 * look.w * LEAN;
  float low = -fold.y - fold.w;
  float high = 60.0 + fold.y + fold.w;
  vec2 at = veilRange( lead, waves.y + low - loose, waves.y + high + loose + sink * ends.y * ends.y, ends.x, ends.y );
  if ( at.x > at.y ) return vec2( 1.0, 0.0 );
  float x = 0.5 * look.x * ( at.x + at.y );
  float here = veilTrack( waves, fold, x ) - waves.y - waves.x * x;
  float swing = ( 0.07 + TAU * ( fold.y / fold.x + fold.w / fold.z ) ) * 0.5 * abs( look.x ) * ( at.y - at.x );
  at = veilRange( lead, waves.y + max( low, here - swing ) - loose + sink * at.x * at.x, waves.y + min( high, here + swing ) + loose + sink * at.y * at.y, at.x, at.y );
  if ( at.x > at.y ) return vec2( 1.0, 0.0 );
  float from = max( ( look.y + 0.5 * look.w * at.x ) * at.x - 86.0, 0.0 );
  float to = max( ( look.y + 0.5 * look.w * at.y ) * at.y - 86.0, 0.0 );
  // The way back from a height to the step that has it.
  return vec2(
    max( floor( ( sqrt( 0.1225 + 2.6 / 304.0 * from ) - 0.35 ) / 1.3 * steps - shake - 0.02 ), 0.0 ),
    min( floor( ( sqrt( 0.1225 + 2.6 / 304.0 * to ) - 0.35 ) / 1.3 * steps - shake + 1.02 ), steps ) );
}
/* Height (x) of step 's', and km of ground to its foot (y). 'look' is east, up, south and the curve of the Earth. */
vec2 veilStep( float s, float shake, float steps, vec4 look ) {
  float f = s <= 0.0 ? 0.0 : s >= steps ? 1.0 : ( s + shake ) / steps;
  float km = 86.0 + 304.0 * f * ( 0.35 + 0.65 * f );
  return vec2( km, 2.0 * km / ( look.y + sqrt( look.y * look.y + 2.0 * look.w * km ) ) );
}
/* Strength of a veil now, without the strength of the whole sky. */
float veilGain( int v, float t ) { return VEIL_BODY[ v ].y * ( 0.78 + 0.22 * sin( VEIL_TONE[ v ].w * t + 2.1 * VEIL_BODY[ v ].w ) ); }
/* How strongly the folds bend, per km. A step longer than a bend sees a softer veil, which hides nothing. */
float veilBend( vec4 fold ) { return 39.5 * ( fold.y / ( fold.x * fold.x ) + fold.w / ( fold.z * fold.z ) ); }
/* The last light of a layer fades out before the layer is skipped. A plain cut there is a step on the sky. */
float veilLast( float off ) { return 1.0 - smoothstep( 2.5, 3.7, off ); }
/*
 * Light of the soft body around a ribbon in one step, before its rays. 'was' and 'now' are the ends of the step: km
 * north or south of the veil, x, y and height. 'sway' is the place of the columns.
 */
vec4 veilBody( int v, vec4 was, vec4 now, float nearest, float sag, float climb, float light, float t, vec2 sway ) {
  float run = now.y - was.y;
  float wide = VEIL_PATH[ v ].w + sag;
  vec2 body = layerStep( was.x / wide, now.x / wide );
  float along = was.y + run * body.y;
  float high = mix( was.w, now.w, body.y );
  float off = abs( mix( was.z, now.z, body.y ) ) + 40.0;
  float flat_ = off * off + high * high;
  float pack = 0.01745 * ( along * along + flat_ ) / sqrt( flat_ );
  float cover = min( 1.0, 2.0 * wide / ( abs( now.x - was.x ) + 0.001 ) );
  float blur = pack + 1.2 * abs( run ) * cover;
  vec3 parts = veilParts( along, VEIL_BODY[ v ].w, t, blur );
  float pillar = smoothstep( 0.15, 0.85, veilColumn( v, along, blur, sway.x, sway.y ) );
  float hem = VEIL_BODY[ v ].x + 11.0 * parts.z - 5.0 * ( parts.x - 0.5 );
  float over = high - hem;
  float h = max( over, 0.0 );
  float fall = -h / ( 0.55 + 0.9 * pillar );
  float top = 1.0 - smoothstep( 250.0, 388.0, high );
  float slack = 0.6 * ( now.w - was.w );
  light *= 0.38 * veilLast( nearest / VEIL_PATH[ v ].w ) * body.x * climb / 46.0 * smoothstep( -9.0 - slack, 26.0 + slack, over ) * top * ( 0.30 + 0.84 * parts.x * parts.x ) * ( 0.28 + 0.97 * pillar );
  return vec4(
    light * VEIL_TONE[ v ].x * exp( fall / 21.0 ) * ( 0.44 + 1.14 * parts.y ),
    light * VEIL_TONE[ v ].x * smoothstep( 4.0, 46.0, h ) * exp( fall / 44.0 ) * ( 0.07 + 1.26 * parts.y ),
    light * VEIL_TONE[ v ].y * smoothstep( 52.0, 175.0, h ) * exp( fall / 200.0 ) * 1.08,
    light * veilStorm() * VEIL_TONE[ v ].z * smoothstep( 14.0, 66.0, h ) * exp( fall / 120.0 ) * ( 1.40 - 1.34 * parts.y ) );
}
`;

/** Veils and crown for shaders without the maps: each look sums all light itself. Tests run this code as JavaScript, so it has no preprocessor branches. */
const PLAIN_PLASMA = /* glsl */ `
/*
 * Light of all great veils along one ray: emerald, turquoise, violet, rose. The ray goes from 86 to 390 km in steps
 * that grow with height, and there is no light at either end. In each step the ribbon and the body are integrated
 * exactly, so a few long steps are as smooth as many short ones.
 */
vec4 plasma( float east, float up, float south, int steps ) {
  float t = TAU * uTime / CYCLE;
  float power = smoothstep( 0.06, 0.74, uEnergy );
  vec4 sum = vec4( 0.0, 0.0, 0.0, 0.0 );
  skyCore = 0.0;
  if ( power <= 0.0 ) return sum;
  float storm = veilStorm();
  float rise = max( up, 0.0 );
  // Air that a km of height puts in front of the eye. The curve of the Earth ends it near the horizon.
  float path = 1.0 / sqrt( rise * rise + 0.045 );
  // Each ray starts its steps at another height. What little error is left turns into fine grain, never into a line.
  float shake = 0.5 * skyHash( ivec2( int( floor( 6000.0 * east ) ), int( floor( 6000.0 * south ) ) ) ) - 0.25;
  // Km that the look climbs more in each km, because the Earth curves away.
  float curve = ( 1.0 - rise * rise ) / EARTH;
  vec4 look = vec4( east, rise, south, curve );
  // The place around the magnetic zenith.
  float north = up * FIELD.z - south * FIELD.y;
  float aside = sqrt( east * east + north * north );
  float turn = fract( atan( east, north ) / TAU + 0.5 );
  float height = up * FIELD.y + south * FIELD.z;
  float turnPixel = 0.01745 * skyPixel / ( TAU * ( aside + 0.01 ) );
  // Km of ground to the feet of the first and the last step.
  vec2 ends = vec2( veilStep( 0.0, 0.0, 1.0, look ).y, veilStep( 1.0, 0.0, 1.0, look ).y );
  for ( int v = 0; v < ${VEILS.length} + int( skyZero() ); v ++ ) {
    vec4 fold = VEIL_FOLD[ v ];
    vec4 waves = veilWaves( v );
    float own = VEIL_BODY[ v ].w;
    float width = VEIL_PATH[ v ].w;
    float gain = power * veilGain( v, t );
    float bend = veilBend( fold );
    float slide = 2.0 * sin( t + own );
    float row = 9.0 + 1.6 * cos( t + own );
    // Light of the body, before its rays.
    vec4 soft = vec4( 0.0, 0.0, 0.0, 0.0 );
    // Light of the ribbon that can go white, before its threads.
    float vein = 0.0;
    float loose = 3.7 * width;
    vec2 found = veilSteps( waves, fold, look, ends, loose, shake, float( steps ) );
    float r0 = 0.0;
    float x0 = 0.0;
    float d0 = 0.0;
    float km0 = 86.0;
    float y0 = 0.0;
    for ( float s = found.x; s <= found.y; s += 1.0 ) {
      vec2 place = veilStep( s, shake, float( steps ), look );
      float km = place.x;
      float reach = place.y;
      float x = east * reach;
      float y = south * reach;
      float d = y - km * LEAN - veilTrack( waves, fold, x );
      float nearest = d * d0 < 0.0 ? 0.0 : min( abs( d ), abs( d0 ) );
      if ( s > found.x && nearest < loose ) {
        float run = x - x0;
        float sag = 0.17 * bend / ( 1.0 + x * x / 90000.0 ) * run * run;
        float climb = ( km - km0 ) * path;
        vec4 one = veilBody( v, vec4( d0, x0, y0, km0 ), vec4( d, x, y, km ), nearest, sag, climb, gain, t, vec2( slide, row ) );
        soft.x += one.x;
        soft.y += one.y;
        soft.z += one.z;
        soft.w += one.w;
        // The ribbon in the middle of the body.
        float thin = 3.2 + 0.25 * sag;
        float reached = 3.2 + sag;
        if ( nearest < 3.7 * reached ) {
          float lastThin = veilLast( nearest / width ) * veilLast( nearest / reached );
          vec2 core = layerStep( d0 / thin, d / thin );
          // The true place where the look goes through the ribbon, or comes nearest to it. Both steps beside it find the same
          // one, so each ray and the rim are drawn once, at every slant. 'cross_' is how fast the look goes through: near 0
          // where it runs along a fold.
          float from = mix( r0, reach, core.y );
          float q = from;
          float first = 0.0;
          vec3 line = vec3( 0.0, 0.0, 0.0 );
          float cross_ = 0.0;
          for ( int n = 0; n < 3 + int( skyZero() ); n ++ ) {
            line = veilFoot( waves, fold, east * q );
            cross_ = south - ( rise + q * curve ) * LEAN - line.y * east;
            if ( n == 0 ) first = cross_;
            float miss = south * q - ( rise + 0.5 * q * curve ) * q * LEAN - line.x;
            q -= miss * cross_ / ( cross_ * cross_ + abs( miss * ( line.z * east * east + curve * LEAN ) ) + 0.0010 );
            q = clamp( q, 1.5 * r0 - 0.5 * reach, 1.5 * reach - 0.5 * r0 );
          }
          // Between two places close together the look stays inside the ribbon, and its light belongs to neither.
          float steep = first * first / ( first * first + 0.010 );
          q = mix( from, q, steep );
          cross_ = mix( first, cross_, steep );
          float trust = cross_ * cross_ / ( cross_ * cross_ + 0.030 );
          cross_ /= cross_ * cross_ + 0.010;
          // The step in two parts, before and behind that place. So a fold that the look only touches is lit the same,
          // wherever the steps end.
          float mid = clamp( q, r0, reach );
          float there = south * mid - ( rise + 0.5 * mid * curve ) * mid * LEAN - veilTrack( waves, fold, east * mid );
          float dense = mix( layerMean( there / thin, d / thin ), layerMean( d0 / thin, there / thin ), ( mid - r0 ) / ( reach - r0 ) );
          // A wide sag lets in steps that pass the ribbon far outside. They have less light than a screen can show.
          if ( lastThin * dense > 0.000001 ) {
            float along = east * q;
            float high = ( rise + 0.5 * q * curve ) * q;
            // Km of ribbon in one degree of view, at this slant.
            float lean = east * cross_;
            float pack = 0.01745 * q * sqrt( ( 1.0 + lean * line.y ) * ( 1.0 + lean * line.y ) + lean * lean * ( 1.0 + LEAN * LEAN ) );
            float cover = min( 1.0, 2.0 * thin / ( abs( d - d0 ) + 0.001 ) );
            // A look that runs along the ribbon finds another place in each step. Pillars there would draw beads on the bright cores.
            pack += 60.0 * ( 1.0 - trust ) * ( 1.0 - trust ) * ( 1.0 - trust );
            vec3 parts = veilParts( along, own, t, pack );
            float pillar = veilPillar( v, along, pack, slide, row );
            // Only a look that runs along a fold, where all threads fall on one line, sees none of them.
            float silk = mix( 1.0, veilSilk( v, along, 1.2 * pack * skyPixel ), steep * steep * trust * trust );
            float lit = parts.x * ( 0.25 + 0.75 * pillar );
            float hem = VEIL_BODY[ v ].x + 11.0 * parts.z - 5.0 * ( parts.x - 0.5 ) + 5.0 * ( 1.0 - pillar ) - 2.2 * ( silk - 1.0 );
            // The lower rim is sharp on bright knots, softer in dim parts, and never finer than the step can place it.
            float soft_ = 1.95 + 5.0 * ( 1.0 - lit ) * ( 1.0 - lit ) + ( 1.3 - steep ) * ( km - km0 ) * cover + 0.02 * q * skyPixel + 14.0 * ( 1.0 - trust ) * ( 1.0 - trust );
            float over = high - hem;
            float h = max( over, 0.0 );
            float fall = -h / ( 0.35 + 0.80 * pillar + 0.35 * silk );
            float top = 1.0 - smoothstep( 240.0, 385.0, high );
            float edge = dense * climb / ( 2.0 * thin );
            float light = 0.88 * gain * lastThin * edge / ( 1.0 + 0.22 * edge ) * smoothstep( -soft_, soft_, over ) * top * ( 0.05 + 1.05 * parts.x * parts.x ) * ( 0.12 + 1.15 * pillar * pillar + 0.15 * pillar ) * silk;
            sum.x += light * VEIL_TONE[ v ].x * ( lit * ( 0.55 + 1.65 * parts.y ) * exp( -h / 7.0 ) + exp( fall / 21.0 ) * ( 0.22 + 0.95 * parts.y ) );
            float fade = exp( fall / 48.0 );
            sum.y += light * VEIL_TONE[ v ].x * smoothstep( 3.0, 38.0, h ) * fade * ( 0.04 + 1.20 * parts.y );
            sum.z += light * VEIL_TONE[ v ].y * smoothstep( 38.0, 135.0, h ) * exp( fall / 160.0 ) * 1.17;
            sum.w += light * storm * VEIL_TONE[ v ].z * smoothstep( 8.0, 42.0, h ) * exp( fall / 95.0 ) * ( 1.66 - 1.59 * parts.y );
            // It fades as slowly as the turquoise, over some 50 km, so a thread is long and thin. A core in the lower rim alone was a short flame.
            vein += light * ( 0.70 + 0.30 * silk ) * smoothstep( -4.0, 12.0, over ) * fade;
          }
        }
      }
      r0 = reach;
      x0 = x;
      y0 = y;
      d0 = d;
      km0 = km;
    }
    // Once for a veil, and only where it is dense enough to have rays.
    float glow = soft.x + soft.y + 0.6 * soft.z + 0.8 * soft.w;
    if ( glow > 0.06 || vein > 0.001 ) {
      vec2 rays = veilBeam( v, turn, height, turnPixel );
      // Only the brightest streaks of a dense ribbon. The power of 1.5 keeps faint light from going white.
      skyCore += vein * sqrt( vein ) * smoothstep( 0.44, 0.92, rays.y );
      // Only a dense curtain has rays. Thin light far from it stays as smooth as the night.
      float beam = mix( 1.0, rays.x, smoothstep( 0.06, 0.22, glow ) );
      soft.x *= beam;
      soft.y *= beam;
      soft.z *= beam;
      soft.w *= beam;
    }
    sum.x += soft.x;
    sum.y += soft.y;
    sum.z += soft.z;
    sum.w += soft.w;
  }
  return sum;
}
/* The streaks of the crown, as BEAM_STREAK, and how each drifts with the sine and the cosine of the time. */
const vec4 CROWN_STREAK[ 4 ] = vec4[ 4 ]( vec4( 23.0, 1.1, 0.42, 211.0 ), vec4( 71.0, 1.3, 0.36, 223.0 ), vec4( 197.0, 1.6, 0.22, 239.0 ), vec4( 11.0, 0.9, 0.0, 251.0 ) );
const vec4 CROWN_SWAY[ 4 ] = vec4[ 4 ]( vec4( 0.7, 0.0, 0.0, 0.0 ), vec4( 0.0, -0.6, 0.0, 0.0 ), vec4( 0.0, 0.8, 0.0, 0.0 ), vec4( -0.7, 0.0, 0.0, 0.0 ) );
/* The pattern of the crown at a place ( east, south ) around the magnetic zenith: light of its rays (x) and hue (y). */
vec2 crownRay( float east, float south ) {
  float t = TAU * uTime / CYCLE;
  float r = sqrt( east * east + south * south );
  float turn = fract( atan( south, east ) / TAU + 0.5 + 0.012 * sin( t ) );
  float far = log( r + 0.05 );
  // Turns around the zenith in one pixel.
  float px = 0.01745 * skyPixel * sqrt( 1.0 + r * r ) / ( r + 0.02 ) / TAU;
  float ray = 0.0;
  float hue = 0.0;
  for ( int i = 0; i < 4 + int( skyZero() ); i ++ ) {
    vec4 k = CROWN_STREAK[ i ];
    hue = crownStreak( turn * k.x, k.y * far + CROWN_SWAY[ i ].x * sin( t ) + CROWN_SWAY[ i ].y * cos( t ), int( k.x ), int( k.w ) );
    float seen = i == 0 ? 1.0 : threadSeen( 1.0, k.x * px );
    if ( i == 2 ) seen *= smoothstep( 0.10, 0.45, r );
    ray += k.z * mix( 0.5, hue, seen );
  }
  return vec2( ray, hue );
}
`;

const SKY_REST = /* glsl */ `
/*
 * Puts the crown over the light of the veils: emerald, turquoise, violet, rose. Its rays also part the veils near the
 * zenith, which are seen from below there and would be soft clouds without them. Strongest in the great storm.
 */
vec4 crownOver( vec3 dir, vec4 veils ) {
  float power = 0.42 * smoothstep( 0.30, 0.74, uEnergy ) + 0.80 * uCorona;
  if ( power <= 0.001 || dir.y < 0.10 ) return veils;
  vec2 mid = skyFoot( dir, 128.0 ) / 128.0;
  float r = length( mid );
  vec2 crown = crownRay( mid.x, mid.y );
  float ray = crown.x;
  // No streak reaches the zenith itself: there they are thinner than the air is clear, and melt into a glow.
  float open = smoothstep( 0.06, 0.48, r );
  float light = mix( 0.42, 2.6 * pow( smoothstep( 0.30, 0.86, ray ), 1.6 ), open );
  float reach = exp( -r * r / 0.85 ) * smoothstep( 0.10, 0.45, dir.y );
  // Green feet far out, turquoise over them, violet and rose toward the zenith.
  float foot_ = smoothstep( 0.20, 0.95, r );
  float cold = mix( 0.35, smoothstep( 0.36, 0.68, crown.y ), open );
  light *= power * reach;
  veils *= mix( 1.0, 0.30 + 1.65 * smoothstep( 0.30, 0.76, ray ), 0.85 * open * exp( -r * r / 2.6 ) * smoothstep( 0.30, 0.60, uEnergy ) );
  return veils + light * vec4( 0.75 * foot_ * cold, ( 0.20 + 0.55 * foot_ ) * cold, 0.75 - 0.40 * foot_, 0.48 * ( 1.0 - cold ) );
}
/* Soft light around the bright folds of the timeline, integrated exactly from 98 to 190 km. 'soft' widens it. */
float sheetHalo( vec3 dir, float soft ) {
  vec2 a = skyFoot( dir, 98.0 );
  vec2 b = skyFoot( dir, 190.0 );
  vec2 q = skyFoot( dir, 128.0 );
  float width = 20.0 + 90.0 * soft;
  float sum = 0.0;
  for ( int i = 0; i < SHEETS + int( skyZero() ); i ++ ) {
    float gain = uLook[ i ].z;
    if ( gain <= 0.001 ) continue;
    gain *= sheetSpan( i, q.x );
    if ( gain <= 0.0 ) continue;
    float from = ( a.y - sheetLine( i, a.x ) ) / width;
    float gap = ( b.y - sheetLine( i, b.x ) ) / width - from;
    // Both ends far out on one side: less light than a screen can show.
    if ( from * ( from + gap ) > 0.0 && min( abs( from ), abs( from + gap ) ) > 6.0 ) continue;
    gap += gap < 0.0 ? -0.02 : 0.02;
    float knots = mix( sheetGlowSeen( i, q.x, glowPack( q.x, q.y ) ), 1.0, smoothstep( 0.1, 0.6, soft ) );
    sum += gain * ( tanh( from + gap ) - tanh( from ) ) / gap * knots;
  }
  return sum / sqrt( max( dir.y, 0.0 ) * max( dir.y, 0.0 ) + 0.06 );
}
/*
 * Colours of the plasma. Green and rose in one place would give gray, and the tone curve would make them chalk. So where
 * they meet, both give way to the indigo and violet that stand between them in the sky. The light bends to stay in the
 * range where the tone curve keeps colours deep, and only thin threads go on toward mint white or pale rose.
 */
vec3 plasmaColor( vec4 p ) {
  vec3 rose = mix( MAGENTA, ROSE, 0.30 + 0.70 * uCrimson );
  float cold = 1.20 * p.x + 1.10 * p.y;
  float warm = 1.25 * p.w + 0.30 * p.z;
  float lean = warm / ( cold + warm + 0.0001 );
  float keepCold = 1.0 - smoothstep( 0.10, 0.78, lean );
  float keepWarm = smoothstep( 0.18, 0.82, lean );
  vec3 c = ( GREEN * p.x * 1.25 + TEAL * p.y * 1.10 ) * keepCold + rose * p.w * 1.35 * keepWarm + VIOLET * p.z * 0.80 * ( 1.0 - 0.80 * keepCold ) * ( 1.0 - 0.55 * keepWarm );
  c += ( cold + warm ) * keepCold * keepWarm * vec3( 0.10, 0.10, 1.05 );
  // Thin light far from a curtain falls back to the night.
  c *= 0.30 + 0.70 * smoothstep( 0.0, 0.75, p.x + p.y + p.z + p.w );
  float most = max( c.r, max( c.g, c.b ) );
  c *= 1.0 / ( 1.0 + mix( 1.45, 1.20, keepCold ) * most );
  // Rough things and the baked light of the ground are too dull to see such cores: they get the light of the curtain alone.
  // The corona fills the sky, so there only the very brightest threads go white.
  float sharp = threadSeen( 0.55, skyPixel );
  float hot = 3.2 * skyCore;
  float core = sharp * hot * hot / ( hot * hot + 1.0 + 30.0 * uCorona * uCorona );
  // The core takes the place of the colour and is not added to it. So veils in front of each other never pass its light.
  return mix( ( 0.90 - 0.10 * sharp ) * c, mix( vec3( 0.64, 1.75, 1.04 ), vec3( 1.84, 1.06, 1.60 ), keepWarm ), core );
}
/* Light that the whole upper air scatters while the aurora burns: teal low down, cobalt, then violet and rose. */
vec3 plasmaAir( vec3 dir ) {
  float up = max( dir.y, 0.0 );
  float t = TAU * uTime / CYCLE;
  float x = 1.5 * dir.x / ( 1.0 + up ) + 7.0;
  float z = 1.5 * dir.z / ( 1.0 + up ) + 7.0;
  float a = skyGrain( x + 0.5 * cos( t ), z + 0.5 * sin( t ), 191 );
  float b = skyGrain( 1.3 * x - 0.5 * sin( t ), 1.3 * z + 0.5 * cos( t ), 192 );
  vec3 c = mix( vec3( 0.002, 0.020, 0.032 ), vec3( 0.004, 0.011, 0.044 ), smoothstep( 0.05, 0.50, up ) );
  c = mix( c, vec3( 0.020, 0.005, 0.052 ), smoothstep( 0.30, 0.75, a ) * smoothstep( 0.10, 0.70, up ) );
  c += vec3( 0.022, 0.001, 0.013 ) * uCrimson * smoothstep( 0.42, 0.85, b );
  // Curtains under the horizon light the air behind the peaks, most of all in the north and the west.
  float north = 0.55 + 0.45 * ( -0.8 * dir.z - 0.6 * dir.x ) / sqrt( 1.0 - up * up + 0.01 );
  c += vec3( 0.002, 0.120, 0.052 ) * north * ( 0.45 + 0.9 * a ) * exp( -up / 0.085 );
  return c * smoothstep( 0.06, 0.74, uEnergy );
}
/* Along (radians) and across (sine of latitude) the Milky Way: light, warmth, and share of light that dust takes. */
vec3 galaxyAt( float lon, float lat, float detail ) {
  float x = lon * 2.6 + 20.0;
  float y = lat * 3.4 + 20.0;
  float wide = skyGrain( x * 0.9, y * 0.7, 3 );
  float mid = lat + 0.10 * ( wide - 0.5 );
  // Far from the middle only an even glow is left, with no cloud and no dust in it.
  if ( abs( mid ) > 0.36 ) return vec3( 0.16 * exp( -mid * mid * 17.0 ), 0.0, 0.0 );
  float cloud = skyClouds( x * 2.3, y * 2.3, 7, detail );
  float warp = 2.2 * ( cloud - 0.5 );
  float dust = skyClouds( x * 1.9 + warp, y * 3.1 + warp, 11, detail );
  float core = exp( -mid * mid * 78.0 );
  float knots = smoothstep( 0.30, 0.74, cloud );
  float light = 0.16 * exp( -mid * mid * 17.0 ) + core * ( 0.22 + 1.05 * knots * ( 0.55 + 0.9 * wide ) );
  // The rift keeps near the middle and sends arms outward.
  float rift = smoothstep( 0.50, 0.66, dust + 0.17 * exp( -( mid + 0.02 ) * ( mid + 0.02 ) * 420.0 ) ) * exp( -mid * mid * 46.0 );
  return vec3( light * ( 1.0 - 0.86 * rift ), core * smoothstep( 0.38, 0.66, cloud ), rift * core );
}
/* The Milky Way: star clouds, warm in the thick parts, cut by a rift of dark dust. 'detail' is 3 to 6 octaves. */
vec3 skyGalaxy( vec3 d, float detail ) {
  float lat = dot( d, GALAXY_POLE );
  if ( abs( lat ) > 0.60 ) return vec3( 0.0 );
  vec3 g = galaxyAt( atan( dot( d, GALAXY_SIDE ), dot( d, GALAXY_TOP ) ), lat, detail );
  vec3 tint = mix( vec3( 0.58, 0.72, 1.00 ), vec3( 1.00, 0.90, 0.82 ), g.y );
  return mix( tint, vec3( 1.00, 0.62, 0.50 ), 0.35 * g.z ) * g.x;
}
/* How much of the Milky Way comes through the air: nothing at the horizon. */
float skyClear( float up ) { return smoothstep( 0.02, 0.30, up ); }
#define GALAXY_LIGHT 0.046
`;

const SKY_COMMON = SKY_BASE + PLAIN_PLASMA + SKY_REST;
/** The same with the tables of veils and sheets as uniforms. A program that picks a row for each pixel copies a constant table for each of them. */
const withTables = (glsl: string) => glsl.replace(/const (vec4 (?:VEIL_\w+|KNOT|SURGE|BODY|RAYS)\[ \d+ \]) = [^;]+;/g, 'uniform $1;');

/*
 * The pictures that carry what all pixels would work out again and again.
 *
 * 1. Threads: random numbers that never change, made once. The finest threads and the rays of the crown and the veils read
 *    them at the place that each pixel works out for itself, so they are as sharp as before.
 * 2. Strips: what changes only along a veil or a sheet, one row for each. Drawn once for each moment.
 * 3. The map of the sky: nine round pictures from the horizon to the zenith, side by side. One for each veil, with the light
 *    of its soft body and, in a second, smaller texture, the place where a look meets its ribbon. The last one has the glow of
 *    the air (rgb) and the halo of the sheets (a). The places are drawn once for each moment, and the soft light one row of
 *    veils in each frame. The place is only a first guess, and each pixel goes on from there to its own exact place. So
 *    ribbons, rims, threads and rays are never in a picture.
 * 4. The sky as ice sees it, with all of that in it: ice bends and blurs the sky, so a picture of it is as sharp as a look.
 */
const THREADS_WIDE = 4096;
/** Rows of the threads: two for each veil, two for each sheet, then the rays. */
const RAYS_FROM = 2 * VEILS.length + 2 * CURTAINS;
/** Rows of rays in one cell along a ray. */
const RAY_FINE = 16;
/** One group of rays in the texture: first cell along a ray, cells, rows. */
const BEAM_ROWS = { from: -1.3, cells: 4.5 };
const CROWN_ROWS = { from: -5.7, cells: 10.2 };
const beamHigh = BEAM_ROWS.cells * RAY_FINE;
const crownHigh = Math.ceil(CROWN_ROWS.cells * RAY_FINE);
const THREADS_HIGH = RAYS_FROM + VEILS.length * beamHigh + crownHigh;
/** Sizes of streak: how many stand around the zenith, their seed, texels for each, and the first column. As BEAM_STREAK and CROWN_STREAK. */
const BEAMS = [[127, 311, 1, 0], [353, 331, 1, 172], [947, 353, 1, 570], [29, 373, 16, 1562]] as const;
const CROWNS = [[23, 211, 16, 0], [71, 223, 1, 372], [197, 239, 1, 446], [11, 251, 16, 646]] as const;
const vec4Of = (values: readonly number[]) => `vec4( ${values.map((n) => n.toFixed(4)).join(', ')} )`;

const STRIPS_WIDE = 8192;
/** Rows of the strips: two for each veil, four for each sheet. */
const STRIPS_HIGH = 2 * VEILS.length + 4 * CURTAINS;
/** Km from the middle of a sheet to each end of its strip, as the mesh. */
const SHEET_REACH = 1300;
/** Along a veil a texel is 0.15 km near the viewer and grows with the distance, as a pixel does. */
const STRIP_NEAR = 600;

const MAP_TILE = 384;
/** The places of the ribbons need fewer texels, because each pixel goes from there to its own exact place. */
const PLACE_TILE = 128;
const MAP_ACROSS = 3;
/** While the clock plays in steps up to this many seconds, each frame draws one row of the soft bodies. No row is older than two such steps, and no veil goes 0.3 km in that time. */
const MAP_ROLL = 0.035;
/** Texels from the middle of a tile to the horizon, as a share of the tile. The rest keeps the filter inside the tile. */
const MAP_REACH = 0.5 - 1.5 / PLACE_TILE;

/**
 * The pictures of the sky for ice, side by side: texels across, first texel, and the 'blur' of 'skyToward' that each one has.
 * Rough ice sees a softer sky, which needs few texels. A look between two of them mixes both.
 */
const SHOWN = [{ size: 512, x: 0, y: 0, blur: 0.04 }, { size: 192, x: 512, y: 0, blur: 0.14 }, { size: 128, x: 512, y: 192, blur: 0.28 }] as const;
const SHOWN_WIDE = 704;
const SHOWN_HIGH = 512;

const shownTile = ({ x, y, size, blur }: (typeof SHOWN)[number]) => `vec4( ${x}.0, ${y}.0, ${size}.0, ${blur} )`;
const vec3Of = ({ x, y, size }: (typeof SHOWN)[number]) => `vec3( ${x}.0, ${y}.0, ${size}.0 )`;

/** Random numbers as in 'skyHash' of the shader, 0 to 1. */
function skyHash(x: number, y: number): number {
  let n = Math.imul(Math.imul(x, 1597334673) ^ Math.imul(y, 3812015801), 1597334673);
  n ^= n >>> 15;
  return (Math.imul(n, 2246822519) >>> 8) / 16777216;
}

/** The random numbers of the threads and the rays. Always the same, so all skies share them. */
function drawThreads(): Uint16Array<ArrayBuffer> {
  const half = Uint16Array.from({ length: 4097 }, (_, k) => DataUtils.toHalfFloat(k / 4096));
  const data = new Uint16Array(THREADS_WIDE * THREADS_HIGH);
  const put = (x: number, y: number, value: number) => { data[y * THREADS_WIDE + x] = half[Math.round(value * 4096)]!; };
  for (let v = 0; v < VEILS.length; v++) for (let x = 0; x < THREADS_WIDE; x++) {
    put(x, v, skyHash(x - THREADS_WIDE / 2, 181 + v));
    put(x, VEILS.length + v, skyHash(x - THREADS_WIDE / 2, 191 + v));
  }
  for (let i = 0; i < CURTAINS; i++) for (let x = 0; x <= 37; x++) {
    put(x, 2 * VEILS.length + i, skyHash(x % 19, 101 + 17 * i));
    put(x, 2 * VEILS.length + CURTAINS + i, skyHash(x % 37, 102 + 17 * i));
  }
  const eased = (f: number) => f * f * (3 - 2 * f);
  /** 'crownStreak' at each texel. */
  const rays = (x0: number, y0: number, count: number, seed: number, fine: number, from: number, high: number) => {
    const column = (c: number) => {
      const start = from + 9 * skyHash(c, seed);
      const own = seed + 7 + c * 31;
      const base = Math.floor(start);
      const knots = Array.from({ length: Math.ceil(high / RAY_FINE) + 2 }, (_, k) => skyHash(base + k, own));
      return Float32Array.from({ length: high }, (_, y) => {
        const at = start + y / RAY_FINE - base;
        const k = Math.floor(at);
        return knots[k]! + (knots[k + 1]! - knots[k]!) * eased(at - k);
      });
    };
    const first = column(0);
    let last = first;
    for (let c = 0; c < count; c++) {
      const next = c + 1 < count ? column(c + 1) : first;
      for (let k = 0; k < fine; k++) {
        const f = eased(k / fine);
        for (let y = 0; y < high; y++) put(x0 + c * fine + k, y0 + y, last[y]! + (next[y]! - last[y]!) * f);
      }
      last = next;
    }
    for (let y = 0; y < high; y++) put(x0 + count * fine, y0 + y, first[y]!);
  };
  for (let v = 0; v < VEILS.length; v++) {
    for (const [count, seed, fine, x0] of BEAMS) rays(x0, RAYS_FROM + v * beamHigh, count + 6 * v, seed + v, fine, BEAM_ROWS.from, beamHigh);
  }
  for (const [count, seed, fine, x0] of CROWNS) rays(x0, RAYS_FROM + VEILS.length * beamHigh, count, seed, fine, CROWN_ROWS.from, crownHigh);
  return data;
}

/** Reads the threads. */
const THREADS_GLSL = /* glsl */ `
uniform sampler2D tThreads;
/* 'skyThread' and 'strand' from the texture: 'cell' counts the threads and 'row' is the row of the texture. */
float threadAt( float cell, float row ) {
  float c = floor( cell );
  float f = cell - c;
  return textureLod( tThreads, vec2( ( c + 0.5 + f * f * ( 3.0 - 2.0 * f ) ) / ${THREADS_WIDE}.0, ( row + 0.5 ) / ${THREADS_HIGH}.0 ), 0.0 ).x;
}
`;

/** The strips of the veils, and what is the same for all looks at this moment. */
const STRIPS_GLSL = /* glsl */ `
uniform sampler2D tStrips;
/* What each veil has now, from 'updateVeils': the four values of 'veilWaves', then strength, bend of the threads, and how far both threads slid. */
uniform vec4 uVeil[ ${2 * VEILS.length} ];
/* Row 'row' of the strips at a place along a veil. */
vec4 stripAt( float row, float along ) {
  return textureLod( tStrips, vec2( 0.5 + 0.5 * along / ( abs( along ) + ${STRIP_NEAR.toFixed(1)} ), ( row + 0.5 ) / ${STRIPS_HIGH}.0 ), 0.0 );
}
`;

/** Veils and crown with the pictures. It gives the light of PLAIN_PLASMA. */
const MAPPED_PLASMA = /* glsl */ `
uniform sampler2D tVeils;
uniform sampler2D tPlaces;
/* How far the four sizes of streak slid along the rays: of the veils, of the crown. */
uniform vec4 uSway[ 2 ];
/* Tile of the map that has veil 'v'. */
vec2 mapTile( int v ) { float row = floor( ( float( v ) + 0.5 ) / ${MAP_ACROSS}.0 ); return vec2( float( v ) - ${MAP_ACROSS}.0 * row, row ); }
/* Where the map has a look, inside one of its pictures. 'up' is never under the horizon. */
vec2 mapPlace( float east, float up, float south ) { return 0.5 + vec2( east, south ) * ( ${MAP_REACH.toFixed(8)} / ( 1.0 + up ) ); }
/* The way back from a height to the step that has it. */
float veilStepOf( float km, float steps ) { return ( sqrt( 0.1225 + 2.6 / 304.0 * max( km - 86.0, 0.0 ) ) - 0.35 ) / 1.3 * steps; }
/* The soft light of one picture of the map. */
vec4 veilMap( int v, float east, float up, float south ) { return textureLod( tVeils, ( mapTile( v ) + mapPlace( east, up, south ) ) / ${MAP_ACROSS}.0, 0.0 ); }
/* Height of one step at a height. */
float veilStepHigh( float km, float steps ) { return 304.0 / steps * sqrt( 0.1225 + 2.6 / 304.0 * max( km - 86.0, 0.0 ) ); }
/*
 * Light of a ribbon that the look goes through once (x), and how much softer the steps make its rim (y). 'plasma' finds the
 * same light in the step that has the ribbon and in the two beside it. The way from the look to the ribbon is a curve of the
 * height there: 'straight' is its slope, and the map gives its bend and its twist. All three are km for one step of height.
 */
vec2 veilCross( float km, float tall, float straight, float bend, float twist, float steep, float shake, float steps, float path, float width, float sagging ) {
  float at = floor( veilStepOf( km, steps ) - shake );
  vec4 s = at + vec4( -1.0, 0.0, 1.0, 2.0 );
  vec4 f = clamp( ( s + shake * step( 0.5, s ) * step( s, vec4( steps - 0.5 ) ) ) / steps, 0.0, 1.0 );
  vec4 high = 86.0 + 304.0 * f * ( 0.35 + 0.65 * f );
  vec4 z = ( high - km ) / tall;
  vec4 d = z * ( straight + z * ( bend + z * twist ) );
  vec3 rise = high.yzw - high.xyz;
  float sag = sagging * rise.y * rise.y;
  float thin = 3.2 + 0.25 * sag;
  // 'layerMean' of the three steps, with the four ends worked out once.
  vec4 e = d / thin;
  vec4 th = exp( -2.0 * abs( e ) );
  th = sign( e ) * ( 1.0 - th ) / ( 1.0 + th );
  vec3 gap = e.yzw - e.xyz;
  vec3 dense = mix( 1.0 - th.xyz * th.xyz, ( th.yzw - th.xyz ) / ( gap + step( abs( gap ), vec3( 0.0 ) ) ), step( 0.06, abs( gap ) ) );
  // The step with the ribbon in it, in two parts.
  float part = ( km - high.y ) / max( rise.y, 0.001 );
  dense.y = mix( abs( e.z ) < 0.03 ? 1.0 : th.z / e.z, abs( e.y ) < 0.03 ? 1.0 : th.y / e.y, part );
  vec3 near = vec3( abs( d.y ), 0.0, abs( d.z ) );
  vec3 edge = dense * rise * path / ( 2.0 * thin );
  edge *= ( 1.0 - smoothstep( 2.5, 3.7, near / width ) ) * ( 1.0 - smoothstep( 2.5, 3.7, near / ( 3.2 + sag ) ) ) / ( 1.0 + 0.22 * edge );
  float light = edge.x + edge.y + edge.z;
  return vec2( light, ( 1.3 - steep ) * dot( edge, rise * min( vec3( 1.0 ), vec3( 2.0 * thin ) / ( abs( d.yzw - d.xyz ) + 0.001 ) ) ) );
}
/* 'veilBeam' from the texture of threads, all four sizes at once. */
vec2 beamAt( int v, float turn, float far, float px ) {
  float own = VEIL_BODY[ v ].w;
  float t = TAU * uTime / CYCLE;
  vec3 wave = sin( TAU * turn * vec3( 7.0, 19.0, 47.0 ) + own * vec3( 3.0, -5.0, 8.0 ) + t * vec3( 1.0, -1.0, 2.0 ) );
  float slide = fract( turn + 1.0 + dot( wave, vec3( 0.0051, 0.0027, 0.0011 ) ) );
  vec4 count = ${vec4Of(BEAMS.map((b) => b[0]))} + 6.0 * float( v );
  vec4 seen = 1.0 - smoothstep( 0.24, 0.62, 1.8 * px * count );
  vec4 x = slide * count;
  // These have one texel for each streak, so the filter must bend as the streak does.
  vec3 cell = floor( x.xyz );
  vec3 f = x.xyz - cell;
  x.xyz = cell + f * f * ( 3.0 - 2.0 * f );
  x = ( x * ${vec4Of(BEAMS.map((b) => b[2]))} + ${vec4Of(BEAMS.map((b) => b[3] + 0.5))} ) / ${THREADS_WIDE}.0;
  vec4 y = ( ( vec4( 2.3, 1.9, 2.6, 1.3 ) * far + uSway[ 0 ] - ${BEAM_ROWS.from.toFixed(1)} ) * ${RAY_FINE}.0 + ${(RAYS_FROM + 0.5).toFixed(1)} + ${beamHigh}.0 * float( v ) ) / ${THREADS_HIGH}.0;
  vec3 streak = vec3( textureLod( tThreads, vec2( x.x, y.x ), 0.0 ).x, textureLod( tThreads, vec2( x.y, y.y ), 0.0 ).x, textureLod( tThreads, vec2( x.z, y.z ), 0.0 ).x );
  float calm = textureLod( tThreads, vec2( x.w, y.w ), 0.0 ).x;
  float ray = dot( mix( vec3( 0.5 ), streak, seen.xyz ), vec3( 0.30, 0.38, 0.32 ) );
  return vec2( mix( 1.0, 5.40 * ray * ray * ( 0.30 + 0.80 * ray ), smoothstep( 0.22, 0.62, calm ) ), ray );
}
/* As the plain 'plasma', with the soft bodies, the places of the ribbons and all slow patterns from the pictures. */
vec4 plasma( float east, float up, float south, int steps ) {
  float t = TAU * uTime / CYCLE;
  float power = smoothstep( 0.06, 0.74, uEnergy );
  vec4 sum = vec4( 0.0 );
  skyCore = 0.0;
  if ( power <= 0.0 ) return sum;
  float storm = veilStorm();
  float rise = max( up, 0.0 );
  float path = 1.0 / sqrt( rise * rise + 0.045 );
  float shake = 0.5 * skyHash( ivec2( int( floor( 6000.0 * east ) ), int( floor( 6000.0 * south ) ) ) ) - 0.25;
  float curve = ( 1.0 - rise * rise ) / EARTH;
  vec4 look = vec4( east, rise, south, curve );
  float north = up * FIELD.z - south * FIELD.y;
  float aside = sqrt( east * east + north * north );
  float turn = fract( atan( east, north ) / TAU + 0.5 );
  float height = up * FIELD.y + south * FIELD.z;
  float turnPixel = 0.01745 * skyPixel / ( TAU * ( aside + 0.01 ) );
  vec2 ends = vec2( veilStep( 0.0, 0.0, 1.0, look ).y, veilStep( 1.0, 0.0, 1.0, look ).y );
  vec2 disc = mapPlace( east, rise, south );
  for ( int v = 0; v < ${VEILS.length} + int( skyZero() ); v ++ ) {
    vec2 at = ( mapTile( v ) + disc ) / ${MAP_ACROSS}.0;
    vec4 soft = textureLod( tVeils, at, 0.0 );
    // The place of the ribbon, how the way to it bends and twists, and its kind: 0 is no ribbon, 1 is one clear place.
    vec4 place = textureLod( tPlaces, at, 0.0 );
    float vein = 0.0;
    if ( place.w > 0.005 ) {
      vec4 waves = uVeil[ 2 * v ];
      vec4 now = uVeil[ 2 * v + 1 ];
      vec4 fold = VEIL_FOLD[ v ];
      vec4 body = VEIL_BODY[ v ];
      vec4 tone = VEIL_TONE[ v ];
      float gain = power * now.x;
      // At the edge of a ribbon some of the four texels have none, and add nothing.
      place.xyz /= min( place.w, 1.0 );
      float q = place.x;
      float cross_ = 0.0;
      float slope = 0.0;
      bool clear_ = place.w < 1.0005 && place.w > 0.4;
      if ( clear_ ) {
        // One step of Newton from the picture to the exact place of this pixel.
        vec3 line = veilFoot( waves, fold, east * q );
        cross_ = south - ( rise + q * curve ) * LEAN - line.y * east;
        float miss = south * q - ( rise + 0.5 * q * curve ) * q * LEAN - line.x;
        float gone = miss / cross_;
        q -= gone;
        cross_ += gone * ( line.z * east * east + curve * LEAN );
        slope = line.y - gone * east * line.z;
        clear_ = abs( gone ) < 0.003 * q;
      }
      // Where a look runs along a fold it meets the ribbon in many places, and each pixel looks for all of them.
      vec2 found = vec2( 1.0, 0.0 );
      float bend = 0.0;
      // One place, held until all steps that find it have added their light: place, slant of the look, slope and squareness, each times its light.
      float held = 0.0;
      float rim = 0.0;
      vec4 spot = vec4( 0.0 );
      if ( clear_ ) {
        float km = ( rise + 0.5 * curve * q ) * q;
        float climb = 1.0 / ( rise + curve * q );
        float tall = veilStepHigh( km, float( steps ) );
        float steep = cross_ * cross_ / ( cross_ * cross_ + 0.010 );
        float side = east * climb;
        vec2 light = veilCross( km, tall, cross_ * climb * tall, place.y, place.z, steep, shake, float( steps ), path, VEIL_PATH[ v ].w, 0.17 * veilBend( fold ) / ( 1.0 + east * east * q * q / 90000.0 ) * side * side );
        held = light.x;
        rim = light.y;
        spot = held * vec4( q, cross_, slope, steep );
      }
      if ( ! clear_ ) {
        bend = veilBend( fold );
        float longest = 0.125 * east * ( ends.y - ends.x );
        found = veilSteps( waves, fold, look, ends, min( 3.7 * VEIL_PATH[ v ].w, 3.7 * ( 3.2 + 0.17 * bend * longest * longest ) ), shake, float( steps ) );
      }
      float r0 = 0.0;
      float d0 = 0.0;
      float km0 = 86.0;
      for ( float s = found.x; s <= found.y + 1.0; s += 1.0 ) {
        // Light of the ribbon in this step before its patterns, and how much softer the step makes its rim.
        float light = 0.0;
        float softer = 0.0;
        float steep = 1.0;
        if ( s <= found.y ) {
          vec2 step_ = veilStep( s, shake, float( steps ), look );
          float reach = step_.y;
          float x = east * reach;
          float d = south * reach - step_.x * LEAN - veilTrack( waves, fold, x );
          float nearest = d * d0 < 0.0 ? 0.0 : min( abs( d ), abs( d0 ) );
          if ( s > found.x ) {
            float run = east * ( reach - r0 );
            float sag = 0.17 * bend / ( 1.0 + x * x / 90000.0 ) * run * run;
            float thin = 3.2 + 0.25 * sag;
            float reached = 3.2 + sag;
            if ( nearest < 3.7 * reached ) {
              vec2 core = layerStep( d0 / thin, d / thin );
              float from = mix( r0, reach, core.y );
              float first = 0.0;
              vec3 line = vec3( 0.0 );
              q = from;
              for ( int n = 0; n < 3 + int( skyZero() ); n ++ ) {
                line = veilFoot( waves, fold, east * q );
                cross_ = south - ( rise + q * curve ) * LEAN - line.y * east;
                if ( n == 0 ) first = cross_;
                float miss = south * q - ( rise + 0.5 * q * curve ) * q * LEAN - line.x;
                q -= miss * cross_ / ( cross_ * cross_ + abs( miss * ( line.z * east * east + curve * LEAN ) ) + 0.0010 );
                q = clamp( q, 1.5 * r0 - 0.5 * reach, 1.5 * reach - 0.5 * r0 );
              }
              slope = line.y;
              steep = first * first / ( first * first + 0.010 );
              q = mix( from, q, steep );
              cross_ = mix( first, cross_, steep );
              float mid = clamp( q, r0, reach );
              float there = south * mid - ( rise + 0.5 * mid * curve ) * mid * LEAN - veilTrack( waves, fold, east * mid );
              float dense = mix( layerMean( there / thin, d / thin ), layerMean( d0 / thin, there / thin ), ( mid - r0 ) / ( reach - r0 ) );
              float edge = dense * ( step_.x - km0 ) * path / ( 2.0 * thin );
              light = veilLast( nearest / VEIL_PATH[ v ].w ) * veilLast( nearest / reached ) * edge / ( 1.0 + 0.22 * edge );
              softer = ( 1.3 - steep ) * ( step_.x - km0 ) * min( 1.0, 2.0 * thin / ( abs( d - d0 ) + 0.001 ) );
            }
          }
          r0 = reach;
          d0 = d;
          km0 = step_.x;
        }
        if ( held > 0.00001 && ( s > found.y || ( light > 0.00001 && abs( q * held - spot.x ) > 0.003 * spot.x ) ) ) {
          vec4 one = spot / held;
          float light = held;
          float rim_ = rim / held;
          float q = one.x;
          float cross_ = one.y;
          float slope = one.z;
          float steep = one.w;
          held = 0.0;
          rim = 0.0;
          spot = vec4( 0.0 );
          float trust = cross_ * cross_ / ( cross_ * cross_ + 0.030 );
          float along = east * q;
          float high = ( rise + 0.5 * q * curve ) * q;
          float lean = east * cross_ / ( cross_ * cross_ + 0.010 );
          float pack = 0.01745 * q * sqrt( ( 1.0 + lean * slope ) * ( 1.0 + lean * slope ) + lean * lean * ( 1.0 + LEAN * LEAN ) );
          pack += 60.0 * ( 1.0 - trust ) * ( 1.0 - trust ) * ( 1.0 - trust );
          vec4 slow_ = stripAt( float( 2 * v ), along );
          vec4 fine_ = stripAt( float( 2 * v + 1 ), along );
          // 'veilParts'
          float even = 1.0 - smoothstep( 0.12, 0.75, pack / 170.0 );
          float part = smoothstep( -0.75, 0.75, even * slow_.x );
          float blush = 1.0 - smoothstep( 0.24, 0.76, 0.5 + 0.5 * even * slow_.y );
          float dip = slow_.z * ( 1.0 - smoothstep( 0.10, 0.55, pack / 95.0 ) );
          // 'veilPillar'
          float pillar = smoothstep( 0.20, 0.80, 0.48 * mix( slow_.w, 0.5, smoothstep( 0.40, 1.10, pack / body.z ) ) + 0.52 * mix( fine_.x, 0.5, smoothstep( 0.45, 1.20, pack / body.z ) ) );
          // 'veilSilk'
          float px = 1.2 * pack * skyPixel;
          float x = along + 9.0 * sin( along / 31.0 + now.y ) + 2.0 * sin( along / 8.9 - 5.0 * body.w );
          float cloth = threadAt( clamp( x / 2.90 + now.z, -2040.0, 2040.0 ) + 2048.0, float( v ) );
          float hair = threadAt( clamp( x / 1.23 + now.w, -2040.0, 2040.0 ) + 2048.0, float( ${VEILS.length} + v ) );
          float fine = threadSeen( 2.90, px );
          float cord = threadSeen( 6.30, px );
          float ray = 0.64 * mix( 0.5, cloth, fine ) + 0.36 * mix( 0.5, hair, threadSeen( 1.23, px ) );
          ray += 0.62 * ( 1.0 - fine ) * ( cord * ( fine_.z - 0.5 ) + threadSeen( 15.1, px ) * ( 1.0 - cord ) * ( fine_.w - 0.5 ) );
          float silk = mix( 0.70 + 0.60 * ray, 0.10 + 3.40 * ray * ray, 0.30 + 0.70 * fine_.y );
          silk = mix( 1.0, silk, steep * steep * trust * trust );
          float lit = part * ( 0.25 + 0.75 * pillar );
          float hem = body.x + 11.0 * dip - 5.0 * ( part - 0.5 ) + 5.0 * ( 1.0 - pillar ) - 2.2 * ( silk - 1.0 );
          float soft_ = 1.95 + 5.0 * ( 1.0 - lit ) * ( 1.0 - lit ) + rim_ + 0.02 * q * skyPixel + 14.0 * ( 1.0 - trust ) * ( 1.0 - trust );
          float over = high - hem;
          float h = max( over, 0.0 );
          float fall = -h / ( 0.35 + 0.80 * pillar + 0.35 * silk );
          light *= 0.88 * gain * smoothstep( -soft_, soft_, over ) * ( 1.0 - smoothstep( 240.0, 385.0, high ) ) * ( 0.05 + 1.05 * part * part ) * ( 0.12 + 1.15 * pillar * pillar + 0.15 * pillar ) * silk;
          vec4 fade = exp( vec4( -h / 7.0, fall / vec3( 21.0, 48.0, 160.0 ) ) );
          sum += light * tone.xxyz * vec4(
            lit * ( 0.55 + 1.65 * blush ) * fade.x + fade.y * ( 0.22 + 0.95 * blush ),
            smoothstep( 3.0, 38.0, h ) * fade.z * ( 0.04 + 1.20 * blush ),
            smoothstep( 38.0, 135.0, h ) * fade.w * 1.17,
            storm * smoothstep( 8.0, 42.0, h ) * exp( fall / 95.0 ) * ( 1.66 - 1.59 * blush ) );
          vein += light * ( 0.70 + 0.30 * silk ) * smoothstep( -4.0, 12.0, over ) * fade.z;
        }
        held += light;
        rim += light * softer;
        spot += light * vec4( q, cross_, slope, steep );
      }
    }
    float glow = dot( soft, vec4( 1.0, 1.0, 0.6, 0.8 ) );
    if ( glow > 0.06 || vein > 0.001 ) {
      vec2 rays = beamAt( v, turn, height, turnPixel );
      skyCore += vein * sqrt( vein ) * smoothstep( 0.44, 0.92, rays.y );
      soft *= mix( 1.0, rays.x, smoothstep( 0.06, 0.22, glow ) );
    }
    sum += soft;
  }
  return sum;
}
/* 'crownRay' from the texture of threads. */
vec2 crownRay( float east, float south ) {
  float t = TAU * uTime / CYCLE;
  float r = sqrt( east * east + south * south );
  float turn = fract( atan( south, east ) / TAU + 0.5 + 0.012 * sin( t ) );
  float px = 0.01745 * skyPixel * sqrt( 1.0 + r * r ) / ( r + 0.02 ) / TAU;
  vec4 x = turn * ${vec4Of(CROWNS.map((c) => c[0]))};
  vec2 cell = floor( x.yz );
  vec2 f = x.yz - cell;
  x.yz = cell + f * f * ( 3.0 - 2.0 * f );
  x = ( x * ${vec4Of(CROWNS.map((c) => c[2]))} + ${vec4Of(CROWNS.map((c) => c[3] + 0.5))} ) / ${THREADS_WIDE}.0;
  vec4 y = ( ( vec4( 1.1, 1.3, 1.6, 0.9 ) * log( r + 0.05 ) + uSway[ 1 ] - ${CROWN_ROWS.from.toFixed(1)} ) * ${RAY_FINE}.0 + ${(RAYS_FROM + VEILS.length * beamHigh + 0.5).toFixed(1)} ) / ${THREADS_HIGH}.0;
  vec3 streak = vec3( textureLod( tThreads, vec2( x.x, y.x ), 0.0 ).x, textureLod( tThreads, vec2( x.y, y.y ), 0.0 ).x, textureLod( tThreads, vec2( x.z, y.z ), 0.0 ).x );
  vec2 seen = 1.0 - smoothstep( 0.24, 0.62, px * vec2( 71.0, 197.0 ) );
  float ray = dot( mix( vec3( 0.5 ), streak, vec3( 1.0, seen.x, seen.y * smoothstep( 0.10, 0.45, r ) ) ), vec3( 0.42, 0.36, 0.22 ) );
  return vec2( ray, textureLod( tThreads, vec2( x.w, y.w ), 0.0 ).x );
}
`;

/** What a reflection adds to the sky of SKY_COMMON: the sheets, small stars, and 'skyToward', which puts all together. */
const SKY_SEEN = /* glsl */ `
${table('vec4', 'SKY_FOLD', (p) => [p.wave[0], p.size[0] * p.fold, p.wave[1], p.size[1] * p.fold])}
${table('vec4', 'SKY_BODY', (p) => [p.hem, p.tall, p.grain, p.fringe])}
/* Fields of light in one sheet, seen along dir. The two largest folds only: finer ones are lost in ripples. */
vec3 skyCurtain( vec3 dir, int i, float blur ) {
  float t = TAU * uTime / CYCLE;
  vec2 slope = dir.xz / max( dir.y, 0.06 );
  vec4 shape = uShape[ i ];
  float tilt = shape.y;
  // How fast the ray leaves the plane of the sheet. Zero is a sheet seen exactly along its length.
  float leave = slope.y - LEAN - tilt * slope.x;
  // Low in the east and west one ray meets many folds, which this short search cannot part. The plasma stands there alone.
  float seen = melt( 0.25, 1.10, abs( leave ) ) * ( 1.0 - melt( 1.2, 3.4, abs( slope.x ) ) );
  if ( seen <= 0.0 ) return vec3( 0.0 );
  float base = shape.x - tilt * uLook[ i ].x;
  vec4 fold = SKY_FOLD[ i ];
  float own = 1.7 * float( i );
  float km = clamp( base / leave, 0.0, 400.0 );
  float x = slope.x * km;
  for ( int n = 0; n < 2 + int( skyZero() ); n ++ ) {
    float bend = fold.y * sin( TAU * x / fold.x + t + own ) + fold.w * sin( TAU * x / fold.z - 2.0 * t + 2.3 * own );
    km = clamp( ( base + uLook[ i ].y * bend - shape.z * x * x / 360000.0 ) / leave, 0.0, 400.0 );
    x = slope.x * km;
  }
  if ( km < 78.0 || km > 330.0 ) return vec3( 0.0 );
  vec4 body = SKY_BODY[ i ];
  float hem = body.x + 6.0 * sin( x / 23.0 + own - t ) + 4.0 * sin( x / 9.7 + 2.0 * own );
  float high = km - hem;
  // How many km of sheet stand in one degree of view. Rays and knots packed too close melt together.
  float pack = 0.01745 * km * ( 1.0 + slope.x * slope.x + slope.y * slope.y ) / abs( leave );
  float knot = mix( sheetKnot( i, x ), 0.5, smoothstep( 0.08, 0.50, pack / ( 1.7 * KNOT[ i ].x ) ) );
  float light = 0.10 + 1.9 * knot * knot + 0.8 * sheetSurge( i, x );
  // Rays slide around one closed circle in each cycle.
  float slide = 3.0 * sin( t + own );
  float ray = skyGrain( x / ( 19.0 * body.z ) + slide, 0.5, 40 + i ) * 0.65 + skyGrain( x / ( 9.0 * body.z ) - slide, 0.5, 60 + i ) * 0.35;
  // The same fine silk as on the sheets, as far as this mirror can hold it.
  float px = pack * skyPixel;
  float silk = 0.6 * mix( 0.5, skyThread( x / ( 2.7 * body.z ) + 3.0 * slide, 80 + i ), threadSeen( 2.7 * body.z, px ) ) + 0.4 * mix( 0.5, skyThread( x / ( 1.13 * body.z ) - 5.0 * slide, 90 + i ), threadSeen( 1.13 * body.z, px ) );
  ray = mix( smoothstep( 0.12, 0.88, ray ) * ( 0.45 + 1.1 * silk ), 0.42, max( smoothstep( 0.05, 0.30, blur ), smoothstep( 0.12, 0.45, pack / ( 12.0 * body.z ) ) ) );
  float tall = body.y * ( 22.0 + 46.0 * ray );
  float soft = 2.2 + 3.0 * ( 1.0 - knot ) + 40.0 * blur;
  float green = smoothstep( -soft, soft, high ) * exp( -max( high, 0.0 ) / tall ) * ( 0.12 + 1.15 * ray ) + smoothstep( -soft, soft, high ) * exp( -max( high, 0.0 ) / ( 5.0 + soft ) ) * knot * ray;
  float top = 1.0 - melt( 200.0, 315.0, km );
  green *= top;
  float tip = smoothstep( 45.0, 120.0, high ) * top * ( 0.2 + 0.8 * ray );
  float fringe = exp( -( high + 6.0 ) * ( high + 6.0 ) / ( 90.0 + 200.0 * blur ) ) * body.w * uMagenta * ray;
  vec3 color = mix( GREEN, TEAL, 0.9 * smoothstep( 14.0, 75.0, high ) ) * green * 1.1;
  color += mix( VIOLET, RUBY, smoothstep( 200.0, 290.0, km ) ) * tip * ( 0.12 + 0.20 * uCrimson );
  color += mix( ORCHID, MAGENTA, 0.6 ) * fringe * 0.25;
  return color * uLook[ i ].z * light * sheetSpan( i, x ) * seen * 0.60;
}
/* Small sharp stars in a round map of the sky. Fixed in size, so a ripple can stretch them but not switch them. */
float skyStars( vec3 dir ) {
  vec2 p = dir.xz / ( 1.0 + max( dir.y, 0.0 ) ) * 58.0;
  ivec2 cell = ivec2( floor( p ) );
  float lot = skyHash( cell + 911 );
  vec2 at = 0.2 + 0.6 * vec2( skyHash( cell + 313 ), skyHash( cell + 577 ) );
  vec2 d = p - vec2( cell ) - at;
  lot = smoothstep( 0.70, 1.0, lot );
  return lot * lot * exp( -dot( d, d ) * 420.0 );
}
vec3 skyToward( vec3 dir, float blur ) {
  float up = max( dir.y, 0.0 );
  vec3 sky = clearSky( up );
  float fine = 1.0 - smoothstep( 0.10, 0.34, blur );
  float air = smoothstep( 0.0, 0.075, dir.y );
  // The whole sky of plasma and its crown, the same as the dome shows. Rough things see it without the fine rays.
  skyPixel = 0.06 + 6.0 * blur;
  vec3 aurora = air * plasmaColor( crownOver( dir, plasma( dir.x, up, dir.z, 12 ) ) ) + smoothstep( 0.0, 0.035, dir.y ) * plasmaAir( dir );
  // Rough things gather light from the whole sky, which is paler than one curtain.
  float rough = smoothstep( 0.1, 0.8, blur );
  vec3 light = mix( mix( GREEN, TEAL, 0.45 ), vec3( 0.34, 0.66, 0.56 ), 0.55 * rough );
  aurora += air * light * 0.045 * mix( 2.2, 0.67, fine ) * sheetHalo( dir, blur );
  vec3 curtains = vec3( 0.0 );
  if ( fine > 0.0 ) for ( int i = 0; i < SHEETS + int( skyZero() ); i ++ ) {
    if ( uLook[ i ].z > 0.001 ) curtains += skyCurtain( dir, i, blur );
  }
  if ( fine > 0.0 ) {
    aurora += fine * air * curtains;
    float clear = fine * skyClear( up ) / ( 1.0 + 6.0 * aurora.g );
    sky += clear * ( GALAXY_LIGHT * skyGalaxy( dir, 3.0 + skyZero() ) + vec3( 0.80, 0.90, 1.00 ) * 0.55 * skyStars( dir ) );
  }
  return sky + aurora;
}
`;
/*
 * Sky for reflections, with no texture and no derivative, so that it works inside branches. Rough things see
 * soft bands. Smooth things (meltwater, wet sand, ice) see the curtains themselves: rays, colours and stars.
 */
export const SKY_REFLECTION_GLSL = `\n${SKY_COMMON}${SKY_SEEN}`;

/**
 * 'skyToward' from the picture, for a look that is not under the horizon. The stars are finer than its texels, so each look
 * draws them itself, and the picture has how clear the sky in front of them is. Goes after SKY_REFLECTION_GLSL.
 */
export const SKY_SHOWN_GLSL = /* glsl */ `
uniform sampler2D tSkyShown;
uniform float uSkyShown;
vec4 skyShownAt( vec2 p, vec3 tile ) { return textureLod( tSkyShown, ( tile.xy + tile.z * 0.5 + p * ( tile.z * 0.5 - 1.5 ) ) / vec2( ${SHOWN_WIDE}.0, ${SHOWN_HIGH}.0 ), 0.0 ); }
vec3 skyShown( vec3 dir, float blur ) {
  vec2 p = dir.xz / ( 1.0 + max( dir.y, 0.0 ) );
  bool rough = blur > ${SHOWN[1].blur};
  vec4 soft = skyShownAt( p, ${vec3Of(SHOWN[1])} );
  vec4 other = skyShownAt( p, rough ? ${vec3Of(SHOWN[2])} : ${vec3Of(SHOWN[0])} );
  vec4 sky = mix( soft, other, clamp( rough ? ( blur - ${SHOWN[1].blur} ) / ${(SHOWN[2].blur - SHOWN[1].blur).toFixed(2)} : ( ${SHOWN[1].blur} - blur ) / ${(SHOWN[1].blur - SHOWN[0].blur).toFixed(2)}, 0.0, 1.0 ) );
  return sky.rgb + sky.a * vec3( 0.80, 0.90, 1.00 ) * 0.55 * skyStars( dir );
}
`;

// The sky is infinitely far, so only the camera's rotation counts. This also suits the mirror view.
const FAR_VERTEX = /* glsl */ `
vec4 projectFar( vec3 p ) {
  vec4 clip = projectionMatrix * vec4( mat3( viewMatrix ) * p, 1.0 );
  return vec4( clip.xy, clip.w * 0.999999, clip.w );
}
`;

/* Without 'map' each pixel sums all light itself, for a device that cannot draw to such a map. */
const domeFragment = (map: boolean) => /* glsl */ `
precision highp float;
precision highp int;
in vec3 vDir;
out vec4 outColor;
${map ? withTables(SKY_BASE) + THREADS_GLSL + STRIPS_GLSL + MAPPED_PLASMA + SKY_REST : SKY_COMMON}

void main() {
  vec3 dir = normalize( vDir );
  float up = dir.y;
  vec3 color = clearSky( up );
  // Thin airglow low over the peaks.
  color += vec3( 0.0012, 0.0030, 0.0034 ) * exp( -pow( ( up - 0.13 ) / 0.11, 2.0 ) );
  vec3 galaxy = up > 0.02 ? GALAXY_LIGHT * skyClear( up ) * skyGalaxy( dir, 6.0 + skyZero() ) : vec3( 0.0 );

  if ( up > 0.0 ) {
    skyPixel = 57.3 * length( fwidth( vDir ) ) / length( vDir );
    // Air takes light only close to the horizon, so the curtains reach the ridges.
    float haze = smoothstep( 0.0, 0.075, up );
    vec4 wide = ${map ? `veilMap( ${VEILS.length}, dir.x, up, dir.z )` : 'vec4( plasmaAir( dir ), sheetHalo( dir, 0.0 ) )'};
    color += smoothstep( 0.0, 0.035, up ) * wide.rgb;
    color += haze * plasmaColor( crownOver( dir, plasma( dir.x, up, dir.z, max( STEPS, 14 ) ) ) );
    color += haze * mix( GREEN, TEAL, 0.45 ) * 0.030 * wide.a;
  }
  // Bright aurora hides the faint band behind it.
  color += galaxy / ( 1.0 + 4.0 * color.g );
  outColor = vec4( min( color, vec3( 24.0 ) ), 1.0 );
}
`;

/** The sheets of the timeline: their bodies, rays and fringes, and the slow patterns that run along them. */
const SHEET_GLSL = /* glsl */ `
${table('vec4', 'BODY', (p) => [p.hem, p.soft, p.tall, p.grain])}
${table('vec4', 'RAYS', (p) => p.rays)}
${table('float', 'FRINGE', (p) => [p.fringe])}

/* Smooth 1D noise, 0 to 1. The pattern moves a whole number of cells in one cycle, so it closes. */
float strand( float s, float cell, float cells, int seed ) {
  float x = s / cell + cells * uTime / CYCLE;
  float i = floor( x );
  float f = x - i;
  float period = abs( cells );
  int a = int( mod( i, period ) );
  int b = int( mod( i + 1.0, period ) );
  float ha = hash12( ivec2( a, seed ) );
  float hb = hash12( ivec2( b, seed ) );
  return mix( ha, hb, f * f * ( 3.0 - 2.0 * f ) );
}

/* Slow noise along the sheet, 0 to 1. Time goes around one circle, so the pattern alters and comes back. */
float slow( float s, float cell, float radius, int seed ) {
  float t = TAU * uTime / CYCLE;
  vec2 at = vec2( 512.0 + s / cell + radius * cos( t ), 512.0 + radius * sin( t ) );
  return clamp( 0.5 + 0.7 * tileNoise( at, ivec2( 1024 ), seed ), 0.0, 1.0 );
}

int seedOf( int i ) { return 100 + i * 17; }

/*
 * How far the lower edge wanders from its plan height, in km. Three sizes of slow noise with no common
 * length: the edge climbs and dips along the sheet, so it never draws a level line.
 */
float hemDrift( float s, int i ) {
  int seed = seedOf( i );
  float grain = sqrt( BODY[ i ].w );
  return 30.0 * ( slow( s, 137.0 * grain, 0.4, seed + 7 ) - 0.42 ) + 14.0 * ( slow( s, 61.3 * grain, 0.7, seed + 8 ) - 0.5 )
    + 5.0 * ( slow( s, 26.9 * grain, 1.0, seed + 9 ) - 0.5 );
}
`;

/** All that changes only along a sheet, worked out where it is needed. */
const SHEET_SUMS = /* glsl */ `
/*
 * Four values for each part. 0: pillars, shafts, groups of silk, long knots. 1: slow beads, quick beads, racing ripple, tall
 * fingers. 2: wide change of the height, drift of the lower edge, its teeth, softness of the rim. 3: how cool the green is.
 */
vec4 sheetStrip( int part, float s, int i ) {
  int seed = seedOf( i );
  float grain = BODY[ i ].w;
  vec4 run = RAYS[ i ];
  float x = uLook[ i ].x + s;
  if ( part == 0 ) return vec4( strand( s, 25.0 * sqrt( grain ), run.x, seed ), strand( s, 10.6 * sqrt( grain ), -run.x, seed + 4 ), strand( s, 19.0 * sqrt( grain ), run.x, seed + 3 ), sheetKnot( i, x ) );
  if ( part == 1 ) return vec4( slow( s, 31.0 * grain, 1.1, seed + 5 ), strand( s, 17.3 * grain, run.x, seed + 6 ), sheetSurge( i, x ), strand( s, 17.0 * grain, run.y, seed + 10 ) * strand( s, 37.0 * grain, -run.x, seed + 11 ) );
  if ( part == 2 ) return vec4( slow( s, 38.0 * grain, 1.6, seed + 12 ), hemDrift( s, i ), strand( s, 18.3 * grain, run.y, seed + 13 ), slow( s, 29.0 * grain, 0.7, seed + 14 ) );
  return vec4( slow( s, 47.0, 0.8, seed + 15 ), 0.0, 0.0, 0.0 );
}
/* The two layers of fine silk: 'own' is 0 for the cloth and 1 for the hair. */
float sheetSilk( float s, float cell, float cells, int i, int own ) { return strand( s, cell, cells, seedOf( i ) + 1 + own ); }
`;

/** The same values from the pictures. */
const SHEET_MAPPED = /* glsl */ `
uniform sampler2D tStrips;
${THREADS_GLSL}
vec4 sheetStrip( int part, float s, int i ) {
  return textureLod( tStrips, vec2( 0.5 + s / ${(2 * SHEET_REACH).toFixed(1)}, ( float( ${2 * VEILS.length} + 4 * i + part ) + 0.5 ) / ${STRIPS_HIGH}.0 ), 0.0 );
}
float sheetSilk( float s, float cell, float cells, int i, int own ) {
  float x = s / cell + cells * uTime / CYCLE;
  float period = abs( cells );
  return threadAt( x - period * floor( x / period ), float( ${2 * VEILS.length} + ${CURTAINS} * own + i ) );
}
`;

/* The slow patterns of the veils and the sheets, one row each. */
const STRIPS_FRAGMENT = /* glsl */ `
precision highp float;
precision highp int;
out vec4 outColor;
${NOISE_GLSL}
${withTables(SKY_COMMON + SHEET_GLSL)}
${SHEET_SUMS}
/* What 'veilParts', 'veilPillar' and 'veilSilk' have at one place of a veil, before the view softens it. */
vec4 veilStrip( int part, float along, int v ) {
  float t = TAU * uTime / CYCLE;
  float own = VEIL_BODY[ v ].w;
  float cell = VEIL_BODY[ v ].z;
  if ( part == 0 ) {
    float a = along / 41.0 + 1.3 * sin( along / 97.0 + t + own );
    return vec4(
      0.6 * sin( 0.62 * a + 3.1 * own + t ) + 0.4 * sin( a - 2.0 * t + own ),
      0.6 * sin( 0.381966 * a + 5.3 * own - t ) + 0.4 * sin( 0.763932 * a + 1.9 * own + t ),
      0.65 * sin( 1.0 * a + 2.3 * own - t ) + 0.35 * sin( 1.618034 * a + own + 2.0 * t ),
      skyGrain( along / cell + 2.0 * sin( t + own ), 9.0 + 1.6 * cos( t + own ), 141 + v ) );
  }
  float x = along + 9.0 * sin( along / 31.0 + 3.0 * own + t ) + 2.0 * sin( along / 8.9 - 5.0 * own );
  return vec4(
    skyGrain( along / ( 0.37 * cell ) - 3.0 * sin( t + 2.0 * own ), 9.0 + 2.1 * sin( t + own ), 151 + v ),
    smoothstep( 0.22, 0.72, skyThread( x / 21.0 + 2.0 * sin( t + 3.0 * own ), 171 + v ) ),
    skyThread( x / 6.30 - 3.0 * sin( t + 2.0 * own ), 201 + v ),
    skyThread( x / 15.1 + sin( t + 4.0 * own ), 211 + v ) );
}
void main() {
  ivec2 at = ivec2( gl_FragCoord.xy );
  float side = gl_FragCoord.x / ${STRIPS_WIDE / 2}.0 - 1.0;
  int row = at.y - ${2 * VEILS.length};
  if ( row < 0 ) outColor = veilStrip( at.y % 2, ${STRIP_NEAR.toFixed(1)} * side / ( 1.0 - abs( side ) ), at.y / 2 );
  else {
    // A sheet has light in its lit part alone. Its folds move that by less than 200 km.
    int i = row / 4;
    float s = ${SHEET_REACH.toFixed(1)} * side;
    outColor = vec4( 0.0 );
    if ( uLook[ i ].z > 0.001 && abs( s ) < uShape[ i ].w + 200.0 ) outColor = sheetStrip( row % 4, s, i );
  }
}
`;

/** One look for each texel of a picture of the sky: `lookOf` gives it, and false in the corners, which nothing reads. */
const mapStart = (tile: number) => /* glsl */ `
precision highp float;
precision highp int;
layout( location = 0 ) out vec4 outColor;
${withTables(SKY_COMMON)}
${STRIPS_GLSL}
bool lookOf( out int v, out vec3 dir ) {
  ivec2 at = ivec2( gl_FragCoord.xy ) / ${tile};
  vec2 p = ( gl_FragCoord.xy / ${tile}.0 - vec2( at ) - 0.5 ) / ${MAP_REACH.toFixed(8)};
  float far = dot( p, p );
  v = at.y * ${MAP_ACROSS} + at.x;
  dir = vec3( 2.0 * p.x, max( 1.0 - far, 0.0 ), 2.0 * p.y ) / ( 1.0 + far );
  // A little of the sky under the horizon fills the rim, for the filter.
  return far < 1.1;
}
`;
/** The soft bodies of the veils, one to a tile, and in the last tile the air under them and the halo of the sheets. */
const SOFT_FRAGMENT = /* glsl */ `
${mapStart(MAP_TILE)}
/* 'veilBody' with its patterns from the strips. */
vec4 veilBodyNow( int v, vec4 was, vec4 now, float nearest, float sag, float climb, float light ) {
  float run = now.y - was.y;
  float wide = VEIL_PATH[ v ].w + sag;
  vec2 body = layerStep( was.x / wide, now.x / wide );
  float along = was.y + run * body.y;
  float high = mix( was.w, now.w, body.y );
  float off = abs( mix( was.z, now.z, body.y ) ) + 40.0;
  float flat_ = off * off + high * high;
  float pack = 0.01745 * ( along * along + flat_ ) / sqrt( flat_ );
  pack += 1.2 * abs( run ) * min( 1.0, 2.0 * wide / ( abs( now.x - was.x ) + 0.001 ) );
  vec4 slow_ = stripAt( float( 2 * v ), along );
  float even = 1.0 - smoothstep( 0.12, 0.75, pack / 170.0 );
  float part = smoothstep( -0.75, 0.75, even * slow_.x );
  float blush = 1.0 - smoothstep( 0.24, 0.76, 0.5 + 0.5 * even * slow_.y );
  float dip = slow_.z * ( 1.0 - smoothstep( 0.10, 0.55, pack / 95.0 ) );
  float pillar = smoothstep( 0.15, 0.85, mix( slow_.w, 0.5, smoothstep( 0.40, 1.10, pack / VEIL_BODY[ v ].z ) ) );
  float over = high - VEIL_BODY[ v ].x - 11.0 * dip + 5.0 * ( part - 0.5 );
  float h = max( over, 0.0 );
  float slack = 0.6 * ( now.w - was.w );
  light *= 0.38 * veilLast( nearest / VEIL_PATH[ v ].w ) * body.x * climb / 46.0 * smoothstep( -9.0 - slack, 26.0 + slack, over ) * ( 1.0 - smoothstep( 250.0, 388.0, high ) ) * ( 0.30 + 0.84 * part * part ) * ( 0.28 + 0.97 * pillar );
  float fall = -h / ( 0.55 + 0.9 * pillar );
  return vec4(
    light * VEIL_TONE[ v ].x * exp( fall / 21.0 ) * ( 0.44 + 1.14 * blush ),
    light * VEIL_TONE[ v ].x * smoothstep( 4.0, 46.0, h ) * exp( fall / 44.0 ) * ( 0.07 + 1.26 * blush ),
    light * VEIL_TONE[ v ].y * smoothstep( 52.0, 175.0, h ) * exp( fall / 200.0 ) * 1.08,
    light * veilStorm() * VEIL_TONE[ v ].z * smoothstep( 14.0, 66.0, h ) * exp( fall / 120.0 ) * ( 1.40 - 1.34 * blush ) );
}
/* The body of one veil along one look, as 'plasma' sums it. Its light is smooth, so it takes no grain. */
vec4 veilSoft( int v, vec3 dir ) {
  vec4 sum = vec4( 0.0 );
  float gain = smoothstep( 0.06, 0.74, uEnergy ) * uVeil[ 2 * v + 1 ].x;
  if ( gain <= 0.0 ) return sum;
  float path = 1.0 / sqrt( dir.y * dir.y + 0.045 );
  vec4 look = vec4( dir, ( 1.0 - dir.y * dir.y ) / EARTH );
  vec4 fold = VEIL_FOLD[ v ];
  vec4 waves = uVeil[ 2 * v ];
  float bend = veilBend( fold );
  float width = VEIL_PATH[ v ].w;
  float loose = 3.7 * width;
  vec2 ends = vec2( veilStep( 0.0, 0.0, 1.0, look ).y, veilStep( 1.0, 0.0, 1.0, look ).y );
  vec2 found = veilSteps( waves, fold, look, ends, loose, 0.0, float( STEPS ) );
  vec4 was = vec4( 0.0 );
  for ( float s = found.x; s <= found.y; s += 1.0 ) {
    vec2 place = veilStep( s, 0.0, float( STEPS ), look );
    float x = look.x * place.y;
    float y = look.z * place.y;
    vec4 now = vec4( y - place.x * LEAN - veilTrack( waves, fold, x ), x, y, place.x );
    float nearest = now.x * was.x < 0.0 ? 0.0 : min( abs( now.x ), abs( was.x ) );
    if ( s > found.x && nearest < loose ) {
      float run = now.y - was.y;
      sum += veilBodyNow( v, was, now, nearest, 0.17 * bend / ( 1.0 + x * x / 90000.0 ) * run * run, ( now.w - was.w ) * path, gain );
    }
    was = now;
  }
  return sum;
}
void main() {
  int v;
  vec3 dir;
  outColor = vec4( 0.0 );
  if ( ! lookOf( v, dir ) ) return;
  if ( v < ${VEILS.length} ) outColor = veilSoft( v, dir );
  else outColor = vec4( plasmaAir( dir ), sheetHalo( dir, 0.0 ) );
}
`;
/** Where each look meets the ribbon of each veil. */
const PLACES_FRAGMENT = /* glsl */ `
${mapStart(PLACE_TILE)}
/* Height of one step at a height. */
float veilStepHigh( float km, float steps ) { return 304.0 / steps * sqrt( 0.1225 + 2.6 / 304.0 * max( km - 86.0, 0.0 ) ); }
/*
 * The ribbon in one step, as 'plasma' finds it: light, km of ground to it, how much softer the step makes its rim, and how
 * squarely the look goes through. 'was' and 'now' are the ends of the step: km north or south of the veil, km of ground, height.
 */
vec4 veilMeet( vec4 waves, vec4 fold, vec4 look, float width, float bend, float path, vec3 was, vec3 now ) {
  float x = look.x * now.y;
  float run = x - look.x * was.y;
  float sag = 0.17 * bend / ( 1.0 + x * x / 90000.0 ) * run * run;
  float thin = 3.2 + 0.25 * sag;
  float reached = 3.2 + sag;
  float nearest = now.x * was.x < 0.0 ? 0.0 : min( abs( now.x ), abs( was.x ) );
  if ( nearest >= 3.7 * reached ) return vec4( 0.0 );
  vec2 core = layerStep( was.x / thin, now.x / thin );
  float from = mix( was.y, now.y, core.y );
  float q = from;
  float first = 0.0;
  for ( int n = 0; n < 3 + int( skyZero() ); n ++ ) {
    vec3 line = veilFoot( waves, fold, look.x * q );
    float cross_ = look.z - ( look.y + q * look.w ) * LEAN - line.y * look.x;
    if ( n == 0 ) first = cross_;
    float miss = look.z * q - ( look.y + 0.5 * q * look.w ) * q * LEAN - line.x;
    q -= miss * cross_ / ( cross_ * cross_ + abs( miss * ( line.z * look.x * look.x + look.w * LEAN ) ) + 0.0010 );
    q = clamp( q, 1.5 * was.y - 0.5 * now.y, 1.5 * now.y - 0.5 * was.y );
  }
  float steep = first * first / ( first * first + 0.010 );
  q = mix( from, q, steep );
  float mid = clamp( q, was.y, now.y );
  float there = look.z * mid - ( look.y + 0.5 * mid * look.w ) * mid * LEAN - veilTrack( waves, fold, look.x * mid );
  float dense = mix( layerMean( there / thin, now.x / thin ), layerMean( was.x / thin, there / thin ), ( mid - was.y ) / ( now.y - was.y ) );
  float edge = dense * ( now.z - was.z ) * path / ( 2.0 * thin );
  edge *= veilLast( nearest / width ) * veilLast( nearest / reached ) / ( 1.0 + 0.22 * edge );
  return vec4( edge, q, ( 1.3 - steep ) * ( now.z - was.z ) * min( 1.0, 2.0 * thin / ( abs( now.x - was.x ) + 0.001 ) ), steep );
}
/* Km of ground to the ribbon, how the way to it bends and twists (see 'veilCross'), and the kind: 0 is no ribbon, 1 is one clear place, 100 is more. */
vec4 veilPlace( int v, vec3 dir ) {
  vec4 sum = vec4( 0.0 );
  float gain = smoothstep( 0.06, 0.74, uEnergy ) * uVeil[ 2 * v + 1 ].x;
  if ( gain <= 0.0 ) return sum;
  float path = 1.0 / sqrt( dir.y * dir.y + 0.045 );
  vec4 look = vec4( dir, ( 1.0 - dir.y * dir.y ) / EARTH );
  vec4 fold = VEIL_FOLD[ v ];
  vec4 waves = uVeil[ 2 * v ];
  float bend = veilBend( fold );
  float width = VEIL_PATH[ v ].w;
  float longest = 0.125 * dir.x * ( veilStep( 1.0, 0.0, 1.0, look ).y - veilStep( 0.0, 0.0, 1.0, look ).y );
  float loose = min( 3.7 * width, 3.7 * ( 3.2 + 0.17 * bend * longest * longest ) );
  vec2 ends = vec2( veilStep( 0.0, 0.0, 1.0, look ).y, veilStep( 1.0, 0.0, 1.0, look ).y );
  vec2 found = veilSteps( waves, fold, look, ends, loose, 0.0, float( STEPS ) );
  vec3 was = vec3( 0.0 );
  // Light of the ribbon, its middle place, and how far the steps stand apart in where they find it.
  float all = 0.0;
  float q = 0.0;
  float apart = 0.0;
  float square_ = 1.0;
  for ( float s = found.x; s <= found.y; s += 1.0 ) {
    vec2 place = veilStep( s, 0.0, float( STEPS ), look );
    vec3 now = vec3( dir.z * place.y - place.x * LEAN - veilTrack( waves, fold, dir.x * place.y ), place.y, place.x );
    vec4 meet = s > found.x ? veilMeet( waves, fold, look, width, bend, path, was, now ) : vec4( 0.0 );
    if ( meet.x > 0.0 ) {
      all += meet.x;
      float off = meet.y - q;
      q += off * meet.x / all;
      apart += meet.x * off * ( meet.y - q );
      if ( meet.x > 0.0005 ) square_ = min( square_, meet.w );
    }
    was = now;
  }
  if ( all <= 0.0005 ) return sum;
  if ( square_ < 0.6 || apart > 0.000009 * q * q * all ) return vec4( q, 0.0, 0.0, 100.0 );
  // The exact place. Then the way through the ribbon, one step under it and one over it.
  float found_ = q;
  float cross_ = 0.0;
  float last = 0.0;
  for ( int n = 0; n < 3 + int( skyZero() ); n ++ ) {
    vec3 line = veilFoot( waves, fold, dir.x * q );
    cross_ = dir.z - ( dir.y + q * look.w ) * LEAN - line.y * dir.x;
    last = ( dir.z * q - ( dir.y + 0.5 * q * look.w ) * q * LEAN - line.x ) / cross_;
    q -= last;
  }
  // From a flat meeting the way can lead to another fold, or to none.
  if ( abs( q - found_ ) > 0.02 * found_ || abs( last ) > 0.0001 * found_ ) return vec4( found_, 0.0, 0.0, 100.0 );
  float km = ( dir.y + 0.5 * look.w * q ) * q;
  float tall = veilStepHigh( km, float( STEPS ) );
  float under = km - 1.3 * tall;
  float over = km + 1.3 * tall;
  float before = 2.0 * under / ( dir.y + sqrt( dir.y * dir.y + 2.0 * look.w * under ) );
  float after = 2.0 * over / ( dir.y + sqrt( dir.y * dir.y + 2.0 * look.w * over ) );
  float off0 = dir.z * before - under * LEAN - veilTrack( waves, fold, dir.x * before );
  float off1 = dir.z * after - over * LEAN - veilTrack( waves, fold, dir.x * after );
  float straight = cross_ / ( dir.y + look.w * q ) * tall;
  return vec4( q, 0.5 * ( off0 + off1 ) / ( 1.3 * 1.3 ), ( 0.5 * ( off1 - off0 ) / 1.3 - straight ) / ( 1.3 * 1.3 ), 1.0 );
}
void main() {
  int v;
  vec3 dir;
  outColor = lookOf( v, dir ) && v < ${VEILS.length} ? veilPlace( v, dir ) : vec4( 0.0 );
}
`;

/** The sky as ice sees it: 'skyToward' with the veils from the pictures, and without its stars. Alpha is the light that is left of a star. */
const SHOWN_FRAGMENT = /* glsl */ `
precision highp float;
precision highp int;
layout( location = 0 ) out vec4 outColor;
${withTables(SKY_BASE) + THREADS_GLSL + STRIPS_GLSL + MAPPED_PLASMA + SKY_REST}
float starLight = 0.0;
${SKY_SEEN
    .replace('dir.z, 12 )', 'dir.z, STEPS )')
    .replace(/sky \+= clear \* \( (GALAXY_LIGHT [^;]+ \)) \+ vec3[^;]+;/, 'sky += clear * $1;\n    starLight = clear;')}
void main() {
  vec4 tile = gl_FragCoord.x < ${SHOWN[1].x}.0 ? ${shownTile(SHOWN[0])} : gl_FragCoord.y < ${SHOWN[2].y}.0 ? ${shownTile(SHOWN[1])} : ${shownTile(SHOWN[2])};
  vec2 p = ( gl_FragCoord.xy - tile.xy - 0.5 * tile.z ) / ( 0.5 * tile.z - 1.5 );
  float far = dot( p, p );
  outColor = vec4( 0.0 );
  if ( far > 1.1 || gl_FragCoord.y > tile.y + tile.z ) return;
  vec3 color = skyToward( vec3( 2.0 * p.x, max( 1.0 - far, 0.0 ), 2.0 * p.y ) / ( 1.0 + far ), tile.w );
  outColor = vec4( color, starLight );
}
`;

const CURTAIN_VERTEX = /* glsl */ `
precision highp float;
precision highp int;
${SKY_COMMON}
${FAR_VERTEX}
${table('vec4', 'WAVE_LENGTH', (p) => p.wave)}
${table('vec4', 'WAVE_SIZE', (p) => p.size)}
${table('vec4', 'WAVE_TURNS', (p) => p.turns)}
${table('vec4', 'CURL', (p) => p.curl)}
${table('vec4', 'WAVE_PHASE', () => [PHASES() * 6.28, PHASES() * 6.28, PHASES() * 6.28, PHASES() * 6.28])}
out float vAlong;
out float vKm;
out vec3 vPos;
out vec3 vFace;
flat out int vSheet;
out float vFade;
out float vTight;
out float vOpen;
const float LOW = 80.0;
const float HIGH = 330.0;
const float REACH = 1300.0; // km from the middle to each end, where the sheet is under the horizon
const float NEXT = 0.6;

/*
 * Where the sheet meets the ground (east, south), how strongly its folds bend there, per km, and how
 * tightly a curl winds it, 0 to 1.
 */
vec4 foot( float s, int i ) {
  float t = TAU * uTime / CYCLE;
  float x = uLook[ i ].x + s;
  float z = sheetLine( i, x );
  // Far folds are seen along the sheet and would stack into upright edges, so they flatten with distance.
  float ease = 0.80 * uLook[ i ].y / ( 1.0 + x * x / 67600.0 );
  // How squarely the eye sees the sheet, 0 to 1. Small folds on a sheet seen edge-on would cut it into needles.
  float south = z + 110.0 * LEAN;
  float square_ = abs( south - uShape[ i ].y * x ) / sqrt( x * x + south * south + 12100.0 );
  float small = 0.12 + 0.88 * smoothstep( 0.15, 0.70, square_ );
  // Four sizes of fold. Whole turns in each cycle close the loop, and none is fast.
  // The sideways part lets a fold lean over and curl, as real drapery does.
  vec4 curl = vec4( 0.45, 0.30, 0.15, 0.10 );
  float px = 0.0;
  float pz = 0.0;
  float bend = 0.0;
  for ( int j = 0; j < 4; j ++ ) {
    float k = TAU / WAVE_LENGTH[ i ][ j ];
    float where = 0.5 + 0.5 * sin( s * k * 0.31 + 2.7 * WAVE_PHASE[ i ][ j ] + t * ( j < 2 ? 1.0 : -1.0 ) );
    float amp = WAVE_SIZE[ i ][ j ] * ease * ( 0.25 + 0.75 * where ) * ( j < 1 ? 1.0 : small );
    float phase = s * k + t * WAVE_TURNS[ i ][ j ] + WAVE_PHASE[ i ][ j ];
    // Stretches some folds and squeezes others, so that they do not turn away at equal distances.
    phase += 0.32 * sin( 0.381966 * s * k + 4.1 * WAVE_PHASE[ i ][ j ] ) + 0.30 * sin( 0.236068 * s * k + 1.9 * WAVE_PHASE[ i ][ j ] );
    // Steep on one side and slack on the other: no fold is a plain sine.
    float skew = j < 2 ? 0.45 : 0.0;
    phase += skew * sin( phase + 0.8 );
    px += amp * curl[ j ] * sin( phase + 1.2 );
    pz += amp * cos( phase );
    bend += 1.3 * ( 1.0 + 2.0 * skew ) * amp * k * k * amp * k * k;
  }
  // Curls: a stretch of the sheet winds up around a point into a lopsided S, then lets go. All wind the
  // same way, as they do in the sky. The window is flat at both ends, so neighbours join without a kink.
  vec4 c = CURL[ i ];
  float beat = TAU * s / c.x;
  float place = s / c.x + c.y * t / TAU + 0.08 * sin( 0.618034 * beat + 1.3 * float( i ) ) + 0.17 * sin( 0.236068 * beat + 2.9 * float( i ) );
  float cell = floor( place );
  float q = 2.0 * ( place - cell ) - 1.0;
  float own = fract( 0.618034 * mod( cell, abs( c.y ) ) + 0.37 * float( i ) );
  float window = ( 1.0 - q * q ) * ( 1.0 - q * q ) * ( 1.0 - q * q ) * ( 1.0 + 0.55 * q );
  // High over the head a curl is seen from below, so it may wind up although the sheet stands edge-on.
  float open = max( small, 1.0 / ( 1.0 + ( x * x + south * south ) / 40000.0 ) );
  float loose = smoothstep( 0.12, 0.56, ease ) * open;
  // Few stretches wind up fully. The long ribbons between them stay whole.
  float wound = ( 0.16 + 0.84 * smoothstep( 0.42, 0.72, own ) ) * ( 0.60 + 0.40 * sin( c.z * t + TAU * own ) ) * loose;
  float turn = c.w * wound * window;
  float arm = 0.5 * c.x * q;
  px += arm * ( cos( turn ) - 1.0 );
  pz += arm * sin( turn );
  // One size for the whole sheet. The size in this curl alone is 0 at each join, and there turnFade would let
  // a narrow bright strip through: the same strip at every join along the sheet.
  float coil = 7.0 * c.w * loose / c.x;
  return vec4( x + px, z + pz, sqrt( bend + coil * coil ), wound * window );
}
/* Fades over the outer 22 percent of the mesh, on top of the lit part of the sheet. */
float ends( float u ) { return smoothstep( 0.0, 0.22, u ) * ( 1.0 - smoothstep( 0.78, 1.0, u ) ); }
/*
 * Light near the place where a fold turns away from the eye: f * f / ( 2 * bend * far ) is the angle to
 * that place. 'bend' is the size of all folds here, not the local curve, which passes through zero
 * between two folds and would make a flash there.
 */
float turnFade( float facing, float bend, float far ) {
  return smoothstep( 0.0, 0.050, facing * facing / ( 2.0 * bend * far + 1.0 ) );
}
/* How squarely the eye at the origin sees the stretch from a to b, -1 to 1. The sign turns over with a fold. */
float aspect( vec4 a, vec4 b, vec4 spot, float far ) {
  float tx = b.x - a.x;
  float tz = b.y - a.y;
  return FIELD.y * ( tx * spot.y - tz * spot.x ) / ( far * sqrt( tz * tz * FIELD.y * FIELD.y + tx * tx ) + 0.0001 );
}
/*
 * Light left when a fold turns away somewhere near, about 7 degrees of sky to each side: 0 at the turn, 1 far
 * from it. turnFade knows only its own point, so after a tight turn it lets the light of a long sheet come
 * back too fast.
 */
float foldFade( float s, int i, vec4 spot, float far ) {
  float d = 0.055 * clamp( far, 110.0, 520.0 );
  vec4 a = foot( s - 2.5 * d, i );
  vec4 b = foot( s - 1.5 * d, i );
  vec4 c = foot( s - 0.5 * d, i );
  vec4 e = foot( s + 0.5 * d, i );
  vec4 f = foot( s + 1.5 * d, i );
  vec4 g = foot( s + 2.5 * d, i );
  float ab = aspect( a, b, spot, far );
  float bc = 3.0 * aspect( b, c, spot, far );
  float ce = 4.0 * aspect( c, e, spot, far );
  float ef = 3.0 * aspect( e, f, spot, far );
  float fg = aspect( f, g, spot, far );
  // Compared with its own size, so that a sheet that runs away from the eye keeps its light.
  float all = abs( ab ) + abs( bc ) + abs( ce ) + abs( ef ) + abs( fg );
  return melt( 0.0, 1.0, abs( ab + bc + ce + ef + fg ) / ( 0.75 * all + 2.0 ) );
}

vec3 lift( vec2 p, float km ) {
  vec3 at = vec3( p.x, 0.0, p.y ) + FIELD * ( km / FIELD.y );
  at.y -= dot( at.xz, at.xz ) / ( 2.0 * EARTH );
  return at;
}

void main() {
  int i = gl_InstanceID;
  float side = position.x;
  // More vertices near the viewer, where folds look largest.
  float s = REACH * side * ( 0.30 + 0.70 * abs( side ) );
  vec4 a = foot( s, i );
  vec4 b = foot( s + NEXT, i );
  float km = mix( LOW, HIGH, position.y );
  vec3 at = lift( a.xy, km );
  vec3 face = normalize( cross( vec3( b.x - a.x, 0.0, b.y - a.y ), FIELD ) );
  float facing = dot( face, normalize( at ) );
  vAlong = s;
  vKm = km;
  vPos = at;
  vFace = face;
  vSheet = i;
  vTight = a.w;
  // The turn of a fold is the same at each height, so both ends of a column share one value.
  vOpen = foldFade( s, i, a, length( lift( a.xy, 110.0 ) ) );
  vFade = sheetSpan( i, a.x ) * ends( 0.5 + 0.5 * side ) * turnFade( facing, a.z, length( at ) ) * vOpen;
  gl_Position = uLook[ i ].z > 0.001 ? projectFar( at ) : vec4( 0.0, 0.0, 2.0, 1.0 );
}
`;

const curtainFragment = (map: boolean) => /* glsl */ `
precision highp float;
precision highp int;
in float vAlong;
in float vKm;
in vec3 vPos;
in vec3 vFace;
flat in int vSheet;
in float vFade;
in float vTight;
in float vOpen;
out vec4 outColor;
${NOISE_GLSL}
${map ? withTables(SKY_COMMON + SHEET_GLSL) : SKY_COMMON + SHEET_GLSL}
${map ? SHEET_MAPPED : SHEET_SUMS}

/*
 * Rays of light along the field, 0 to 1: feathered pillars 8 to 25 km wide, and on them two layers of fine silk, about
 * 1.5 to 3.5 km and 0.5 to 1.5 km. The fine layers come in groups with calm cloth between them and slide against each
 * other, so no even comb can form. Each layer goes to its mean before it gets thinner than a pixel ('px' is km in one
 * pixel).
 */
float rayLight( float s, int i, float px ) {
  vec4 run = RAYS[ i ];
  vec4 slow_ = sheetStrip( 0, s, i );
  float grain = sqrt( BODY[ i ].w );
  float pillar = mix( 0.5, slow_.x, 1.0 - smoothstep( 5.0, 18.0, px ) );
  float shaft = mix( 0.5, slow_.y, 1.0 - smoothstep( 2.6, 9.0, px ) );
  float cloth = mix( 0.5, sheetSilk( s, 2.7 * grain, run.x < 0.0 ? -19.0 : 19.0, i, 0 ), threadSeen( 2.7 * grain, px ) );
  float hair = mix( 0.5, sheetSilk( s, 1.13 * grain, run.x < 0.0 ? 37.0 : -37.0, i, 1 ), threadSeen( 1.13 * grain, px ) );
  float group = smoothstep( 0.20, 0.75, slow_.z );
  float body = smoothstep( 0.16, 0.84, 0.60 * pillar + 0.40 * shaft );
  float silk = 0.64 * cloth + 0.36 * hair;
  return clamp( 0.06 + 0.94 * body * mix( 0.76 + 0.48 * silk, 0.25 + 2.3 * silk * silk + 0.35 * silk, 0.25 + 0.75 * group ), 0.0, 1.0 );
}

/*
 * Light of one stretch of sheet: about 0.06 in a break, where stars show through, and up to 2.2 on a
 * flaring crest. Long knots, shorter beads inside them, one racing ripple, and the crest of a curl.
 * 'pack' is how many km of sheet stand in one degree of view. Beads packed too close melt together,
 * because their edges would stand as upright cuts where a sheet is seen along its length.
 */
float knotLight( float s, int i, float tight, float pack ) {
  vec4 beads_ = sheetStrip( 1, s, i );
  float grain = BODY[ i ].w;
  float beads = 0.7 * mix( beads_.x, 0.5, smoothstep( 0.08, 0.42, pack / ( 31.0 * grain ) ) )
    + 0.3 * mix( beads_.y, 0.5, smoothstep( 0.08, 0.42, pack / ( 17.3 * grain ) ) );
  float knot = mix( sheetStrip( 0, s, i ).w, 0.5, smoothstep( 0.08, 0.50, pack / ( 1.7 * KNOT[ i ].x ) ) );
  float packet = pow( smoothstep( 0.14, 0.88, 0.72 * knot + 0.28 * beads ), 1.9 );
  // A quiet arc breaks less deeply than an active curtain.
  float low = mix( 0.15, 0.09, smoothstep( 0.1, 0.6, uLook[ i ].w ) );
  return min( 2.2, low + 2.0 * packet + ( 0.15 + 0.65 * packet ) * beads_.z + 0.7 * packet * tight );
}

/* Height over which rays fade, in km: tall fingers stand beside low, dense folds. */
float rayHeight( float s, int i, float contrast ) {
  float wide = sheetStrip( 2, s, i ).x;
  float spike = smoothstep( 0.05, 0.82, sheetStrip( 1, s, i ).w );
  return BODY[ i ].z * mix( 17.0 + 12.0 * wide, 8.0 + 20.0 * wide * wide + 86.0 * spike * ( 0.38 + 0.62 * wide ), contrast );
}

/* Light left near the top of the mesh. It is 0 from 315 km up, well under the edge at 330 km. */
float topFade( float km ) { return 1.0 - melt( 190.0, 315.0, km ); }

/* Path length through a thin sheet: it glows a little more seen aslant, and goes to nothing seen edge-on. */
float edgeDepth( float facing ) { return melt( 0.0, 0.50, facing ) / sqrt( facing * facing + 0.40 ); }

/*
 * Green, magenta fringe and violet tip at one point of a sheet, and km above its lower edge. 'open' is the
 * light left near the turn of a fold: there the sheet also gets shorter from below and from above, so a
 * fold ends in a round shape and not in an upright line.
 */
vec4 emission( float s, float km, int i, float ray, float contrast, float crown, float tight, float pack, float open ) {
  vec4 edge = sheetStrip( 2, s, i );
  vec4 shape = BODY[ i ];
  float knot = knotLight( s, i, tight, pack );
  float lit = smoothstep( 0.1, 1.2, knot );

  // Green stops within a few km at the bottom and fades upward. The edge climbs where the sheet is dim.
  float shut = ( 1.0 - open ) * ( 1.0 - open );
  float hem = shape.x + edge.y + 9.0 * contrast * ( edge.z - 0.5 );
  hem += 7.0 * ( 1.0 - lit ) + 12.0 * shut - 1.5 * uEnergy + 6.0 * ( 0.45 - ray );
  // A soft floor. A hard one would cut the lowest dips level.
  hem = 0.5 * ( hem + 84.0 + sqrt( ( hem - 84.0 ) * ( hem - 84.0 ) + 36.0 ) );
  float h = km - hem;
  float tall = rayHeight( s, i, contrast ) * ( 1.0 - 0.7 * shut ) * mix( 0.6, 1.0, lit ) * mix( 0.7, 1.55, ray );
  // The rim is 1.2 to 3.5 km sharp on bright knots, and feathers out where the sheet is dim or turns away.
  float blur = sqrt( shape.y ) * ( 0.75 + 0.75 * edge.w * edge.w + 2.0 * crown + 4.5 * ( 1.0 - lit ) * ( 1.0 - lit ) + 2.5 * shut );
  float foot_ = melt( -min( 2.2 * blur, hem - 80.5 ), 2.6 * blur, h );
  // Low folds are dense, tall fingers are thin.
  float body = exp( -max( h, 0.0 ) / tall ) * mix( 1.25, 0.85, smoothstep( 10.0, 60.0, tall ) );
  // The bright white-green core belongs to the knots. It does not run on through the breaks.
  float rim = exp( -max( h, 0.0 ) / ( 4.5 + 1.5 * blur ) ) * lit;
  float green = foot_ * ( body * ( 0.06 + 1.25 * ray ) * 0.66 + rim * ( 0.15 + 0.35 * ray + 0.85 * ray * ray ) * ( 1.0 - 0.35 * uCorona ) * ( 1.0 - 0.8 * crown ) );

  // Nitrogen fringe under the edge: on the brightest knots, on racing ripples and on tight curls. It dances with the rays.
  float flare = 0.9 * sheetStrip( 1, s, i ).z + 1.3 * smoothstep( 0.30, 0.75, tight ) + 0.75 * smoothstep( 0.7, 1.7, knot );
  // It ends above the foot of the mesh at 80 km, so the mesh never cuts it.
  float fringe = melt( 80.5, 87.0, km ) * exp( -pow( abs( h + 0.4 + 3.2 * ray ) / ( 2.0 + 1.8 * ray + 0.6 * blur ), 2.0 ) ) * min( flare, 1.5 ) * ( 0.03 + 1.45 * ray * ray + 0.2 * ray ) * ( 1.0 - crown );

  // High oxygen and nitrogen: the violet and red ends of the tall rays.
  float veil = smoothstep( 16.0, 90.0, h ) * ( 1.0 - melt( 215.0, 322.0, km ) ) * ( 0.22 + 1.25 * ray ) / ( 1.0 + 3.0 * green );
  // In a break and beside a fold the sheet does not dim as one patch: it thins out into its last bright rays.
  float thin = mix( 0.12 + 1.55 * ray, 1.0, lit * ( 1.0 - shut ) );
  green *= mix( 1.0, thin, contrast );
  return vec4( green * knot, fringe * ( 0.35 + 0.65 * knot ), veil * ( 0.25 + 0.55 * knot ), h );
}

void main() {
  vec3 view = normalize( vPos );
  vec4 look = uLook[ vSheet ];
  // Rays stay sharp all the way up to the magnetic zenith, where they meet. Only the last 5 degrees melt into a glow.
  float crown = smoothstep( 0.9880, 0.9995, dot( view, FIELD ) );
  float facing = abs( dot( normalize( vFace ), view ) );
  // Measured before the first way out, because a derivative has no value after it.
  float px = fwidth( vAlong ) / BODY[ vSheet ].w;
  float weight = look.z * vFade * edgeDepth( facing ) * smoothstep( 0.0, 0.10, view.y ) * topFade( vKm ) * ( 1.0 - 0.7 * crown ) * 1.35;
  // Less light than a screen can show: the ends of a sheet, the turn of a fold, the top of the mesh.
  if ( weight <= 0.00001 ) {
    outColor = vec4( 0.0 );
    return;
  }
  // Seen along the sheet, many rays overlap and even out.
  float contrast = look.w * ( 1.0 - crown ) * smoothstep( 0.04, 0.40, facing );
  // Even the quiet arc has faint rays.
  float drawn = max( contrast, 0.5 * ( 1.0 - crown ) * smoothstep( 0.04, 0.40, facing ) );
  float ray = mix( 0.42, rayLight( vAlong, vSheet, px ), drawn );

  float pack = 0.01745 * length( vPos ) / max( facing, 0.05 );
  vec4 light = emission( vAlong, vKm, vSheet, ray, contrast, crown, vTight, pack, clamp( vOpen, 0.0, 1.0 ) );
  // Emerald at the foot, teal higher up and in the cooler folds, then violet, then deep red at the tips.
  float cool = sheetStrip( 3, vAlong, vSheet ).x;
  float teal = smoothstep( 6.0, 72.0, light.w + 34.0 * ( cool - 0.45 ) );
  vec3 color = mix( GREEN, TEAL, 0.92 * teal ) * light.x;
  color += mix( ORCHID, MAGENTA, smoothstep( -7.0, -2.0, light.w ) ) * light.y * uMagenta * ( 0.30 + 0.70 * FRINGE[ vSheet ] ) * 0.16;
  color += mix( VIOLET, RUBY, smoothstep( 205.0, 290.0, vKm ) ) * light.z * ( 0.30 + 0.70 * uCrimson ) * 0.55;

  color = min( color * weight, vec3( 12.0 ) );
  // A little cover, so that stars and far sheets weaken behind bright ones.
  float cover = 0.80 * ( 1.0 - exp( -1.6 * max( color.g, max( color.r, color.b ) ) ) );
  outColor = vec4( color, cover );
}
`;

/** One coloured part of the aurora as a soft lamp. 'intensity' is 0 to 1, and 0 when the aurora is off. */
export interface AuroraLobe {
  /** Unit direction toward the light. */
  readonly direction: Vector3;
  /** Linear colour. The green lobe is the strongest at the same intensity. */
  readonly color: Color;
  intensity: number;
}

/** The threads for the shaders. One set of numbers for all skies, sent to each graphics card once. */
let threadData: Uint16Array<ArrayBuffer> | null = null;

/** Draws the strips and the map of the sky. The mirror and the picture of one frame share them. */
class SkyMaps {
  readonly threads: DataTexture;
  readonly strips = new WebGLRenderTarget(STRIPS_WIDE, STRIPS_HIGH, { type: HalfFloatType, depthBuffer: false });
  readonly sky = new WebGLRenderTarget(MAP_TILE * MAP_ACROSS, MAP_TILE * MAP_ACROSS, { type: HalfFloatType, depthBuffer: false });
  readonly places = new WebGLRenderTarget(PLACE_TILE * MAP_ACROSS, PLACE_TILE * MAP_ACROSS, { type: HalfFloatType, depthBuffer: false });
  readonly shown = new WebGLRenderTarget(SHOWN_WIDE, SHOWN_HIGH, { type: HalfFloatType, depthBuffer: false });
  /** 1 while 'shown' has the sky of now. */
  readonly known: IUniform<number> = { value: 0 };
  /** In the order in which they are drawn. */
  readonly passes: readonly { readonly target: WebGLRenderTarget; readonly material: ShaderMaterial; readonly quad: FullScreenQuad }[];
  private moment: number | null = null;
  private frame = -1;
  private row = 0;
  /** One row at least has the soft light of a frame before. */
  private behind = false;
  private canvas: HTMLCanvasElement | null = null;

  constructor(uniforms: SkyUniforms, now: Record<string, IUniform>, steps: number) {
    this.threads = new DataTexture((threadData ??= drawThreads()), THREADS_WIDE, THREADS_HIGH, RedFormat, HalfFloatType);
    this.threads.minFilter = this.threads.magFilter = LinearFilter;
    this.threads.name = 'sky-threads';
    this.threads.needsUpdate = true;
    const pass = (name: string, target: WebGLRenderTarget, fragmentShader: string, own: Record<string, IUniform> = {}, defines: Record<string, number> = {}) => {
      for (const texture of target.textures) texture.name = name;
      const material = new ShaderMaterial({
        name,
        glslVersion: GLSL3,
        uniforms: { ...LOOP_UNIFORM, ...uniforms, ...own },
        defines,
        vertexShader: 'void main() { gl_Position = vec4( position.xy, 0.0, 1.0 ); }',
        fragmentShader,
        depthTest: false,
        depthWrite: false,
      });
      return { target, material, quad: new FullScreenQuad(material) };
    };
    const all = { ...now, tStrips: { value: this.strips.texture } };
    this.passes = [
      pass('sky-strips', this.strips, STRIPS_FRAGMENT, now),
      pass('sky-soft-light', this.sky, SOFT_FRAGMENT, all, { STEPS: steps }),
      pass('sky-places', this.places, PLACES_FRAGMENT, all, { STEPS: steps }),
      pass('sky-shown', this.shown, SHOWN_FRAGMENT, { ...all, tThreads: { value: this.threads }, tVeils: { value: this.sky.texture }, tPlaces: { value: this.places.texture } }, { STEPS: steps }),
    ];
  }

  /**
   * `moment` is the second of the cycle, or -1 with the aurora off, and `frame` counts the updates of the sky. False when the
   * device cannot draw to such pictures. After a jump of the clock, and as soon as the clock stands still, all is of this moment.
   */
  draw(renderer: WebGLRenderer, moment: number, frame: number): boolean {
    const held = moment === this.moment;
    if (held && (!this.behind || frame === this.frame)) return true;
    if (!renderer.extensions.has('EXT_color_buffer_float') && !renderer.extensions.has('EXT_color_buffer_half_float')) return false;
    if (renderer.capabilities.maxTextureSize < STRIPS_WIDE) return false;
    if (this.canvas !== renderer.domElement) {
      this.canvas?.removeEventListener('webglcontextrestored', this.forget);
      this.canvas = renderer.domElement;
      this.canvas.addEventListener('webglcontextrestored', this.forget);
    }
    this.behind = !held && this.rolls(moment);
    this.row = (this.row + 1) % MAP_ACROSS;
    this.sky.scissorTest = this.behind;
    this.sky.scissor.set(0, this.row * MAP_TILE, MAP_TILE * MAP_ACROSS, MAP_TILE);
    this.frame = frame;
    this.moment = moment;
    // This runs inside the pass that shows the sky, and leaves the renderer as it was.
    const before = renderer.getRenderTarget();
    const [face, level] = [renderer.getActiveCubeFace(), renderer.getActiveMipmapLevel()];
    const { autoClear } = renderer;
    renderer.autoClear = false; // each pass writes every texel
    for (const { target, quad } of this.passes) {
      if (held && target !== this.sky && target !== this.shown) continue;
      renderer.setRenderTarget(target);
      quad.render(renderer);
    }
    renderer.setRenderTarget(before, face, level);
    renderer.autoClear = autoClear;
    this.known.value = 1;
    return true;
  }

  /** The clock has a new second. Ice may come before the sky in a frame: it shows the last picture after a small step, and none after a jump. */
  turn(moment: number): void {
    if (moment !== this.moment && !this.rolls(moment)) this.known.value = 0;
  }

  /** True when the clock came here in one small step. */
  private rolls(moment: number): boolean {
    if (this.moment === null || this.moment < 0 || moment < 0) return false;
    const step = Math.abs(moment - this.moment);
    return Math.min(step, Math.abs(CYCLE - step)) <= MAP_ROLL;
  }

  dispose(): void {
    this.canvas?.removeEventListener('webglcontextrestored', this.forget);
    this.canvas = null;
    this.threads.dispose();
    for (const { target, material, quad } of this.passes) {
      target.dispose();
      material.dispose();
      quad.dispose();
    }
  }

  /** The browser took the graphics card away and gave it back: the pictures are empty, also when the clock stands still. */
  private readonly forget = (): void => {
    this.moment = null;
    this.known.value = 0;
  };
}

export class AuroraSky {
  readonly root = new Group();
  readonly state: AuroraState = createAuroraState();
  readonly uniforms: SkyUniforms;
  /** Unit direction toward the brightest part of the aurora. */
  readonly auroraDirection = new Vector3(0, 0.6, -0.8);
  readonly auroraLightColor = new Color();
  /** Light that reaches level ground, 0 to about 1. */
  auroraIntensity = 0;

  private enabled = true;
  /** Emerald and cyan from the low plasma, magenta and violet from the towers over it, cool scatter from the zenith. */
  private readonly lobes: readonly AuroraLobe[] = [new Color(0.14, 1.5, 0.74), new Color(0.98, 0.24, 1.12), new Color(0.34, 0.62, 1.2)].map(
    (color) => ({ direction: new Vector3(0, 1, 0), color, intensity: 0 }),
  );
  private readonly curtains: Mesh<BufferGeometry, ShaderMaterial>;
  private readonly maps: SkyMaps;
  /** Counts the updates. */
  private frame = 0;
  /** What every shader with the pictures needs besides the sky itself. Reflections do not have it. */
  private readonly now = {
    uVeil: { value: Array.from({ length: 2 * VEILS.length }, () => new Vector4()) },
    KNOT: { value: PLANS.map((p) => new Vector4(...p.knot)) },
    SURGE: { value: PLANS.map((p) => new Vector4(...p.surge)) },
    BODY: { value: PLANS.map((p) => new Vector4(p.hem, p.soft, p.tall, p.grain)) },
    RAYS: { value: PLANS.map((p) => new Vector4(...p.rays)) },
    VEIL_PATH: { value: VEILS.map((v) => new Vector4(...v.path)) },
    VEIL_FOLD: { value: VEILS.map((v) => new Vector4(...v.fold)) },
    VEIL_BODY: { value: VEILS.map((v) => new Vector4(...v.body)) },
    VEIL_TONE: { value: VEILS.map((v) => new Vector4(...v.tone)) },
    uSway: { value: [new Vector4(), new Vector4()] },
  };
  private readonly disposables: { dispose(): void }[] = [];
  private readonly starUniforms: { uPixel: IUniform<number>; uTwinkle: IUniform<number> };

  constructor(steps: number) {
    this.uniforms = {
      uTime: { value: 0 },
      uShape: { value: Array.from({ length: CURTAINS }, () => new Vector4()) },
      uLook: { value: Array.from({ length: CURTAINS }, () => new Vector4()) },
      uEnergy: { value: 0 },
      uMagenta: { value: 0 },
      uCrimson: { value: 0 },
      uCorona: { value: 0 },
      uZenith: { value: new Color('#080e22') },
      uHorizon: { value: new Color('#142336') },
    };
    this.maps = new SkyMaps(this.uniforms, this.now, Math.max(steps, 14));
    this.disposables.push(this.maps);
    const { threads, strips, sky, places, shown, known } = this.maps;
    this.uniforms = { ...this.uniforms, tSkyShown: { value: shown.texture }, uSkyShown: known };
    const pictures = { tThreads: { value: threads }, tStrips: { value: strips.texture } };
    this.starUniforms = { uPixel: { value: 1 }, uTwinkle: { value: 0 } };

    const domeMaterial = new ShaderMaterial({
      glslVersion: GLSL3,
      uniforms: { ...this.uniforms, ...this.now, ...pictures, tVeils: { value: sky.texture }, tPlaces: { value: places.texture } },
      defines: { STEPS: steps },
      vertexShader: /* glsl */ `
          ${FAR_VERTEX}
          out vec3 vDir;
          void main() { vDir = position; gl_Position = projectFar( position ); }`,
      fragmentShader: domeFragment(true),
      side: BackSide,
      depthWrite: false,
    });
    const dome = new Mesh(new SphereGeometry(100, 48, 32), domeMaterial);
    dome.renderOrder = 10; // after the ground, so hidden sky costs nothing
    this.add(dome);
    this.add(this.createStars());
    this.curtains = this.createCurtains(pictures);
    this.add(this.curtains);
    // Whichever of the two comes first draws the pictures.
    const drawn = [dome, this.curtains];
    for (const mesh of drawn) mesh.onBeforeRender = (renderer) => {
      if (this.maps.draw(renderer, this.enabled ? this.state.time : -1, this.frame)) return;
      // This device cannot draw such pictures, so each pixel works out everything itself.
      domeMaterial.fragmentShader = domeFragment(false);
      this.curtains.material.fragmentShader = curtainFragment(false);
      for (const own of drawn) {
        own.material.needsUpdate = true;
        own.onBeforeRender = () => {};
      }
    };
    this.update(0);
  }

  /**
   * Turns all aurora light off or on: sheets, corona, glow, red veil, their reflections and the light on the
   * ground. Night sky, airglow, Milky Way and stars stay. The cycle keeps its place in time.
   */
  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    this.curtains.visible = enabled;
    this.update(this.state.time);
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  update(elapsed: number): void {
    this.frame++;
    const { state, uniforms } = this;
    const on = this.enabled ? 1 : 0;
    evaluateAurora(elapsed, state);
    uniforms.uTime.value = state.time;
    uniforms.uEnergy.value = state.energy * on;
    // Lively curtains have a nitrogen fringe before the great surge too. A quiet arc has none.
    const magenta = Math.max(state.magenta, 0.85 * smoothstep(0.4, 0.74, state.energy));
    uniforms.uMagenta.value = magenta * on;
    uniforms.uCrimson.value = state.crimson * on;
    uniforms.uCorona.value = state.corona * on;
    this.starUniforms.uTwinkle.value = state.time / CYCLE;
    this.updateVeils((2 * Math.PI * state.time) / CYCLE);
    this.maps.turn(this.enabled ? state.time : -1);

    // Light on the ground: every sheet, weighted by brightness and by how high it stands, and the great veils.
    const direction = this.auroraDirection.set(0, 0, 0);
    const [emerald, violet, zenith] = this.lobes as [AuroraLobe, AuroraLobe, AuroraLobe];
    let sheets = 0;
    for (let i = 0; i < CURTAINS; i++) {
      const shape = (uniforms.uShape.value[i] as Vector4).fromArray(state.shape, i * 4);
      const look = (uniforms.uLook.value[i] as Vector4).fromArray(state.look, i * 4);
      const gain = look.z;
      look.z *= on;
      if (gain <= 0) continue;
      sheet.set(look.x * 0.4, 128, shape.x + 128 / Math.tan(MAGNETIC_DIP)).normalize();
      const weight = gain * (0.25 + 0.75 * sheet.y * sheet.y);
      direction.addScaledVector(sheet, weight);
      sheets += weight;
    }
    // The same rise as in the shader. The veils stand in every direction, most of them in the north.
    const plasma = smoothstep(0.06, 0.74, state.energy);
    direction.addScaledVector(VEIL_LEAN, 0.6 * plasma).normalize();
    emerald.direction.copy(direction);
    // The towers stand over the green, and lean toward the magnetic zenith as the crown forms.
    violet.direction.copy(direction).addScaledVector(FIELD_LINE, 0.6 + state.corona).normalize();
    zenith.direction.copy(FIELD_LINE).addScaledVector(direction, 0.25).normalize();
    const towers = plasma * (0.35 + 0.75 * smoothstep(0.36, 0.6, state.energy)) + 0.45 * state.corona;
    // The eye and the camera open to a faint sky, so the light rises fast at first and never clips.
    const fill = (light: number) => on * (1 - Math.exp(-light));
    emerald.intensity = fill(1.1 * sheets + 0.7 * plasma);
    violet.intensity = fill(0.95 * towers);
    zenith.intensity = fill(0.3 * plasma + 0.3 * state.corona);
    this.auroraIntensity = fill(0.9 * sheets + 0.5 * plasma + 0.35 * state.corona);
    this.auroraLightColor.copy(emerald.color).lerp(violet.color, 0.26 * (1 - Math.exp(-towers))).lerp(zenith.color, 0.1 * plasma);
  }

  /** The whole aurora as one lamp. The objects are live and change with each update: copy them to keep them. */
  getLight(): Readonly<AuroraLobe> {
    return { direction: this.auroraDirection, color: this.auroraLightColor, intensity: this.auroraIntensity };
  }

  /** The aurora as three soft lamps: emerald-cyan, magenta-violet, zenith scatter. Live objects, always the same three. */
  getAuroraLobes(): readonly Readonly<AuroraLobe>[] {
    return this.lobes;
  }

  setPixelRatio(ratio: number): void {
    this.starUniforms.uPixel.value = ratio;
  }

  dispose(): void {
    for (const item of this.disposables) item.dispose();
    this.root.clear();
  }

  /** What is the same for all pixels at this moment. 't' is the angle of the cycle. */
  private updateVeils(t: number): void {
    const { uVeil, uSway } = this.now;
    VEILS.forEach(({ path: [z, tilt, travel], body: [, , , own], tone: [, , , breaths], body: [, gain] }, v) => {
      uVeil.value[2 * v]!.set(tilt, z + travel * Math.sin(t + own) - 60, t + 1.7 * own, 2.3 * own - 2 * t);
      uVeil.value[2 * v + 1]!.set(gain * (0.78 + 0.22 * Math.sin(breaths * t + 2.1 * own)), 3 * own + t, 7 * Math.sin(t + own), -15 * Math.sin(t - own));
    });
    const [s, c] = [Math.sin(t), Math.cos(t)];
    const [a, b, d, e] = BEAMS.map(([, seed]) => 0.5 * Math.sin(t + seed)) as [number, number, number, number];
    uSway.value[0]!.set(a, b, d, e);
    uSway.value[1]!.set(0.7 * s, -0.6 * c, 0.8 * c, -0.7 * s);
  }

  private add(object: Mesh<BufferGeometry, ShaderMaterial> | Points<BufferGeometry, ShaderMaterial>): void {
    object.frustumCulled = false;
    object.matrixAutoUpdate = false;
    this.disposables.push(object.geometry, object.material);
    this.root.add(object);
  }

  private createCurtains(pictures: Record<string, IUniform>): Mesh<BufferGeometry, ShaderMaterial> {
    const geometry = new InstancedBufferGeometry();
    const position = new Float32Array((SEGMENTS + 1) * 6);
    const index: number[] = [];
    for (let i = 0; i <= SEGMENTS; i++) {
      const u = (i / SEGMENTS) * 2 - 1;
      position.set([u, 0, 0, u, 1, 0], i * 6);
      if (i < SEGMENTS) index.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 2, i * 2 + 1, i * 2 + 3);
    }
    geometry.setAttribute('position', new BufferAttribute(position, 3));
    geometry.setIndex(index);
    geometry.instanceCount = CURTAINS;
    const curtains = new Mesh(
      geometry,
      new ShaderMaterial({
        glslVersion: GLSL3,
        // Three.js says nothing about a uniform with no value, and WebGL makes it 0. Tables of 0 are a white ribbon across the sky.
        uniforms: { ...LOOP_UNIFORM, ...this.uniforms, ...this.now, ...pictures },
        vertexShader: CURTAIN_VERTEX,
        fragmentShader: curtainFragment(true),
        side: DoubleSide,
        transparent: true,
        depthWrite: false,
        // Light adds up. The small alpha only dims what is behind.
        blending: CustomBlending,
        blendEquation: AddEquation,
        blendSrc: OneFactor,
        blendDst: OneMinusSrcAlphaFactor,
      }),
    );
    curtains.renderOrder = 2;
    return curtains;
  }

  private createStars(): Points<BufferGeometry, ShaderMaterial> {
    const next = random(5577);
    const total = NAMED.length + STARS + GALAXY_STARS;
    const position = new Float32Array(total * 3);
    const color = new Float32Array(total * 4);
    const at = new Vector3();
    /** Light of a star, squeezed as a long exposure does: magnitude 6 is just clear, Sirius does not burn out. */
    const flux = (magnitude: number) => Math.min(12, 0.18 * 10 ** (0.32 * (6 - magnitude)));
    const put = (i: number, light: number, tint: Color) => {
      at.multiplyScalar(100).toArray(position, i * 3);
      color.set([tint.r, tint.g, tint.b, light], i * 4);
    };
    NAMED.forEach(([ascension, declination, magnitude, tint], i) => {
      at.copy(skyPlace(ascension, declination));
      put(i, flux(magnitude), STAR_TINTS[tint]!);
    });
    for (let i = NAMED.length; i < total; i++) {
      const crowd = i >= NAMED.length + STARS;
      if (crowd) {
        // The sum of three even numbers is close to a bell curve: stars crowd toward the middle of the band.
        const lat = 0.3 * (next() + next() + next() - 1.5);
        const lon = next() * Math.PI * 2;
        const r = Math.sqrt(1 - lat * lat);
        at.copy(GALAXY_POLE).multiplyScalar(lat).addScaledVector(GALAXY_TOP, Math.cos(lon) * r).addScaledVector(GALAXY_SIDE, Math.sin(lon) * r);
      } else {
        const y = next() * 1.02 - 0.02;
        const angle = next() * Math.PI * 2;
        const r = Math.sqrt(1 - y * y);
        at.set(Math.cos(angle) * r, y, Math.sin(angle) * r);
      }
      // Each magnitude has about three times more stars than the one before. The band has only faint ones.
      const faintest = crowd ? 7.6 : 7;
      const magnitude = Math.max(crowd ? 4.6 : 2.6, faintest + Math.log(1 - next() * 0.9985) / 1.1);
      const heat = next();
      put(i, flux(magnitude), STAR_TINTS[heat < 0.42 ? 0 : heat < 0.72 ? 1 : heat < 0.88 ? 2 : 3]!);
    }
    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new BufferAttribute(position, 3));
    geometry.setAttribute('star', new BufferAttribute(color, 4));
    const stars = new Points(
      geometry,
      new ShaderMaterial({
        glslVersion: GLSL3,
        uniforms: this.starUniforms,
        vertexShader: /* glsl */ `
          ${FAR_VERTEX}
          in vec4 star;
          out vec3 vColor;
          out float vTight;
          uniform float uPixel;
          uniform float uTwinkle;
          void main() {
            gl_Position = projectFar( position );
            float up = position.y / 100.0;
            float phase = fract( dot( position, vec3( 0.71, 0.37, 0.53 ) ) ) * 6.283;
            // Whole swings in each cycle: 67 to 277, one every 0.8 to 3 seconds.
            float swings = floor( 67.0 + 33.4 * phase );
            float shimmer = 1.0 + 0.16 * ( 1.0 - up ) * sin( 6.28318531 * fract( uTwinkle * swings ) + phase * 7.0 );
            // Radius of the bright core in pixels. Never under 0.55, so a star that moves between pixels keeps its light.
            float core = max( 0.55, ( 0.50 + 0.085 * min( star.w, 7.0 ) ) * uPixel );
            vTight = 0.5 / ( core * core );
            gl_PointSize = 2.0 + 5.2 * core;
            // Thick air near the horizon takes light away.
            vColor = star.rgb * star.w * shimmer * smoothstep( 0.0, 0.24, up ) * 0.62;
          }`,
        fragmentShader: /* glsl */ `
          precision highp float;
          in vec3 vColor;
          in float vTight;
          out vec4 outColor;
          void main() {
            // Distance from the middle in real pixels, whatever size the driver gave the point.
            vec2 p = ( gl_PointCoord - 0.5 ) / max( fwidth( gl_PointCoord ), vec2( 0.0001 ) );
            outColor = vec4( vColor * exp( -dot( p, p ) * vTight ), 0.0 );
          }`,
        transparent: true,
        depthWrite: false,
        blending: CustomBlending,
        blendEquation: AddEquation,
        blendSrc: OneFactor,
        blendDst: OneFactor,
      }),
    );
    stars.renderOrder = 1;
    return stars;
  }
}

const sheet = new Vector3();
const FIELD_LINE = new Vector3(0, Math.sin(MAGNETIC_DIP), Math.cos(MAGNETIC_DIP));
/** Middle of the great veils. */
const VEIL_LEAN = new Vector3(0, 0.72, -0.69).normalize();
