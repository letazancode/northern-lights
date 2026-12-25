import {
  type DepthTexture,
  GLSL3,
  HalfFloatType,
  type IUniform,
  Matrix3,
  Matrix4,
  NearestFilter,
  NoBlending,
  type PerspectiveCamera,
  RawShaderMaterial,
  RGBAFormat,
  type Texture,
  Vector3,
  Vector4,
  type WebGLRenderer,
  WebGLRenderTarget,
} from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import type { CascadeShadowRig, ClimateUniforms } from './LightTransport';

/*
 * Light that needs the finished picture: open sky in corners, thin shadows of small stones, and mist over the
 * water. All of it is measured at half size or less from the resolved depth, smoothed, and laid over the full picture.
 *
 * The noise is a fixed 4 x 4 pattern and the smoothing spans exactly one pattern, so the noise cancels inside one
 * frame. Nothing depends on earlier frames: there is no ghosting, and a held view is always the same picture.
 */

export type FXLevel = 'full' | 'light';

interface FXBudget {
  /** Directions and steps to each side of the point, for each of the two radii: 2 x 2 x 3 = 12 samples. */
  readonly slices: number;
  readonly steps: number;
  readonly contactSteps: number;
  readonly mistSteps: number;
  readonly pocketSteps: number;
}

export const FX_BUDGETS: Record<FXLevel, FXBudget> = {
  full: { slices: 2, steps: 3, contactSteps: 10, mistSteps: 20, pocketSteps: 6 },
  light: { slices: 1, steps: 3, contactSteps: 6, mistSteps: 10, pocketSteps: 3 },
};

/** Metres. Contact of cobbles, driftwood and basalt joints, and the depth of walls, vaults and overhangs. */
export const AO_RADIUS = { contact: 0.35, crevice: 2.4 } as const;

/** Lagoon mist: extinction per metre on the water, the height over which it thins, and where it ends. */
export const LAGOON_MIST = { density: 0.0105, height: 4.2, top: 13 } as const;
/** The lagoon on the ground: middle, and half lengths. The same as LAGOON in IcelandTerrain. */
const LAGOON_AREA = [0, -112, 190, 137] as const;

/** A bank of mist away from the lagoon. */
export interface MistPocket {
  readonly x: number;
  readonly y: number;
  readonly z: number;
  readonly radius: number;
  /** Extinction per metre in the middle. */
  readonly density: number;
}
const MAX_POCKETS = 3;
/** In the vault of the south-west sea arch, and between the walls of the ridge cleft. */
export const MIST_POCKETS: readonly MistPocket[] = [
  { x: -65.2, y: 3.2, z: 80.6, radius: 17, density: 0.018 },
  { x: 150, y: 13.5, z: 106, radius: 28, density: 0.013 },
];

/**
 * The most pixels of the small targets: half of 1440p along each edge. Shade and mist are smooth, and each full pixel finds its
 * own edge in the full depth, so more of them show nothing at 4K and cost more than twice as much.
 * Counted in pixels and not along an edge, so that a tall phone keeps its full half size.
 */
const FX_PIXELS = 1280 * 720;

/** Size of the small targets for a picture. */
export function fxSize(width: number, height: number): [width: number, height: number] {
  const scale = Math.min(0.5, Math.sqrt(FX_PIXELS / (width * height)));
  // The small term keeps the error of the root from adding a pixel to a whole number.
  return [Math.max(1, Math.ceil(width * scale - 1e-6)), Math.max(1, Math.ceil(height * scale - 1e-6))];
}

export const FX_VERTEX = /* glsl */ `
in vec3 position;
in vec2 uv;
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4( position.xy, 0.0, 1.0 );
}
`;

const HEAD = /* glsl */ `
precision highp float;
precision highp int;
precision highp sampler2D;
in vec2 vUv;
`;

/** Metres in front of the eye, from the depth buffer. The sky has the distance SKY. */
const DEPTH_GLSL = /* glsl */ `
#define SKY 9000.0
uniform sampler2D tDepth;
uniform vec4 uLens; // tangents of the half view, near, far
float distanceAt( ivec2 texel ) {
  float d = texelFetch( tDepth, clamp( texel, ivec2( 0 ), textureSize( tDepth, 0 ) - 1 ), 0 ).r;
  return d >= 1.0 ? SKY : uLens.z * uLens.w / ( uLens.w - d * ( uLens.w - uLens.z ) );
}
/* View position of the depth texel under a place on the screen. A pixel of half size lies between four texels, one of a third on the middle of nine. */
vec3 placeAt( vec2 at ) {
  vec2 size = vec2( textureSize( tDepth, 0 ) );
  ivec2 texel = ivec2( floor( at * size ) );
  float z = distanceAt( texel );
  return vec3( ( ( vec2( texel ) + 0.5 ) / size * 2.0 - 1.0 ) * uLens.xy * z, -z );
}
`;

/** Red: open sky. Green: distance. Blue: moonlight past small things. */
export const MEASURE_FRAGMENT = /* glsl */ `
${HEAD}
${DEPTH_GLSL}
layout( location = 0 ) out vec4 outColor;
uniform vec2 uTexel; // of the small target
uniform vec3 uMoonView;
uniform vec2 uRadii;
#define PI 3.14159265

/* The flatter of the two slopes on each side, so that a normal never spans an edge. */
vec3 facing( vec3 p ) {
  vec3 r = placeAt( vUv + vec2( uTexel.x, 0.0 ) ) - p;
  vec3 l = p - placeAt( vUv - vec2( uTexel.x, 0.0 ) );
  vec3 u = placeAt( vUv + vec2( 0.0, uTexel.y ) ) - p;
  vec3 d = p - placeAt( vUv - vec2( 0.0, uTexel.y ) );
  vec3 n = cross( abs( r.z ) < abs( l.z ) ? r : l, abs( u.z ) < abs( d.z ) ? u : d );
  n = normalize( n + vec3( 0.0, 0.0, 1e-9 ) );
  return dot( n, p ) > 0.0 ? -n : n;
}

/* Ground truth ambient occlusion (Jimenez 2016): the exact cosine-weighted sky between two horizons. */
float openSky( vec3 p, vec3 n, float radius, float turn, float jitter ) {
  vec2 reach = 0.5 * radius / ( uLens.xy * -p.z );
  float pixels = reach.y / uTexel.y;
  if ( pixels < 1.0 ) return 1.0;
  reach *= min( 1.0, 0.12 / max( reach.x, reach.y ) );
  vec3 v = normalize( -p );
  // Even directions around the line of sight, also near the edge of a wide view.
  vec3 right = normalize( vec3( v.z, 0.0, -v.x ) );
  vec3 above = cross( v, right );
  float sum = 0.0;
  for ( int s = 0; s < SLICES; s ++ ) {
    float angle = ( float( s ) + turn ) * PI / float( SLICES );
    vec3 along = cos( angle ) * right + sin( angle ) * above;
    vec2 way = along.xy - p.xy / p.z * along.z;
    vec3 axis = cross( along, v );
    vec3 flat_ = n - axis * dot( n, axis );
    float size = max( length( flat_ ), 0.0001 );
    float tilt = ( dot( along, flat_ ) < 0.0 ? -1.0 : 1.0 ) * acos( clamp( dot( flat_, v ) / size, -1.0, 1.0 ) );
    vec2 low = cos( tilt + vec2( 0.5, -0.5 ) * PI );
    vec2 horizon = low;
    for ( int j = 0; j < STEPS; j ++ ) {
      float f = ( float( j ) + jitter ) / float( STEPS );
      vec2 o = way * reach * max( f * f, 1.5 / max( pixels, 1.5 ) );
      vec3 a = placeAt( vUv + o ) - p;
      vec3 b = placeAt( vUv - o ) - p;
      vec2 far = vec2( length( a ), length( b ) ) + 0.00001;
      vec2 up = vec2( dot( a, v ), dot( b, v ) ) / far;
      // Things in front of the point but far from it are not a wall beside it.
      vec2 near = clamp( 1.6 - 1.6 * far / radius, 0.0, 1.0 );
      // Level ground seen at a low angle must not shade itself where a sample lands beside its line.
      near *= smoothstep( 0.02, 0.10, vec2( dot( a, n ), dot( b, n ) ) / far );
      horizon = max( horizon, mix( low, up, near ) );
    }
    vec2 h = vec2( acos( clamp( horizon.x, -1.0, 1.0 ) ), -acos( clamp( horizon.y, -1.0, 1.0 ) ) );
    vec2 arc = cos( tilt ) + 2.0 * h * sin( tilt ) - cos( 2.0 * h - tilt );
    sum += size * 0.25 * ( arc.x + arc.y );
  }
  // One direction alone can give more than 1. Only the mean of a whole pattern is the open sky, so the cap comes
  // after the smoothing. Small radii melt away before they fall under one pixel.
  return mix( 1.0, sum / float( SLICES ), smoothstep( 1.0, 3.0, pixels ) );
}

/* A short march toward the moon, for stones and twigs that are finer than the shadow maps. */
float contact( vec3 p, vec3 n, float jitter ) {
  float near = -p.z;
  float lit = dot( n, uMoonView );
  if ( lit < 0.02 || near > 80.0 ) return 1.0;
  float span = min( 0.26 + near * 0.014, 1.1 );
  float thick = 0.05 + near * 0.010;
  float hit = 0.0;
  vec3 from = p + n * ( 0.004 + 0.0022 * near );
  for ( int i = 0; i < CONTACT_STEPS; i ++ ) {
    float f = ( float( i ) + jitter + 0.15 ) / float( CONTACT_STEPS );
    vec3 q = from + uMoonView * span * f;
    if ( q.z > -0.09 ) break;
    vec2 at = q.xy / ( uLens.xy * -q.z ) * 0.5 + 0.5;
    if ( min( min( at.x, at.y ), min( 1.0 - at.x, 1.0 - at.y ) ) < 0.0 ) break;
    float gap = -q.z - distanceAt( ivec2( at * vec2( textureSize( tDepth, 0 ) ) ) );
    if ( gap > 0.003 + 0.0012 * near && gap < thick ) hit = max( hit, 1.0 - 0.85 * f * f );
  }
  return 1.0 - hit * smoothstep( 0.02, 0.20, lit ) * ( 1.0 - smoothstep( 45.0, 80.0, near ) ) * smoothstep( 0.3, 0.8, near );
}

void main() {
  vec3 p = placeAt( vUv );
  float z = -p.z;
  if ( z > 235.0 ) { outColor = vec4( 1.0, z, 1.0, 1.0 ); return; }
  vec3 n = facing( p );
  // Sixteen directions and sixteen offsets in every 4 x 4 block.
  ivec2 cell = ivec2( gl_FragCoord.xy ) & 3;
  float turn = ( float( ( cell.x * 4 + cell.y * 9 ) & 15 ) + 0.5 ) / 16.0;
  float jitter = ( float( ( cell.x * 7 + cell.y * 4 + 3 ) & 15 ) + 0.5 ) / 16.0;
  float tight = openSky( p, n, uRadii.x, turn, jitter );
  float wide = openSky( p, n, uRadii.y, fract( turn + 0.5 / float( SLICES ) ), jitter );
  // The two overlap, so their product alone would count some walls twice.
  float open = mix( min( tight, wide ), tight * wide, 0.5 );
  outColor = vec4( mix( open, 1.0, smoothstep( 110.0, 235.0, z ) ), z, contact( p, n, jitter ), 1.0 );
}
`;

/** Light that the mist sends to the eye, and in alpha the share of the picture that it lets through. */
export const MIST_FRAGMENT = /* glsl */ `
${HEAD}
precision highp sampler2DShadow;
${DEPTH_GLSL}
layout( location = 0 ) out vec4 outColor;
uniform mat3 uTurn; // view to world
uniform vec3 uEye;
uniform float uTime;
uniform vec4 uMist; // extinction per metre on the water, 1 / height, top, strength
uniform vec4 uLagoon; // middle and half lengths, x and z
uniform vec4 uPocket[ ${MAX_POCKETS} ]; // middle and radius
uniform float uPocketDensity[ ${MAX_POCKETS} ];
uniform vec3 uMoonDir;
uniform vec3 uMoonColor;
uniform vec3 uAuroraLobeDir0;
uniform vec3 uAuroraLobeDir1;
uniform vec3 uAuroraLobeColor0;
uniform vec3 uAuroraLobeColor1;
uniform vec3 uSkyBounceColor;
uniform float uShafts; // 1 when the shadow maps are there
uniform mat4 uShaftMatrix[ 3 ];
uniform sampler2DShadow uShaft0;
uniform sampler2DShadow uShaft1;
uniform sampler2DShadow uShaft2;
#define REACH 620.0

float hash( vec2 p ) {
  vec3 q = fract( vec3( p.xyx ) * 0.1031 );
  q += dot( q, q.yzx + 33.33 );
  return fract( ( q.x + q.y ) * q.z );
}
float cloud( vec2 p ) {
  vec2 cell = floor( p );
  vec2 f = p - cell;
  f = f * f * ( 3.0 - 2.0 * f );
  return mix( mix( hash( cell ), hash( cell + vec2( 1.0, 0.0 ) ), f.x ), mix( hash( cell + vec2( 0.0, 1.0 ) ), hash( cell + 1.0 ), f.x ), f.y );
}
/* Slow banks with torn edges, 0 to about 1.3. */
float banks( vec3 p ) {
  vec2 drift = uTime * vec2( 0.21, -0.09 );
  float broad = cloud( ( p.xz + drift ) * 0.021 );
  float fine = cloud( ( p.zx - 1.7 * drift ) * 0.093 + p.y * 0.31 );
  return smoothstep( 0.22, 0.86, 0.68 * broad + 0.32 * fine ) * ( 0.75 + 0.55 * fine );
}
float lagoonMist( vec3 p ) {
  float y = max( p.y, 0.0 );
  float ring = length( ( p.xz - uLagoon.xy ) / uLagoon.zw );
  // It lies on the water and creeps a little way over the beach.
  float cover = 1.0 - 0.86 * smoothstep( 0.86, 1.30, ring );
  return uMist.x * cover * exp( -y * uMist.y ) * ( 1.0 - smoothstep( 0.55 * uMist.z, uMist.z, y ) );
}
bool inside( vec3 c ) { return all( greaterThan( c.xy, vec2( 0.01 ) ) ) && all( lessThan( c.xy, vec2( 0.99 ) ) ) && c.z < 1.0; }
/* The moon through the same shadow maps as the ground. */
float moonAt( vec3 p ) {
  if ( uShafts < 0.5 ) return 1.0;
  vec3 c = ( uShaftMatrix[ 0 ] * vec4( p, 1.0 ) ).xyz;
  if ( inside( c ) ) return texture( uShaft0, vec3( c.xy, c.z - 0.0002 ) );
  c = ( uShaftMatrix[ 1 ] * vec4( p, 1.0 ) ).xyz;
  if ( inside( c ) ) return texture( uShaft1, vec3( c.xy, c.z - 0.0003 ) );
  c = ( uShaftMatrix[ 2 ] * vec4( p, 1.0 ) ).xyz;
  if ( inside( c ) ) return texture( uShaft2, vec3( c.xy, c.z - 0.0005 ) );
  return 1.0;
}
float phase( float mu, float g ) {
  return 0.0795775 * ( 1.0 - g * g ) / pow( max( 1.0 + g * g - 2.0 * g * mu, 0.0001 ), 1.5 );
}

void main() {
  outColor = vec4( 0.0, 0.0, 0.0, 1.0 );
  vec3 sight = vec3( ( vUv * 2.0 - 1.0 ) * uLens.xy, -1.0 );
  float stretch = length( sight );
  vec3 dir = uTurn * ( sight / stretch );
  float end = min( -placeAt( vUv ).z * stretch, REACH );
  ivec2 cell = ivec2( gl_FragCoord.xy ) & 3;
  float jitter = ( float( ( cell.x * 4 + cell.y * 9 ) & 15 ) + 0.5 ) / 16.0;

  float mu = dot( dir, uMoonDir );
  vec3 moon = uMoonColor * ( 0.35 * ( 0.65 * phase( mu, 0.55 ) + 0.35 * phase( mu, -0.10 ) ) );
  vec3 glow = 0.028 * ( uAuroraLobeColor0 * ( 0.75 + 0.5 * max( dot( dir, uAuroraLobeDir0 ), 0.0 ) ) + uAuroraLobeColor1 * ( 0.75 + 0.5 * max( dot( dir, uAuroraLobeDir1 ), 0.0 ) ) );
  glow += uSkyBounceColor * 0.55;
  vec3 light = vec3( 0.0 );
  float through = 1.0;

  // Only the part of the ray inside the layer is marched, so the view down from the ridge keeps every step.
  float up = abs( dir.y ) < 0.00001 ? 0.00001 : dir.y;
  vec2 cut = ( vec2( -0.3, uMist.z ) - uEye.y ) / up;
  float from = max( min( cut.x, cut.y ), 0.0 );
  float to = min( max( cut.x, cut.y ), end );
  if ( to > from ) {
    // Short steps near the eye, long steps far away.
    float bend = from < 1.0 ? 2.0 : 1.0;
    for ( int i = 0; i < MIST_STEPS; i ++ ) {
      float f = ( float( i ) + jitter ) / float( MIST_STEPS );
      float s = from + ( to - from ) * pow( f, bend );
      float ds = ( to - from ) * bend * pow( f, bend - 1.0 ) / float( MIST_STEPS );
      vec3 p = uEye + dir * s;
      float body = lagoonMist( p ) * uMist.w;
      if ( body < 0.00002 ) continue;
      body *= banks( p );
      float keep = exp( -body * ds );
      light += ( moon * moonAt( p ) + glow ) * ( through * ( 1.0 - keep ) );
      through *= keep;
    }
  }
  for ( int k = 0; k < ${MAX_POCKETS}; k ++ ) {
    if ( uPocketDensity[ k ] <= 0.0 ) continue;
    vec3 o = uEye - uPocket[ k ].xyz;
    // Flat banks: three times as wide as high.
    const vec3 SQUASH = vec3( 1.0, 3.0, 1.0 );
    vec3 a = dir * SQUASH;
    vec3 c = o * SQUASH;
    float aa = dot( a, a );
    float half_ = dot( a, c ) / aa;
    float root = half_ * half_ - ( dot( c, c ) - uPocket[ k ].w * uPocket[ k ].w ) / aa;
    if ( root <= 0.0 ) continue;
    root = sqrt( root );
    float enter = max( -half_ - root, 0.0 );
    float leave = min( -half_ + root, end );
    if ( leave <= enter ) continue;
    float ds = ( leave - enter ) / float( POCKET_STEPS );
    for ( int i = 0; i < POCKET_STEPS; i ++ ) {
      vec3 p = uEye + dir * ( enter + ( float( i ) + jitter ) * ds );
      vec3 q = ( p - uPocket[ k ].xyz ) * SQUASH / uPocket[ k ].w;
      float core = max( 1.0 - dot( q, q ), 0.0 );
      float keep = exp( -uPocketDensity[ k ] * uMist.w * core * core * banks( p * 1.6 ) * ds );
      light += ( moon * moonAt( p ) + glow ) * ( through * ( 1.0 - keep ) );
      through *= keep;
    }
  }
  outColor = vec4( min( light, vec3( 4.0 ) ), through );
}
`;

/** One pattern of noise wide and high: four pixels, with half weight at both ends to stay centred. */
export const SMOOTH_FRAGMENT = /* glsl */ `
${HEAD}
layout( location = 0 ) out vec4 outMeasure;
layout( location = 1 ) out vec4 outMist;
uniform sampler2D tMeasure;
uniform sampler2D tMist;
void main() {
  ivec2 here = ivec2( gl_FragCoord.xy );
  ivec2 last = textureSize( tMeasure, 0 ) - 1;
  float z = texelFetch( tMeasure, here, 0 ).g;
  vec2 measure = vec2( 0.0 );
  vec4 mist = vec4( 0.0 );
  float sum = 0.0;
  for ( int y = -2; y <= 2; y ++ ) for ( int x = -2; x <= 2; x ++ ) {
    ivec2 at = clamp( here + ivec2( x, y ), ivec2( 0 ), last );
    vec4 m = texelFetch( tMeasure, at, 0 );
    float w = ( abs( x ) == 2 ? 0.5 : 1.0 ) * ( abs( y ) == 2 ? 0.5 : 1.0 ) / ( 0.02 + abs( m.g - z ) / ( z * 0.04 + 0.04 ) );
    measure += m.rb * w;
    mist += texelFetch( tMist, at, 0 ) * w;
    sum += w;
  }
  measure = min( measure / sum, 1.0 );
  outMeasure = vec4( measure.x, z, measure.y, 1.0 );
  outMist = mist / sum;
}
`;

/** Each full pixel takes from the small pixels at its own distance, so no light leaks over an outline. */
export const COMPOSITE_FRAGMENT = /* glsl */ `
${HEAD}
${DEPTH_GLSL}
layout( location = 0 ) out vec4 outColor;
uniform sampler2D tColor;
uniform sampler2D tMeasure;
uniform sampler2D tMist;
uniform vec2 uStrength; // of dark corners, of thin shadows
void main() {
  ivec2 here = ivec2( gl_FragCoord.xy );
  vec3 color = texelFetch( tColor, here, 0 ).rgb;
  if ( ! ( color.r + color.g + color.b >= 0.0 ) ) color = vec3( 0.0 );
  float z = distanceAt( here );
  ivec2 size = textureSize( tMeasure, 0 );
  vec2 at = vUv * vec2( size ) - 0.5;
  vec2 cell = floor( at );
  vec2 f = at - cell;
  vec2 measure = vec2( 0.0 );
  vec4 mist = vec4( 0.0 );
  float sum = 0.0;
  for ( int k = 0; k < 4; k ++ ) {
    ivec2 o = ivec2( k & 1, k >> 1 );
    ivec2 texel = clamp( ivec2( cell ) + o, ivec2( 0 ), size - 1 );
    vec4 m = texelFetch( tMeasure, texel, 0 );
    float w = ( o.x == 1 ? f.x : 1.0 - f.x ) * ( o.y == 1 ? f.y : 1.0 - f.y ) / ( 0.01 + abs( m.g - z ) / ( z * 0.04 + 0.03 ) ) + 0.00001;
    measure += m.rb * w;
    mist += texelFetch( tMist, texel, 0 ) * w;
    sum += w;
  }
  measure /= sum;
  mist /= sum;
  // Corners lose sky light, not lamps. Bright snow and the aurora are lit directly and keep their light.
  float bright = smoothstep( 0.05, 0.50, dot( color, vec3( 0.2126, 0.7152, 0.0722 ) ) );
  float open = mix( 1.0, measure.x, uStrength.x * ( 1.0 - 0.80 * bright ) );
  float moon = mix( 1.0, measure.y, uStrength.y * ( 1.0 - 0.55 * bright ) );
  if ( z >= SKY ) { open = 1.0; moon = 1.0; }
  outColor = vec4( color * ( open * moon * mist.a ) + mist.rgb, 1.0 );
}
`;

export interface ScreenFrame {
  /** Linear picture of the scene, resolved to one sample for each pixel. */
  readonly color: Texture;
  /** Resolved depth of the same picture. */
  readonly depth: DepthTexture;
  readonly camera: PerspectiveCamera;
}

export interface ScreenSpaceFXOptions {
  readonly level?: FXLevel;
  /** `LightTransport.uniforms`. */
  readonly light: ClimateUniforms;
  /** Gives the mist its shafts of moonlight. Without it the whole mist is moonlit. */
  readonly shadows?: CascadeShadowRig;
  readonly pockets?: readonly MistPocket[];
}

export class ScreenSpaceFX {
  /** Seconds. Moves the banks of mist, and the film grain of `PostPipeline`. */
  time = 0;

  private on = true;
  private budget: FXLevel;
  private readonly measured = halfTarget('measure');
  private readonly marched = halfTarget('mist');
  private readonly smoothed = halfTarget('smooth', 2);
  private readonly lens: IUniform<Vector4> = { value: new Vector4() };
  private readonly depth: IUniform<DepthTexture | null> = { value: null };
  private readonly measure: RawShaderMaterial;
  private readonly mist: RawShaderMaterial;
  private readonly smooth: RawShaderMaterial;
  private readonly composite: RawShaderMaterial;
  private readonly quad = new FullScreenQuad();
  private readonly shadows: CascadeShadowRig | undefined;
  private readonly light: ClimateUniforms;

  constructor({ level = 'full', light, shadows, pockets = MIST_POCKETS }: ScreenSpaceFXOptions) {
    this.budget = level;
    this.light = light;
    this.shadows = shadows;
    const { lens: uLens, depth: tDepth } = this;
    this.measure = pass('fx-measure', MEASURE_FRAGMENT, {
      tDepth,
      uLens,
      uTexel: { value: [1, 1] },
      uMoonView: { value: new Vector3() },
      uRadii: { value: [AO_RADIUS.contact, AO_RADIUS.crevice] },
    });
    const { uMoonDir, uMoonColor, uAuroraLobeDir0, uAuroraLobeDir1, uAuroraLobeColor0, uAuroraLobeColor1, uSkyBounceColor } = light;
    this.mist = pass('fx-mist', MIST_FRAGMENT, {
      tDepth,
      uLens,
      uTurn: { value: new Matrix3() },
      uEye: { value: new Vector3() },
      uTime: { value: 0 },
      uMist: { value: new Vector4(LAGOON_MIST.density, 1 / LAGOON_MIST.height, LAGOON_MIST.top, 1) },
      uLagoon: { value: new Vector4(...LAGOON_AREA) },
      uPocket: { value: Array.from({ length: MAX_POCKETS }, () => new Vector4()) },
      uPocketDensity: { value: Array.from({ length: MAX_POCKETS }, () => 0) },
      uMoonDir,
      uMoonColor,
      uAuroraLobeDir0,
      uAuroraLobeDir1,
      uAuroraLobeColor0,
      uAuroraLobeColor1,
      uSkyBounceColor,
      uShafts: { value: 0 },
      uShaftMatrix: { value: [new Matrix4(), new Matrix4(), new Matrix4()] },
      uShaft0: { value: null },
      uShaft1: { value: null },
      uShaft2: { value: null },
    });
    const [tMeasure, tMist] = this.smoothed.textures;
    this.smooth = pass('fx-smooth', SMOOTH_FRAGMENT, { tMeasure: { value: this.measured.texture }, tMist: { value: this.marched.texture } });
    this.composite = pass('fx-composite', COMPOSITE_FRAGMENT, {
      tDepth,
      uLens,
      tColor: { value: null },
      tMeasure: { value: tMeasure },
      tMist: { value: tMist },
      uStrength: { value: [0.8, 0.62] },
    });
    this.setMistPockets(pockets);
    this.setLevel(level);
  }

  get enabled(): boolean {
    return this.on;
  }

  /** Off costs nothing: the picture then goes straight to the film finish. */
  setEnabled(enabled: boolean): void {
    this.on = enabled;
  }

  get level(): FXLevel {
    return this.budget;
  }

  setLevel(level: FXLevel): void {
    this.budget = level;
    const { slices, steps, contactSteps, mistSteps, pocketSteps } = FX_BUDGETS[level];
    this.measure.defines = { SLICES: slices, STEPS: steps, CONTACT_STEPS: contactSteps };
    this.mist.defines = { MIST_STEPS: mistSteps, POCKET_STEPS: pocketSteps };
    this.measure.needsUpdate = true;
    this.mist.needsUpdate = true;
  }

  /** 1 is the planned mist, 0 is clear air. */
  setMistStrength(strength: number): void {
    (this.mist.uniforms.uMist!.value as Vector4).w = strength;
  }

  setMistPockets(pockets: readonly MistPocket[]): void {
    if (pockets.length > MAX_POCKETS) throw new Error(`There is room for ${MAX_POCKETS} pockets of mist`);
    const { uPocket, uPocketDensity } = this.mist.uniforms;
    for (let i = 0; i < MAX_POCKETS; i++) {
      const pocket = pockets[i];
      uPocketDensity!.value[i] = pocket?.density ?? 0;
      if (pocket) (uPocket!.value[i] as Vector4).set(pocket.x, pocket.y, pocket.z, pocket.radius);
    }
  }

  /** Pixels of the full picture. */
  setSize(width: number, height: number): void {
    const [w, h] = fxSize(width, height);
    for (const target of [this.measured, this.marched, this.smoothed]) target.setSize(w, h);
    this.measure.uniforms.uTexel!.value = [1 / w, 1 / h];
  }

  /** Graphics memory of the small targets: four half-float pictures. */
  get estimatedBytes(): number {
    return this.measured.width * this.measured.height * 4 * 8;
  }

  /** Draws the scene with corners, thin shadows and mist to `target`. That target must not own `frame.color`. */
  render(renderer: WebGLRenderer, { color, depth, camera }: ScreenFrame, target: WebGLRenderTarget | null): void {
    const { measure, mist, light } = this;
    const up = Math.tan((camera.fov * Math.PI) / 360) / camera.zoom;
    this.lens.value.set(up * camera.aspect, up, camera.near, camera.far);
    this.depth.value = depth;
    this.composite.uniforms.tColor!.value = color;
    (measure.uniforms.uMoonView!.value as Vector3).copy(light.uMoonDir.value).transformDirection(camera.matrixWorldInverse);
    (mist.uniforms.uTurn!.value as Matrix3).setFromMatrix4(camera.matrixWorld);
    (mist.uniforms.uEye!.value as Vector3).setFromMatrixPosition(camera.matrixWorld);
    mist.uniforms.uTime!.value = this.time;
    this.bindShafts();

    const autoClear = renderer.autoClear;
    renderer.autoClear = false; // every pass writes every pixel
    this.draw(renderer, measure, this.measured);
    this.draw(renderer, mist, this.marched);
    this.draw(renderer, this.smooth, this.smoothed);
    this.draw(renderer, this.composite, target);
    renderer.autoClear = autoClear;
  }

  dispose(): void {
    for (const item of [this.measured, this.marched, this.smoothed, this.measure, this.mist, this.smooth, this.composite, this.quad]) item.dispose();
  }

  private draw(renderer: WebGLRenderer, material: RawShaderMaterial, target: WebGLRenderTarget | null): void {
    this.quad.material = material;
    renderer.setRenderTarget(target);
    this.quad.render(renderer);
  }

  /** The maps exist from the first shadow pass on. Their size and place can change in every frame. */
  private bindShafts(): void {
    const { uniforms } = this.mist;
    const lights = this.shadows?.lights ?? [];
    const maps = lights.map(({ shadow }) => shadow.map?.depthTexture ?? null);
    const ready = maps.length === 3 && maps.every((map) => map !== null);
    uniforms.uShafts!.value = ready ? 1 : 0;
    maps.forEach((map, i) => {
      uniforms[`uShaft${i}`]!.value = ready ? map : null;
      (uniforms.uShaftMatrix!.value[i] as Matrix4).copy(lights[i]!.shadow.matrix);
    });
  }
}

/** Exact texels only: a blend of two distances is the distance of nothing. */
function halfTarget(name: string, count = 1): WebGLRenderTarget {
  const target = new WebGLRenderTarget(1, 1, {
    count,
    type: HalfFloatType,
    format: RGBAFormat,
    minFilter: NearestFilter,
    magFilter: NearestFilter,
    depthBuffer: false,
  });
  target.textures.forEach((texture, i) => (texture.name = `fx-${name}-${i}`));
  return target;
}

function pass(name: string, fragmentShader: string, uniforms: Record<string, IUniform>): RawShaderMaterial {
  return new RawShaderMaterial({
    name,
    glslVersion: GLSL3,
    vertexShader: FX_VERTEX,
    fragmentShader,
    uniforms,
    blending: NoBlending,
    depthTest: false,
    depthWrite: false,
  });
}
