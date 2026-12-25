import {
  ClampToEdgeWrapping,
  DataTexture,
  FloatType,
  HalfFloatType,
  LinearFilter,
  LinearMipmapLinearFilter,
  NearestFilter,
  RGBAFormat,
  type Texture,
  type WebGLRenderer,
  WebGLRenderTarget,
} from 'three';
import { NOISE_GLSL } from './glsl';
import { type MountainForm, mountainForm } from './IcelandTerrain';
import { drawPass, passMaterial, warmUp } from './ProceduralTextures';

/** Square of ground that the maps cover, in metres. */
export const EROSION_AREA = { x: 0, z: -20, size: 1240 };
const GRID = 384;

export interface ErosionMaps {
  /** r = metres to add to the ground, g = where snow gathers (-1 rib or wall, 1 gully floor or ledge). */
  readonly relief: Texture;
  /** rg = world normal x and z, b = where snow gathers, a = open sky share. */
  readonly surface: Texture;
  dispose(): void;
}

/*
 * Water and frost cut gullies that run straight down a slope. This filter adds stripes whose
 * direction follows the local slope, octave by octave, so that small gullies branch from big ones.
 */
const BASE_GLSL = /* glsl */ `
precision highp float;
precision highp int;
in vec2 vUv;
out vec4 outColor;
uniform sampler2D tBase;
uniform float uSize;
${NOISE_GLSL}
/* Smooth height (x), ruggedness (y) and lava steps (z) from a coarse grid with a cubic B-spline. */
vec3 baseForm( vec2 uv ) {
  vec2 grid = vec2( textureSize( tBase, 0 ) );
  vec2 p = uv * grid - 0.5;
  ivec2 i = ivec2( floor( p ) );
  vec2 f = p - vec2( i );
  vec4 wx = vec4( pow( 1.0 - f.x, 3.0 ), 3.0 * f.x * f.x * f.x - 6.0 * f.x * f.x + 4.0, -3.0 * f.x * f.x * f.x + 3.0 * f.x * f.x + 3.0 * f.x + 1.0, f.x * f.x * f.x ) / 6.0;
  vec4 wy = vec4( pow( 1.0 - f.y, 3.0 ), 3.0 * f.y * f.y * f.y - 6.0 * f.y * f.y + 4.0, -3.0 * f.y * f.y * f.y + 3.0 * f.y * f.y + 3.0 * f.y + 1.0, f.y * f.y * f.y ) / 6.0;
  vec3 sum = vec3( 0.0 );
  for ( int y = 0; y < 4 * uOne; y ++ ) for ( int x = 0; x < 4 * uOne; x ++ ) {
    ivec2 at = clamp( i + ivec2( x - 1, y - 1 ), ivec2( 0 ), ivec2( grid ) - 1 );
    sum += wx[ x ] * wy[ y ] * texelFetch( tBase, at, 0 ).rgb;
  }
  return sum;
}
float baseHeight( vec2 uv ) { return baseForm( uv ).x; }`;

/** rg = slope of the bare peaks, in metres of rise for each metre east and south. */
const FLOW_FRAGMENT = /* glsl */ `
${BASE_GLSL}
void main() {
  float e = 3.0 / uSize;
  outColor = vec4( vec2(
    baseHeight( vUv + vec2( e, 0.0 ) ) - baseHeight( vUv - vec2( e, 0.0 ) ),
    baseHeight( vUv + vec2( 0.0, e ) ) - baseHeight( vUv - vec2( 0.0, e ) )
  ) / 6.0, 0.0, 1.0 );
}`;

const RELIEF_FRAGMENT = /* glsl */ `
${BASE_GLSL}
uniform sampler2D tFlow;
/*
 * Couloirs: noise averaged along the path that water takes down the face. What stays is long,
 * thin, and always points downhill. x = wide couloirs, y = narrow runnels, both about -1 to 1.
 */
vec2 couloirs( vec2 p ) {
  const float STEP = 4.5;
  vec2 cells = vec2( 27.0, 10.5 );
  vec2 sum = vec2( 0.0 );
  float total = 0.0;
  for ( int side = -1; side <= 1 * uOne; side += 2 ) {
    vec2 q = p;
    vec2 last = vec2( 0.0 );
    for ( int s = 0; s < 22 * uOne; s ++ ) {
      vec2 g = textureLod( tFlow, q / uSize, 0.0 ).xy;
      // Stop at a crest or a valley floor, where the slope turns around.
      if ( dot( g, g ) < 1e-5 || dot( g, last ) < 0.0 ) break;
      last = g;
      float w = 1.0 - float( s * s ) / 484.0;
      sum += w * vec2( tileNoise( q / cells.x, ivec2( 4096 ), 61 ), tileNoise( q / cells.y, ivec2( 4096 ), 62 ) );
      total += w;
      // Look half a step ahead. Full steps jump from bank to bank of a narrow valley and leave ripples.
      vec2 ahead = textureLod( tFlow, ( q + float( side ) * normalize( g ) * STEP * 0.5 ) / uSize, 0.0 ).xy;
      if ( dot( ahead, ahead ) < 1e-5 || dot( ahead, g ) <= 0.0 ) break;
      q += float( side ) * normalize( ahead ) * STEP;
    }
  }
  if ( total < 0.5 ) return vec2( 0.0 );
  // Longer averages are flatter. Scale each one back to the same strength.
  vec2 signal = sum / total / 0.30 * sqrt( max( vec2( total * STEP ) / cells, 1.0 ) );
  return signal / sqrt( 1.0 + signal * signal );
}
vec3 gullies( vec2 p, vec2 dir, int seed ) {
  ivec2 i = ivec2( floor( p ) );
  vec2 f = p - vec2( i );
  vec3 sum = vec3( 0.0 );
  float total = 0.0;
  for ( int y = -1; y <= 2 * uOne; y ++ ) for ( int x = -1; x <= 2 * uOne; x ++ ) {
    ivec2 o = ivec2( x, y );
    vec2 r = f - vec2( o ) - ( hash22( i + o + 4096 + seed * 57 ) - 0.5 ) * 0.8;
    float w = exp( -2.0 * dot( r, r ) );
    float phase = 6.2831853 * dot( r, dir );
    sum += vec3( cos( phase ), -sin( phase ) * dir ) * w;
    total += w;
  }
  return sum / total;
}
const float STRIPES = 2.3; // gullies across one cell, so each is longer than it is wide
void main() {
  vec3 form = baseForm( vUv );
  float h = form.x;
  // Gabbro is cut deep. Lava walls and old hills keep their own broad shapes.
  float rugged = form.y;
  vec2 grad = textureLod( tFlow, vUv, 0.0 ).xy;
  float steep = length( grad );
  vec2 across = steep > 1e-4 ? vec2( -grad.y, grad.x ) / steep : vec2( 0.0 );
  vec2 p = vUv * uSize;
  float reach = smoothstep( 2.0, 34.0, h );
  float bite = reach * smoothstep( 0.12, 0.75, steep );
  float cell = 118.0;
  float amp = 8.5 * rugged;
  float delta = 0.0;
  float gully = 0.0;
  float weight = 0.0;
  vec2 slope = grad;
  for ( int i = 0; i < 5 * uOne; i ++ ) {
    vec3 g = gullies( p / cell, across * STRIPES, i );
    delta += amp * bite * g.x;
    slope += amp * bite * g.yz * 6.2831853 / cell * 0.55;
    across = vec2( -slope.y, slope.x ) / max( length( slope ), 1e-4 );
    float share = i < 2 ? 1.0 : i == 2 ? 0.6 : 0.3;
    gully -= share * g.x;
    weight += share;
    cell *= 0.5;
    amp *= 0.47;
  }
  vec2 runs = couloirs( p );
  delta -= bite * mix( 0.45, 1.0, rugged ) * ( 3.4 * runs.x + 1.1 * runs.y );
  // Lava flows lie on each other in level sheets. Each one ends in a wall (riser) with a ledge on top
  // (tread). The ledges hold snow, and the walls break the couloirs. Sheets differ in depth and reach.
  float at = h + delta;
  float lie = at / 9.5 + 0.9 * tileNoise( p / 130.0, ivec2( 4096 ), 71 ) + 0.16 * tileNoise( p / 27.0, ivec2( 4096 ), 72 ) + 0.2 * sin( at * 0.2 );
  float sheet = floor( lie );
  float part = lie - sheet;
  float tread = smoothstep( 0.04, 0.16, part ) * ( 1.0 - smoothstep( 0.40, 0.58, part ) );
  float riser = smoothstep( 0.50, 0.64, part ) * ( 1.0 - smoothstep( 0.90, 1.0, part ) );
  float whole = smoothstep( -0.42, 0.18, tileNoise( p / 64.0 + vec2( sheet * 7.3, 0.0 ), ivec2( 4096 ), 73 ) );
  float bench = ( 0.4 * part + 0.6 * smoothstep( 0.46, 0.94, part ) - part ) * 9.5;
  delta += bite * bench * mix( 0.22, 0.62, form.z ) * whole;
  // Lava walls and worn hills have few couloirs, and no two are equally wide. Gabbro keeps its own.
  float calm = max( form.z, 1.0 - smoothstep( 0.36, 0.85, rugged ) );
  float region = tileNoise( p / 92.0, ivec2( 4096 ), 74 );
  float snap = tileNoise( p / 21.0 + vec2( sheet * 3.7, 0.0 ), ivec2( 4096 ), 75 );
  runs -= calm * vec2( 0.52 + 0.9 * region, 0.30 + 0.6 * region );
  float unbroken = 1.0 - mix( 0.30, 0.78, calm ) * riser * whole * smoothstep( -0.2, 0.35, snap );
  float signal = ( 0.30 * gully / weight + 0.42 * runs.x + 0.38 * runs.y ) * unbroken;
  signal += calm * whole * ( 0.46 * tread * smoothstep( -0.5, 0.15, 0.45 * snap + 0.8 * region ) - 0.24 * riser );
  outColor = vec4( delta, signal * bite, h + delta, 1.0 );
}`;

const SURFACE_FRAGMENT = /* glsl */ `
precision highp float;
in vec2 vUv;
out vec4 outColor;
uniform int uOne;
uniform sampler2D tRelief;
uniform float uSize;
float heightAt( vec2 uv ) { return textureLod( tRelief, uv, 0.0 ).b; }
void main() {
  float texel = 1.0 / float( textureSize( tRelief, 0 ).x );
  float span = 2.0 * texel * uSize;
  vec3 n = normalize( vec3(
    heightAt( vUv - vec2( texel, 0.0 ) ) - heightAt( vUv + vec2( texel, 0.0 ) ),
    span,
    heightAt( vUv - vec2( 0.0, texel ) ) - heightAt( vUv + vec2( 0.0, texel ) )
  ) );
  float h = heightAt( vUv );
  float open = 0.0;
  for ( int a = 0; a < 12 * uOne; a ++ ) {
    float angle = 6.2831853 * ( float( a ) + 0.5 ) / 12.0;
    vec2 dir = vec2( cos( angle ), sin( angle ) );
    float horizon = 0.0;
    for ( int s = 1; s <= 7 * uOne; s ++ ) {
      float far = 2.2 * pow( 1.85, float( s ) );
      horizon = max( horizon, ( heightAt( vUv + dir * far / uSize ) - h ) / far );
    }
    open += 1.0 - horizon / sqrt( 1.0 + horizon * horizon );
  }
  outColor = vec4( n.xz, texture( tRelief, vUv ).g, open / 12.0 );
}`;

export function bakeErosion(renderer: WebGLRenderer, size: number): ErosionMaps {
  const { x: cx, z: cz, size: area } = EROSION_AREA;
  const forms = new Float32Array(GRID * GRID * 4);
  const form: MountainForm = { height: 0, rugged: 0, layered: 0 };
  for (let j = 0; j < GRID; j++) {
    const z = cz + ((j + 0.5) / GRID - 0.5) * area;
    for (let i = 0; i < GRID; i++) {
      const x = cx + ((i + 0.5) / GRID - 0.5) * area;
      // Only the peaks are eroded. The basin floor keeps its exact shape for walking.
      mountainForm(x, z, form);
      forms.set([form.height, form.rugged, form.layered], (j * GRID + i) * 4);
    }
  }
  const base = new DataTexture(forms, GRID, GRID, RGBAFormat, FloatType);
  base.minFilter = base.magFilter = NearestFilter;
  base.needsUpdate = true;

  const target = (mipmaps: boolean, edge = size) =>
    new WebGLRenderTarget(edge, edge, {
      type: HalfFloatType,
      depthBuffer: false,
      generateMipmaps: mipmaps,
      minFilter: mipmaps ? LinearMipmapLinearFilter : LinearFilter,
      magFilter: LinearFilter,
      wrapS: ClampToEdgeWrapping,
      wrapT: ClampToEdgeWrapping,
      anisotropy: mipmaps ? Math.min(8, renderer.capabilities.getMaxAnisotropy()) : 1,
    });
  const flow = target(false, GRID);
  const flowPass = passMaterial(FLOW_FRAGMENT, { tBase: { value: base }, uSize: { value: area } });
  const relief = target(false);
  const reliefPass = passMaterial(RELIEF_FRAGMENT, { tBase: { value: base }, tFlow: { value: flow.texture }, uSize: { value: area } });
  const surface = target(true);
  const surfacePass = passMaterial(SURFACE_FRAGMENT, { tRelief: { value: relief.texture }, uSize: { value: area } });
  warmUp(renderer, relief, [flowPass, reliefPass, surfacePass]);
  drawPass(renderer, flow, flowPass);
  drawPass(renderer, relief, reliefPass);
  drawPass(renderer, surface, surfacePass);
  flowPass.dispose();
  flow.dispose();
  reliefPass.dispose();
  surfacePass.dispose();
  base.dispose();

  return {
    relief: relief.texture,
    surface: surface.texture,
    dispose() {
      relief.dispose();
      surface.dispose();
    },
  };
}
