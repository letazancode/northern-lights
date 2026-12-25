import {
  BufferAttribute,
  BufferGeometry,
  DataTexture,
  type FogExp2,
  HalfFloatType,
  type IUniform,
  LinearFilter,
  Matrix4,
  Mesh,
  type Object3D,
  PerspectiveCamera,
  Plane,
  Scene,
  ShaderMaterial,
  type Texture,
  UniformsLib,
  UniformsUtils,
  Vector3,
  Vector4,
  type WebGLRenderer,
  WebGLRenderTarget,
} from 'three';
import { CLIMATE_ATMO_GLSL, type ClimateUniforms } from '../engine/LightTransport';
import { DepthFirst } from '../engine/PostPipeline';
import { SKY_REFLECTION_GLSL, type SkyUniforms } from './AuroraSky';
import { TILE } from './ProceduralTextures';

/** Things on this layer are drawn in the main view only, never in the lagoon mirror. */
export const DETAIL_LAYER = 1;

/** The mirror sees a little past the screen edge, so that ripples can bend the view outward. */
const OVERSCAN = 1.12;

export const MIRROR_GLSL = /* glsl */ `
uniform sampler2D tMirror;
uniform mat4 uMirror;
vec3 mirrorTap( vec3 at, vec3 ray ) {
  ray.y = max( ray.y, 0.004 );
  vec4 clip = uMirror * vec4( at + ray * 260.0, 1.0 );
  return texture2D( tMirror, clamp( clip.xy / clip.w, 0.002, 0.998 ) ).rgb;
}
/*
 * The mirror image seen through a surface with a given slope. Waves too small for a pixel
 * are 'spread': they smear light up and down, which draws the tall columns under a light.
 * The loop is 'reflect' and nine even steps, written with the fewest instructions that give the same bits.
 */
vec3 mirrorView( vec3 at, vec3 fromEye, vec2 slope, float spread ) {
  vec2 ahead = normalize( fromEye.xz );
  vec3 twice = 2.0 * fromEye;
  vec2 tilt = -spread * ahead;
  vec3 sum = vec3( 0.0 );
  float total = 0.0;
  for ( float t = -2.0; t < 2.25; t += 0.5 ) {
    float w = exp( -0.5 * t * t );
    vec2 s = tilt * t - slope;
    vec3 n = normalize( vec3( s.x, 1.0, s.y ) );
    sum += w * mirrorTap( at, fromEye - dot( n, twice ) * n );
    total += w;
  }
  return sum / total;
}
/*
 * One sheet of water covers the lagoon and the wet sand. Each of them draws a share of it, and both
 * use the functions below, so that nothing changes where one takes over from the other.
 */
const float CALM_SPREAD = 0.00245; // waves too small to see on still water
const float CALM_F0 = 0.02;
float waterFresnel( vec3 toEye, vec2 slope, float spread, float f0 ) {
  // Far waves hide their own back sides, so grazing light is weaker than on flat glass.
  float facing = max( dot( normalize( vec3( -slope.x, 1.0, -slope.y ) ), toEye ), 0.0 ) + spread * 0.55;
  return f0 + ( 1.0 - f0 ) * pow( 1.0 - min( facing, 1.0 ), 5.0 );
}
/* Share of the sheet that the lagoon mesh draws. It is 0 at the waterline. */
float lagoonShare( float depth ) { return smoothstep( 0.0, 0.08, depth ); }
/*
 * Share that the sand below the water draws. The lagoon then covers the sand, and the two reflections
 * together are exactly one: ( 1 - F * bed ) * ( 1 - F * lagoon ) = 1 - F.
 */
float bedShare( float depth, float fresnel ) {
  float lagoon = lagoonShare( depth );
  return ( 1.0 - lagoon ) / max( 1.0 - lagoon * fresnel, 0.001 );
}
`;

const VERTEX = /* glsl */ `
attribute float depth;
varying vec3 vWorld;
varying float vDepth;
#include <fog_pars_vertex>
void main() {
  vWorld = position;
  vDepth = depth;
  vec4 mvPosition = viewMatrix * vec4( position, 1.0 );
  gl_Position = projectionMatrix * mvPosition;
  #include <fog_vertex>
}`;

/** Where foam may lie. Metres of water, north end of the beach on z, and metres around a berg. */
export const FOAM = { depth: 0.14, beach: 22, collar: 1.2 } as const;

/** Froth at the edge of the water. Needs uClock and the hash and noise of the sky code. */
const FOAM_GLSL = /* glsl */ `
/* Round bubbles with clear water between them, 0 to 1. Most cells of the grid hold one, and each has its own size. */
float bubbles( vec2 p, float fill ) {
  ivec2 cell = ivec2( floor( p ) );
  vec2 f = p - vec2( cell );
  float sum = 0.0;
  for ( int j = -1; j <= 1; j ++ ) for ( int i = -1; i <= 1; i ++ ) {
    ivec2 o = ivec2( i, j );
    float size = 0.16 + 0.34 * skyHash( cell + o + 389 );
    vec2 r = vec2( o ) + vec2( skyHash( cell + o + 71 ), skyHash( cell + o + 733 ) ) - f;
    float d = length( r ) / size;
    // Light gathers on the rim of a bubble, and its middle is thin.
    sum = max( sum, step( skyHash( cell + o + 157 ), fill ) * ( 1.0 - smoothstep( 0.80, 1.05, d ) ) * ( 0.45 + 0.55 * d * d ) );
  }
  return sum;
}
/* Broken froth, 0 to 1: rafts of bubbles of a few mm and cm that thin out into single ones. 'pixel' is metres of water. */
float froth( vec2 p, float much, float pixel ) {
  if ( much < 0.01 ) return 0.0;
  float t = uClock;
  p += 0.10 * ( vec2( skyGrain( p.x * 1.7 + 0.06 * t, p.y * 1.7, 91 ), skyGrain( p.x * 1.7, p.y * 1.7 - 0.05 * t, 92 ) ) - 0.5 );
  float torn = 0.45 * skyGrain( p.x * 2.3 + 0.04 * t, p.y * 2.3, 95 ) + 0.35 * skyGrain( p.x * 7.1, p.y * 7.1 - 0.09 * t, 96 ) + 0.20 * skyGrain( p.x * 19.0, p.y * 19.0, 98 );
  float raft = much * smoothstep( 0.62 - 0.30 * much, 0.86 - 0.24 * much, torn );
  float haze = 0.38 * raft;
  float fade = smoothstep( 0.006, 0.030, pixel );
  if ( raft <= 0.0 || fade >= 1.0 ) return haze;
  float fine = max( bubbles( p * 26.0, 0.35 + 0.60 * raft ), 0.75 * bubbles( p * 61.0 + 3.7, 0.45 + 0.55 * raft ) );
  return mix( raft * ( 0.22 + 0.78 * fine ), haze, fade );
}
/*
 * How much foam lies here. Each lap climbs the sand of the south beach and falls back at its own time along the shore,
 * and a narrow collar frets at the ice. Open water has none: 0 from ${FOAM.depth.toFixed(2)} m of depth, 0 north of the beach, and 0 from
 * ${FOAM.collar.toFixed(1)} m around a berg. 'ice' is the distance to the edge of the nearest berg in metres, negative inside.
 */
float foamAmount( vec2 p, float depth, float ice ) {
  bool swash = depth < ${FOAM.depth.toFixed(2)} && p.y > ${FOAM.beach.toFixed(1)};
  if ( ! swash && ice >= ${FOAM.collar.toFixed(1)} ) return 0.0;
  float t = uClock;
  float wander = skyGrain( p.x * 0.09, p.y * 0.09, 93 );
  float lap = 0.5 + 0.5 * sin( 0.62 * t + 13.0 * wander + 2.5 * skyGrain( p.x * 0.4, p.y * 0.4, 94 ) );
  float edge = 0.0;
  if ( swash ) {
    // A line where the lap turns, and a thin wash that it leaves behind. Both follow the depth, so both follow the shore.
    float reach = mix( 0.010, 0.034, lap );
    float front = smoothstep( 0.35 * reach, 0.75 * reach, depth ) * ( 1.0 - smoothstep( 0.80 * reach, 1.35 * reach, depth ) );
    float wash = 0.35 * ( 1.0 - smoothstep( 0.02, ${FOAM.depth.toFixed(2)}, depth ) ) * lap;
    edge = max( ( 0.50 + 0.30 * lap ) * front, wash ) * smoothstep( ${FOAM.beach.toFixed(1)}, ${(FOAM.beach + 4).toFixed(1)}, p.y );
  }
  float grip = 0.18 + 0.50 * lap + 0.50 * skyGrain( p.x * 1.1, p.y * 1.1, 99 ); // never past the collar: 0.18 + 0.5 + 0.5 < ${FOAM.collar.toFixed(1)}
  float ring = ( 0.30 + 0.20 * lap ) * ( 1.0 - smoothstep( 0.0, grip, max( ice, -0.5 * ice ) ) ); // it fades under the ice too
  float stretch = smoothstep( 0.22, 0.62, skyGrain( p.x * 0.17 + 0.011 * t, p.y * 0.17, 97 ) );
  // It starts from nothing at the waterline, where the sand takes over the sheet of water.
  return max( edge, ring ) * stretch * smoothstep( 0.0, 0.008, depth );
}
`;

const FRAGMENT = (climate: boolean) => /* glsl */ `
varying vec3 vWorld;
varying float vDepth;
#include <common>
#include <fog_pars_fragment>
uniform sampler2D tRipples;
uniform float uClock;
uniform vec3 uAuroraLight;
uniform vec4 uBergs[ BERGS ]; // x, z, waterline radius, unused
${SKY_REFLECTION_GLSL}
${climate ? CLIMATE_ATMO_GLSL : ''}
${MIRROR_GLSL}
${FOAM_GLSL}
vec4 ripple( vec2 p, float scale, vec2 drift, mat2 turn ) {
  vec4 r = texture2D( tRipples, ( turn * p * scale + drift ) );
  return vec4( r.xy * turn, max( r.zw - r.xy * r.xy, 0.0 ) );
}

void main() {
  vec3 fromEye = normalize( vWorld - cameraPosition );
  vec2 p = vWorld.xz;
  float pixel = max( length( dFdx( p ) ), length( dFdy( p ) ) );
  if ( vDepth <= 0.0 ) discard;

  // Wind lanes: ruffled patches slide over glassy, sheltered water.
  float t = uClock;
  float lane = sin( p.x * 0.021 + p.y * 0.034 + t * 0.021 + 1.6 * sin( p.x * 0.011 - p.y * 0.017 + 2.0 ) )
    + 0.6 * sin( p.x * -0.043 + p.y * 0.019 - t * 0.017 + 1.2 * sin( p.y * 0.031 + t * 0.013 ) );
  float wind = mix( 0.20, 1.0, smoothstep( -0.7, 1.3, lane ) );
  // Shallow water near the sand lies still.
  wind *= smoothstep( 0.0, 0.65, vDepth );

  mat2 turnA = mat2( 0.906, 0.423, -0.423, 0.906 );
  mat2 turnB = mat2( 0.643, -0.766, 0.766, 0.643 );
  vec4 a = ripple( p, ${(1 / TILE.ripples).toFixed(4)}, vec2( 0.041, 0.028 ) * t, turnA );
  vec4 b = ripple( p, ${(0.43 / TILE.ripples).toFixed(4)}, vec2( -0.017, 0.022 ) * t, turnB );
  vec4 c = ripple( p, ${(0.094 / TILE.ripples).toFixed(4)}, vec2( 0.0045, 0.0032 ) * t, turnA );

  float collar = 0.0;
  float ice = 100.0;
  for ( int i = 0; i < BERGS; i ++ ) {
    float d = distance( p, uBergs[ i ].xy ) - uBergs[ i ].z;
    float near = 1.0 - smoothstep( 0.0, 3.2, d );
    collar = max( collar, near );
    ice = min( ice, d );
  }
  wind *= 1.0 - 0.55 * collar;

  vec2 slope = ( a.xy * 0.42 + b.xy * 0.40 + c.xy * 0.30 ) * wind;
  vec2 lost = ( a.zw * 0.176 + b.zw * 0.16 + c.zw * 0.09 ) * wind * wind;
  float spread = sqrt( max( lost.x, lost.y ) + CALM_SPREAD * CALM_SPREAD );

  vec3 n = normalize( vec3( -slope.x, 1.0, -slope.y ) );
  float fresnel = waterFresnel( -fromEye, slope, spread, CALM_F0 );
  vec3 mirror = mirrorView( vWorld, fromEye, slope, spread );

  // What the water itself sends back: cold, dark, slightly green under the aurora.
  float path = vDepth / max( -refract( fromEye, n, 0.75 ).y, 0.25 ) + vDepth;
  vec3 clear = exp( -path * vec3( 1.25, 0.62, 0.52 ) );
  vec3 deep = vec3( 0.0012, 0.0033, 0.0052 ) + uAuroraLight * vec3( 0.0012, 0.0024, 0.0030 );
  vec3 body = deep * ( 1.0 - clear.g );
  body *= 1.0 - 0.75 * collar * collar;

  vec3 color = mirror * fresnel + body * ( 1.0 - fresnel );
  float through = ( 1.0 - fresnel ) * dot( clear, vec3( 0.2, 0.45, 0.35 ) );
  // The color already carries its cover, so fog must carry it too. Else fog draws the edge of the mesh.
  gl_FragColor = vec4( color, 1.0 - through ) * lagoonShare( vDepth );
  float foam = 0.62 * froth( p + 0.5 * slope, foamAmount( p, vDepth, ice ), pixel );
  if ( foam > 0.0 ) {
    // Bubbles scatter the light of the night. They are gray, never white.
    vec3 bubbly = ${climate
      ? '0.60 * ( 0.31831 * ( uMoonColor * uMoonDir.y + 0.5 * ( uAuroraLobeColor0 + uAuroraLobeColor1 ) ) + 1.2 * uSkyBounceColor )'
      : 'vec3( 0.034, 0.045, 0.058 ) + uAuroraLight * vec3( 0.010, 0.026, 0.026 )'};
    gl_FragColor = mix( gl_FragColor, vec4( bubbly, 1.0 ), foam );
  }
  ${climate
    ? `if ( gl_FragColor.a > 0.0 ) gl_FragColor.rgb = gl_FragColor.a * icelandHeightFog( gl_FragColor.rgb / gl_FragColor.a, vWorld, cameraPosition, uAuroraLight );`
    : `#if defined( USE_FOG ) && defined( FOG_EXP2 )
    float haze = 1.0 - exp( -fogDensity * fogDensity * vFogDepth * vFogDepth );
    gl_FragColor.rgb = mix( gl_FragColor.rgb, fogColor * gl_FragColor.a, haze );
  #endif`}
}`;

export interface MirrorUniforms {
  readonly tMirror: IUniform<Texture>;
  readonly uMirror: IUniform<Matrix4>;
  [name: string]: IUniform;
}

export interface LagoonOptions {
  /** `LightTransport.uniforms`. The water then lies in the same valley mist as the ground, in place of the scene fog. */
  readonly climate?: ClimateUniforms;
}

/** The lagoon surface and the mirror image that it shares with wet sand. */
export class LagoonWater {
  readonly mesh: Mesh<BufferGeometry, ShaderMaterial>;
  readonly mirror: MirrorUniforms;

  private readonly target: WebGLRenderTarget;
  private readonly blank = new DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1);
  private readonly eye = new PerspectiveCamera();

  constructor(
    surface: { position: Float32Array; depth: Float32Array; index: Uint32Array },
    ripples: Texture,
    sky: SkyUniforms,
    shared: { uClock: IUniform<number>; uAuroraLight: IUniform },
    bergs: readonly { x: number; z: number; radius: number }[],
    { climate }: LagoonOptions = {},
  ) {
    this.blank.needsUpdate = true;
    this.target = new WebGLRenderTarget(1, 1, {
      type: HalfFloatType,
      minFilter: LinearFilter,
      magFilter: LinearFilter,
      generateMipmaps: false,
    });
    this.mirror = { tMirror: { value: this.blank }, uMirror: { value: new Matrix4() } };

    const geometry = new BufferGeometry();
    geometry.setAttribute('position', new BufferAttribute(surface.position, 3));
    geometry.setAttribute('depth', new BufferAttribute(surface.depth, 1));
    geometry.setIndex(new BufferAttribute(surface.index, 1));
    const material = new ShaderMaterial({
      name: 'lagoon',
      defines: { BERGS: bergs.length },
      uniforms: {
        ...(climate ?? UniformsUtils.clone(UniformsLib.fog)),
        ...sky,
        ...this.mirror,
        ...shared,
        tRipples: { value: ripples },
        uBergs: { value: bergs.map((b) => new Vector4(b.x, b.z, b.radius, 0)) },
      },
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT(!!climate),
      transparent: true,
      premultipliedAlpha: true,
      depthWrite: false,
      fog: !climate,
    });
    this.mesh = new Mesh(geometry, material);
    this.mesh.layers.set(DETAIL_LAYER);
    this.mesh.renderOrder = 5;
    this.eye.layers.set(0);
    this.eye.matrixAutoUpdate = false;
    this.eye.matrixWorldAutoUpdate = false;
  }

  /** Starts every scene program at once, for a float target. One by one at first sight takes much longer. */
  prepare(renderer: WebGLRenderer, root: Object3D, fog: FogExp2): void {
    const scene = new Scene();
    scene.fog = fog;
    scene.add(root);
    const before = renderer.getRenderTarget();
    renderer.setRenderTarget(this.target);
    this.eye.layers.enable(DETAIL_LAYER);
    renderer.compile(scene, this.eye);
    this.eye.layers.set(0);
    renderer.setRenderTarget(before);
    scene.remove(root);
  }

  /** Pixels of the mirror image. It should have the shape of the view. */
  setReflectionSize(width: number, height: number): void {
    if (width === this.target.width && height === this.target.height) return;
    this.target.setSize(width, height);
    // The new target is empty until the next mirror pass.
    this.mirror.tMirror.value = this.blank;
  }

  getReflectionBufferSize(): [width: number, height: number] {
    return [this.target.width, this.target.height];
  }

  /** Draws the world as seen from below the surface. Must run before the main view. */
  renderMirror(renderer: WebGLRenderer, scene: Scene, camera: PerspectiveCamera): void {
    // Looking so high that no water or wet sand is in view.
    if (Math.asin(camera.getWorldDirection(forward).y) - (camera.fov * Math.PI) / 360 > 0.03) return;

    const { eye } = this;
    // Mirror the camera in y = 0. Flipping its own x axis as well keeps triangles facing the right way.
    eye.matrixWorld.multiplyMatrices(FLIP_Y, camera.matrixWorld).multiply(FLIP_X);
    eye.matrixWorldInverse.copy(eye.matrixWorld).invert();
    eye.matrixWorld.decompose(eye.position, eye.quaternion, eye.scale);
    eye.projectionMatrix.copy(camera.projectionMatrix);
    eye.projectionMatrix.elements[0]! /= OVERSCAN;
    eye.projectionMatrix.elements[5]! /= OVERSCAN;
    this.mirror.uMirror.value.copy(BIAS).multiply(eye.projectionMatrix).multiply(eye.matrixWorldInverse);

    // Slanted near plane at the water, so that the lagoon bed never shows (Lengyel 2005).
    plane.set(UP, -0.015).applyMatrix4(eye.matrixWorldInverse);
    clip.set(plane.normal.x, plane.normal.y, plane.normal.z, plane.constant);
    const m = eye.projectionMatrix.elements;
    corner.set((Math.sign(clip.x) + m[8]!) / m[0]!, (Math.sign(clip.y) + m[9]!) / m[5]!, -1, (1 + m[10]!) / m[14]!);
    clip.multiplyScalar(2 / clip.dot(corner));
    m[2] = clip.x;
    m[6] = clip.y;
    m[10] = clip.z + 1;
    m[14] = clip.w;
    eye.projectionMatrixInverse.copy(eye.projectionMatrix).invert();

    const before = renderer.getRenderTarget();
    // A texture cannot be read while it is drawn.
    this.mirror.tMirror.value = this.blank;
    DepthFirst.on(scene); // the mirror too shades only what it shows
    renderer.setRenderTarget(this.target);
    renderer.clear();
    renderer.render(scene, eye);
    renderer.setRenderTarget(before);
    this.mirror.tMirror.value = this.target.texture;
  }

  dispose(): void {
    this.target.dispose();
    this.blank.dispose();
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
  }
}

const FLIP_Y = new Matrix4().makeScale(1, -1, 1);
const FLIP_X = new Matrix4().makeScale(-1, 1, 1);
const BIAS = new Matrix4().set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1);
const UP = new Vector3(0, 1, 0);
const forward = new Vector3();
const plane = new Plane();
const clip = new Vector4();
const corner = new Vector4();
