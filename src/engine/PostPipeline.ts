import {
  BufferGeometry,
  type Camera,
  DepthTexture,
  GLSL3,
  HalfFloatType,
  type InstancedMesh,
  type IUniform,
  LessEqualDepth,
  type Material,
  Matrix4,
  Mesh,
  type MeshStandardMaterial,
  type Object3D,
  type PerspectiveCamera,
  type RawShaderMaterial,
  type Scene,
  ShaderLib,
  ShaderMaterial,
  type Side,
  type Texture,
  UnsignedIntType,
  Vector2,
  Vector3,
  Vector4,
  type WebGLRenderer,
  WebGLRenderTarget,
} from 'three';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { AwakeningOverlayPass, type AwakeningOverlayState } from './AwakeningIntro';
import type { ScreenSpaceFX } from './ScreenSpaceFX';
import { copyBalls, trianglesOf } from '../world/AssetKit';

// Bytes per pixel of the half-float colour and 24-bit depth buffers.
const COLOR_BYTES = 8;
const DEPTH_BYTES = 4;

/** `knee` is the width of the soft start above the threshold. */
const BLOOM = { strength: 0.18, radius: 0.6, threshold: 1, knee: 0.5 };
/** The brightest that one pixel may be for the glow. The aurora stays under it. One pixel over it grew into a round lamp. */
export const GLOW_MOST = 2.5;
/**
 * The most pixels that the glow starts from: 1440p. The glow is wide and soft, so at 4K more of them show nothing and cost more than twice as much.
 * Counted in pixels and not along an edge, so that a tall phone is not cut down for its height.
 */
const GLOW_PIXELS = 2560 * 1440;

/** Where highlights start to bend, how slowly they rise after that, unsharp mask, vignette. */
const FINISH = { knee: 0.95, shoulder: 1.5, sharpen: 0.15, vignette: 0.16 } as const;
const GRAIN = 1;
/** Patterns of grain in each second of the scene, and how many there are. */
const GRAIN_RATE = 60;
const GRAIN_FRAMES = 64;

/**
 * Eyes in the dark. AgX prints everything under 0.002 as black, and dark basalt in the shade of the moon gives less.
 * `gain` lifts such light by up to 1 + gain, half gone at about 0.4 `level` and small on moonlit things, and
 * `pale` takes some colour out of it. The curve always rises, so no texture is lost. The sky is left alone.
 * Moonlit black sand gives about 0.006. With a `level` of 0.01 it got twice its light and looked like pale blue mud.
 */
export const SHADE = { gain: 6, level: 0.005, pale: 0.5 } as const;
/** Share of the lift for the grain of far land, which the air already lights, from 40 m to 300 m. */
const FAR_SHADE = 0.35;

/** The pattern for one moment of the scene. The same moment always has the same grain. */
export const grainFrame = (time: number): number => Math.floor(Math.max(0, time) * GRAIN_RATE) % GRAIN_FRAMES;

const FINISH_HEAD = /* glsl */ `
uniform sampler2D tGlow;
uniform highp sampler2D tDepth;
uniform vec2 uLens; // near, far
uniform vec4 uFinish; // knee, shoulder, unsharp mask, vignette
uniform vec2 uGrain; // strength, frame
uniform vec4 uShade; // gain, level, pale, 1 when alpha holds the share of the view that passes the eyelids
in vec2 vUv;
layout( location = 0 ) out highp vec4 pc_fragColor;

float finishLuma( vec3 c ) { return dot( c, vec3( 0.2126, 0.7152, 0.0722 ) ); }
/* Highlights bend on their brightness alone, so a strong green stays the same green. */
vec3 finishKnee( vec3 c ) {
	float l = finishLuma( c );
	return l > uFinish.x ? c * ( ( uFinish.x + uFinish.y * log( 1.0 + ( l - uFinish.x ) / uFinish.y ) ) / l ) : c;
}
float finishDistance( float d ) { return uLens.x * uLens.y / ( uLens.y - d * ( uLens.y - uLens.x ) ); }
/*
 * What only the ground gets. The sky keeps its soft light and its stars. Both steps look at the same five depths, so each is read once.
 *
 * First an unsharp mask. It never looks over an outline, and it never makes a pixel brighter or darker than its neighbours
 * already are, so no halo can grow. Then a lift for dark ground. Outlines against the sky get half of it, so that no
 * bright line grows there. 'seen' is the share of the view that passes the eyelids.
 */
vec3 finishGround( vec3 c, float seen ) {
	ivec2 last = textureSize( tDepth, 0 ) - 1;
	ivec2 here = min( ivec2( gl_FragCoord.xy ), last );
	float d = texelFetch( tDepth, here, 0 ).r;
	if ( d >= 1.0 ) return c;
	float z = finishDistance( d );
	float l = finishLuma( c );
	float middle = l / ( 1.0 + l );
	float low = middle;
	float high = middle;
	float sum = 0.0;
	float count = 0.0;
	float rim = 1.0;
	for ( int k = 0; k < 4; k ++ ) {
		ivec2 o = k < 2 ? ivec2( k * 2 - 1, 0 ) : ivec2( 0, k * 2 - 5 );
		ivec2 at = clamp( here + o, ivec2( 0 ), last );
		float beside = texelFetch( tDepth, at, 0 ).r;
		if ( beside >= 1.0 ) rim = 0.5;
		if ( abs( finishDistance( beside ) - z ) > 0.04 * z + 0.03 ) continue;
		float n = max( finishLuma( texelFetch( tDiffuse, at, 0 ).rgb ), 0.0 );
		n = n / ( 1.0 + n );
		low = min( low, n );
		high = max( high, n );
		sum += n;
		count += 1.0;
	}
	if ( ! ( count < 1.0 || l < 0.00001 ) ) {
		float crisp = clamp( middle + uFinish.z * ( middle - sum / count ), low, high );
		c *= crisp / ( 1.0 - crisp ) / l;
		l = finishLuma( c );
	}
	float dark = 1.0 / ( 1.0 + l / uShade.y );
	dark *= dark * rim * mix( 1.0, ${FAR_SHADE.toFixed(2)}, smoothstep( 40.0, 300.0, z ) );
	dark *= mix( 1.0, clamp( seen, 0.0, 1.0 ), uShade.w );
	return mix( c, vec3( l ), uShade.z * dark ) * ( 1.0 + uShade.x * dark );
}
float finishNoise( vec2 p ) { return fract( 52.9829189 * fract( dot( p, vec2( 0.06711056, 0.00583715 ) ) ) ); }
/* Two even noises make a triangle from -1 to 1, which hides every step of an 8-bit screen. */
vec3 finishGrain() {
	vec2 p = gl_FragCoord.xy + 5.588238 * uGrain.y;
	vec3 a = vec3( finishNoise( p ), finishNoise( p + vec2( 47.0, 17.0 ) ), finishNoise( p + vec2( 13.0, 71.0 ) ) );
	vec3 b = vec3( finishNoise( p.yx + vec2( 83.0, 29.0 ) ), finishNoise( p.yx + vec2( 31.0, 97.0 ) ), finishNoise( p.yx + vec2( 61.0, 5.0 ) ) );
	return a + b - 1.0;
}
`;

const FINISH_LIGHT = /* glsl */ `
	vec4 view = texture( tDiffuse, vUv );
	vec3 image = max( view.rgb, 0.0 );
	image = finishGround( image, view.a ) + texture( tGlow, vUv ).rgb;
	vec2 edge = ( vUv - 0.5 ) * vec2( 1.0, 0.86 );
	image *= 1.0 - uFinish.w * smoothstep( 0.10, 0.44, dot( edge, edge ) );
	pc_fragColor = vec4( finishKnee( image ), 1.0 );
`;

/** AgX is flat by design. This is its usual "look" step: a little more contrast and colour depth. */
const FINISH_LOOK = /* glsl */ `
	float lightness = dot( pc_fragColor.rgb, vec3( 0.2126, 0.7152, 0.0722 ) );
	pc_fragColor.rgb = max( mix( vec3( lightness ), pc_fragColor.rgb, 1.12 ), 0.0 );
	pc_fragColor.rgb = pow( pc_fragColor.rgb, vec3( 1.10 ) ) * 1.08;
`;

/** On screen values, after the colour space. One step of the screen hides bands, and the mid tones get a little more. */
const FINISH_END = /* glsl */ `
	float shown = clamp( finishLuma( pc_fragColor.rgb ), 0.0, 1.0 );
	pc_fragColor.rgb += finishGrain() * uGrain.x * ( 1.0 + 1.6 * shown * ( 1.0 - shown ) ) / 255.0;
`;

function replaceOnce(source: string, anchor: string, text: string): string {
  if (source.split(anchor).length !== 2) throw new Error(`This version of Three.js has another output shader: "${anchor}"`);
  return source.replace(anchor, () => text);
}

function finishVertex(source: string): string {
  let shader = replaceOnce(source, 'attribute vec3 position;', 'in vec3 position;');
  shader = replaceOnce(shader, 'attribute vec2 uv;', 'in vec2 uv;');
  return replaceOnce(shader, 'varying vec2 vUv;', 'out vec2 vUv;');
}

/** The output shader of Three.js, which keeps its tone curves and colour space, with the film finish around them. */
function finishFragment(source: string): string {
  let shader = replaceOnce(source, 'varying vec2 vUv;', FINISH_HEAD);
  shader = replaceOnce(shader, 'gl_FragColor = texture2D( tDiffuse, vUv );', FINISH_LIGHT);
  shader = replaceOnce(shader, '// color space', `${FINISH_LOOK}\n// color space`);
  shader = shader.replaceAll('gl_FragColor', 'pc_fragColor');
  const end = shader.lastIndexOf('}');
  return `${shader.slice(0, end)}${FINISH_END}${shader.slice(end)}`;
}

/**
 * Turns the material of `OutputPass` into the finish. It is a `RawShaderMaterial`, so Three.js adds no `#version` and
 * no old names to it. Without `glslVersion` it is GLSL ES 1.00, which has no `texelFetch`, and the screen stays black.
 */
function applyFinish(material: RawShaderMaterial): void {
  material.glslVersion = GLSL3;
  material.vertexShader = finishVertex(material.vertexShader);
  material.fragmentShader = finishFragment(material.fragmentShader);
}

/**
 * The bright pass of Three.js, safe against one broken pixel. It only cut at the half-float limit, so a pixel of 65504 spread
 * into an orb of light, and a pixel that is not a number spread into a hole. The colour of the light stays the same.
 * Something that is not a number fails every comparison. The test has no `isnan`, so it is good in GLSL ES 1.00 and 3.00.
 *
 * One read in the middle takes the mean of 2 x 2 pixels, which is all of them while the pass has half the size of the picture. Where it
 * has less, `glowTaps` spreads nine such means over the whole of its pixel, and each goes through the threshold alone. A star is one
 * pixel: in a mean of nine it falls under the threshold and loses its halo, and between two reads it blinks as the eye turns.
 */
export function glowFragment(source: string): string {
  let shader = replaceOnce(source, 'void main() {', 'uniform vec4 glowTaps; // pixels of the picture between two means, or 0 for one in the middle, and its size\n\t\tvec4 brightAt( vec2 at ) {');
  shader = replaceOnce(shader, 'texture2D( tDiffuse, vUv )', 'texture2D( tDiffuse, at )');
  shader = replaceOnce(shader, 'gl_FragColor = mix( outputColor, texel, alpha );', 'return mix( outputColor, texel, alpha );');
  shader += /* glsl */ `
		void main() {
			// The end of the loop is a value of the pass. Direct3D would run both sides of an 'if', and every size would pay for nine.
			vec4 sum = vec4( 0.0 );
			float count = glowTaps.x > 0.0 ? 9.0 : 1.0;
			for ( float i = 0.0; i < count; i ++ ) {
				vec2 at = vUv;
				// On the corner of four pixels. The term is a quarter, because a pixel of three has its middle at a half.
				if ( glowTaps.x > 0.0 ) at = floor( vUv * glowTaps.zw + glowTaps.xy * ( vec2( mod( i, 3.0 ), floor( i / 3.0 ) ) - 1.0 ) + 0.25 ) / glowTaps.zw;
				sum += brightAt( at );
			}
			gl_FragColor = sum / count;
		}`;
  return replaceOnce(shader, 'float v = luminance( texel.xyz );', /* glsl */ `
			if ( !( texel.x >= 0.0 && texel.x <= 65504.0 && texel.y >= 0.0 && texel.y <= 65504.0 && texel.z >= 0.0 && texel.z <= 65504.0 ) ) texel = vec4( 0.0, 0.0, 0.0, 1.0 );
			float v = luminance( texel.xyz );
			texel.xyz *= ${GLOW_MOST.toFixed(1)} / max( v, ${GLOW_MOST.toFixed(1)} );
			v = min( v, ${GLOW_MOST.toFixed(1)} );`);
}

interface GlowKernel {
  readonly center: number;
  readonly offsets: readonly number[];
  readonly weights: readonly number[];
}

/**
 * The blur of UnrealBloomPass at `share` of its width, with the same light in all. It is a Gaussian of one third of the reach, and each read
 * after the middle one takes two neighbours. Three.js counts the width in pixels, so on fewer pixels the same blur gives a wider halo.
 */
export function narrowKernel(kernel: GlowKernel, share: number): GlowKernel {
  if (share === 1) return kernel;
  const sigma = (0.39894 / kernel.center) * share;
  const at = (i: number) => (i < 3 * sigma ? Math.exp((-0.5 * i * i) / (sigma * sigma)) : 0);
  const pairs = kernel.weights.map((_, k) => [2 * k + 1, at(2 * k + 1), at(2 * k + 2)] as const);
  const sum = (center: number, weights: readonly number[]) => center + 2 * weights.reduce((all, w) => all + w, 0);
  const gain = sum(kernel.center, kernel.weights) / sum(1, pairs.map(([, a, b]) => a + b));
  return {
    center: gain,
    offsets: pairs.map(([i, a, b]) => i + (a > 0 ? b / (a + b) : 0)),
    weights: pairs.map(([, a, b]) => gain * (a + b)),
  };
}

const ACROSS = new Vector2(1, 0);
const DOWN = new Vector2(0, 1);

/**
 * The glow of UnrealBloomPass, left in a texture. The original adds it to the picture that it came from. That picture
 * is multisampled here, so every frame paid for resolving its colour and depth a second time.
 */
export class GlowPass extends UnrealBloomPass {
  private readonly quad = new FullScreenQuad();
  /** For `glowFragment`. */
  private readonly taps: IUniform<Vector4> = { value: new Vector4() };
  /** As Three.js made them. */
  private readonly kernels: readonly GlowKernel[];

  constructor() {
    super(new Vector2(2, 2), BLOOM.strength, BLOOM.radius, BLOOM.threshold);
    this.materialHighPassFilter.uniforms.smoothWidth!.value = BLOOM.knee;
    this.materialHighPassFilter.fragmentShader = glowFragment(this.materialHighPassFilter.fragmentShader);
    this.materialHighPassFilter.uniforms.glowTaps = this.taps;
    this.compositeMaterial.uniforms.bloomRadius!.value = this.radius;
    this.kernels = this.separableBlurMaterials.map(({ uniforms }) => ({
      center: uniforms.centerWeight!.value, offsets: uniforms.gaussianOffsets!.value, weights: uniforms.gaussianWeights!.value,
    }));
  }

  get texture(): Texture {
    return this.renderTargetsHorizontal[0]!.texture;
  }

  /** Pixels of the picture. The chain starts at half of them, or at half of `GLOW_PIXELS`. */
  override setSize(width: number, height: number): void {
    const scale = Math.min(1, Math.sqrt(GLOW_PIXELS / (width * height)));
    super.setSize(Math.round(width * scale), Math.round(height * scale));
    const apart = scale < 1 ? 2 / scale / 3 : 0;
    this.taps.value.set(apart, apart, width, height);
    // The halo keeps its width on the screen.
    this.separableBlurMaterials.forEach(({ uniforms }, i) => {
      const { center, offsets, weights } = narrowKernel(this.kernels[i]!, scale);
      Object.assign(uniforms.centerWeight!, { value: center });
      Object.assign(uniforms.gaussianOffsets!, { value: offsets });
      Object.assign(uniforms.gaussianWeights!, { value: weights });
    });
  }

  extract(renderer: WebGLRenderer, image: Texture): void {
    const autoClear = renderer.autoClear;
    renderer.autoClear = false; // every pass writes every pixel
    this.materialHighPassFilter.uniforms.tDiffuse!.value = image;
    this.draw(renderer, this.materialHighPassFilter, this.renderTargetBright);
    let source = this.renderTargetBright;
    this.separableBlurMaterials.forEach((blur, i) => {
      const { colorTexture, direction } = blur.uniforms as Record<'colorTexture' | 'direction', IUniform>;
      const across = this.renderTargetsHorizontal[i]!;
      const down = this.renderTargetsVertical[i]!;
      colorTexture.value = source.texture;
      direction.value = ACROSS;
      this.draw(renderer, blur, across);
      colorTexture.value = across.texture;
      direction.value = DOWN;
      this.draw(renderer, blur, down);
      source = down;
    });
    this.draw(renderer, this.compositeMaterial, this.renderTargetsHorizontal[0]!);
    renderer.autoClear = autoClear;
  }

  override dispose(): void {
    super.dispose();
    this.quad.dispose();
  }

  private draw(renderer: WebGLRenderer, material: FullScreenQuad['material'], target: WebGLRenderTarget): void {
    this.quad.material = material;
    renderer.setRenderTarget(target);
    this.quad.render(renderer);
  }
}

/** The place of a vertex exactly as the built-in materials work it out, from the same chunks, and nothing else. */
export const DEPTH_VERTEX = /* glsl */ `
void main() {
	#include <begin_vertex>
	#include <project_vertex>
}`;

const uncommented = (source: string): string => source.replace(/\/\*[\s\S]*?\*\/|\/\/.*/g, '');

/**
 * True when a vertex shader puts each vertex where `DEPTH_VERTEX` does. `transformed` may only be read, as a whole, in
 * `vec4( transformed, 1.0 )`. Anything else counts as a move, so code that this test does not know is never trusted.
 */
export function keepsPlace(vertexShader: string): boolean {
  const code = uncommented(vertexShader);
  if (code.split('#include <begin_vertex>').length !== 2 || code.split('#include <project_vertex>').length !== 2) return false;
  return !/\btransformed\b|\bgl_Position\b|\bmvPosition\s*(?:\.\s*\w+\s*)?[-+*/]?=(?!=)/.test(code.replace(/\bvec4\s*\(\s*transformed\s*,\s*1\.0\s*\)/g, ''));
}

/**
 * Draws the depth of the solid world before its colours, in every view of one scene: the picture and the lagoon mirror.
 * The costly shaders of the ground and the mountains then run only where the eye sees them.
 *
 * It works inside the pass that `renderer.render` has already cleared: an empty mesh is first in the list of solid things,
 * and Three.js calls it just before the first of them. So the target is cleared once and resolved once, as without it, and
 * the list has exactly the meshes that this view is about to draw.
 *
 * No pixel changes. The depth here lies a little behind the true one (`polygonOffset`), so the nearest surface always passes
 * `LessEqualDepth` and writes its true depth itself. Meshes that touch still settle it by their order.
 *
 * A mesh takes part only if its outline is certain to be the same in both passes. One sample of difference would be a hole.
 * Scattered rocks and ice take part only where they cover enough of the view, see `coverOf`. That changes no pixel either: what
 * is not drawn ahead still tests and writes its depth with its colours.
 */
/**
 * About how much of the view the copies of a mesh cover, 0 to 1: the sum of the discs of their balls that reach into the view.
 * Null for a mesh without balls: the ground, the mountains and all that `cullByCopy` does not know.
 */
export function coverOf(mesh: Object3D, camera: Camera): number | null {
  const balls = copyBalls(mesh);
  if (!balls) return null;
  const { elements: p } = camera.projectionMatrix;
  let sum = 0;
  toView.multiplyMatrices(camera.matrixWorldInverse, mesh.matrixWorld);
  for (let i = 0; i < balls.length; i += 4) {
    at.set(balls[i]!, balls[i + 1]!, balls[i + 2]!).applyMatrix4(toView);
    const radius = balls[i + 3]!;
    const away = -at.z;
    if (away < -radius) continue;
    const near = Math.max(away, radius); // an eye in the ball sees it all around
    const [wide, high] = [(radius * p[0]!) / near, (radius * p[5]!) / near];
    if (Math.abs(at.x * p[0]!) / near > 1 + wide || Math.abs(at.y * p[5]!) / near > 1 + high) continue;
    sum += (Math.PI / 4) * Math.min(wide, 1) * Math.min(high, 1);
  }
  return Math.min(sum, 1);
}
const toView = new Matrix4();
const at = new Vector3();

/** Share of the view that a mesh must cover to pay for one more draw call, and for each of its triangles. */
const WORTH = { call: 0.0005, triangle: 1.8e-7 } as const;

export class DepthFirst {
  private static readonly scenes = new WeakMap<Scene, DepthFirst>();

  /** Meshes drawn in the last pass, and solid ones left out. For tests and measurements. */
  readonly stats = { drawn: 0, left: 0 };
  private readonly first: Mesh<BufferGeometry, Material>;
  private readonly materials = new Map<string, ShaderMaterial>();
  private readonly known = new WeakMap<Material, { version: number; fixed: boolean }>();

  /** The one of this scene. Asking again costs nothing. */
  static on(scene: Scene): DepthFirst {
    let own = DepthFirst.scenes.get(scene);
    if (!own) DepthFirst.scenes.set(scene, (own = new DepthFirst(scene)));
    return own;
  }

  private constructor(private readonly scene: Scene) {
    this.first = new Mesh(new BufferGeometry(), this.materialFor(0, false, false)); // no vertices, so it draws nothing itself
    this.first.name = 'depth-first';
    this.first.renderOrder = -Infinity;
    this.first.frustumCulled = false;
    this.first.matrixAutoUpdate = false;
    this.first.layers.enableAll();
    this.first.onBeforeRender = (renderer, _scene, camera) => this.draw(renderer as WebGLRenderer, camera);
    scene.add(this.first);
  }

  /** Whether the depth of this mesh may be drawn ahead. */
  accepts(renderer: WebGLRenderer, object: Object3D, geometry: BufferGeometry, material: Material): boolean {
    // Small things that only the main view shows hide next to nothing, and they have most of the vertices.
    if (!object.layers.isEnabled(0)) return false;
    const mesh = object as Mesh & { isSkinnedMesh?: boolean; isBatchedMesh?: boolean; morphTexture?: Texture | null };
    if (!mesh.isMesh || mesh.isSkinnedMesh || mesh.isBatchedMesh || mesh.morphTexture || Object.keys(geometry.morphAttributes).length > 0) return false;
    const m = material as MeshStandardMaterial;
    if (!m.isMeshStandardMaterial || m.transparent || !m.depthWrite || !m.depthTest || m.depthFunc !== LessEqualDepth || !m.colorWrite) return false;
    if (m.alphaTest > 0 || m.alphaHash || m.alphaToCoverage || m.alphaMap || m.polygonOffset || m.wireframe || m.displacementMap || m.clippingPlanes) return false;
    let known = this.known.get(m);
    if (known?.version !== m.version) this.known.set(m, (known = { version: m.version, fixed: this.fixed(renderer, m) }));
    return known.fixed;
  }

  /** False for copies that hide so little that their triangles cost more than the ground behind them. */
  private pays(object: Object3D, geometry: BufferGeometry, camera: Camera): boolean {
    const cover = coverOf(object, camera);
    if (cover === null) return true;
    const copies = (object as InstancedMesh).isInstancedMesh ? (object as InstancedMesh).count : 1;
    return cover >= WORTH.call + WORTH.triangle * trianglesOf(geometry) * copies;
  }

  dispose(): void {
    this.first.removeFromParent();
    this.first.geometry.dispose();
    for (const material of this.materials.values()) material.dispose();
    DepthFirst.scenes.delete(this.scene);
  }

  /** Reads the code that the material really gives to the graphics card. */
  private fixed(renderer: WebGLRenderer, material: MeshStandardMaterial): boolean {
    const shader = { uniforms: {}, defines: {}, vertexShader: ShaderLib.physical.vertexShader, fragmentShader: ShaderLib.physical.fragmentShader };
    material.onBeforeCompile(shader as never, renderer);
    // Neither may be cut away in its fragment stage: then its depth would stay where it shows nothing.
    return keepsPlace(shader.vertexShader) && !/\bdiscard\b|\bgl_FragDepth\b/.test(uncommented(shader.fragmentShader));
  }

  private materialFor(side: Side, instanced: boolean, tinted: boolean): ShaderMaterial {
    const key = `${side}-${instanced}-${tinted}`; // apart, because Three.js looks up the program again when one material changes between them
    let material = this.materials.get(key);
    if (!material) {
      material = new ShaderMaterial({
        name: 'depth-first',
        vertexShader: DEPTH_VERTEX,
        fragmentShader: 'void main() {}',
        side,
        colorWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
        toneMapped: false,
      });
      this.materials.set(key, material);
    }
    return material;
  }

  private draw(renderer: WebGLRenderer, camera: Camera): void {
    const { scene, stats } = this;
    stats.drawn = stats.left = 0;
    const { opaque } = renderer.renderLists.get(scene, 0);
    // Inside another `render`, or under one material for all, the list is not the one of this pass. The picture is right without it.
    if (opaque[0]?.object !== this.first || scene.overrideMaterial) return;
    for (const { object, geometry, material, group } of opaque) {
      if (object === this.first) continue;
      if (!geometry || !this.accepts(renderer, object, geometry, material) || !this.pays(object, geometry, camera)) {
        stats.left++;
        continue;
      }
      const { isInstancedMesh, instanceColor } = object as InstancedMesh;
      object.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse, object.matrixWorld);
      renderer.renderBufferDirect(camera, scene, geometry, this.materialFor(material.side, !!isInstancedMesh, !!instanceColor), object, group as never); // its type leaves out null, which is the whole mesh
      stats.drawn++;
    }
  }
}

/**
 * Linear HDR view, screen-space light, the player's eyelids while they wake, restrained glow on the brightest light, then tone mapping once at the end.
 *
 * Depth and multisampling: WebGL2 cannot sample a multisampled depth buffer. The scene target therefore has a
 * `DepthTexture` on its resolved side. When the scene is drawn, Three.js copies colour and depth there with one
 * `blitFramebuffer( COLOR | DEPTH, NEAREST )`. WebGL2 allows the depth part only between equal formats and equal
 * sizes. Three.js makes both from the type of this texture, so both are DEPTH_COMPONENT24.
 * Without multisampling the texture is the depth buffer itself.
 * `DepthFirst` draws into the same buffers in the same pass, so all of this is the same with it.
 */
export class PostPipeline {
  private screen: ScreenSpaceFX | null = null;
  private readonly awakening = new AwakeningOverlayPass();

  private constructor(
    private readonly renderer: WebGLRenderer,
    private readonly camera: PerspectiveCamera,
    private readonly target: WebGLRenderTarget,
    /** The picture with screen-space light. Three.js gives it memory only when it is first drawn to. */
    private readonly lit: WebGLRenderTarget,
    private readonly view: RenderPass,
    private readonly glow: GlowPass,
    private readonly output: OutputPass,
    private readonly depthFirst: DepthFirst,
  ) {}

  /** Null when the device cannot draw to float targets. */
  static create(
    renderer: WebGLRenderer,
    scene: Scene,
    camera: PerspectiveCamera,
    samples: number,
  ): PostPipeline | null {
    if (!renderer.extensions.has('EXT_color_buffer_float') && !renderer.extensions.has('EXT_color_buffer_half_float')) {
      return null;
    }
    const depthTexture = new DepthTexture(1, 1, UnsignedIntType);
    const target = new WebGLRenderTarget(1, 1, { type: HalfFloatType, samples, depthTexture, resolveDepthBuffer: true });
    target.texture.name = 'scene';
    const lit = new WebGLRenderTarget(1, 1, { type: HalfFloatType, depthBuffer: false });
    lit.texture.name = 'scene-lit';
    const glow = new GlowPass();
    const output = new OutputPass();
    output.renderToScreen = true;
    applyFinish(output.material);
    Object.assign(output.material.uniforms, {
      tGlow: { value: glow.texture },
      tDepth: { value: depthTexture },
      uLens: { value: new Vector2() },
      uFinish: { value: new Vector4(FINISH.knee, FINISH.shoulder, FINISH.sharpen, FINISH.vignette) },
      uGrain: { value: new Vector2(GRAIN, 0) },
      uShade: { value: new Vector4(SHADE.gain, SHADE.level, SHADE.pale, 0) },
    });
    return new PostPipeline(renderer, camera, target, lit, new RenderPass(scene, camera), glow, output, DepthFirst.on(scene));
  }

  /** Drawing-buffer pixels. The scene target takes all of them. The glow and the screen-space light take half or less. */
  setSize(width: number, height: number): void {
    this.target.setSize(width, height);
    this.lit.setSize(width, height);
    this.glow.setSize(width, height);
    this.screen?.setSize(width, height);
  }

  setSamples(samples: number): void {
    const { target } = this;
    if (target.samples === samples) return;
    target.dispose(); // Three.js reads the sample count only when it makes the buffers.
    target.samples = samples;
  }

  /** Adds corners, thin shadows and mist, or takes them out with null. The caller disposes of the effects. */
  setScreenFX(effects: ScreenSpaceFX | null): void {
    this.screen = effects;
    effects?.setSize(...this.sceneSize);
    if (!effects) this.lit.dispose();
  }

  /** Eyelids and focus of the opening. Eyes that are open and sharp cost nothing. */
  setAwakeningState(state: Pick<AwakeningOverlayState, 'eyelidOpen' | 'blurStrength'>): void {
    this.awakening.setState(state);
  }

  /** Builds the shader of the opening while the scene loads. */
  prewarmAwakening(renderer: WebGLRenderer): void {
    this.awakening.prewarm(renderer);
  }

  /** 1 is the planned grain. 0 also shows the bands of an 8-bit screen again. */
  setGrain(strength: number): void {
    (this.output.material.uniforms.uGrain!.value as Vector2).x = strength;
  }

  /** Pixels of the target that the scene is drawn to. */
  get sceneSize(): [width: number, height: number] {
    return [this.target.width, this.target.height];
  }

  /** Multisample count in use on that target. */
  get samples(): number {
    return Math.min(this.target.samples, this.renderer.capabilities.maxSamples);
  }

  /** Graphics memory of the scene target, the glow chain and the screen-space light, from their sizes and formats. */
  get estimatedBytes(): number {
    const [width, height] = this.sceneSize;
    const copies = this.samples > 0 ? this.samples + 1 : 1; // Multisampled buffers resolve to a plain one.
    const { renderTargetBright, renderTargetsHorizontal, renderTargetsVertical } = this.glow;
    const glow = [renderTargetBright, ...renderTargetsHorizontal, ...renderTargetsVertical];
    const screen = this.screen ? this.screen.estimatedBytes + width * height * COLOR_BYTES : 0;
    return glow.reduce(
      (sum, target) => sum + target.width * target.height * COLOR_BYTES,
      width * height * copies * (COLOR_BYTES + DEPTH_BYTES) + screen,
    );
  }

  render(): void {
    const { renderer, camera, target, lit, screen, awakening, output } = this;
    const before = renderer.getRenderTarget();
    this.view.render(renderer, target, target, 0, false);
    let image = target;
    if (screen?.enabled) {
      screen.render(renderer, { color: target.texture, depth: target.depthTexture!, camera }, lit);
      image = lit;
    }
    const waking = awakening.isActive();
    if (waking) image = awakening.apply(renderer, image);
    this.glow.extract(renderer, image.texture);
    const { uLens, uGrain, uShade } = output.material.uniforms;
    (uLens!.value as Vector2).set(camera.near, camera.far);
    // From the clock of the scene and never from a count of draws: a paused or repeated moment is the same picture.
    (uGrain!.value as Vector2).y = grainFrame(screen?.time ?? 0);
    (uShade!.value as Vector4).w = waking ? 1 : 0;
    output.render(renderer, target, image, 0, false);
    renderer.setRenderTarget(before);
  }

  dispose(): void {
    this.target.dispose();
    this.lit.dispose();
    this.view.dispose();
    this.awakening.dispose();
    this.glow.dispose();
    this.output.dispose();
    this.depthFirst.dispose();
  }
}
