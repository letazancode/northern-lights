import {
  FloatType,
  GLSL3,
  HalfFloatType,
  type IUniform,
  LinearFilter,
  LinearMipmapLinearFilter,
  Mesh,
  NearestFilter,
  NoBlending,
  OrthographicCamera,
  PlaneGeometry,
  RepeatWrapping,
  Scene,
  ShaderMaterial,
  type Texture,
  UnsignedByteType,
  type WebGLRenderer,
  WebGLRenderTarget,
} from 'three';
import { LOOP_UNIFORM, NOISE_GLSL } from './glsl';

/*
 * Seamless surface maps drawn once at start on the graphics card. Nothing is downloaded.
 * Each surface has two maps:
 *   albedo  rgb = square root of linear albedo (keeps dark sand precise in 8 bits), a = mask
 *   detail  rg = tangent normal, b = roughness, a = cavity occlusion
 */

export interface SurfaceMaps {
  readonly albedo: Texture;
  readonly detail: Texture;
}

export interface ProceduralTextures {
  readonly sand: SurfaceMaps;
  readonly shingle: SurfaceMaps;
  readonly rock: SurfaceMaps;
  readonly snow: SurfaceMaps;
  readonly ice: SurfaceMaps;
  /** rg = wave slope, ba = slope squared. Mipmaps turn the last two into lost roughness. */
  readonly ripples: Texture;
  dispose(): void;
}

/** Real size of one tile in metres. The bake needs it for true slopes, the shaders for lookup. */
export const TILE = { sand: 1.7, shingle: 1.5, rock: 4.6, snow: 3.2, ice: 1.8, ripples: 3.4 } as const;

const QUAD = new OrthographicCamera(-1, 1, 1, -1, 0, 1);

/** Draws one full-target pass. Leaves the renderer as it was. */
export function drawPass(renderer: WebGLRenderer, target: WebGLRenderTarget, material: ShaderMaterial): void {
  const quad = new Mesh(new PlaneGeometry(2, 2), material);
  quad.frustumCulled = false;
  const before = renderer.getRenderTarget();
  renderer.setRenderTarget(target);
  renderer.render(quad, QUAD);
  renderer.setRenderTarget(before);
  quad.geometry.dispose();
}

export const PASS_VERTEX = /* glsl */ `
out vec2 vUv;
void main() { vUv = uv; gl_Position = vec4( position.xy, 0.0, 1.0 ); }
`;

/**
 * Two steps for each surface. `relief(vec2 uv)` gives height in metres plus three spare values.
 * `shade(...)` turns that stored image into colour, roughness and occlusion.
 */
const SURFACES = {
  sand: {
    relief: /* glsl */ `
    vec4 relief( vec2 uv ) {
      // Wind ripples about 13 cm apart. Strong bending makes them fork and fade, so no two run side by side for long.
      float phase = 6.2831853 * ( 2.0 * uv.x + 13.0 * uv.y ) + 4.6 * tileFbm( uv, ivec2( 3 ), 4, 1 );
      float ripple = ( 0.5 + 0.5 * sin( phase + 0.55 * sin( phase ) ) ) * smoothstep( -0.32, 0.40, tileFbm( uv + 0.37, ivec2( 2 ), 3, 5 ) );
      vec4 coarse = tileCells( uv * 150.0, ivec2( 150 ), 3, 1.0 );
      vec4 fine = tileCells( uv * 330.0, ivec2( 330 ), 4, 1.0 );
      float h = 0.0048 * ripple + 0.0032 * tileFbm( uv, ivec2( 9 ), 5, 8 );
      h += 0.0013 * sqrt( max( 0.0, 0.62 - coarse.x ) ) * step( 0.90, coarse.w );
      h += 0.0011 * sqrt( max( 0.0, 0.62 - fine.x ) );
      return vec4( h, coarse.w, fine.w, tileFbm( uv, ivec2( 4 ), 4, 21 ) );
    }`,
    shade: /* glsl */ `
    void shade( vec2 uv, vec4 r, out vec3 albedo, out float mask, out float rough, out float ao ) {
      // Each grain is a round, dark bead with a darker gap around it.
      float bead = 1.0 - smoothstep( 0.18, 0.62, tileCells( uv * 330.0, ivec2( 330 ), 4, 1.0 ).x );
      float big = step( 0.90, r.y ) * ( 1.0 - smoothstep( 0.30, 0.55, tileCells( uv * 150.0, ivec2( 150 ), 3, 1.0 ).x ) );
      float tone = 0.65 * r.z + 0.35 * r.y;
      albedo = mix( vec3( 0.0108, 0.0115, 0.0129 ), vec3( 0.0196, 0.0205, 0.0228 ), tone );
      // Keep this gentle: the ground shader makes the same contrast much stronger near the eye.
      albedo *= mix( 0.76, 1.08, bead );
      albedo = mix( albedo, vec3( 0.0225, 0.0238, 0.0262 ), 0.6 * big ); // coarse basalt
      albedo = mix( albedo, vec3( 0.0270, 0.0212, 0.0168 ), 0.6 * big * step( 0.965, r.y ) ); // rusty tephra
      albedo = mix( albedo, vec3( 0.056, 0.057, 0.056 ), step( 0.9945, r.z ) * bead ); // feldspar
      albedo *= 1.0 + 0.24 * r.w;
      mask = step( 0.9945, fract( r.z * 37.0 ) ) * smoothstep( 0.2, 0.7, bead ); // obsidian glints
      ao = 0.50 + 0.32 * smoothstep( 0.0, 0.0062, r.x ) + 0.18 * bead;
      rough = 0.93 - 0.08 * tone;
    }`,
  },
  shingle: {
    relief: /* glsl */ `
    vec4 relief( vec2 uv ) {
      vec2 w = uv + 0.030 * vec2( tileFbm( uv, ivec2( 6 ), 4, 2 ), tileFbm( uv + 0.5, ivec2( 6 ), 4, 3 ) );
      vec4 big = tileCells( w * 17.0, ivec2( 17 ), 11, 1.0 );
      vec4 mid = tileCells( w * 41.0, ivec2( 41 ), 12, 1.0 );
      vec4 small = tileCells( w * 97.0, ivec2( 97 ), 13, 1.0 );
      // Round domes of uneven size, trimmed softly where two stones touch.
      float wideB = mix( 0.34, 0.52, fract( big.w * 53.0 ) );
      float wideM = mix( 0.32, 0.52, fract( mid.w * 53.0 ) );
      float hb = big.w > 0.62 ? 0.050 * wideB * sqrt( max( 0.0, 1.0 - pow( big.x / wideB, 2.0 ) ) ) * smoothstep( 0.0, 0.14, big.z ) : 0.0;
      float hm = mid.w > 0.25 ? 0.026 * wideM * sqrt( max( 0.0, 1.0 - pow( mid.x / wideM, 2.0 ) ) ) * smoothstep( 0.0, 0.14, mid.z ) : 0.0;
      float hs = 0.0048 * sqrt( max( 0.0, 1.0 - pow( small.x / 0.52, 2.0 ) ) );
      float h = max( hb, max( hm, hs ) );
      float id = h == hb ? big.w : h == hm ? mid.w : small.w;
      return vec4( h + 0.0006 * tileFbm( uv, ivec2( 90 ), 3, 6 ), id, tileFbm( uv, ivec2( 60 ), 3, 31 ), tileFbm( uv, ivec2( 5 ), 5, 37 ) );
    }`,
    shade: /* glsl */ `
    void shade( vec2 uv, vec4 r, out vec3 albedo, out float mask, out float rough, out float ao ) {
      float tone = fract( r.y * 17.31 );
      albedo = mix( vec3( 0.0085, 0.0095, 0.0110 ), vec3( 0.028, 0.030, 0.034 ), tone * tone );
      albedo = mix( albedo, vec3( 0.036, 0.028, 0.023 ), 0.5 * step( 0.9, fract( r.y * 91.7 ) ) );
      albedo *= 1.0 + 0.45 * r.z;
      // Black sand lies between the stones, in the tone of the sand map, so the two maps meet without a border.
      float grit = hash12( ivec2( gl_FragCoord.xy ) );
      albedo = mix( mix( vec3( 0.0095, 0.0102, 0.0116 ), vec3( 0.0195, 0.0205, 0.0228 ), grit ), albedo, smoothstep( 0.0015, 0.0055, r.x ) );
      // The ground blends the two maps by this mask: tall stones first, in wandering drifts.
      mask = clamp( 0.60 * smoothstep( 0.001, 0.018, r.x ) + 0.20 + 0.60 * r.w, 0.0, 1.0 );
      ao = 0.30 + 0.70 * smoothstep( 0.0003, 0.010, r.x );
      rough = 0.82 - 0.10 * fract( r.y * 7.7 );
    }`,
  },
  rock: {
    relief: /* glsl */ `
    vec4 relief( vec2 uv ) {
      vec2 w = uv + 0.045 * vec2( tileFbm( uv, ivec2( 4 ), 4, 41 ), tileFbm( uv + 0.3, ivec2( 4 ), 4, 42 ) );
      vec4 block = tileCells( w * vec2( 5.0, 7.0 ), ivec2( 5, 7 ), 43, 0.95 );
      vec2 inBlock = cellOffset;
      vec4 chip = tileCells( w * vec2( 17.0, 23.0 ), ivec2( 17, 23 ), 44, 0.95 );
      // Tilted planar facets inside each block, split by sharp joints.
      vec2 tilt = hash22( ivec2( block.w * 65536.0, 5 ) ) - 0.5;
      float h = 0.10 * block.w + 0.24 * dot( tilt, inBlock );
      h -= 0.050 * ( 1.0 - smoothstep( 0.0, 0.022, block.z ) );
      h += 0.026 * chip.w - 0.022 * ( 1.0 - smoothstep( 0.0, 0.07, chip.z ) );
      h += 0.024 * tileNoise( vec2( uv.x * 3.0 + 13.0 * ( w.x - uv.x ), uv.y * 26.0 ), ivec2( 3, 26 ), 46 );
      h += 0.055 * tileFbm( uv, ivec2( 9 ), 6, 47 );
      vec4 pit = tileCells( uv * 74.0, ivec2( 74 ), 48, 0.95 );
      h -= 0.0065 * ( 1.0 - smoothstep( 0.12, 0.34, pit.x ) );
      return vec4( h, pit.w, 0.0, 0.0 );
    }`,
    shade: /* glsl */ `
    void shade( vec2 uv, vec4 r, out vec3 albedo, out float mask, out float rough, out float ao ) {
      float h = r.x;
      float broad = tileFbm( uv, ivec2( 3 ), 5, 51 );
      float speck = clamp( 0.5 + 0.7 * tileNoise( uv * 310.0, ivec2( 310 ), 55 ), 0.0, 1.0 ); // mineral crystals, 1 to 2 cm
      albedo = mix( vec3( 0.0105, 0.0120, 0.0145 ), vec3( 0.034, 0.037, 0.043 ), clamp( 0.5 + broad + 0.35 * ( speck - 0.5 ), 0.0, 1.0 ) );
      albedo = mix( albedo, vec3( 0.040, 0.030, 0.023 ), 0.5 * smoothstep( 0.12, 0.42, tileFbm( uv + 0.71, ivec2( 5 ), 4, 53 ) ) ); // iron stain
      albedo = mix( albedo, vec3( 0.062, 0.066, 0.065 ), 0.42 * smoothstep( 0.16, 0.46, tileFbm( uv + 0.19, ivec2( 19 ), 5, 54 ) ) ); // lichen
      albedo *= mix( 0.7, 1.15, smoothstep( -0.05, 0.16, h ) );
      mask = clamp( 0.5 + 3.0 * h, 0.0, 1.0 );
      ao = 0.35 + 0.65 * smoothstep( -0.09, 0.07, h );
      rough = 0.80 + 0.10 * broad - 0.07 * speck;
    }`,
  },
  snow: {
    relief: /* glsl */ `
    vec4 relief( vec2 uv ) {
      vec2 w = uv + 0.05 * vec2( tileFbm( uv, ivec2( 3 ), 3, 61 ), tileFbm( uv + 0.4, ivec2( 3 ), 3, 62 ) );
      float ridge = tileNoise( w * vec2( 4.0, 19.0 ), ivec2( 4, 19 ), 63 );
      float h = 0.030 * ( 0.5 - abs( ridge ) ) + 0.045 * tileFbm( w, ivec2( 3 ), 4, 64 );
      return vec4( h + 0.0016 * tileFbm( uv, ivec2( 130 ), 3, 65 ), tileFbm( uv, ivec2( 7 ), 5, 66 ), 0.0, 0.0 );
    }`,
    shade: /* glsl */ `
    void shade( vec2 uv, vec4 r, out vec3 albedo, out float mask, out float rough, out float ao ) {
      albedo = mix( vec3( 0.74, 0.79, 0.86 ), vec3( 0.60, 0.68, 0.78 ), 1.0 - smoothstep( -0.03, 0.02, r.x ) );
      albedo = mix( albedo, vec3( 0.33, 0.35, 0.38 ), 0.25 * smoothstep( 0.1, 0.5, r.y ) ); // wind-blown ash
      mask = step( 0.984, hash12( ivec2( uv * 520.0 ) ) );
      ao = 0.75 + 0.25 * smoothstep( -0.03, 0.03, r.x );
      rough = 0.68 + 0.10 * r.y;
    }`,
  },
  ice: {
    relief: /* glsl */ `
    vec4 relief( vec2 uv ) {
      vec2 w = uv + 0.035 * vec2( tileFbm( uv, ivec2( 5 ), 3, 71 ), tileFbm( uv + 0.6, ivec2( 5 ), 3, 72 ) );
      vec4 cup = tileCells( w * 11.0, ivec2( 11 ), 73, 0.9 );
      vec4 cup2 = tileCells( w * 27.0, ivec2( 27 ), 74, 0.9 );
      float h = 0.026 * cup.x * cup.x + 0.006 * cup2.x * cup2.x + 0.004 * tileFbm( uv, ivec2( 24 ), 4, 75 );
      return vec4( h, tileFbm( uv + 0.4, ivec2( 4 ), 5, 83 ), tileFbm( uv, ivec2( 6 ), 3, 80 ), 0.0 );
    }`,
    shade: /* glsl */ `
    void shade( vec2 uv, vec4 r, out vec3 albedo, out float mask, out float rough, out float ao ) {
      vec2 w = uv + 0.09 * vec2( tileFbm( uv, ivec2( 3 ), 4, 76 ), tileFbm( uv + 0.2, ivec2( 3 ), 4, 77 ) );
      float a = tileCells( w * vec2( 5.0, 3.0 ), ivec2( 5, 3 ), 78, 1.0 ).z;
      float b = tileCells( w * vec2( 11.0, 13.0 ), ivec2( 11, 13 ), 79, 1.0 ).z;
      float crack = exp( -a * 34.0 ) * ( 0.5 + 0.8 * r.z ) + 0.35 * exp( -b * 30.0 );
      float bubble = ( 1.0 - smoothstep( 0.05, 0.22, tileCells( uv * 88.0, ivec2( 88 ), 81, 1.0 ).x ) ) * smoothstep( 0.0, 0.3, r.z );
      float frost = smoothstep( -0.05, 0.4, r.y );
      mask = clamp( crack + 0.6 * bubble, 0.0, 1.0 );
      albedo = vec3( frost, clamp( crack, 0.0, 1.0 ), bubble );
      ao = 0.7 + 0.3 * smoothstep( 0.0, 0.012, r.x );
      rough = mix( 0.09, 0.42, frost );
    }`,
  },
} as const;

const HEAD = /* glsl */ `
precision highp float;
precision highp int;
in vec2 vUv;
${NOISE_GLSL}`;

const reliefFragment = (body: string) => /* glsl */ `${HEAD}
out vec4 outColor;
${body}
void main() { outColor = relief( vUv ); }`;

const shadeFragment = (body: string) => /* glsl */ `${HEAD}
layout( location = 0 ) out vec4 outAlbedo;
layout( location = 1 ) out vec4 outDetail;
uniform sampler2D tRelief;
uniform float uTile;
${body}
float heightAt( ivec2 at, ivec2 size ) { return texelFetch( tRelief, wrapCell( at, size ), 0 ).r; }
void main() {
  ivec2 size = textureSize( tRelief, 0 );
  ivec2 at = ivec2( gl_FragCoord.xy );
  vec2 rise = vec2(
    heightAt( at + ivec2( 1, 0 ), size ) - heightAt( at - ivec2( 1, 0 ), size ),
    heightAt( at + ivec2( 0, 1 ), size ) - heightAt( at - ivec2( 0, 1 ), size )
  );
  vec3 n = normalize( vec3( -rise * float( size.x ) / ( 2.0 * uTile ), 1.0 ) );
  vec3 albedo; float mask; float rough; float ao;
  shade( vUv, texelFetch( tRelief, at, 0 ), albedo, mask, rough, ao );
  outAlbedo = vec4( sqrt( clamp( albedo, 0.0, 1.0 ) ), mask );
  outDetail = vec4( n.xy * 0.5 + 0.5, clamp( rough, 0.0, 1.0 ), clamp( ao, 0.0, 1.0 ) );
}`;

const RIPPLE_FRAGMENT = /* glsl */ `${HEAD}
out vec4 outColor;
/* Whole wave counts, so the tile has no seam. The wind blows from the south-west. */
void main() {
  vec2 slope = vec2( 0.0 );
  vec2 uv = vUv + 0.018 * vec2( tileFbm( vUv, ivec2( 3 ), 3, 91 ), tileFbm( vUv + 0.5, ivec2( 3 ), 3, 92 ) );
  for ( int i = 0; i < 26 * uOne; i ++ ) {
    vec2 r = hash22( ivec2( i, 97 ) );
    float size = mix( 4.0, 46.0, pow( ( float( i ) + 0.5 ) / 26.0, 1.5 ) );
    float angle = 0.75 + ( r.x - 0.5 ) * 2.3;
    vec2 k = round( size * vec2( cos( angle ), sin( angle ) ) );
    float amp = 0.034 * pow( size / 4.0, -0.32 );
    slope += normalize( k ) * amp * cos( 6.2831853 * ( dot( k, uv ) + r.y ) );
  }
  slope *= 0.75 + 0.6 * tileFbm( vUv, ivec2( 4 ), 2, 93 );
  outColor = vec4( slope, slope * slope );
}`;

export const passMaterial = (fragmentShader: string, uniforms: Record<string, IUniform> = {}) =>
  new ShaderMaterial({
    glslVersion: GLSL3,
    vertexShader: PASS_VERTEX,
    fragmentShader,
    uniforms: { ...LOOP_UNIFORM, ...uniforms },
    blending: NoBlending,
    depthTest: false,
    depthWrite: false,
  });

/** Starts all builds at once. The driver then works on several programs side by side. */
export function warmUp(renderer: WebGLRenderer, target: WebGLRenderTarget, materials: readonly ShaderMaterial[]): void {
  const scene = new Scene();
  const plane = new PlaneGeometry(2, 2);
  for (const material of materials) scene.add(new Mesh(plane, material));
  const before = renderer.getRenderTarget();
  renderer.setRenderTarget(target);
  renderer.compile(scene, QUAD);
  renderer.setRenderTarget(before);
  plane.dispose();
}

type SurfaceName = keyof typeof SURFACES;

export function createTextures(renderer: WebGLRenderer, size: number): ProceduralTextures {
  const anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  const options = {
    depthBuffer: false,
    generateMipmaps: true,
    minFilter: LinearMipmapLinearFilter,
    magFilter: LinearFilter,
    wrapS: RepeatWrapping,
    wrapT: RepeatWrapping,
    anisotropy,
  } as const;
  const height = new WebGLRenderTarget(size, size, {
    type: renderer.extensions.has('EXT_color_buffer_float') ? FloatType : HalfFloatType,
    depthBuffer: false,
    minFilter: NearestFilter,
    magFilter: NearestFilter,
  });
  const jobs = (Object.keys(SURFACES) as SurfaceName[]).map((name) => ({
    name,
    relief: passMaterial(reliefFragment(SURFACES[name].relief)),
    shade: passMaterial(shadeFragment(SURFACES[name].shade), {
      tRelief: { value: height.texture },
      uTile: { value: TILE[name] },
    }),
  }));
  const waves = passMaterial(RIPPLE_FRAGMENT);
  warmUp(renderer, height, [waves, ...jobs.flatMap((job) => [job.relief, job.shade])]);

  const targets: WebGLRenderTarget[] = [];
  const surfaces = Object.fromEntries(
    jobs.map(({ name, relief, shade }) => {
      const maps = new WebGLRenderTarget(size, size, { ...options, count: 2, type: UnsignedByteType });
      drawPass(renderer, height, relief);
      drawPass(renderer, maps, shade);
      relief.dispose();
      shade.dispose();
      targets.push(maps);
      return [name, { albedo: maps.textures[0]!, detail: maps.textures[1]! }];
    }),
  ) as Record<SurfaceName, SurfaceMaps>;
  const rippleSize = Math.min(512, size);
  const ripples = new WebGLRenderTarget(rippleSize, rippleSize, { ...options, type: HalfFloatType });
  drawPass(renderer, ripples, waves);
  waves.dispose();
  targets.push(ripples);
  height.dispose();

  return { ...surfaces, ripples: ripples.texture, dispose: () => targets.forEach((target) => target.dispose()) };
}
