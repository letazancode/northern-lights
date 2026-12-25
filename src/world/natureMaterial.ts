import { type IUniform, MeshStandardMaterial, type MeshStandardMaterialParameters, ShaderChunk } from 'three';
import { CLIMATE_ATMO_GLSL, type ClimateUniforms } from '../engine/LightTransport';
import { SKY_REFLECTION_GLSL } from './AuroraSky';
import { LOOP_UNIFORM, NOISE_GLSL } from './glsl';

export interface NatureOptions {
  /** Unique name. It also keys the compiled program. */
  readonly name: string;
  /** Tells programs apart that share a name but not their code. */
  readonly variant?: string;
  /**
   * `LightTransport.uniforms`. The material then has the air, snow and rock light of CLIMATE_ATMO_GLSL in its head and
   * `icelandHeightFog` after its finish, in place of the scene fog and of `aerial`, which gives back its colour unchanged.
   */
  readonly climate?: ClimateUniforms;
  readonly uniforms: Record<string, IUniform>;
  readonly parameters?: MeshStandardMaterialParameters;
  /** Declarations for the vertex stage. */
  readonly vertexHead?: string;
  /** May change `transformed`. */
  readonly displace?: string;
  /** Declarations for the fragment stage. */
  readonly head?: string;
  /**
   * Sets any of: vec3 sAlbedo, vec3 sNormal (world), float sRough, float sAo, vec3 sEmit,
   * float sGloss (share of the plain sky reflection to keep), float sOpen (share of the sky that far land leaves
   * open: it dims only light that has no shadow map).
   * Can read vWorld, vFacing (world normal) and toEye.
   */
  readonly surface: string;
  /** May change `outgoingLight` after lighting. */
  readonly finish?: string;
}

/**
 * The shadow of the moon for light that a material adds after the lamps of Three.js, 1 in the open. It is always 1
 * without the cascades of LightTransport.
 */
const keyShadow = () => /* glsl */ `
float natureKeyShadow() {
  #if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS == 3
    ${ShaderChunk.shadowmap_pars_fragment.includes('icelandKeyShadow') ? 'if ( icelandKeyKnown ) return icelandKeyOpen;\n    return receiveShadow ? icelandKeyShadow() : 1.0' : 'return 1.0'};
  #else
    return 1.0;
  #endif
}`;

const declared = (pattern: RegExp) => [...SKY_REFLECTION_GLSL.matchAll(pattern)].map((match) => match[1]!);
/** What only the whole sky has: its functions, tables, colours and `skyPixel`. */
const SKY_CODE = new RegExp(`\\b(?:${[...declared(/^(?:void|float|int|bool|[iu]?vec[234]) (\w+)(?=\(| =)/gm), ...declared(/^const \w+ (\w+)/gm)].join('|')})\\b`);
const SKY_DEFINES = (SKY_REFLECTION_GLSL.match(/^#define .*$/gm) ?? []).join('\n');
const SKY_UNIFORMS = [...SKY_REFLECTION_GLSL.matchAll(/^uniform \w+ (\w+).*$/gm)].map(([line, name]) => ({ line, uses: new RegExp(`\\b${name}\\b`) }));

/**
 * The sky is 500 lines of code for the driver to read. A material that has a baked sky and calls none of it gets only the
 * uniforms that it reads. Without a baked sky the reflection still comes from the live one.
 */
function skyFor(source: string): string {
  const code = source.replace(/\/\*[\s\S]*?\*\/|\/\/.*/g, '');
  if (SKY_CODE.test(code)) return SKY_REFLECTION_GLSL;
  const own = SKY_UNIFORMS.filter(({ uses }) => uses.test(code)).map(({ line }) => line);
  return `#ifdef USE_ENVMAP\n${[SKY_DEFINES, ...own].join('\n')}\n#else\n${SKY_REFLECTION_GLSL}\n#endif`;
}

/**
 * Standard physically based lighting, with surface values from a shader snippet. Reflections come from
 * `scene.environment` where there is one, else from the live aurora sky, and never from both.
 */
export function natureMaterial(options: NatureOptions): MeshStandardMaterial {
  const { climate } = options;
  const material = new MeshStandardMaterial({ metalness: 0, ...options.parameters });
  if (climate) material.fog = false; // icelandHeightFog is all of the air
  material.name = options.name;
  const key = [options.name, options.variant ?? '', climate ? 'climate' : ''].join('|');
  material.customProgramCacheKey = () => key;
  let head = options.head ?? '';
  let finish = options.finish ?? '';
  if (climate) {
    head = head.replace(AERIAL_GLSL, 'vec3 aerial( vec3 color, vec3 at ) { return color; }');
    if (!/uniform\s+vec3\s+uAuroraLight\b/.test(head)) head = `uniform vec3 uAuroraLight;\n${head}`;
    finish += '\noutgoingLight = icelandHeightFog( outgoingLight, vWorld, cameraPosition, uAuroraLight );';
  }
  material.onBeforeCompile = (shader) => {
    const air = climate ? CLIMATE_ATMO_GLSL + keyShadow() : '';
    Object.assign(shader.uniforms, LOOP_UNIFORM, climate, options.uniforms);
    shader.vertexShader = shader.vertexShader
      .replace(
        'void main() {',
        `varying vec3 vWorld;\nvarying vec3 vFacing;\n${options.vertexHead ?? ''}\nvoid main() {`,
      )
      .replace('#include <begin_vertex>', `#include <begin_vertex>\n${options.displace ?? ''}`)
      .replace(
        '#include <project_vertex>',
        /* glsl */ `#include <project_vertex>
        vec4 worldAt = vec4( transformed, 1.0 );
        #ifdef USE_INSTANCING
          worldAt = instanceMatrix * worldAt;
        #endif
        vWorld = ( modelMatrix * worldAt ).xyz;
        vFacing = inverseTransformDirection( transformedNormal, viewMatrix );`,
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        'void main() {',
        `varying vec3 vWorld;\nvarying vec3 vFacing;\n${NOISE_GLSL}\n${skyFor(`${air}\n${head}\n${options.surface}\n${finish}`)}\n${air}\n${head}\nvoid main() {`,
      )
      .replace(
        '#include <map_fragment>',
        /* glsl */ `
        vec3 toEye = normalize( cameraPosition - vWorld );
        vec3 sAlbedo = vec3( 0.02 );
        vec3 sNormal = normalize( vFacing );
        float sRough = 0.8;
        float sAo = 1.0;
        float sGloss = 1.0;
        float sOpen = 1.0;
        vec3 sEmit = vec3( 0.0 );
        ${options.surface}
        diffuseColor.rgb = sAlbedo;`,
      )
      .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = sRough;')
      .replace(
        '#include <normal_fragment_maps>',
        'normal = normalize( ( viewMatrix * vec4( sNormal, 0.0 ) ).xyz );',
      )
      .replace('#include <emissivemap_fragment>', 'totalEmissiveRadiance += sEmit;')
      .replace(
        '#include <lights_fragment_maps>',
        /* glsl */ `#include <lights_fragment_maps>
        #ifdef USE_ENVMAP
          // The baked sky is the reflection. A mirror that the finish draws takes its place, never joins it.
          radiance *= sGloss * computeSpecularOcclusion( saturate( dot( geometryNormal, geometryViewDir ) ), sAo * sOpen, material.roughness );
        #else
          vec3 skyRay = reflect( -toEye, sNormal );
          // Peaks hide the lowest sky, and rays that go down meet dark ground.
          float skyOpen = smoothstep( -0.12, 0.30, skyRay.y );
          radiance += skyToward( normalize( vec3( skyRay.x, abs( skyRay.y ), skyRay.z ) ), roughnessFactor ) * skyOpen * sGloss * sAo * sOpen;
        #endif`,
      )
      .replace(
        '#include <aomap_fragment>',
        /* glsl */ `
        reflectedLight.indirectDiffuse *= sAo * sOpen;
        reflectedLight.directDiffuse *= mix( 1.0, sAo, 0.45 );
        reflectedLight.directSpecular *= sAo;`,
      )
      .replace('#include <opaque_fragment>', `${finish}\n#include <opaque_fragment>`);
  };
  return material;
}

/** Samples a surface map on the three world planes. No stretching on any slope. */
export const TRIPLANAR_GLSL = /* glsl */ `
struct Triplanar { vec4 albedo; vec3 normal; float rough; float ao; };
Triplanar triplanar( sampler2D albedoMap, sampler2D detailMap, vec3 p, vec3 dx, vec3 dy, vec3 n, float scale, float bump ) {
  vec3 w = pow( abs( n ), vec3( 5.0 ) );
  w /= w.x + w.y + w.z;
  p *= scale; dx *= scale; dy *= scale;
  Triplanar t = Triplanar( vec4( 0.0 ), vec3( 0.0 ), 0.0, 0.0 );
  vec3 tilt = vec3( 0.0 );
  if ( w.x > 0.02 ) {
    vec4 d = textureGrad( detailMap, p.zy, dx.zy, dy.zy );
    t.albedo += w.x * textureGrad( albedoMap, p.zy, dx.zy, dy.zy );
    tilt += w.x * vec3( 0.0, d.y * 2.0 - 1.0, d.x * 2.0 - 1.0 );
    t.rough += w.x * d.z; t.ao += w.x * d.w;
  }
  if ( w.y > 0.02 ) {
    vec4 d = textureGrad( detailMap, p.xz, dx.xz, dy.xz );
    t.albedo += w.y * textureGrad( albedoMap, p.xz, dx.xz, dy.xz );
    tilt += w.y * vec3( d.x * 2.0 - 1.0, 0.0, d.y * 2.0 - 1.0 );
    t.rough += w.y * d.z; t.ao += w.y * d.w;
  }
  if ( w.z > 0.02 ) {
    vec4 d = textureGrad( detailMap, p.xy, dx.xy, dy.xy );
    t.albedo += w.z * textureGrad( albedoMap, p.xy, dx.xy, dy.xy );
    tilt += w.z * vec3( d.x * 2.0 - 1.0, d.y * 2.0 - 1.0, 0.0 );
    t.rough += w.z * d.z; t.ao += w.z * d.w;
  }
  t.albedo.rgb *= t.albedo.rgb;
  t.normal = normalize( n + tilt * bump );
  return t;
}
`;

/**
 * Cold night air between the eye and a far mountain, on top of the scene fog. The air is thicker near
 * the ground, so the foot of a wall fades before its crest. It needs the uniform vec3 uAuroraLight.
 * With `climate`, natureMaterial takes it out and uses `icelandHeightFog`.
 */
export const AERIAL_GLSL = /* glsl */ `
vec3 aerial( vec3 color, vec3 at ) {
  const vec3 AIR = vec3( 0.0021, 0.0056, 0.0103 ); // #07111A
  float range = max( distance( cameraPosition, at ) - 150.0, 0.0 );
  float climb = max( at.y, 1.0 ) / 170.0;
  float thin = ( 1.0 - exp( -climb ) ) / climb; // mean air density on the way up
  float share = 1.0 - exp( -range * 0.0017 * thin );
  return mix( color, AIR + uAuroraLight * vec3( 0.0010, 0.0022, 0.0024 ), share );
}
`;
