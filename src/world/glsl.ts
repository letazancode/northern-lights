/**
 * Set this uniform to 1 in every material that uses NOISE_GLSL. A loop limit that the compiler cannot
 * see stays a loop. Direct3D would unroll constant loops into huge programs that take seconds to build.
 */
export const LOOP_UNIFORM = { uOne: { value: 1 } };

/** Shader pieces shared by the baked maps, the sky and the ground. Integer hashes, so results repeat. */
export const NOISE_GLSL = /* glsl */ `
uniform int uOne;
uvec2 hashU( ivec2 p ) {
  uvec2 q = uvec2( p ) * uvec2( 1597334673U, 3812015801U );
  uint n = ( q.x ^ q.y ) * 1597334673U;
  n ^= n >> 15U;
  return uvec2( n * 2246822519U, n * 3266489917U );
}
vec2 hash22( ivec2 p ) { return vec2( hashU( p ) >> 8U ) * ( 1.0 / 16777216.0 ); }
float hash12( ivec2 p ) { return hash22( p ).x; }
ivec2 wrapCell( ivec2 p, ivec2 period ) { return ( ( p % period ) + period ) % period; }

/* Gradient noise that repeats every 'period' cells. About -1 to 1. */
float tileNoise( vec2 p, ivec2 period, int seed ) {
  vec2 cell = floor( p );
  vec2 f = p - cell;
  vec2 u = f * f * f * ( f * ( f * 6.0 - 15.0 ) + 10.0 );
  uvec2 a = uvec2( wrapCell( ivec2( cell ), period ) + seed * 131 );
  uvec2 b = uvec2( wrapCell( ivec2( cell ) + 1, period ) + seed * 131 );
  uvec4 n = ( uvec4( a.x, b.x, a.x, b.x ) * 1597334673U ) ^ ( uvec4( a.y, a.y, b.y, b.y ) * 3812015801U );
  n *= 1597334673U;
  n ^= n >> 15U;
  n *= 2246822519U;
  vec4 angle = vec4( n >> 8U ) * ( 6.2831853 / 16777216.0 );
  vec4 g = cos( angle ) * ( f.x - vec4( 0.0, 1.0, 0.0, 1.0 ) ) + sin( angle ) * ( f.y - vec4( 0.0, 0.0, 1.0, 1.0 ) );
  return 1.5 * mix( mix( g.x, g.y, u.x ), mix( g.z, g.w, u.x ), u.y );
}
float tileFbm( vec2 uv, ivec2 cells, int octaves, int seed ) {
  float sum = 0.0;
  float amp = 0.5;
  for ( int i = 0; i < octaves * uOne; i ++ ) {
    sum += amp * tileNoise( uv * vec2( cells ), cells, seed + i );
    cells *= 2;
    amp *= 0.5;
  }
  return sum;
}
vec2 cellOffset; // from the point to the nearest cell centre, set by tileCells
/* Nearest-cell distances (x, y), distance to the cell edge (z) and a cell number (w). */
vec4 tileCells( vec2 p, ivec2 period, int seed, float jitter ) {
  ivec2 i = ivec2( floor( p ) );
  vec2 f = p - vec2( i );
  float d1 = 9.0;
  float d2 = 9.0;
  float id = 0.0;
  vec2 near = vec2( 0.0 );
  for ( int y = -1; y <= uOne; y ++ ) for ( int x = -1; x <= uOne; x ++ ) {
    ivec2 o = ivec2( x, y );
    ivec2 cell = wrapCell( i + o, period ) + seed * 173;
    vec2 r = vec2( o ) + 0.5 + jitter * ( hash22( cell ) - 0.5 ) - f;
    float d = dot( r, r );
    if ( d < d1 ) { d2 = d1; d1 = d; near = r; id = hash12( cell + 7919 ); }
    else if ( d < d2 ) d2 = d;
  }
  cellOffset = near;
  float edge = 9.0;
  for ( int y = -1; y <= uOne; y ++ ) for ( int x = -1; x <= uOne; x ++ ) {
    ivec2 o = ivec2( x, y );
    ivec2 cell = wrapCell( i + o, period ) + seed * 173;
    vec2 r = vec2( o ) + 0.5 + jitter * ( hash22( cell ) - 0.5 ) - f;
    vec2 span = r - near;
    if ( dot( span, span ) > 1e-5 ) edge = min( edge, dot( 0.5 * ( near + r ), normalize( span ) ) );
  }
  return vec4( sqrt( d1 ), sqrt( d2 ), edge, id );
}
`;
