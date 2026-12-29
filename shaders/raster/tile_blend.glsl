// Splat evaluation shared by blend and backward, so both see the same alphas. One invocation per pixel of a tile;
// splats are fetched in rounds of 128, one per invocation.
#ifdef FLAT_WORKGROUP  // full subgroups need a multiple of the subgroup size in x
layout(local_size_x = 128) in;
#else
layout(local_size_x = 16, local_size_y = 8) in;
#endif
#ifndef ROUND
#define ROUND 128u
#endif
const float STOP_TRANSMITTANCE = 1.0 / 8192.0;

shared vec4 s_factor[ROUND];   // Cholesky factor s, w, t of the negated conic; log2 opacity
shared vec2 s_offset[ROUND];   // mean relative to the tile's first pixel
shared vec3 s_rgb[ROUND];

void fetchSplat(uint slot, uint splat, vec2 origin) {
  SplatGeometry g = p.geometry.v[splat];
  uvec2 a = p.appearance.v[splat];
  vec4 q = negatedConicOpacity(g);
  vec2 bo = unpackHalf2x16(a.y);
  float s = sqrt(max(q.x, 5.9604644775390625e-08)), w = q.y / s;
  s_factor[slot] = vec4(s, w, sqrt(max(q.z - w * w, 0.0)), bo.y);
  s_offset[slot] = g.mean - origin;
  s_rgb[slot] = vec3(unpackHalf2x16(a.x), bo.x);
}

// log2(alpha) of splat `slot` at tile pixel l
float splatPower(uint slot, vec2 l) {
  vec4 f = s_factor[slot];
  vec2 d = l - s_offset[slot];
  float u = f.x * d.x + f.y * d.y, v = f.z * d.y;
  return f.w - u * u - v * v;
}

// Upstream tests the stop threshold before every fourth splat.
bool stopsAt(uint slot, float T) { return (slot & 3u) == 0u && T <= STOP_TRANSMITTANCE; }
