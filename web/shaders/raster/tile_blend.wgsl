#include "raster/params.wgsl"
// Splat evaluation shared by blend and backward, so both see the same alphas. One invocation per pixel of a tile;
// splats are fetched in rounds of ROUND (defined by the shader), one per invocation.
const STOP_TRANSMITTANCE = 1.0 / 8192.0;

var<workgroup> s_factor: array<vec4f, ROUND>;  // Cholesky factor s, w, t of the negated conic; log2 opacity
var<workgroup> s_offset: array<vec2f, ROUND>;  // mean relative to the tile's first pixel
var<workgroup> s_rgb: array<vec3f, ROUND>;

fn fetchSplat(slot: u32, splat: u32, origin: vec2f) {
  let g = geometry[splat];
  let a = appearance[splat];
  let q = negatedConicOpacity(g);
  let bo = unpack2x16float(a.y);
  let s = sqrt(max(q.x, 5.9604644775390625e-08)); let w = q.y / s;
  s_factor[slot] = vec4f(s, w, sqrt(max(q.z - w * w, 0.0)), bo.y);
  s_offset[slot] = g.mean - origin;
  s_rgb[slot] = vec3f(unpack2x16float(a.x), bo.x);
}

// log2(alpha) of splat `slot` at tile pixel l
fn splatPower(slot: u32, l: vec2f) -> f32 {
  let f = s_factor[slot];
  let d = l - s_offset[slot];
  let u = f.x * d.x + f.y * d.y; let v = f.z * d.y;
  return f.w - u * u - v * v;
}

// Upstream tests the stop threshold before every fourth splat.
fn stopsAt(slot: u32, T: f32) -> bool { return (slot & 3u) == 0u && T <= STOP_TRANSMITTANCE; }
