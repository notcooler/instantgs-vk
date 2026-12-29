#include "densify/ordered_bits.wgsl"
// 63-bit Morton codes, 21 bits per axis, low word first.
params { xyz: [vec3f]  ids: [u32]  bounds: [u32]  keys: [vec2u]  n: u32 }
fn spread10(x: u32) -> u32 {
  var v = (x | (x << 16u)) & 0x030000ffu;
  v = (v | (v << 8u)) & 0x0300f00fu;
  v = (v | (v << 4u)) & 0x030c30c3u;
  return (v | (v << 2u)) & 0x09249249u;
}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) { return; }
  let x = xyz[ids[i]];
  var key = vec2u(0u);
  for (var c = 0u; c < 3u; c++) {
    let lo = orderedFloat(bounds[c]);
    let span = max(orderedFloat(bounds[3u + c]) - lo, 1e-12);
    let v = u32(clamp((x[c] - lo) * (2097151.0 * (1.0 / span)), 0.0, 2097151.0));
    let low = spread10(v & 1023u) << c;
    let mid = spread10((v >> 10u) & 1023u) << c;
    key.x |= low | (mid << 30u);
    key.y |= (mid >> 2u) | ((v >> 20u) << (28u + c));
  }
  keys[i] = key;
}
