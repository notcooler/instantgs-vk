#include "stats/st_common.wgsl"
// One axis of a separable Gaussian blur with reflected borders.
@id(0) override CHANNELS: u32 = 3u;  // 1 or 3 floats per pixel
@id(1) override VERTICAL: u32 = 0u;
@id(2) override RGBA8: u32 = 0u;     // source holds packed bytes
params {
#if RGBA8
  src: [u32]
#else
  src: [f32]
#endif
  dst: [f32]  width: i32  height: i32  radius: i32  w: f32 x 16
}
fn fetch(x: i32, y: i32) -> vec3f {
  let i = u32(y * p.width + x);
#if RGBA8
  return unpackRgb(src[i]);
#else
  if (CHANNELS == 1u) { return vec3f(src[i], 0.0, 0.0); }
  return vec3f(src[3u * i], src[3u * i + 1u], src[3u * i + 2u]);
#endif
}
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  let q = vec2i(id.xy);
  if (q.x >= p.width || q.y >= p.height) { return; }
  var sum = vec3f(0.0);
  for (var k = -p.radius; k <= p.radius; k++) {
    var at = q;
    if (VERTICAL != 0u) { at.y = reflectIndex(q.y + k, p.height); } else { at.x = reflectIndex(q.x + k, p.width); }
    sum += p.w[k + p.radius] * fetch(at.x, at.y);
  }
  let i = u32(q.y * p.width + q.x);
  if (CHANNELS == 1u) {
    dst[i] = sum.x;
  } else {
    dst[3u * i] = sum.x;
    dst[3u * i + 1u] = sum.y;
    dst[3u * i + 2u] = sum.z;
  }
}
