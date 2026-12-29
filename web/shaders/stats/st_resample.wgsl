#include "stats/st_common.wgsl"
// Bilinear downsampling of a three-channel image, optionally divided by the maximum trace.
@id(0) override NORMALIZE: u32 = 0u;
params { src: [vec3f]  dst: [vec3f]  max_trace: [f32]  in_size: i32 x 2  out_size: i32 x 2 }
fn fetch(x: i32, y: i32) -> vec3f { return src[y * p.in_size[0] + x]; }
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  let q = vec2i(id.xy);
  let in_size = vec2i(p.in_size[0], p.in_size[1]);
  let out_size = vec2i(p.out_size[0], p.out_size[1]);
  if (any(q >= out_size)) { return; }
  let t = bilinearTaps(vec2f(in_size) / vec2f(out_size), q, in_size);
  var v = bilinear3(fetch(t.a.x, t.a.y), fetch(t.b.x, t.a.y), fetch(t.a.x, t.b.y), fetch(t.b.x, t.b.y), t.w);
#if NORMALIZE
  v /= max_trace[0] + 1e-6;
#endif
  dst[q.y * out_size.x + q.x] = v;
}
