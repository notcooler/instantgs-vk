#include "stats/st_common.wgsl"
// Band response |current - next| at full size, bilinearly sampled at the band size. `next` may be a smaller image that
// is upsampled first.
@id(0) override UPSAMPLED: u32 = 0u;
params { current: [vec3f]  next: [vec3f]  dst: [f32]  in_size: i32 x 2  next_size: i32 x 2  out_size: i32 x 2 }
fn fetchNext(x: i32, y: i32) -> vec3f { return next[y * p.next_size[0] + x]; }
fn response(x: i32, y: i32) -> f32 {
  let in_size = vec2i(p.in_size[0], p.in_size[1]);
  let i = y * in_size.x + x;
#if UPSAMPLED
  let next_size = vec2i(p.next_size[0], p.next_size[1]);
  let t = bilinearTaps(vec2f(next_size) / vec2f(in_size), vec2i(x, y), next_size);
  let n = bilinear3(fetchNext(t.a.x, t.a.y), fetchNext(t.b.x, t.a.y), fetchNext(t.a.x, t.b.y),
                    fetchNext(t.b.x, t.b.y), t.w);
#else
  let n = next[i];
#endif
  return length(current[i] - n);
}
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  let q = vec2i(id.xy);
  let in_size = vec2i(p.in_size[0], p.in_size[1]);
  let out_size = vec2i(p.out_size[0], p.out_size[1]);
  if (any(q >= out_size)) { return; }
  let t = bilinearTaps(vec2f(in_size) / vec2f(out_size), q, in_size);
  dst[q.y * out_size.x + q.x] = bilinear(response(t.a.x, t.a.y), response(t.b.x, t.a.y), response(t.a.x, t.b.y),
                                         response(t.b.x, t.b.y), t.w);
}
