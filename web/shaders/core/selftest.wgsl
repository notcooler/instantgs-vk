#include "common/atomic_float.wgsl"
params { o: [u32]  n: u32  k: f32 }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i < p.n) { atomicAddF(&o[i], p.k * f32(i)); }
}
