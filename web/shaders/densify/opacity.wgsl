#include "densify/common.wgsl"
params { opacity: [f32]  n: u32  cap: u32  value: f32 }
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) { return; }
  let s = sigmoid(opacity[i]);
  opacity[i] = logit(select(s * p.value, min(s, p.value), p.cap != 0u));
}
