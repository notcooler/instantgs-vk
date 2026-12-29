#include "densify/common.wgsl"
params {
  opacity: [f32]  scaling: [vec3f]  prune: [u32]  has_children: [u32]  keep: [u32]
  n: u32
  masked: u32  // leading Gaussians that prune and has_children cover
  min_opacity: f32  max_scale: f32
}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) { return; }
  var gone = sigmoid(opacity[i]) < p.min_opacity;
  if (p.max_scale > 0.0) {
    let s = scaling[i];
    gone = gone || exp(max(s.x, max(s.y, s.z))) > p.max_scale;
  }
  if (i < p.masked) { gone = gone || prune[i] != 0u || has_children[i] != 0u; }
  keep[i] = u32(!gone);
}
