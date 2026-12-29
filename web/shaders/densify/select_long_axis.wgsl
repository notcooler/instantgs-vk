#include "densify/common.wgsl"
#include "densify/mean_gradients.wgsl"
params {
  dens: [u32]  opacity: [f32]  flags: [u32]
  n: u32  gate: u32  threshold: f32  child_opacity_scale: f32  min_opacity: f32
}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) { return; }
  let grads = meanGradients(i);
  const eps = 1.0e-8;
  let x = 1.0 - clamp((grads.x + eps) / (grads.y + eps), 0.0, 1.0);
  let x2 = x * x; let x4 = x2 * x2; let x8 = x4 * x4;
  var selected = abs(grads.y) * (0.8 + 25.0 * (x8 * x4 * (x2 * x))) >= p.threshold;
  if (p.gate != 0u) {
    selected = selected && sigmoid(childOpacityLogit(opacity[i], p.child_opacity_scale)) >= p.min_opacity;
  }
  flags[i] = u32(selected);
}
