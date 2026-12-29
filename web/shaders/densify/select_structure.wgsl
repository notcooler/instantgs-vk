#include "densify/mean_gradients.wgsl"
params {
  dens: [u32]  freq: [u32]  scaling: [vec3f]  clone_flags: [u32]  split_flags: [u32]  prune: [u32]  protect: [u32]
  n: u32  ratio_grad: f32  split_ratio: f32  prune_ratio: f32  grad: f32  grad_abs: f32  dense_extent: f32
  importance: f32
}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) { return; }
  let grads = abs(meanGradients(i));
  let grad_high = grads.x >= p.grad;
  let abs_high = grads.y >= p.grad_abs;
  let f = vec2u(freq[i * 3u], freq[i * 3u + 1u]);
  let views = f32(f.x & 0xffffu);
  let valid = views > 0.0;
  var high = 0.0; var low = 0.0;
  if (valid) {
    high = f32(f.x >> 16u) / views;
    low = f32(f.y & 0xffffu) / views;
  }
  let high_ratio = high > p.split_ratio && grads.x >= p.ratio_grad;
  let raw = scaling[i];
  let max_scale = exp(max(raw.x, max(raw.y, raw.z)));
  let important = views > p.importance;
  let clone = important && max_scale <= p.dense_extent && (high_ratio || grad_high);
  let split = important && max_scale > p.dense_extent && (high_ratio || abs_high);
  clone_flags[i] = u32(clone);
  split_flags[i] = u32(split);
  prune[i] = u32((low > p.prune_ratio && valid) || (dens[i * DENS_WORDS + DENS_META] & 0x10000u) == 0u);
  protect[i] = u32(high_ratio || clone || split);
}
