#include "raster/visible.wgsl"
// Zeroes the gradient records of visible splats.
@id(0) override ABS_GRAD: u32 = 0u;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u) {
  let i = id.x; let splat = group.y * p.count + i;
  if (i >= p.count || !splatVisible(splat)) { return; }
  for (var k = 0u; k < 10u; k++) { grads[splat * 10u + k] = 0.0; }
#if ABS_GRAD
  grads_abs[splat * 2u] = 0.0;
  grads_abs[splat * 2u + 1u] = 0.0;
#endif
}
