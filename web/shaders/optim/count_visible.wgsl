#include "optim/frame_access.wgsl"
// Visible Gaussians of each view, for the opacity entropy mean. counts were zeroed before.
params { visible: [u32]  counts: [u32]  count: u32  views: u32 }
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let words = (p.count + 31u) / 32u; let i = id.x;
  if (i >= words * p.views) { return; }
  let view = i / words; let n = countOneBits(visibleWord(view, p.count, i % words));
  if (n != 0u) { atomicAdd(&counts[view], n); }
}
