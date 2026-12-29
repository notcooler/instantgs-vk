#include "core/radix.wgsl"
var<workgroup> h: array<atomic<u32>, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) id: u32, @builtin(workgroup_id) group: vec3u) {
  let n = keyCount();
  let blocks = (n + BLOCK - 1u) / BLOCK;
  for (var r = 0u; r < BATCHES; r++) {
    let i = group.x * BLOCK + r * 256u + id;
    if (i >= n) { break; }
    let lo = keys[i * p.words];
    var hi = 0u;
    if (p.words == 2u) { hi = keys[i * 2u + 1u]; }
    atomicAdd(&h[digitOf(lo, hi)], 1u);
  }
  workgroupBarrier();
  hist[id * blocks + group.x] = atomicLoad(&h[id]);
}
