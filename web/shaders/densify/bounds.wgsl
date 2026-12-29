#include "densify/ordered_bits.wgsl"
// Min and max of the selected positions as ordered bits: bounds[0..2] = min (preset to ~0), [3..5] = max (0).
params { xyz: [vec3f]  ids: [u32]  bounds: [u32]  n: u32 }
var<workgroup> lo_s: array<atomic<u32>, 3>;
var<workgroup> hi_s: array<atomic<u32>, 3>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32) {
  if (local < 3u) { atomicStore(&lo_s[local], 0xffffffffu); }
  workgroupBarrier();
  let i = id.x;
  if (i < p.n) {
    let x = xyz[ids[i]];
    for (var c = 0u; c < 3u; c++) {
      let u = orderedBits(x[c]);
      atomicMin(&lo_s[c], u);
      atomicMax(&hi_s[c], u);
    }
  }
  workgroupBarrier();
  if (local < 3u) {
    atomicMin(&bounds[local], atomicLoad(&lo_s[local]));
    atomicMax(&bounds[3u + local], atomicLoad(&hi_s[local]));
  }
}
