#include "densify/common.wgsl"
#include "common/packed.wgsl"
// Optimizer prune: sort keys (bits of the non-negative score, +inf when not eligible).
params {
  dens: [u32]  opacity: [f32]
#if PACKED
  moments: [u32]
#else
  moments: [vec2f]
#endif
  prune: [u32]  protect: [u32]  keys: [u32]  ids: [u32]  ineligible: [u32]
  n: u32  zeroed_step: i32  step: i32  log2_beta2: f32  min_opacity: f32  denominator_floor: f32
}
var<workgroup> count_s: atomic<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32) {
  let i = id.x;
  if (i < p.n) {
    let at = i * 11u + 10u;  // the opacity in AdamBuffers::geometry
#if PACKED
    let root = unpackRoot(moments[at] & 0xffffu, 10u);
#else
    let root = moments[at].y;
#endif
    let start = max(i32(dens[i * DENS_WORDS + DENS_META] >> 17u), p.zeroed_step);
    let moment = root * root / (1.0 - exp2(f32(max(p.step - start, 1)) * p.log2_beta2));
    let alpha = sigmoid(opacity[i]);
    let rest = 1.0 - alpha;
    let score = moment / max(rest * rest, p.denominator_floor);
    let eligible = prune[i] == 0u && protect[i] == 0u && alpha >= p.min_opacity && moment > 0.0;
    let key = select(0x7f800000u, bitcast<u32>(score), eligible);
    keys[i] = key;
    ids[i] = i;
    if (key >= 0x7f800000u) { atomicAdd(&count_s, 1u); }
  }
  workgroupBarrier();
  if (local == 0u) {
    let count = atomicLoad(&count_s);
    if (count != 0u) { atomicAdd(&ineligible[0], count); }
  }
}
