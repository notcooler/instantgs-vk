#include "densify/probe_grid.wgsl"
params {
  split_flags: [u32]  freq: [u32]  probe_slot: [u32]  probe_count: [u32]  probe_lossgrad: [f32]
  split_k: [u32]  keep_bits: [u32]  repeats: [u32]  too_large: [u32]
  n: u32  probes: u32  split_ratio: f32  loss_ratio: f32  loss_eps: f32
}
fn probeKeepBits(slot: u32) -> u32 {
  var sum = 0.0; var cells = 0.0;
  for (var c = 0u; c < PROBE_CELLS; c++) {
    let seen = f32(probe_count[slot * PROBE_CELLS + c] & 0xffffu);
    if (seen > 0.0) { sum += probe_lossgrad[slot * PROBE_CELLS + c] / seen; cells += 1.0; }
  }
  let mean = sum / max(cells, 1.0);
  var bits = 0u;
  for (var c = 0u; c < PROBE_CELLS; c++) {
    let cell = probe_count[slot * PROBE_CELLS + c];
    let seen = f32(cell & 0xffffu);
    let inv = 1.0 / max(seen, 1.0);
    let base = seen > 0.0 && f32(cell >> 16u) * inv > p.split_ratio;
    var loss = 1.0;
    if (mean > p.loss_eps) { loss = probe_lossgrad[slot * PROBE_CELLS + c] * inv / max(mean, p.loss_eps); }
    if (base && loss >= p.loss_ratio) { bits |= 1u << c; }
  }
  return bits;
}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) { return; }
  var children = 0u;
  if (split_flags[i] != 0u) {
    let f = vec2u(freq[i * 3u + 1u], freq[i * 3u + 2u]);
    let k = max(vec3u(f.x >> 16u, f.y & 0xffffu, f.y >> 16u), vec3u(1u));
    split_k[i * 3u] = k.x;
    split_k[i * 3u + 1u] = k.y;
    split_k[i * 3u + 2u] = k.z;
    let layer = k.x * k.y;  // fits: both have 16 bits
    let cells = layer * k.z;
    if (any(k == vec3u(0xffffu)) || layer > 0xffffffffu / k.z || cells > 0x7fffffffu) {
      atomicOr(&too_large[0], 1u);
    } else if (p.probes != 0u) {
      let bits = probeKeepBits(probe_slot[i]);
      keep_bits[i] = bits;
      let x = axisCells(k.x); let y = axisCells(k.y); let z = axisCells(k.z);
      for (var c = 0u; c < PROBE_CELLS; c++) {
        if (((bits >> c) & 1u) != 0u) { children += x[c / 9u] * y[(c / 3u) % 3u] * z[c % 3u]; }
      }
    } else {
      children = cells;
    }
    // Sums of such counts could wrap 32 bits, and no device could hold them.
    if (children > (1u << 28u)) { atomicOr(&too_large[0], 2u); children = 0u; }
  }
  repeats[i] = children;
}
