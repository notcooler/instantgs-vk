#include "core/radix.wgsl"
var<workgroup> bits: array<atomic<u32>, 256 * 8>;
var<workgroup> next: array<atomic<u32>, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) id: u32, @builtin(workgroup_id) group: vec3u) {
  let n = keyCount();
  let blocks = (n + BLOCK - 1u) / BLOCK;
  atomicStore(&next[id], hist[id * blocks + group.x]);
  var base = group.x * BLOCK;
  let word = id >> 5u;
  let bit = 1u << (id & 31u);
  for (var r = 0u; r < BATCHES; r++) {
    workgroupBarrier();
    if (base >= n) { break; }
    let i = base + id;
    var lo = 0u; var hi = 0u; var d = 0u;
    let live = i < n;
    if (live) {
      lo = keys[i * p.words];
      if (p.words == 2u) { hi = keys[i * 2u + 1u]; }
      d = digitOf(lo, hi);
      atomicOr(&bits[d * 8u + word], bit);
    }
    workgroupBarrier();
    if (live) {
      var at = atomicLoad(&next[d]) + countOneBits(atomicLoad(&bits[d * 8u + word]) & (bit - 1u));
      for (var w = 0u; w < word; w++) { at += countOneBits(atomicLoad(&bits[d * 8u + w])); }
      keys_out[at * p.words] = lo;
      if (p.words == 2u) { keys_out[at * 2u + 1u] = hi; }
      if (p.has_vals != 0u) { vals_out[at] = vals[i]; }
    }
    workgroupBarrier();
    if (live) {
      atomicAdd(&next[d], 1u);
      atomicAnd(&bits[d * 8u + word], ~bit);
    }
    base += 256u;
  }
}
