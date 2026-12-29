// One workgroup owns BLOCK consecutive keys, processed as BATCHES batches of one key per invocation. Ranks inside a
// batch come from per-digit bitmasks in workgroup memory, so no subgroup size is assumed and the sort is stable.
params {
  keys: [u32]  vals: [u32]  keys_out: [u32]  vals_out: [u32]  hist: [u32]  count: [u32]
  max_count: u32  shift: u32  mask: u32  words: u32  has_vals: u32
}
const BATCHES = 16u;
const BLOCK = 4096u;

fn keyCount() -> u32 { return min(count[0], p.max_count); }
fn digitOf(lo: u32, hi: u32) -> u32 {
  let s = p.shift & 31u;
  var x = lo;
  if (p.shift >= 32u) { x = hi >> s; } else if (s != 0u) { x = (lo >> s) | (hi << (32u - s)); }
  return x & p.mask;
}
