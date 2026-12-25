// One workgroup owns BLOCK consecutive keys, processed as BATCHES batches of one key per invocation. Ranks inside a
// batch come from per-digit bitmasks in shared memory, so no subgroup size is assumed and the sort is stable.
layout(local_size_x = 256) in;
layout(buffer_reference, scalar) readonly buffer Params {
  U32 keys, vals, keys_out, vals_out, hist, count;
  uint max_count, shift, mask, words, has_vals;
};
layout(push_constant) uniform PC { Params p; };
const uint BATCHES = 16u, BLOCK = 4096u;

uint keyCount() { return min(p.count.v[0], p.max_count); }
uint digitOf(uint lo, uint hi) {
  uint s = p.shift & 31u;
  uint x = p.shift >= 32u ? hi >> s : s == 0u ? lo : (lo >> s) | (hi << (32u - s));
  return x & p.mask;
}
