// Shared by scan_reduce and scan_down. Level L holds one sum per 1024^L items.
layout(local_size_x = 256) in;
layout(buffer_reference, scalar) readonly buffer Params {
  U32 src, dst, prefix, total, count;
  uint max_count, level, pred, has_prefix, has_total;
};
layout(push_constant) uniform PC { Params p; };
const uint PER = 4u, BLOCK = 1024u;

uint itemCount() {
  uint n = min(p.count.v[0], p.max_count);
  for (uint l = 0u; l < p.level; ++l) n = (n + BLOCK - 1u) / BLOCK;
  return n;
}
uint item(uint i) {  // pred 1: count non-zero, 2: count zero
  uint x = p.src.v[i];
  return p.pred == 0u ? x : uint((x != 0u) == (p.pred == 1u));
}
