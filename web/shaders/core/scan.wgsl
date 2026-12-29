// Shared by scan_reduce and scan_down. Level L holds one sum per 1024^L items.
params {
  src: [u32]  dst: [u32]  prefix: [u32]  total: [u32]  count: [u32]
  max_count: u32  level: u32  pred: u32  has_prefix: u32  has_total: u32
}
const PER = 4u;
const BLOCK = 1024u;

fn itemCount() -> u32 {
  var n = min(count[0], p.max_count);
  for (var l = 0u; l < p.level; l++) { n = (n + BLOCK - 1u) / BLOCK; }
  return n;
}
fn item(i: u32) -> u32 {  // pred 1: count non-zero, 2: count zero
  let x = src[i];
  if (p.pred == 0u) { return x; }
  return u32((x != 0u) == (p.pred == 1u));
}
