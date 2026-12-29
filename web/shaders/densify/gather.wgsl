// dst[j] = src[order[j]], WORDS uints per row of which the first p.copy_words are live (the others stay as they are).
@id(0) override WORDS: u32 = 1u;
params {
  src: [u32]  dst: [u32]  order: [u32]  parent: [u32]
  n: u32  copy_words: u32
  mode: u32          // 0 copy, 1 zero reset rows, 2 restart the gradient window
  append_start: u32  // rows from here on read parent[row - append_start]
  reset_meta: u32
}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let j = id.x;
  if (j >= p.n) { return; }
  let entry = order[j];
  var row = entry & 0x7fffffffu;
  let reset = (entry >> 31u) != 0u;
  if (row >= p.append_start) { row = parent[row - p.append_start]; }
  for (var w = 0u; w < min(WORDS, p.copy_words); w++) {
    var value = src[row * WORDS + w];
    if (p.mode == 1u) {
      if (reset) { value = 0u; }
    } else if (p.mode != 0u) {
      if (w + 1u < WORDS) { value = 0u; }
      else if (reset) { value = p.reset_meta; }
      else { value &= 0xffff0000u; }
    }
    dst[j * WORDS + w] = value;
  }
}
