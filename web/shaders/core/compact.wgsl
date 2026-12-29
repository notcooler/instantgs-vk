params { flags: [u32]  index: [u32]  dst: [u32]  count: [u32]  max_count: u32  pred: u32 }
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = min(count[0], p.max_count);
  let first = id.x * 4u;
  for (var i = first; i < min(first + 4u, n); i++) {
    if ((flags[i] != 0u) == (p.pred == 1u)) { dst[index[i]] = i; }
  }
}
