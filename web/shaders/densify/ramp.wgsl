params { dst: [u32]  n: u32 }
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i < p.n) { dst[i] = i; }
}
