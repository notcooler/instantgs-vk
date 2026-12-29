// Sets the top bit of the entries whose moments and statistics restart.
params { order: [u32]  mask: [u32]  n: u32  reset_from: u32 }
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let j = id.x;
  if (j >= p.n) { return; }
  let i = order[j];
  if (i >= p.reset_from || mask[i] != 0u) { order[j] = i | 0x80000000u; }
}
