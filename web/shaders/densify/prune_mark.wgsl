params { ids: [u32]  ineligible: [u32]  prune: [u32]  n: u32  max_remove: u32 }
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let take = min(i32(p.max_remove), i32(p.n) - i32(ineligible[0]) - 1);
  let j = id.x;
  if (i32(j) < take) { prune[ids[j]] = 1u; }
}
