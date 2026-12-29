// Maximum trace; non-negative floats order like their bits.
params { tensor: [vec3f]  result: [u32]  n: u32 }
var<workgroup> group_max: atomic<u32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32) {
  let base = id.x * 4u;
  var m = 0.0;
  for (var i = base; i < min(base + 4u, p.n); i++) {
    let t = tensor[i];
    m = max(m, t.x + t.z);
  }
  atomicMax(&group_max, bitcast<u32>(m));
  workgroupBarrier();
  if (local == 0u) { atomicMax(&result[0], atomicLoad(&group_max)); }
}
