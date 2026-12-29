#include "core/scan.wgsl"
var<workgroup> s: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) id: u32, @builtin(workgroup_id) group: vec3u) {
  let n = itemCount();
  let first = group.x * BLOCK + id * PER;
  var sum = 0u;
  for (var k = 0u; k < PER; k++) {
    if (first + k < n) { sum += item(first + k); }
  }
  s[id] = sum;
  for (var w = 128u; w > 0u; w >>= 1u) {
    workgroupBarrier();
    if (id < w) { s[id] += s[id + w]; }
  }
  if (id == 0u) { dst[group.x] = s[0]; }
}
