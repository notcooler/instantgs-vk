#include "core/scan.wgsl"
var<workgroup> s: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) id: u32, @builtin(workgroup_id) group: vec3u) {
  let n = itemCount();
  let first = group.x * BLOCK + id * PER;
  var sum = 0u;
  var x: array<u32, PER>;
  for (var k = 0u; k < PER; k++) {
    if (first + k < n) { x[k] = item(first + k); }
    sum += x[k];
  }
  s[id] = sum;
  for (var w = 1u; w < 256u; w <<= 1u) {
    workgroupBarrier();
    if ((id & w) != 0u) { s[id] += s[(id & ~(w - 1u)) - 1u]; }
  }
  workgroupBarrier();
  var at = s[id] - sum;
  if (p.has_prefix != 0u) { at += prefix[group.x]; }
  for (var k = 0u; k < PER; k++) {
    if (first + k < n) { dst[first + k] = at; }
    at += x[k];
  }
  if (p.has_total != 0u && id == 255u && group.x == 0u) { total[0] = at; }
}
