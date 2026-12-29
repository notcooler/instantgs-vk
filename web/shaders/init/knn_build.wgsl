#include "init/knn.wgsl"
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let node = id.x;
  if (node >= p.count[p.level]) { return; }
  var lo = vec3f(LARGEST);
  var hi = vec3f(-LARGEST);
  let below = max(p.level, 1u) - 1u;
  let items = select(p.count[below], p.n, p.level == 0u);
  for (var i = node * FAN; i < min(node * FAN + FAN, items); i++) {
    if (p.level == 0u) {
      let x = sortedPoint(i);
      lo = min(lo, x);
      hi = max(hi, x);
    } else {
      let c = boxAt(p.offset[below] + i);
      lo = min(lo, c.lo);
      hi = max(hi, c.hi);
    }
  }
  let b = (p.offset[p.level] + node) * 6u;
  for (var k = 0u; k < 3u; k++) {
    boxes[b + k] = lo[k];
    boxes[b + 3u + k] = hi[k];
  }
}
