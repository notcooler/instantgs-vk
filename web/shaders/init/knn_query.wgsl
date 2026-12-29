#include "init/knn.wgsl"
// Exact mean squared distance to the three nearest other points.
var<private> best: vec3f = vec3f(LARGEST);  // ascending
fn scanLeaf(leaf: u32, x: vec3f, me: u32) {
  for (var i = leaf * FAN; i < min(leaf * FAN + FAN, p.n); i++) {
    if (i == me) { continue; }
    let e = sortedPoint(i) - x;
    let d = dot(e, e);
    if (d < best.x) { best = vec3f(d, best.xy); }
    else if (d < best.y) { best = vec3f(best.x, d, best.y); }
    else if (d < best.z) { best.z = d; }
  }
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let me = id.x;
  if (me >= p.n) { return; }
  let x = sortedPoint(me);
  let own = me / FAN;
  scanLeaf(own, x, me);
  var level = p.top; var node = 0u;
  var walking = true;
  while (walking) {
    let b = boxAt(p.offset[level] + node);
    let e = max(max(b.lo - x, x - b.hi), vec3f(0.0));
    if (dot(e, e) < best.z) {
      if (level > 0u) { level--; node *= FAN; continue; }
      if (node != own) { scanLeaf(node, x, me); }
    }
    loop {  // the next sibling, or the next sibling of an ancestor
      if (level == p.top) { walking = false; break; }
      if (node % FAN != FAN - 1u && node + 1u < p.count[level]) { node++; break; }
      node /= FAN;
      level++;
    }
  }
  distances[sorted[me].w] = (best.x + best.y + best.z) / 3.0;
}
