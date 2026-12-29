#include "densify/common.wgsl"
#include "densify/probe_grid.wgsl"
// Items [0, clones) copy their parent; the next ones are children of the split grids.
params {
  xyz: [vec3f]  scaling: [vec3f]  dc: [vec3f]  rotation: [vec4f]  opacity: [f32]
  clone_ids: [u32]  starts: [u32]  split_k: [u32]  keep_bits: [u32]  parent: [u32]  has_children: [u32]
  n: u32  clones: u32  children: u32  probes: u32  scale_power: f32  opacity_scale: f32
}

fn keptCell(bits: u32, k: vec3u, rank: u32) -> vec3u {
  let x = axisCells(k.x); let y = axisCells(k.y); let z = axisCells(k.z);
  var line: array<u32, 9>;
  var slab: array<u32, 3>;
  for (var i = 0u; i < 3u; i++) {
    for (var j = 0u; j < 3u; j++) {
      var kept = 0u;
      for (var l = 0u; l < 3u; l++) {
        if (keepBit(bits, i, j, l)) { kept += z[l]; }
      }
      line[3u * i + j] = kept;
      slab[i] += kept * y[j];
    }
  }
  var r = rank;
  var at = vec3u(0u);
  var cx = 0u; var cy = 0u; var cz = 0u;
  while (cx < 2u && r >= x[cx] * slab[cx]) { r -= x[cx] * slab[cx]; at.x += x[cx]; cx++; }
  at.x += r / slab[cx];
  r %= slab[cx];
  while (cy < 2u && r >= y[cy] * line[3u * cx + cy]) { r -= y[cy] * line[3u * cx + cy]; at.y += y[cy]; cy++; }
  at.y += r / line[3u * cx + cy];
  r %= line[3u * cx + cy];
  for (; cz < 3u; cz++) {
    var width = 0u;
    if (keepBit(bits, cx, cy, cz)) { width = z[cz]; }
    if (r < width) { break; }
    r -= width;
    at.z += z[cz];
  }
  at.z += r;
  return at;
}

@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let item = id.x;
  if (item >= p.clones + p.children) { return; }
  let dst = p.n + item;
  if (item < p.clones) {
    let src = clone_ids[item];
    parent[item] = src;
    xyz[dst] = xyz[src];
    scaling[dst] = scaling[src];
    dc[dst] = dc[src];
    rotation[dst] = rotation[src];
    opacity[dst] = opacity[src];
    return;
  }
  let j = item - p.clones;
  var lo = 0u; var hi = p.n - 1u;  // the last start <= j; Gaussians without children share the start that follows them
  while (lo < hi) {
    let mid = (lo + hi + 1u) >> 1u;
    if (starts[mid] <= j) { lo = mid; } else { hi = mid - 1u; }
  }
  let src = lo;
  let r = j - starts[lo];
  let k = vec3u(split_k[src * 3u], split_k[src * 3u + 1u], split_k[src * 3u + 2u]);
  var cell: vec3u;
  if (p.probes != 0u) { cell = keptCell(keep_bits[src], k, r); }
  else { cell = vec3u(r / (k.y * k.z), (r / k.z) % k.y, r % k.z); }
  if (r == 0u) { has_children[src] = 1u; }
  parent[item] = src;
  let kf = vec3f(k);
  let raw = scaling[src];
  let g = vec3f(cell) - (kf - 1.0) * 0.5;
  scaling[dst] = raw - p.scale_power * log(kf);
  let q = rotation[src];
  xyz[dst] = xyz[src] + rotate(q, 3.4641016151377544 * g * (exp(raw) / kf));
  rotation[dst] = q;
  dc[dst] = dc[src];
  opacity[dst] = childOpacityLogit(opacity[src], p.opacity_scale);
}
