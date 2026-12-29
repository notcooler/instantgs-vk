#include "raster/params.wgsl"
#include "raster/tile_walk.wgsl"
// Expands one large splat per workgroup, one slice per invocation and round.
var<workgroup> first: array<u32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) id: u32, @builtin(workgroup_id) group: vec3u,
        @builtin(num_workgroups) dispatched: vec3u) {
  let item = group.y * dispatched.x + group.x;
  if (item >= counters[C_LARGE]) { return; }
  let i = large[item]; let splat = order[i];
  var left = tile_count[splat];
  var at = offsets[i];
  let s = geometry[splat];
  let q = negatedConicOpacity(s);
  let last_pixel = vec2f(f32(p.width), f32(p.height)) - 1.0;
  let g = prepareTileWalk(s.mean, q, vec2i(i32(p.tiles_x), i32(p.tiles_y)), p.box_mult, last_pixel);
  let tile_base = splat / p.count * (p.tiles_x * p.tiles_y);
  let slices = select(0, g.cut_hi.x - g.cut_lo.x, g.valid);
  for (var begin = 0; begin < slices; begin += 128) {
    let slice = begin + i32(id);
    let u = g.cut_lo.x + slice;
    var r = vec2i(0);
    if (slice < slices) { r = sliceTiles(g, q, s.mean, u, vec2i(g.cut_lo.y, g.cut_hi.y)); }
    let tiles = u32(max(0, r.y - r.x));
    workgroupBarrier();
    first[id] = tiles;
    for (var w = 1u; w < 128u; w <<= 1u) {
      workgroupBarrier();
      if ((id & w) != 0u) { first[id] += first[(id & ~(w - 1u)) - 1u]; }
    }
    workgroupBarrier();
    let before = first[id] - tiles;
    let total = min(first[127], left);
    for (var k = 0u; k < tiles && before + k < left; k++) {
      pair_tile[at + before + k] = tile_base + tileIndex(g, u, r.x + i32(k), i32(p.tiles_x));
      pair_splat[at + before + k] = splat;
    }
    at += total;
    left -= total;
  }
  for (var k = id; k < left; k += 128u) { pair_tile[at + k] = p.views * p.tiles_x * p.tiles_y; }
}
