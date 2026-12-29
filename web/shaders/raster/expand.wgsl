#include "raster/params.wgsl"
#include "raster/tile_walk.wgsl"
// Writes the (tile, splat) pairs of each covered splat in depth order; large ones are queued for expand_large.
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= atomicLoad(&counters[C_LIVE_SPLATS])) { return; }
  let splat = order[i];
  var left = tile_count[splat];
  var at = offsets[i];
  if (left > LARGE_SPLAT_TILES) {
    large[atomicAdd(&counters[C_LARGE], 1u)] = i;
    return;
  }
  let s = geometry[splat];
  let q = negatedConicOpacity(s);
  let last_pixel = vec2f(f32(p.width), f32(p.height)) - 1.0;
  let g = prepareTileWalk(s.mean, q, vec2i(i32(p.tiles_x), i32(p.tiles_y)), p.box_mult, last_pixel);
  let tile_base = splat / p.count * (p.tiles_x * p.tiles_y);
  if (g.valid) {
    for (var u = g.cut_lo.x; u < g.cut_hi.x; u++) {
      let r = sliceTiles(g, q, s.mean, u, vec2i(g.cut_lo.y, g.cut_hi.y));
      for (var v = r.x; v < r.y && left > 0u; v++) {
        pair_tile[at] = tile_base + tileIndex(g, u, v, i32(p.tiles_x));
        pair_splat[at] = splat;
        at++;
        left--;
      }
    }
  }
  for (; left > 0u; left--) {  // only if this walk rounded differently from the counting one
    pair_tile[at] = p.views * p.tiles_x * p.tiles_y;
    at++;
  }
}
