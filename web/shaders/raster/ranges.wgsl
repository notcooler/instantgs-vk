#include "raster/params.wgsl"
// ranges[2 * tile], [2 * tile + 1] = [begin, end) of its run in the sorted pairs (cleared to 0 before).
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = counters[C_LIVE_PAIRS]; let tiles = p.views * p.tiles_x * p.tiles_y; let first = id.x * 4u;
  if (first >= n) { return; }
  var prev = 0xffffffffu;
  if (first != 0u) { prev = pair_tile[first - 1u]; }
  var tile = pair_tile[first];
  for (var i = first; i < min(first + 4u, n); i++) {
    var next = 0xffffffffu;
    if (i + 1u < n) { next = pair_tile[i + 1u]; }
    if (tile < tiles) {
      if (prev != tile) { ranges[tile * 2u] = i; }
      if (next != tile) { ranges[tile * 2u + 1u] = i + 1u; }
    }
    prev = tile;
    tile = next;
  }
}
