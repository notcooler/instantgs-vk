#include "common/gaussian.wgsl"
#include "raster/tile_blend.wgsl"
// Front-to-back blending, one workgroup per tile. Dispatch: (tiles_x, tiles_y, views).
const ROUND = 128u;
var<workgroup> s_live: u32;  // any pixel still blending
@compute @workgroup_size(16, 8)
fn main(@builtin(local_invocation_index) id: u32, @builtin(local_invocation_id) local: vec3u,
        @builtin(workgroup_id) group: vec3u) {
  let view = group.z;
  let corner = group.xy * vec2u(u32(TILE_W), u32(TILE_H));
  let pix = corner + local.xy;
  let l = vec2f(local.xy); let origin = vec2f(corner);
  let tile = (view * p.tiles_y + group.y) * p.tiles_x + group.x;
  let begin = ranges[tile * 2u];
  let n = ranges[tile * 2u + 1u] - begin;
  let inside = pix.x < p.width && pix.y < p.height;
  var live = inside;
  var T = 1.0;
  var rgb = vec3f(0.0);
  for (var first = 0u; first < n; first += ROUND) {
    if (id == 0u) { s_live = 0u; }
    if (first + id < n) { fetchSplat(id, pair_splat[begin + first + id], origin); }
    workgroupBarrier();
    let m = min(ROUND, n - first);
    for (var j = 0u; j < m && live; j++) {
      if (stopsAt(j, T)) { live = false; break; }
      let power = splatPower(j, l);
      if (power < MIN_ALPHA_LOG2) { continue; }
      let weight = T * exp2(power);
      rgb += weight * s_rgb[j];
      T -= weight;
    }
    if (live) { s_live = 1u; }
    if (workgroupUniformLoad(&s_live) == 0u) { break; }
  }
  if (!inside) { return; }
  rgb += T * vec3f(p.background[0], p.background[1], p.background[2]);
  let at = (view * p.height + pix.y) * p.width + pix.x;
  color[at] = vec2u(packHalf(rgb.rg), packHalf(vec2f(rgb.b, 0.0)));
  if (p.training != 0u) { total[at] = rgb; }
}
