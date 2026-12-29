#include "common/cameras.wgsl"
#include "common/sh_rest.wgsl"
#include "raster/params.wgsl"
#include "raster/tile_walk.wgsl"
// Projects every Gaussian into every view, counts the tiles it touches and evaluates its colour (upstream
// preprocessCUDA). Dispatch: (count / 256, views).
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u) {
  let i = id.x; let view = group.y;
  if (i >= p.count) { return; }
  let splat = view * p.count + i;
  tile_count[splat] = 0u;
  let cam = camera(view);
  let pos = xyz[i];
  let pv = (cam.view * vec4f(pos, 1.0)).xyz;
  if (!(pv.z > NEAR_PLANE)) { return; }

  let inv_z = 1.0 / pv.z;
  let k = intrinsicsOf(cam);
  let size = vec2f(f32(cam.width), f32(cam.height));
  let mean = k.focal * pv.xy * inv_z + 0.5 * (size - 1.0);
  let scale = activateScale(scaling[i]);
  let R = quatToRotation(activateRotation(rotation[i]));
  var cov = covEntries(projectCov(clampedMean(pv, inv_z, k), inv_z, k, scale, R, cam.view));
  let det_raw = max(1.0e-6, cov.x * cov.z - cov.y * cov.y);
  cov.x += FILTER_VARIANCE;
  cov.z += FILTER_VARIANCE;
  let det = cov.x * cov.z - cov.y * cov.y;
  if (det == 0.0) { return; }
  let inv_det = 1.0 / det;
  let conic = CONIC_LOG2_SCALE * vec3f(cov.z, -cov.y, cov.x) * inv_det;
  let filtered_opacity = sigmoid(opacity[i]) * sqrt(det_raw * inv_det);
  let s = SplatGeometry(mean, packHalf(conic.xy), packHalf(vec2f(conic.z, filtered_opacity)));

  let q = negatedConicOpacity(s);
  let g = prepareTileWalk(mean, q, vec2i(i32(p.tiles_x), i32(p.tiles_y)), p.box_mult, size - 1.0);
  if (!g.valid) { return; }
  var tiles = 0u;
  for (var u = g.cut_lo.x; u < g.cut_hi.x; u++) {
    let r = sliceTiles(g, q, mean, u, vec2i(g.cut_lo.y, g.cut_hi.y));
    tiles += u32(max(0, r.y - r.x));
  }
  if (tiles == 0u) {  // visible for the optimizer if the uncut footprint touches the grid
    var touched = false;
    for (var u = g.rect_lo.x; u < g.rect_hi.x && !touched; u++) {
      let r = sliceTiles(g, q, mean, u, vec2i(g.rect_lo.y, g.rect_hi.y));
      touched = r.y > r.x;
    }
    if (!touched) { return; }
  }
  geometry[splat] = s;
  let byte = 8u * (splat & 3u);
  if (p.training != 0u) {
    atomicOr(&visible[splat >> 5u], 1u << (splat & 31u));
    atomicAnd(&clamped[splat >> 2u], ~(255u << byte));
  }
  if (p.stats != 0u) {
    let c = splat * 5u;
    cov2d[c] = cov.x;
    cov2d[c + 1u] = cov.y;
    cov2d[c + 2u] = cov.z;
    cov2d[c + 3u] = pv.z;
    cov2d[c + 4u] = 0.0;
  }
  if (tiles == 0u) { return; }

  let sh = shColor(dc[i], i, p.degree, pos, cam.campos);
  if (p.training != 0u && sh.clamp_bits != 0u) { atomicOr(&clamped[splat >> 2u], sh.clamp_bits << byte); }
  appearance[splat] = vec2u(packHalf(sh.rgb.rg), packHalf(vec2f(sh.rgb.b, log2(min(q.w, MAX_ALPHA)))));
  tile_count[splat] = tiles;
  // Upstream's depth code: depth / (depth + extent) in the key bits left over by the tile ID.
  let levels = f32(1u << p.depth_bits);
  depth_key[splat] = min(u32(floor(pv.z / (pv.z + p.extent) * levels)), (1u << p.depth_bits) - 1u);
}
