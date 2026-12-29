#include "common/packed.wgsl"
#include "raster/raster_types.wgsl"
// One parameter block for the whole rasterizer, mirrored by RasterParams in raster.cpp.
params {
  xyz: [vec3f]  opacity: [f32]  scaling: [vec3f]  rotation: [vec4f]  dc: [vec3f]
#if PACKED
  sh_rest: [u32]
#else
  sh_rest: [f32]
#endif
  cams: [vec4f]
  geometry: [SplatGeometry/16]  appearance: [vec2u]  visible: [u32]  clamped: [u32]  cov2d: [f32]
  tile_count: [u32]  depth_key: [u32]  order: [u32]  keys: [u32]  offsets: [u32]  counters: [u32]  large: [u32]
  gate: [u32]
  pair_tile: [u32]  pair_splat: [u32]  ranges: [u32]
  color: [vec2u]  total: [vec3f]  pixel_grad: [vec2u]
  grads: [f32]  grads_abs: [f32]
  count: u32  views: u32  tiles_x: u32  tiles_y: u32  width: u32  height: u32  pair_cap: u32  step_index: u32
  degree: i32
  depth_bits: u32  training: u32  stats: u32
  box_mult: f32  extent: f32  inv_grad_scale: f32  transmittance_gate: f32
  background: f32 x 3
}

// counters
const C_SPLATS = 0u;
const C_PAIRS = 1u;
const C_LIVE_SPLATS = 2u;
const C_LIVE_PAIRS = 3u;
const C_LARGE = 4u;
const C_LARGE_ARGS = 12u;

const LARGE_SPLAT_TILES = 128u;  // splats covering more are expanded by a workgroup each
