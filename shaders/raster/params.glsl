// One parameter block for the whole rasterizer, mirrored by RasterParams in raster.cpp.
#include "raster/raster_types.glsl"
layout(buffer_reference, scalar) buffer Params {
  V3F xyz; F32 opacity; V3F scaling; V4F rotation; V3F dc; F32 sh_rest;
  Cameras cams;
  SplatGeometryRef geometry; V2U appearance; U32 visible; U8 clamped; F32 cov2d;
  U32 tile_count, depth_key, order, keys, offsets, counters, large;
  GateRef gate;
  U32 pair_tile, pair_splat; V2U ranges;
  V2U color; V3F total; V2U pixel_grad;
  F32 grads, grads_abs;
  uint count, views, tiles_x, tiles_y, width, height, pair_cap, step_index;
  int degree;
  uint depth_bits, training, stats;
  float box_mult, extent, inv_grad_scale, transmittance_gate;
  vec3 background;
};
#ifndef NO_PUSH_CONSTANT
layout(push_constant) uniform PC { Params p; };
#endif

// counters
const uint C_SPLATS = 0u, C_PAIRS = 1u, C_LIVE_SPLATS = 2u, C_LIVE_PAIRS = 3u, C_LARGE = 4u, C_LARGE_ARGS = 12u;

const uint LARGE_SPLAT_TILES = 128u;  // splats covering more are expanded by a workgroup each
