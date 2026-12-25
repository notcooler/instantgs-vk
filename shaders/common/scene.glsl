// GLSL mirror of src/train/types.h. Include after base.glsl.
struct GpuCamera { mat4 view; vec3 campos; float tan_fovx, tan_fovy; int width, height; float pad[5]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Cameras { GpuCamera v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer GateRef { uint overflow, step, pairs, pad; };
struct DensificationStats { float grad_accum, grad_accum_abs; uint meta; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer DensStatsRef { DensificationStats v[]; };
struct ProjGrad { vec2 mean; vec3 conic; vec3 color; float opacity; float pad; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer ProjGradRef { ProjGrad v[]; };

const int TILE_W = 16, TILE_H = 8;
const float HALF_COLOR_SCALE = 128.0;
