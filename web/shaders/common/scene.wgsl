// Mirror of src/train/types.h.
struct GpuCamera {
  view: mat4x4f, campos: vec3f, tan_fovx: f32, tan_fovy: f32, width: i32, height: i32,
}
struct ProjGrad { mean: vec2f, conic: vec3f, color: vec3f, opacity: f32 }  // 10 floats in buffers, the last unused

const TILE_W = 16;
const TILE_H = 8;
const HALF_COLOR_SCALE = 128.0;

// Words of a gate buffer.
const GATE_OVERFLOW = 0u;
const GATE_STEP = 1u;
const GATE_PAIRS = 2u;
// Words of DensificationStats: two floats and the packed counts.
const DENS_WORDS = 3u;
const DENS_GRAD = 0u;
const DENS_GRAD_ABS = 1u;
const DENS_META = 2u;
