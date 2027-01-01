// Data shared by every GPU module. GLSL mirror: shaders/common/scene.glsl. Read docs/CONTRACT.md.
#pragma once
#include "core/gpu.h"

namespace igs {

constexpr int kMaxBatchViews = 8;
constexpr int kTileW = 16, kTileH = 8;
constexpr int kShRest = 45;        // floats per Gaussian
constexpr int kShStateRows = 16;   // DC + 15 rest coefficients
constexpr int kGeometryMoments = 11, kOpacityMoment = 10;

struct GpuCamera {                 // 112 bytes, scalar
  float view[16];                  // column-major world->camera (p_cam = view * vec4(p,1)), +z forward, y down (COLMAP)
  float campos[3];
  float tan_fovx, tan_fovy;        // tan(fov/2)
  int32_t width, height;           // of this draw
  float pad[5];
};
static_assert(sizeof(GpuCamera) == 112);

// Structure of arrays, float32, `capacity` elements allocated, `count` live.
struct GaussianBuffers {
  // xyz, opacity, scaling, dc and the spares are allocated together (Context::allocateTogether).
  Buffer xyz;        // vec3
  Buffer opacity;    // float, logit
  Buffer scaling;    // vec3, log
  Buffer rotation;   // vec4, scalar first, unnormalized
  Buffer dc;         // vec3
  Buffer sh_rest;    // float[45]: coefficient-major, rest[c * 3 + channel], c in 0..14 (NOT the PLY order);
                     // Model::packed: uint[12], see shaders/common/packed.glsl
  Buffer spare_vec3, spare_float;  // where the densifier writes reordered rows; empty when only rendering
};

// Adam state. Pairs are (first moment, sqrt of second moment) exactly as upstream keeps them ("root").
// Model::packed: every vec2 and every SH vec4 becomes one uint (shaders/common/packed.glsl).
struct AdamBuffers {
  Buffer geometry;   // vec2[11]: xyz 0-2, scaling 3-5, rotation 6-9, opacity 10 (kGeometryMoments)
  Buffer sh;         // vec4[16]: per coefficient (0 = DC) rgb first moments + shared root
};

struct DensificationStats {        // 12 bytes, upstream layout (training/adam.h)
  float grad_accum, grad_accum_abs;
  uint32_t meta;                   // bits 0..15 view count (denom), bit 16 ever_visible, bits 17..31 moment_start_step
};

struct StatsBuffers {
  Buffer densification;            // DensificationStats per Gaussian
  Buffer freq;                     // FreqStats per Gaussian (layout in shaders/stats/freq_types.glsl, as upstream)
  Buffer probe_slot;               // int per Gaussian, -1: none
  Buffer probe_count, probe_lossgrad;  // indexed by probe slot (layout as upstream)
};

// The whole trainable state. Owned by the training loop; densify.cpp may replace buffers when it grows or gathers.
struct Model {
  uint32_t count = 0, capacity = 0;
  uint32_t probe_slots = 0;        // used probe slots
  int moments_zeroed_step = 0;     // upstream TrainingStorage::moments_zeroed_step
  bool packed = false;             // storage of sh_rest and of the Adam state
  bool probes = true;              // upstream: probe_split_ratio_threshold decides
  GaussianBuffers g;
  AdamBuffers adam;                // empty when only rendering
  StatsBuffers stats;
};

// Sticky overflow latch (one 16-byte device buffer). The raster forward sets it when its pair count exceeds the pair
// capacity. Every shader that MUTATES persistent state (Adam, EMA, statistics) starts with `if (gate.overflow != 0)
// return;`, so a step that overflowed and all later in-flight steps change nothing. The CPU then grows and replays.
struct Gate { uint32_t overflow, step, pairs, pad; };

// Per-projected-Gaussian gradient record accumulated by the raster backward, index = view * count + gaussian.
struct ProjGrad {                  // 40 bytes, scalar, all atomically accumulated floats
  float mean[2];                   // dL/d(pixel-space mean)
  float conic[3];                  // dL/d(conic xx, xy, yy)
  float color[3];                  // dL/d(rgb)
  float opacity;                   // dL/d(activated opacity)
  float pad;
};

}  // namespace igs
