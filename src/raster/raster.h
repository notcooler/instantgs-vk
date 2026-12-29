#pragma once
#include "train/types.h"

namespace igs {

struct RasterInput {
  const Model* model = nullptr;
  std::vector<GpuCamera> cameras;  // 1..8 views, all the same size
  int sh_degree = 0;
  float compact_box_mult = 1.0f;
  float background[3] = {0, 0, 0};
  bool training = false;           // also write what backward needs
  bool stats = false;              // also write cov2d_depth (frequency statistics)
  float extent = 1.0f;             // upstream depth_scale (cameras_extent): scales depth in the sort key
  uint32_t step = 0;               // recorded in the Gate on overflow
};

// Buffers one forward leaves for backward, statistics and the loss. index = view * count + gaussian ("splat").
struct RasterFrame {
  Buffer means_conic_opacity;      // upstream Mean2DConicOpacity per splat
  Buffer rgb_opacity;              // per splat colour + log2 opacity (see shaders/raster/raster_types.glsl)
  Buffer visible;                  // uint bitset over splats: touches the image (upstream filter)
  Buffer clamped;                  // one uint8 per splat, bit c: SH colour channel c was clamped
  Buffer cov2d_depth;              // 5 floats per splat, upstream kCov2D* order (max-T flag written by BACKWARD)
  // view*W*H + y*W + x; two words per pixel: packHalf2x16(r,g), packHalf2x16(b,0)
  Buffer color;
  Buffer pixel_grad;               // written by the loss: dL/dcolor * pixelGradientScale(W*H), same packing
  // Written by backward; only the records of VISIBLE splats are valid (the others are not cleared). Mean gradients are
  // per pixel, not NDC: see ndcMeanGrad and projectionBackward in shaders/common/gaussian.glsl. grads.conic[1] is, as
  // upstream, half the derivative with respect to the off-diagonal conic entry.
  Buffer grads;                    // ProjGrad per splat
  Buffer grads_abs;                // vec2 per splat, dL/dmean accumulated from absolute per-pixel terms (upstream abs)
};

class Rasterizer {
public:
  explicit Rasterizer(Context& ctx);
  ~Rasterizer();
  // Sizes every buffer for this draw; call outside recording (it may allocate). Grows only.
  void reserve(uint32_t gaussians, int views, int width, int height, bool training);
  // Records projection, tile binning, sort and blending. The colour is in frame().color afterwards.
  void forward(Cmd& cmd, const RasterInput& in);
  // Records pixel_grad -> frame().grads (zeroing them first) for the draw forward() just recorded.
  void backward(Cmd& cmd, const RasterInput& in, bool abs_grad, float freq_transmittance_threshold);
  // Rendering helper: forward outside training with automatic growth and retry, synchronous. RGB8, rounded as
  // upstream quantizeU8.
  std::vector<uint8_t> renderRgb8(const RasterInput& in);

  const RasterFrame& frame() const;
  const Buffer& gate() const;      // Gate, device
  uint32_t pairCapacity() const;
  void growPairs(uint32_t needed); // after an overflow: reallocates to at least needed * headroom
  void clearGate(Cmd& cmd);
  // For tests, after backward(): 10 floats per Gaussian, the gradients of position, log scale and raw quaternion.
  void chainTest(Cmd& cmd, Addr dst) const;
  struct Impl;
  std::unique_ptr<Impl> impl;
};

float pixelGradientScale(int pixels);  // upstream formats.h

}  // namespace igs
