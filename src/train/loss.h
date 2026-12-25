#pragma once
#include "raster/raster.h"
namespace igs {
struct LossSettings { float lambda_dssim, lambda_l2; };  // derive c1, c2, lambda_l1 as upstream's python side does
class Loss {
public:
  explicit Loss(Context& ctx);
  // targets: one device buffer address per view holding RGBA8 (R in the low byte), W*H uints, row-major.
  // Reads frame.color, writes frame.pixel_grad. If loss_out is set (float[views], device) also writes each view's loss.
  void record(Cmd& cmd, const RasterFrame& frame, const std::vector<Addr>& targets, int width, int height,
              const LossSettings& s, const Buffer* loss_out = nullptr);
  void reserve(int views, int width, int height);
private:
  Context& ctx;
  std::vector<Buffer> scratch;
};
}
