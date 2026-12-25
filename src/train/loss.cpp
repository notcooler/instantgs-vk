#include "train/loss.h"

namespace igs {

namespace {
struct LossParams {
  Addr color, target, grad, loss;
  int32_t width, height;
  float c1, c2, l1, dssim, l2, grad_scale;
};
constexpr float kC1 = float(0.01 * 0.01), kC2 = float(0.03 * 0.03);
}

Loss::Loss(Context& c) : ctx(c) {}

void Loss::reserve(int, int, int) {}  // the pass keeps its intermediates in shared memory

void Loss::record(Cmd& cmd, const RasterFrame& frame, const std::vector<Addr>& targets, int width, int height,
                  const LossSettings& s, const Buffer* loss_out) {
  if (loss_out) {
    cmd.fill(*loss_out, 0, 0, targets.size() * sizeof(float));
    cmd.barrier();
  }
  // Each view contributes its own mean loss; the batch loss is their sum (upstream scales by the view count).
  const VkDeviceSize image_bytes = VkDeviceSize(width) * height * 8;
  for (size_t v = 0; v < targets.size(); ++v) {
    const LossParams p{frame.color.addr + v * image_bytes, targets[v], frame.pixel_grad.addr + v * image_bytes,
                       loss_out ? loss_out->addr + v * sizeof(float) : 0, width, height, kC1, kC2,
                       1.0f - s.lambda_dssim, s.lambda_dssim, s.lambda_l2, pixelGradientScale(width * height)};
    cmd.dispatch("loss/loss", p, groups(width, 16), groups(height, 16), 1, {loss_out ? 1u : 0u});
  }
}

}  // namespace igs
