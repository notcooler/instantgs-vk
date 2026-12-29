#pragma once
#include "core/gpu.h"
#include "data/dataset.h"
namespace igs {
struct ImageScores { double psnr = 0, ssim = 0, lpips = -1; };
// Scores RGB8 image pairs on the GPU exactly as upstream utils/image_utils.py (PSNR, 11x11 Gaussian SSIM, LPIPS VGG).
class ImageMetrics {
public:
  // lpips_weights: empty -> LPIPS skipped. Otherwise a file as documented by `instantgs lpips --help`.
  ImageMetrics(Context& ctx, const std::string& lpips_weights);
  ~ImageMetrics();
  ImageScores score(const uint8_t* a_rgb, const uint8_t* b_rgb, int width, int height);
  struct Impl;
  std::unique_ptr<Impl> impl;
};
std::string findLpipsWeights();  // default locations ($INSTANTGS_LPIPS, next to the binary, ~/.cache/instantgs), or ""
}
