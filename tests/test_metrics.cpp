// test_metrics                                       self-contained checks of PSNR and SSIM
// test_metrics WEIGHTS|- A.raw B.raw W H             scores RGB8 raw images (for comparison with other programs)
// test_metrics convert VGG.pth LIN.pth OUT [fp16]    the conversion of `instantgs lpips`
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <random>
#include "eval/lpips_weights.h"
#include "eval/metrics.h"
using namespace igs;

static std::vector<uint8_t> load(const char* path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}

static double referenceSsim(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int w, int h) {
  double k[11], sum = 0, total = 0;
  for (int i = 0; i < 11; ++i) sum += k[i] = std::exp(-(i - 5) * (i - 5) / 4.5);
  for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int c = 0; c < 3; ++c) {
    double m1 = 0, m2 = 0, s11 = 0, s22 = 0, s12 = 0;
    for (int j = 0; j < 11; ++j) for (int i = 0; i < 11; ++i) {
      const int xx = x + i - 5, yy = y + j - 5;
      if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue;
      const double t = k[i] * k[j] / (sum * sum), u = a[(yy * w + xx) * 3 + c] / 255.0, v = b[(yy * w + xx) * 3 + c] / 255.0;
      m1 += t * u; m2 += t * v; s11 += t * u * u; s22 += t * v * v; s12 += t * u * v;
    }
    total += (2 * m1 * m2 + 1e-4) * (2 * (s12 - m1 * m2) + 9e-4) /
             ((m1 * m1 + m2 * m2 + 1e-4) * (s11 - m1 * m1 + s22 - m2 * m2 + 9e-4));
  }
  return total / (3.0 * w * h);
}

int main(int argc, char** argv) {
  if (argc >= 5 && std::string(argv[1]) == "convert") {
    writeLpips(argv[4], readTorchLpips(argv[2], argv[3]), argc == 6);
    return 0;
  }
  Context ctx;
  if (argc == 6) {
    const auto a = load(argv[2]), b = load(argv[3]);
    const int w = atoi(argv[4]), h = atoi(argv[5]);
    if (a.size() != size_t(w) * h * 3 || b.size() != a.size()) return fprintf(stderr, "bad image size\n"), 2;
    ImageMetrics m(ctx, std::string(argv[1]) == "-" ? "" : argv[1]);
    const ImageScores s = m.score(a.data(), b.data(), w, h);
    printf("PSNR %.9f SSIM %.9f LPIPS %.9f\n", s.psnr, s.ssim, s.lpips);
    return 0;
  }
  ImageMetrics m(ctx, "");
  std::mt19937 rng(3);
  bool ok = true;
  for (auto [w, h] : {std::pair{37, 50}, {128, 96}, {9, 7}}) {
    std::vector<uint8_t> a(size_t(w) * h * 3), b(a.size());
    double squared = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      a[i] = uint8_t(127 + 100 * std::sin(i * 0.03) + rng() % 20);
      b[i] = uint8_t(std::min(255, a[i] + int(rng() % 30)));
      squared += (a[i] - b[i]) * (a[i] - b[i]);
    }
    const double psnr = -10 * std::log10(squared / 65025 / double(a.size())), ssim = referenceSsim(a, b, w, h);
    const ImageScores s = m.score(a.data(), b.data(), w, h);
    const bool good = std::fabs(s.psnr - psnr) < 1e-9 && std::fabs(s.ssim - ssim) < 1e-5;
    printf("%dx%d: PSNR %.6f (reference %.6f) SSIM %.7f (reference %.7f): %s\n", w, h, s.psnr, psnr, s.ssim, ssim,
           good ? "ok" : "FAIL");
    ok &= good;
    ok &= std::isinf(m.score(a.data(), a.data(), w, h).psnr);
  }
  printf("%s\n", ok ? "all ok" : "FAIL");
  return !ok;
}
