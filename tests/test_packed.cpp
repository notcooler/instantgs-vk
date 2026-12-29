// The packed training state: encoding error and bias on the GPU, SH rest codes on the CPU, and the momentum limit.
#include <cmath>
#include <cstdio>
#include <random>
#include "train/packed.h"
using namespace igs;

int main() {
  bool ok = true;
  auto check = [&](const char* what, double value, double limit) {
    ok &= value <= limit;
    printf("  %-62s %.3e (limit %.0e) %s\n", what, value, limit, value <= limit ? "ok" : "FAIL");
  };
  std::mt19937 rng(3);
  auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };

  // The limit holds for gradient sequences built to maximise |m| / root, and is not needlessly wide.
  const double b1 = 0.6, b2 = 0.9985, limit = momentRatioLimit(b1, b2, false), limit_sh = momentRatioLimit(b1, b2, true);
  double highest = 0;
  for (int trial = 0; trial < 2000; ++trial) {
    double m = 0, v = 0;
    const double growth = uni(0.5, 4);
    double g = 1e-3;
    for (int k = 0; k < 40; ++k, g *= trial % 2 ? growth : uni(0.2, 5)) {
      m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g;
      highest = std::max(highest, std::abs(m) / std::sqrt(v));
    }
  }
  check("largest momentum ratio / limit", highest / limit, 1.0);
  check("limit / largest momentum ratio", limit / highest, 1.1);

  Context ctx;
  const uint32_t n = 4096, trials = 4096;
  std::vector<float> in(n * 4);
  for (uint32_t i = 0; i < n; ++i) {
    const double root = std::pow(10, uni(-11, 0));
    in[i * 4 + 3] = float(root);
    for (int c = 0; c < 3; ++c) in[i * 4 + c] = float(root * uni(-1, 1) * (i % 2 ? 1 : limit / 1.02));
  }
  for (int k = 0; k < 4; ++k) in[k] = 0;  // zero stays zero
  Buffer src = ctx.bufferFrom(in), mean = ctx.buffer(n * 16), worst = ctx.buffer(n * 16);
  Buffer pair_mean = ctx.buffer(n * 8), pair_worst = ctx.buffer(n * 8);
  struct P { Addr moments, mean, worst, pair_mean, pair_worst; uint32_t n, trials; float limit, limit_sh; };
  ctx.run([&](Cmd& c) {
    c.dispatch("core/packed_test", P{src, mean, worst, pair_mean, pair_worst, n, trials, float(limit),
                                     float(limit_sh)}, groups(n, 64));
  });
  auto m = ctx.read<float>(mean, n * 4), w = ctx.read<float>(worst, n * 4);
  auto pm = ctx.read<float>(pair_mean, n * 2), pw = ctx.read<float>(pair_worst, n * 2);
  double zero = 0, bias = 0, root = 0, pbias = 0, proot = 0, pfirst = 0, first = 0;
  for (int k = 0; k < 4; ++k) zero = std::max<double>(zero, w[k]);
  for (uint32_t i = 1; i < n; ++i) {
    const double r = in[i * 4 + 3];
    bias = std::max(bias, std::abs(m[i * 4 + 3]) / r); root = std::max(root, w[i * 4 + 3] / r);
    pbias = std::max(pbias, std::abs(pm[i * 2 + 1]) / r); proot = std::max(proot, pw[i * 2 + 1] / r);
    pfirst = std::max(pfirst, double(pw[i * 2]) / (limit * r));
    for (int c = 0; c < 3; ++c) first = std::max(first, double(w[i * 4 + c]) / (limit_sh * r));
  }
  check("zero state does not stay zero", zero, 0);
  check("SH root: largest relative error (5-bit mantissa)", root, 1.0 / 32);
  check("SH root: relative bias of the stochastic rounding", bias, 2e-3);
  check("SH momentum: largest error / range (6-bit companded)", first, 1.0 / 60);
  check("element root: largest relative error (10-bit mantissa)", proot, 1.0 / 1024);
  check("element root: relative bias", pbias, 6e-5);
  check("element momentum: largest error / range", pfirst, 1.0 / 32767 + 1.0 / 1024);

  double rest_error = 0;
  bool stable = true;
  for (int trial = 0; trial < 2000; ++trial) {
    float v[kShRest], back[kShRest];
    uint32_t words[kPackedRestWords], again[kPackedRestWords];
    const double scale = std::pow(2, uni(-20, 4));
    for (float& x : v) x = float(uni(-1, 1) * scale);
    packRest(v, words);
    unpackRest(words, back);
    packRest(back, again);
    stable &= std::equal(words, words + kPackedRestWords, again);
    for (int i = 0; i < kShRest; ++i) rest_error = std::max(rest_error, std::abs(double(v[i]) - back[i]) / scale);
  }
  check("SH rest: largest error / band maximum", rest_error, 0.5 / 63);
  check("SH rest: decoded values re-encode differently", !stable, 0);
  puts(ok ? "packed: ok" : "packed: FAIL");
  return !ok;
}
