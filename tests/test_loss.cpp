// Loss gradient against central differences of an independent double-precision CPU loss.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include "train/loss.h"
using namespace igs;

__attribute__((weak)) float igs::pixelGradientScale(int pixels) {
  int shift = -8;
  for (int p = pixels; p > 1; p >>= 1) ++shift;
  return float(1 << std::max(shift, 0));
}

static uint16_t toHalf(float f) {  // values in [2^-14, 2) or 0, truncated
  if (f < 6.2e-5f) return 0;
  int e; float m = std::frexp(f, &e);
  return uint16_t(((e + 14) << 10) | int((m * 2 - 1) * 1024));
}
static double fromHalf(uint16_t h) {
  const int s = h >> 15, e = h >> 10 & 31, m = h & 1023;
  const double v = e ? std::ldexp(1 + m / 1024.0, e - 15) : std::ldexp(m, -24);
  return s ? -v : v;
}

struct Weights { double l1, dssim, l2; };

static double cpuLoss(const std::vector<double>& x, const std::vector<double>& y, int W, int H, Weights w) {
  // Normalized 3-tap Gaussian of sigma 1.5, zero padding, C1 = 0.01^2, C2 = 0.03^2.
  double t[3] = {std::exp(-1 / 4.5), 1, std::exp(-1 / 4.5)};
  const double s = t[0] + t[1] + t[2];
  for (double& v : t) v /= s;
  double sum = 0;
  for (int c = 0; c < 3; ++c)
    for (int j = 0; j < H; ++j)
      for (int i = 0; i < W; ++i) {
        double m1 = 0, m2 = 0, xx = 0, yy = 0, xy = 0;
        for (int v = -1; v <= 1; ++v)
          for (int u = -1; u <= 1; ++u) {
            const int a = i + u, b = j + v;
            if (a < 0 || b < 0 || a >= W || b >= H) continue;
            const double k = t[u + 1] * t[v + 1], p = x[(b * W + a) * 3 + c], q = y[(b * W + a) * 3 + c];
            m1 += k * p; m2 += k * q; xx += k * p * p; yy += k * q * q; xy += k * p * q;
          }
        const double ssim = (2 * m1 * m2 + 1e-4) * (2 * (xy - m1 * m2) + 9e-4) /
                            ((m1 * m1 + m2 * m2 + 1e-4) * (xx - m1 * m1 + yy - m2 * m2 + 9e-4));
        const double d = x[(j * W + i) * 3 + c] - y[(j * W + i) * 3 + c];
        sum += w.l1 * std::abs(d) + w.dssim * (1 - ssim) + w.l2 * d * d;
      }
  return sum / (3.0 * W * H);
}

int main() {
  Context ctx;
  Loss loss(ctx);
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> uni(0, 1);
  bool ok = true;
  const int sizes[][3] = {{37, 21, 2}, {16, 16, 1}, {5, 33, 3}, {1, 1, 1}};
  for (auto [W, H, V] : sizes)
    for (LossSettings set : {LossSettings{0.2f, 6.0f}, LossSettings{1.0f, 6.0f}, LossSettings{0.0f, 0.0f}}) {
      const int n = W * H;
      std::vector<uint32_t> color(n * V * 2);
      std::vector<std::vector<double>> x(V), y(V);
      std::vector<Buffer> tb;
      for (int v = 0; v < V; ++v) {
        std::vector<uint32_t> target(n);
        x[v].resize(n * 3); y[v].resize(n * 3);
        for (int i = 0; i < n; ++i) {
          uint16_t h[3];
          for (int c = 0; c < 3; ++c) {
            const float base = 0.5f + 0.4f * std::sin(0.3f * (i % W) + 0.2f * (i / W) + c + v);
            const int q = int(255 * std::clamp(base + 0.1f * (uni(rng) - 0.5f), 0.f, 1.f));
            target[i] |= uint32_t(q) << (8 * c);
            y[v][i * 3 + c] = q / 255.0;
            h[c] = toHalf(std::clamp(base + 0.3f * (uni(rng) - 0.5f), 0.f, 1.f));
            x[v][i * 3 + c] = fromHalf(h[c]);
          }
          color[(v * n + i) * 2] = h[0] | uint32_t(h[1]) << 16;
          color[(v * n + i) * 2 + 1] = h[2];
        }
        tb.push_back(ctx.bufferFrom(target));
      }
      RasterFrame f;
      f.color = ctx.bufferFrom(color);
      f.pixel_grad = ctx.buffer(n * V * 8);
      Buffer out = ctx.buffer(V * 4);
      std::vector<Addr> targets(tb.begin(), tb.end());
      ctx.run([&](Cmd& c) { loss.record(c, f, targets, W, H, set, &out); });
      auto g = ctx.read<uint32_t>(f.pixel_grad, n * V * 2);
      auto value = ctx.read<float>(out, V);
      const Weights w{1.0 - set.lambda_dssim, set.lambda_dssim, set.lambda_l2};
      double worst = 0, biggest = 0, worst_value = 0;
      for (int v = 0; v < V; ++v) {
        const double l = cpuLoss(x[v], y[v], W, H, w);
        worst_value = std::max(worst_value, std::abs(l - value[v]) / l);
        for (int i = 0; i < n * 3; i += n > 100 ? 1 + int(rng() % 5) : 1) {
          const double diff = x[v][i] - y[v][i], h = 1e-5;
          if (std::abs(diff) < 2 * h) continue;
          const double keep = x[v][i];
          x[v][i] = keep + h; const double a = cpuLoss(x[v], y[v], W, H, w);
          x[v][i] = keep - h; const double b = cpuLoss(x[v], y[v], W, H, w);
          x[v][i] = keep;
          const uint32_t word = g[(v * n + i / 3) * 2 + (i % 3 == 2)];
          const double gpu = fromHalf(uint16_t(i % 3 == 1 ? word >> 16 : word)) / pixelGradientScale(n);
          worst = std::max(worst, std::abs(gpu - (a - b) / (2 * h)));
          biggest = std::max(biggest, std::abs(gpu));
        }
      }
      const bool pass = worst < 2e-3 * biggest && worst_value < 1e-4;
      ok &= pass;
      printf("%dx%d views %d dssim %.1f l2 %.0f: max |grad error| / max |grad| = %.2e, loss rel error %.2e %s\n", W, H,
             V, set.lambda_dssim, set.lambda_l2, worst / biggest, worst_value, pass ? "ok" : "FAIL");
    }
  puts(ok ? "loss: ok" : "loss: FAIL");
  return !ok;
}
