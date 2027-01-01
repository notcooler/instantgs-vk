// Compares FreqStats with straightforward CPU ports of the reference kernels.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include "together.h"
#include "train/stats.h"
using namespace igs;

namespace {
float halfToFloat(uint16_t h) {
  const int e = h >> 10 & 31, m = h & 1023;
  const float v = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m + 1024), e - 25);
  return h & 0x8000 ? -v : v;
}
uint16_t floatToHalf(float f) {  // normal range, truncating
  if (f == 0) return 0;
  int e;
  const float m = std::frexp(std::fabs(f), &e);
  if (e < -13) return 0;
  return uint16_t((f < 0 ? 0x8000 : 0) | (e + 14) << 10 | (int(m * 2048) & 1023));
}

using Plane = std::vector<double>;
struct Img { int w, h; std::vector<Plane> c; };
int reflect(int x, int n) {
  while (x < 0 || x >= n) x = x < 0 ? -x : 2 * n - 2 - x;
  return x;
}
Img blur(const Img& a, double sigma) {
  const int size = std::min({int(8 * sigma + 1) | 1, 2 * a.h - 3, 2 * a.w - 3}), r = size / 2;
  std::vector<double> w;
  double sum = 0;
  for (int k = -r; k <= r; ++k) { w.push_back(std::exp(-k * k / (2 * sigma * sigma))); sum += w.back(); }
  Img t = a, o = a;
  for (size_t c = 0; c < a.c.size(); ++c) {
    for (int y = 0; y < a.h; ++y) for (int x = 0; x < a.w; ++x) {
      double s = 0;
      for (int k = -r; k <= r; ++k) s += a.c[c][y * a.w + reflect(x + k, a.w)] * w[k + r] / sum;
      t.c[c][y * a.w + x] = s;
    }
    for (int y = 0; y < a.h; ++y) for (int x = 0; x < a.w; ++x) {
      double s = 0;
      for (int k = -r; k <= r; ++k) s += t.c[c][reflect(y + k, a.h) * a.w + x] * w[k + r] / sum;
      o.c[c][y * a.w + x] = s;
    }
  }
  return o;
}
double lerpAt(const Img& a, int c, int x, int y, int ow, int oh) {  // sample for output pixel (x, y) of ow x oh
  const double sx = std::max(0.0, double(a.w) / ow * (x + 0.5) - 0.5), sy = std::max(0.0, double(a.h) / oh * (y + 0.5) - 0.5);
  const int x0 = std::min(int(sx), a.w - 1), y0 = std::min(int(sy), a.h - 1);
  const int x1 = std::min(x0 + 1, a.w - 1), y1 = std::min(y0 + 1, a.h - 1);
  const double fx = std::min(1.0, sx - x0), fy = std::min(1.0, sy - y0);
  const auto& p = a.c[c];
  return (1 - fy) * ((1 - fx) * p[y0 * a.w + x0] + fx * p[y0 * a.w + x1]) +
         fy * ((1 - fx) * p[y1 * a.w + x0] + fx * p[y1 * a.w + x1]);
}
Img resize(const Img& a, int w, int h) {
  Img o{w, h, std::vector<Plane>(a.c.size(), Plane(size_t(w) * h))};
  for (size_t c = 0; c < a.c.size(); ++c)
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) o.c[c][y * w + x] = lerpAt(a, int(c), x, y, w, h);
  return o;
}
Img downBlur(const Img& a, double sigma) {
  const int s = std::min({int(sigma), a.h / 4, a.w / 4});
  const int h = a.h / s, w = a.w / s;
  return blur(resize(a, w, h), sigma / (double(a.h) / h));
}
Img distance(const Img& a, const Img& b) {
  Img o{a.w, a.h, {Plane(a.c[0].size())}};
  for (size_t i = 0; i < a.c[0].size(); ++i) {
    double s = 0;
    for (int c = 0; c < 3; ++c) s += (a.c[c][i] - b.c[c][i]) * (a.c[c][i] - b.c[c][i]);
    o.c[0][i] = std::sqrt(s);
  }
  return o;
}
Plane structureReference(const Img& image) {
  const int w = image.w, h = image.h;
  const Img s = blur(image, 1.0);
  Img t{w, h, std::vector<Plane>(3, Plane(size_t(w) * h))};
  const auto at = [&](int c, int x, int y) { return x < 0 || y < 0 || x >= w || y >= h ? 0.0 : s.c[c][y * w + x]; };
  for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int c = 0; c < 3; ++c) {
    const double ix = at(c, x + 1, y - 1) + 2 * at(c, x + 1, y) + at(c, x + 1, y + 1) - at(c, x - 1, y - 1) -
                      2 * at(c, x - 1, y) - at(c, x - 1, y + 1);
    const double iy = at(c, x - 1, y + 1) + 2 * at(c, x, y + 1) + at(c, x + 1, y + 1) - at(c, x - 1, y - 1) -
                      2 * at(c, x, y - 1) - at(c, x + 1, y - 1);
    t.c[0][y * w + x] += ix * ix; t.c[1][y * w + x] += ix * iy; t.c[2][y * w + x] += iy * iy;
  }
  t = blur(t, 1.0);
  double m = 0;
  for (size_t i = 0; i < t.c[0].size(); ++i) m = std::max(m, t.c[0][i] + t.c[2][i]);
  for (auto& c : t.c) for (auto& v : c) v /= m + 1e-6;
  const double scale[] = {1.0, 1.5, 2.25, 3.375};
  std::vector<Img> level, band{distance(image, s)};
  for (double v : scale) level.push_back(downBlur(t, 3 * v));
  Img current = s;
  for (int i = 1; i < 4; ++i) {
    const double sigma = std::sqrt(scale[i] * scale[i] - scale[i - 1] * scale[i - 1]);
    Img next = i == 3 ? resize(downBlur(current, sigma), w, h) : blur(current, sigma);
    band.push_back(downBlur(distance(current, next), 2 * scale[i]));
    current = next;
  }
  Plane out(size_t(w) * h);
  for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
    double a = 0, b = 0, d = 0, total = 0;
    for (int i = 0; i < 4; ++i) {
      const double xx = lerpAt(level[i], 0, x, y, w, h), xy = lerpAt(level[i], 1, x, y, w, h),
                   yy = lerpAt(level[i], 2, x, y, w, h), r = lerpAt(band[i], 0, x, y, w, h), k = r * r * r;
      const double f = k / (scale[i] * scale[i]) / (xx + yy + 1e-6);
      a += xx * f; b += xy * f; d += yy * f; total += k;
    }
    a /= total + 1e-6; b /= total + 1e-6; d /= total + 1e-6;
    const double mid = (a + d) / 2;
    out[y * w + x] = std::sqrt(mid + std::sqrt(std::max(0.0, mid * mid - (a * d - b * b))));
  }
  return out;
}

int testStructure(Context& ctx, FreqStats& stats, int w, int h, std::vector<uint16_t>* map = nullptr, int seed = 1) {
  std::mt19937 rng(seed);
  std::vector<uint32_t> rgba(size_t(w) * h);
  Img img{w, h, std::vector<Plane>(3, Plane(size_t(w) * h))};
  for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
    uint32_t v = 0xff000000u;
    for (int c = 0; c < 3; ++c) {
      const double f = 0.5 + 0.3 * std::sin(x * (0.1 + 0.02 * x / 10) + c) * std::cos(y * 0.15 * (c + 1)) +
                       0.2 * ((x / 13 + y / 9) & 1);
      const int byte = std::clamp(int(f * 255) + int(rng() % 9) - 4, 0, 255);
      v |= uint32_t(byte) << (8 * c);
      img.c[c][y * w + x] = byte / 255.0;
    }
    rgba[y * w + x] = v;
  }
  const Buffer target = ctx.bufferFrom(rgba);
  const Buffer out = stats.structureTensor(target, w, h);
  const auto got = ctx.read<uint16_t>(out, rgba.size());
  const Plane want = structureReference(img);
  double worst = 0, lo = 1e9, hi = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    worst = std::max(worst, std::fabs(halfToFloat(got[i]) - want[i]) / (want[i] + 1e-3));
    lo = std::min(lo, want[i]); hi = std::max(hi, want[i]);
  }
  const bool ok = worst < 3e-3;  // half precision is 5e-4
  printf("structure tensor %dx%d: max relative error %.2e, range %.3f..%.3f: %s\n", w, h, worst, lo, hi, ok ? "ok" : "FAIL");
  if (map) *map = got;
  return !ok;
}

uint32_t pcg(uint32_t v) {
  const uint32_t s = v * 747796405u + 2891336453u, w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737u;
  return w >> 22 ^ w;
}
double unit(uint32_t h) { return (h >> 8) / 16777216.0; }
double tapSum(double x, double y, int w, int h, const std::function<double(int, int)>& f) {
  const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
  double s = 0;
  for (int j = 0; j < 2; ++j) for (int i = 0; i < 2; ++i) {
    if (x0 + i < 0 || y0 + j < 0 || x0 + i >= w || y0 + j >= h) continue;
    s += (i ? x - x0 : 1 - (x - x0)) * (j ? y - y0 : 1 - (y - y0)) * f(x0 + i, y0 + j);
  }
  return s;
}

int testUpdate(Context& ctx, FreqStats& stats, const TrainOptions& opt, int views, bool gated) {
  constexpr int W = 95, H = 71;
  const uint32_t n = 3001;
  const int iteration = 40;
  const uint64_t seed = 0x123456789abcdefull;
  std::mt19937 rng(views);
  std::uniform_real_distribution<float> u(0, 1);
  std::vector<std::vector<uint16_t>> maps(views);  // different in every view
  std::vector<Buffer> map_buffers;
  std::vector<const Buffer*> map_pointers;
  int bad = 0;
  for (int v = 0; v < views; ++v) {
    bad += testStructure(ctx, stats, W, H, &maps[v], views + v);
    if (maps[v].size() & 1) maps[v].push_back(0);
    map_buffers.push_back(ctx.bufferFrom(maps[v]));
  }
  for (const Buffer& b : map_buffers) map_pointers.push_back(&b);

  RasterInput in;
  for (int v = 0; v < views; ++v) {
    GpuCamera c{};
    const float a = 0.3f * v, ca = std::cos(a), sa = std::sin(a);
    const float R[9] = {ca, 0, sa, sa * 0.6f, 0.8f, -ca * 0.6f, -sa * 0.8f, 0.6f, ca * 0.8f};  // orthonormal rows
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) c.view[j * 4 + i] = R[i * 3 + j];
    c.view[15] = 1;
    c.tan_fovx = 0.6f; c.tan_fovy = 0.6f * H / W; c.width = W; c.height = H;
    in.cameras.push_back(c);
  }
  std::vector<float> opacity(n), scaling(n * 3), rotation(n * 4), cov(n * views * 5), means(n * views * 4), grads(n * views * 10);
  std::vector<uint32_t> visible((n * views + 31) / 32);
  std::vector<int> slot(n);
  std::vector<uint32_t> pixel(size_t(W) * H * views * 2);
  for (uint32_t i = 0; i < n; ++i) {
    opacity[i] = u(rng) * 4 - 1.5f;
    for (int k = 0; k < 3; ++k) scaling[i * 3 + k] = std::log(0.002f + 0.1f * u(rng) * u(rng) * u(rng));
    for (int k = 0; k < 4; ++k) rotation[i * 4 + k] = u(rng) * 2 - 1;
    slot[i] = int(n - 1 - i);
  }
  for (uint32_t s = 0; s < n * views; ++s) {
    if (u(rng) < 0.8f) visible[s >> 5] |= 1u << (s & 31);
    float* c = &cov[s * 5];
    c[0] = 0.3f + 9 * u(rng); c[2] = 0.3f + 9 * u(rng); c[1] = (2 * u(rng) - 1) * 0.9f * std::sqrt(c[0] * c[2]);
    c[3] = 0.25f + 4 * u(rng); c[4] = u(rng) < 0.8f;
    means[s * 4] = u(rng) * (W + 6) - 3; means[s * 4 + 1] = u(rng) * (H + 6) - 3;
    grads[s * 10] = (u(rng) - 0.5f) * 1e-4f; grads[s * 10 + 1] = (u(rng) - 0.5f) * 1e-4f;
  }
  for (auto& w : pixel) w = floatToHalf(u(rng) * 8 - 4) | uint32_t(floatToHalf(u(rng) * 8 - 4)) << 16;

  Model model;
  model.count = model.capacity = model.probe_slots = n;
  uploadTogether(ctx, {{&model.g.opacity, opacity}, {&model.g.scaling, scaling}});
  model.g.rotation = ctx.bufferFrom(rotation);
  model.stats.freq = ctx.buffer(n * 12);
  model.stats.probe_count = ctx.buffer(n * 27 * 4);
  model.stats.probe_lossgrad = ctx.buffer(n * 27 * 4);
  model.stats.probe_slot = ctx.bufferFrom(slot);
  RasterFrame frame;
  frame.visible = ctx.bufferFrom(visible);
  frame.cov2d_depth = ctx.bufferFrom(cov);
  frame.means_conic_opacity = ctx.bufferFrom(means);
  frame.grads = ctx.bufferFrom(grads);
  frame.pixel_grad = ctx.bufferFrom(pixel);
  const Buffer gate = ctx.bufferFrom(std::vector<uint32_t>{gated, 0, 0, 0});
  constexpr int kRounds = 2;
  ctx.run([&](Cmd& cmd) {
    cmd.fill(model.stats.freq); cmd.fill(model.stats.probe_count); cmd.fill(model.stats.probe_lossgrad);
    for (int r = 0; r < kRounds; ++r) {
      cmd.barrier();
      stats.update(cmd, model, frame, in, map_pointers, seed, iteration + r, gate);
    }
  });
  const auto freq = ctx.read<uint16_t>(model.stats.freq, n * 6);
  const auto count = ctx.read<uint16_t>(model.stats.probe_count, n * 54);
  const auto loss = ctx.read<float>(model.stats.probe_lossgrad, n * 27);
  if (gated) {
    const auto nonzero = [](auto& v) { return std::any_of(v.begin(), v.end(), [](auto x) { return x != 0; }); };
    const bool clean = !nonzero(freq) && !nonzero(count) && !nonzero(loss);
    printf("gate: %s\n", clean ? "ok" : "FAIL");
    return bad + !clean;
  }

  std::vector<uint16_t> wf(n * 6), wc(n * 54);
  std::vector<double> wl(n * 27);
  const double limx = 1.3 * in.cameras[0].tan_fovx, limy = 1.3 * in.cameras[0].tan_fovy;
  const double fx = W / (2.0 * in.cameras[0].tan_fovx), fy = H / (2.0 * in.cameras[0].tan_fovy);
  const double cx = (W - 1) / 2.0, cy = (H - 1) / 2.0;
  const double grad_scale = W * H / 3.0 / pixelGradientScale(W * H), threshold = 0.1 * opt.structure_grad_threshold;
  const auto frequency = [&](int v, double x, double y) {
    return 1e-5 + tapSum(x, y, W, H, [&](int i, int j) { return double(halfToFloat(maps[v][j * W + i])); });
  };
  size_t active = 0;
  for (int r = 0; r < kRounds; ++r)
    for (uint32_t i = 0; i < n; ++i) for (int v = 0; v < views; ++v) {
      const uint32_t s = v * n + i;
      const float* c = &cov[s * 5];
      const double gx = grads[s * 10], gy = grads[s * 10 + 1];
      if (!(visible[s >> 5] >> (s & 31) & 1) || c[4] == 0 || 1 / (1 + std::exp(-double(opacity[i]))) <= opt.freq_opacity_threshold ||
          gx * gx + gy * gy <= threshold * threshold) continue;
      ++active;
      double q[4], norm = 0;
      for (int k = 0; k < 4; ++k) norm += double(rotation[i * 4 + k]) * rotation[i * 4 + k];
      for (int k = 0; k < 4; ++k) q[k] = rotation[i * 4 + k] / std::sqrt(norm);
      const double w = q[0], x = q[1], y = q[2], z = q[3];
      const double L[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)},
                              {2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)},
                              {2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}};
      double A[3][3], scale[3];  // view-space axes, columns scaled below
      for (int k = 0; k < 3; ++k) scale[k] = std::exp(double(scaling[i * 3 + k]));
      for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) {
        A[a][b] = 0;
        for (int k = 0; k < 3; ++k) A[a][b] += in.cameras[v].view[k * 4 + a] * L[k][b];
      }
      const auto lengths = [&](double rx, double ry, double iz, double out[3]) {
        const double j02 = -fx * iz * std::clamp(rx, -limx, limx), j12 = -fy * iz * std::clamp(ry, -limy, limy);
        for (int k = 0; k < 3; ++k) {
          const double a = scale[k] * (fx * iz * A[0][k] + j02 * A[2][k]), b = scale[k] * (fy * iz * A[1][k] + j12 * A[2][k]);
          out[k] = a * a + b * b + 1e-8;
        }
        return std::sqrt(std::max({out[0], out[1], out[2]}));
      };
      const double mx = means[s * 4], my = means[s * 4 + 1], depth = c[3];
      const uint64_t h = seed ^ (uint64_t(iteration + r) * 8 + v);
      const uint32_t lo = uint32_t(h), hi = uint32_t(h >> 32);
      const double u1 = 1 - unit(pcg(i ^ pcg(lo))), u2 = unit(pcg(i ^ pcg(lo ^ 0x9e3779b9u ^ pcg(hi))));
      const double rad = std::sqrt(-2 * std::log(u1)), ex = rad * std::cos(2 * M_PI * u2), ey = rad * std::sin(2 * M_PI * u2);
      const double l11 = std::sqrt(c[0]), l21 = c[1] / l11, l22 = std::sqrt(std::max(1e-6, c[2] - l21 * l21));
      const double f = frequency(v, mx + l11 * ex, my + l21 * ex + l22 * ey);
      double a2[3];
      const double eta = lengths((mx - cx) / fx, (my - cy) / fy, 1 / depth, a2) * f;
      uint16_t* o = &wf[i * 6];
      ++o[0];
      if (eta > opt.eta_high_threshold) ++o[1]; else if (eta <= opt.eta_low_threshold) ++o[2];
      for (int k = 0; k < 3; ++k)
        o[3 + k] = std::max(o[3 + k], uint16_t(std::ceil(std::sqrt(std::max(1.0, std::sqrt(a2[k]) * f)))));
      for (int cell = 0; cell < 27; ++cell) {
        const double l[3] = {(cell / 9 - 1) * opt.probe_radius * scale[0], (cell / 3 % 3 - 1) * opt.probe_radius * scale[1],
                             (cell % 3 - 1) * opt.probe_radius * scale[2]};
        double pc[3] = {(mx - cx) * depth / fx, (my - cy) * depth / fy, depth};
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) pc[a] += A[a][b] * l[b];
        if (pc[2] <= 0.2) continue;
        const double sx = fx * pc[0] / pc[2] + cx, sy = fy * pc[1] / pc[2] + cy;
        if (sx < 0 || sx >= W || sy < 0 || sy >= H) continue;
        double t2[3];
        const double e = lengths(pc[0] / pc[2], pc[1] / pc[2], 1 / pc[2], t2) * frequency(v, sx, sy);
        const size_t at = size_t(slot[i]) * 27 + cell;
        ++wc[at * 2];
        wc[at * 2 + 1] += e > opt.eta_high_threshold;
        wl[at] += grad_scale * tapSum(sx, sy, W, H, [&](int px, int py) {
          const uint32_t* g = &pixel[(size_t(v) * W * H + py * W + px) * 2];
          return std::fabs(halfToFloat(uint16_t(g[0]))) + std::fabs(halfToFloat(uint16_t(g[0] >> 16))) +
                 std::fabs(halfToFloat(uint16_t(g[1])));
        });
      }
    }
  size_t freq_diff = 0, count_diff = 0, loss_diff = 0, high = 0, low = 0, split = 0, probe_high = 0, probe_seen = 0;
  for (size_t i = 0; i < wf.size(); ++i) freq_diff += wf[i] != freq[i];
  for (size_t i = 0; i < n; ++i) { high += wf[i * 6 + 1]; low += wf[i * 6 + 2]; split += wf[i * 6 + 3] > 1; }
  for (size_t i = 0; i < wc.size(); ++i) { count_diff += wc[i] != count[i]; (i & 1 ? probe_high : probe_seen) += wc[i]; }
  for (size_t i = 0; i < wl.size(); ++i) loss_diff += std::fabs(wl[i] - loss[i]) > 1e-3 * (std::fabs(wl[i]) + 0.05);
  // Thresholded counters may differ for values within float rounding of a threshold.
  const bool ok = freq_diff <= 4 && count_diff <= 20 && loss_diff <= 20 && active > 500;
  printf("update, %d views: %zu active (eta high %zu, low %zu, split>1 %zu); differing: freq %zu/%zu, probe counts %zu "
         "(seen %zu, high %zu), probe loss %zu/%zu: %s\n", views, active, high, low, split, freq_diff, wf.size(),
         count_diff, probe_seen, probe_high, loss_diff, wl.size(), ok ? "ok" : "FAIL");
  return bad + !ok;
}
}  // namespace

int main() {
  Context ctx;
  TrainOptions opt;
  FreqStats stats(ctx, opt);
  int bad = testStructure(ctx, stats, 160, 121) + testStructure(ctx, stats, 333, 250);
  bad += testUpdate(ctx, stats, opt, 1, false);
  bad += testUpdate(ctx, stats, opt, 4, false);
  bad += testUpdate(ctx, stats, opt, 8, false);
  bad += testUpdate(ctx, stats, opt, 2, true);
  printf("%s\n", bad ? "FAIL" : "all ok");
  return bad != 0;
}
