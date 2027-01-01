#include "train/stats.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace igs {
namespace {

uint32_t pcgHash(uint32_t input) {
  const uint32_t state = input * 747796405u + 2891336453u;
  const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

struct FreqView {  // shaders/stats/freq_common.glsl
  float cx, cy, limx, limy, fx, fy, inv_fx, inv_fy, grad_scale;
  uint32_t seed0, seed1;
  float R[9];
  int32_t width, height;
  Addr st_map;
};
static_assert(sizeof(FreqView) == 96 && offsetof(FreqView, st_map) == 88);

struct FreqParams {
  Addr gate, freq_stats, probe_count, probe_lossgrad, probe_slot, visible, cov2d_depth, means, opacity, scaling,
      rotation, grads, pixel_grad, list;
  uint32_t n, views, probes;
  float opacity_threshold, grad_threshold2, eta_high, eta_low, probe_radius;
  FreqView view[kMaxBatchViews];
};

constexpr int kLevels = 4, kBands = kLevels - 1, kMaxTaps = 16;
constexpr std::array<double, kLevels> kScales{1.0, 1.5, 2.25, 3.375};
constexpr double kSupportSigma = 4.0;

struct Size { int32_t w = 0, h = 0; };
struct Blur { Size size; int radius = 0; std::array<float, kMaxTaps> weights{}; };

Blur gaussian(int taps, double sigma, Size size) {
  Blur b{size, taps / 2, {}};
  if (taps < 1 || taps > kMaxTaps) throw std::logic_error("structure tensor blur is too wide");
  double sum = 0;
  for (int k = -b.radius; k <= b.radius; ++k) {
    const double v = std::exp(-double(k * k) / (2.0 * sigma * sigma));
    b.weights[k + b.radius] = float(v);
    sum += v;
  }
  for (int i = 0; i < taps; ++i) b.weights[i] = float(double(b.weights[i]) / sum);
  return b;
}

struct Plan {
  Blur base;
  std::array<Blur, kLevels> integration;
  std::array<Blur, kBands> smooth, response;
};

Plan blurPlan(int height, int width) {
  const auto blur = [](int h, int w, double sigma) {
    const int64_t taps = std::min({int64_t(2 * kSupportSigma * sigma + 1) | 1, int64_t(h - 1) * 2 - 1,
                                   int64_t(w - 1) * 2 - 1});
    return gaussian(int(taps), sigma, {w, h});
  };
  const auto downsampled = [&](double sigma) {
    const int scale = std::min({int(sigma), height / 4, width / 4});
    if (scale <= 1)
      throw std::runtime_error("structure tensor image must be at least 8x8 px, got " + std::to_string(height) + "x" +
                               std::to_string(width));
    const int h = height / scale, w = width / scale;
    return blur(h, w, sigma / (double(height) / h));
  };
  Plan plan;
  plan.base = gaussian(9, 1.0, {width, height});
  for (int i = 0; i < kLevels; ++i) plan.integration[i] = downsampled(kScales[i] * 3.0);
  for (int i = 1; i < kLevels; ++i) {
    const double sigma = std::sqrt(std::max(1e-6, kScales[i] * kScales[i] - kScales[i - 1] * kScales[i - 1]));
    plan.smooth[i - 1] = i + 1 == kLevels ? downsampled(sigma) : blur(height, width, sigma);
    plan.response[i - 1] = downsampled(kScales[i] * 2.0);
  }
  return plan;
}

size_t pixels(Size s) { return size_t(s.w) * size_t(s.h); }

}  // namespace

struct FreqStats::Impl {
  Context& ctx;
  float opacity_threshold, grad_threshold, eta_high, eta_low, probe_radius;
  Buffer list;
  Buffer draw_maps;  // WebGPU only
  // Structure tensor scratch, released by the first update().
  Size scratch_size;
  Buffer full[5], low, level[kLevels], band[kBands], max_trace;

  Impl(Context& c, const TrainOptions& o)
      : ctx(c), opacity_threshold(float(o.freq_opacity_threshold)),
        grad_threshold(float(0.1 * o.structure_grad_threshold)), eta_high(float(o.eta_high_threshold)),
        eta_low(float(o.eta_low_threshold)), probe_radius(float(o.probe_radius)) {}

  void releaseScratch() {
    scratch_size = {};
    for (auto& b : full) b = {};
    for (auto& b : level) b = {};
    for (auto& b : band) b = {};
    low = {};
    max_trace = {};
  }

  void blurAxis(Cmd& cmd, Addr src, Addr dst, const Blur& b, uint32_t channels, bool vertical, bool rgba8) {
    struct P { Addr src, dst; int32_t width, height, radius; float w[kMaxTaps]; } p{
        src, dst, b.size.w, b.size.h, b.radius, {}};
    std::copy(b.weights.begin(), b.weights.end(), p.w);
    cmd.barrier();
    cmd.dispatch("stats/st_blur", p, groups(b.size.w, 16), groups(b.size.h, 16), 1, {channels, vertical, rgba8});
  }
  void blur(Cmd& cmd, Addr src, Addr tmp, Addr dst, const Blur& b, uint32_t channels, bool rgba8 = false) {
    blurAxis(cmd, src, tmp, b, channels, false, rgba8);
    blurAxis(cmd, tmp, dst, b, channels, true, false);
  }
  void resample(Cmd& cmd, Addr src, Size in, Addr dst, Size out, bool normalize) {
    struct P { Addr src, dst, max_trace; Size in, out; } p{src, dst, max_trace, in, out};
    cmd.barrier();
    cmd.dispatch("stats/st_resample", p, groups(out.w, 16), groups(out.h, 16), 1, {normalize});
  }
};

FreqStats::FreqStats(Context& ctx, const TrainOptions& opt) : impl(std::make_unique<Impl>(ctx, opt)) {}
FreqStats::~FreqStats() = default;

Buffer FreqStats::structureTensor(const Buffer& target, int width, int height) {
  Impl& m = *impl;
  const Size size{width, height};
  const Plan plan = blurPlan(height, width);
  constexpr size_t kVec3 = 12;
  if (m.scratch_size.w != width || m.scratch_size.h != height) {
    m.releaseScratch();
    m.scratch_size = size;
    for (auto& b : m.full) b = m.ctx.buffer(pixels(size) * kVec3);
    for (int i = 0; i < kLevels; ++i) m.level[i] = m.ctx.buffer(pixels(plan.integration[i].size) * kVec3);
    for (int i = 0; i < kBands; ++i) m.band[i] = m.ctx.buffer(pixels(plan.response[i].size) * 4);
    m.low = m.ctx.buffer(pixels(plan.smooth[kBands - 1].size) * kVec3);
    m.max_trace = m.ctx.buffer(4);
  }
  Buffer out = m.ctx.buffer((pixels(size) + 1) / 2 * 4);
  Buffer &smoothed = m.full[0], &tmp = m.full[1], &tensor = m.full[2];

  Cmd& cmd = m.ctx.begin();
  cmd.fill(m.max_trace, 0);
  m.blur(cmd, target, tmp, smoothed, plan.base, 3, true);
  struct SobelP { Addr src, dst; Size size; };
  cmd.barrier();
  cmd.dispatch("stats/st_sobel", SobelP{smoothed, tensor, size}, groups(width, 16), groups(height, 16));
  m.blur(cmd, tensor, tmp, tensor, plan.base, 3);
  struct MaxP { Addr tensor, result; uint32_t n; };
  cmd.barrier();
  cmd.dispatch("stats/st_max", MaxP{tensor, m.max_trace, uint32_t(pixels(size))}, groups(pixels(size), 1024));
  for (int i = 0; i < kLevels; ++i) {
    const Blur& b = plan.integration[i];
    m.resample(cmd, tensor, size, m.level[i], b.size, true);
    m.blur(cmd, m.level[i], tmp, m.level[i], b, 3);
  }
  const Buffer* current = &smoothed;
  for (int i = 0; i < kBands; ++i) {
    const bool upsampled = i + 1 == kBands;
    const Buffer& next = upsampled ? m.low : m.full[3 + i];
    const Blur& s = plan.smooth[i];
    if (upsampled) {
      m.resample(cmd, *current, size, next, s.size, false);
      m.blur(cmd, next, tmp, next, s, 3);
    } else {
      m.blur(cmd, *current, tmp, next, s, 3);
    }
    struct BandP { Addr current, next, dst; Size in, next_size, out; };
    const Blur& r = plan.response[i];
    cmd.barrier();
    cmd.dispatch("stats/st_band", BandP{*current, next, m.band[i], size, s.size, r.size}, groups(r.size.w, 16),
                 groups(r.size.h, 16), 1, {upsampled});
    m.blur(cmd, m.band[i], tmp, m.band[i], r, 1);
    current = &next;
  }
  struct AccumulateP {
    Addr image, smoothed, dst, tensor[kLevels], band[kBands];
    Size tensor_size[kLevels], band_size[kBands];
    float inv_wavelength_sq[kLevels];
    Size size;
  } a{target, smoothed, out, {}, {}, {}, {}, {}, size};
  for (int i = 0; i < kLevels; ++i) {
    a.tensor[i] = m.level[i];
    a.tensor_size[i] = plan.integration[i].size;
    a.inv_wavelength_sq[i] = float(std::pow(1.0 / kScales[i], 2));
  }
  for (int i = 0; i < kBands; ++i) {
    a.band[i] = m.band[i];
    a.band_size[i] = plan.response[i].size;
  }
  cmd.barrier();
  cmd.dispatch("stats/st_accumulate", a, groups(pixels(size), 512));
  m.ctx.submit(cmd);
  return out;
}

void FreqStats::update(Cmd& cmd, Model& model, const RasterFrame& frame, const RasterInput& in,
                       const std::vector<const Buffer*>& maps, uint64_t seed, int iteration, const Buffer& gate) {
  Impl& m = *impl;
  if (m.scratch_size.w) m.releaseScratch();
  const uint32_t n = model.count, views = uint32_t(in.cameras.size());
  if (!n || !views) return;
  if (views > uint32_t(kMaxBatchViews) || maps.size() != views)
    throw std::logic_error("FreqStats::update: one structure tensor per view is required");
  const DeviceSize list_bytes = 16 + DeviceSize(n) * 8;
  if (m.list.size < list_bytes) m.list = m.ctx.buffer(std::max<DeviceSize>(list_bytes, 16 + model.capacity * 8ull));

  FreqParams p{gate, model.stats.freq, model.stats.probe_count, model.stats.probe_lossgrad, model.stats.probe_slot,
               frame.visible, frame.cov2d_depth, frame.means_conic_opacity, model.g.opacity, model.g.scaling,
               model.g.rotation, frame.grads, frame.pixel_grad, m.list, n, views, model.probes, m.opacity_threshold,
               m.grad_threshold * m.grad_threshold, m.eta_high, m.eta_low, m.probe_radius, {}};
  for (uint32_t i = 0; i < views; ++i) {
    const GpuCamera& c = in.cameras[i];
    FreqView& v = p.view[i];
    v.width = c.width;
    v.height = c.height;
    v.cx = (c.width - 1.0f) * 0.5f;
    v.cy = (c.height - 1.0f) * 0.5f;
    v.limx = 1.3f * c.tan_fovx;
    v.limy = 1.3f * c.tan_fovy;
    v.fx = c.width / (2.0f * c.tan_fovx);
    v.fy = c.height / (2.0f * c.tan_fovy);
    v.inv_fx = 1.0f / v.fx;
    v.inv_fy = 1.0f / v.fy;
    v.grad_scale = float(c.height * c.width) / 3.0f / pixelGradientScale(c.height * c.width);
    for (int row = 0; row < 3; ++row)
      for (int col = 0; col < 3; ++col) v.R[row * 3 + col] = c.view[col * 4 + row];
    const uint64_t s = seed ^ (uint64_t(iteration) * kMaxBatchViews + i);
    const uint32_t low = uint32_t(s), high = uint32_t(s >> 32);
    v.seed0 = pcgHash(low);
    v.seed1 = pcgHash(low ^ 0x9e3779b9u ^ pcgHash(high));
    v.st_map = *maps[i];
  }
#ifdef __EMSCRIPTEN__
  // WebGPU binds at most 10 to 16 buffers per shader, too few for one map per view: gather the maps of the draw in one.
  DeviceSize map_bytes = 0;
  for (const Buffer* map : maps) map_bytes += map->size;
  if (m.draw_maps.size < map_bytes) m.draw_maps = m.ctx.buffer(map_bytes);
  map_bytes = 0;
  for (uint32_t i = 0; i < views; ++i) {
    cmd.copy(*maps[i], m.draw_maps, maps[i]->size, 0, map_bytes);
    p.view[i].st_map = m.draw_maps.addr + map_bytes;
    map_bytes += maps[i]->size;
  }
  for (uint32_t i = views; i < uint32_t(kMaxBatchViews); ++i) p.view[i].st_map = m.draw_maps;  // null needs a binding
#endif
  cmd.fill(m.list, 0, 0, 16);
#ifdef __EMSCRIPTEN__
  // One binding less for freq_update: the overflow flag travels in the last word of the list's header, which only
  // freq_args overwrites, later.
  cmd.copy(gate, m.list, 4, 0, 12);
  p.gate = m.list.addr + 12;
#endif
  cmd.barrier();
  cmd.dispatch("stats/freq_update", p, groups(n, 256));
  if (!model.probes) return;
  struct ArgsP { Addr list; };
  cmd.barrier();
  cmd.dispatch("stats/freq_args", ArgsP{m.list}, 1);
  cmd.barrier();
  cmd.dispatchIndirect("stats/freq_probe", p, m.list, 4);
}

}  // namespace igs
