#include "train/optimizer.h"
#include "train/packed.h"
#include <algorithm>
#include <cmath>

namespace igs {

namespace {

struct StepParams {
  Addr gate;
  Addr xyz, opacity, scaling, rotation, dc, rest;
  Addr moments, m_sh;
  Addr visible, clamped, grads, grads_abs, stats, counts, ema_opacity, ema_scaling;
  uint32_t count, sparse, collect_stats, ema;
  float beta1, beta2, eps, inv_bias2;
  float step_xyz, step_dc, step_opacity, step_scaling, step_rotation, step_sh;
  float lr_opacity, lr_scaling, scale_reg, entropy_weight, ema_weight;
  uint32_t iteration;
  float limit, limit_sh;  // momentRatioLimit
  GpuCamera cameras[kMaxBatchViews];
};
struct CountParams { Addr visible, counts; uint32_t count, views; };
struct EmaParams { Addr gate, param, residual; uint32_t elements; float weight; };

constexpr DeviceSize kCountBytes = kMaxBatchViews * sizeof(uint32_t);

// Largest EMA update weight before the residuals are rescaled (upstream uses a smaller one to fit them in fp16).
constexpr double kMaxEmaWeight = 1e6;

double exponentialLr(double init, double final, int step, int iterations) {
  if (init == final) return init;
  const double t = double(step) / iterations;
  return std::exp(std::log(init) * (1 - t) + std::log(final) * t);
}

template <class P> void dispatchElements(Cmd& cmd, const char* name, const P& p, uint64_t n, uint32_t local,
                                         const std::vector<uint32_t>& spec) {
  const uint32_t g = groups(n, local), x = std::min(g, 32768u);
  if (g) cmd.dispatch(name, p, x, groups(g, x), 1, spec);
}

}  // namespace

struct Optimizer::Impl {
  Context& ctx;
  TrainOptions opt;
  double extent;
  std::vector<IterationSettings> settings;
  Buffer counts;  // visible Gaussians of each view, then a copy of the gate (WebGPU only)
  Buffer ema_residuals;  // of opacity, then of scaling from ema_scaling on
  Addr ema_scaling = 0;
  double ema_beta;
  int ema_start = -1, ema_segment = 1, ema_last = -1;  // EMA covers iterations ema_start + 1 .. ema_last

  Impl(Context& c, const TrainOptions& o, float e, const CompiledSchedule& s)
      : ctx(c), opt(o), extent(e), settings(s.settings), ema_beta(float(o.ema_decay)) {
    counts = ctx.buffer(kCountBytes + sizeof(Gate));
    if (ema_beta > 0) ema_segment = 1 + int(std::min(1e9, std::log(kMaxEmaWeight) / -std::log(ema_beta)));
  }

  void reserveEma(uint32_t capacity) {
    if (!ema_residuals || ema_residuals.size < DeviceSize(capacity) * 16) ema_residuals = ctx.buffer(DeviceSize(capacity) * 16);
    ema_scaling = ema_residuals.addr + DeviceSize(capacity) * 4;
  }

  void ema(Cmd& cmd, Model& m, const Buffer* gate, uint32_t mode, float weight) {
    const EmaParams o{gate ? gate->addr : 0, m.g.opacity, ema_residuals, m.count, weight};
    const EmaParams s{gate ? gate->addr : 0, m.g.scaling, ema_scaling, m.count * 3, weight};
    dispatchElements(cmd, "optim/ema", o, o.elements, 256, {mode});
    dispatchElements(cmd, "optim/ema", s, s.elements, 256, {mode});
    cmd.barrier();
  }
};

Optimizer::Optimizer(Context& ctx, const TrainOptions& opt, float extent, const CompiledSchedule& schedule)
    : impl(std::make_unique<Impl>(ctx, opt, extent, schedule)) {}
Optimizer::~Optimizer() = default;

// The EMA residuals are allocated by startEma, after the last density event.
void Optimizer::reserve(uint32_t) {}

void Optimizer::step(Cmd& cmd, int iteration, Model& model, const RasterFrame& f, const RasterInput& in,
                     const Buffer& gate) {
  Impl& s = *impl;
  const TrainOptions& o = s.opt;
  const IterationSettings& set = s.settings.at(iteration);
  const uint32_t views = uint32_t(in.cameras.size());
  if (!model.count) return;

  StepParams p{};
  p.gate = gate;
  std::copy(in.cameras.begin(), in.cameras.end(), p.cameras);
  p.xyz = model.g.xyz; p.opacity = model.g.opacity; p.scaling = model.g.scaling; p.rotation = model.g.rotation;
  p.dc = model.g.dc; p.rest = model.g.sh_rest;
  p.moments = model.adam.geometry; p.m_sh = model.adam.sh;
  p.visible = f.visible; p.clamped = f.clamped; p.grads = f.grads; p.grads_abs = f.grads_abs;
  p.count = model.count;
  p.sparse = set.use_sparse_adam;
  p.collect_stats = set.collect_densification_stats;
  p.stats = model.stats.densification;

  const double correction1 = 1.0 - std::pow(o.adam_beta1, iteration);
  const auto rate = [&](double lr) { return float(lr / correction1); };
  const double lr_scaling = exponentialLr(o.scaling_lr_init, o.scaling_lr_final, iteration, o.iterations);
  p.beta1 = float(o.adam_beta1); p.beta2 = float(o.adam_beta2); p.eps = float(o.adam_eps);
  p.inv_bias2 = float(1.0 / std::sqrt(1.0 - std::pow(o.adam_beta2, iteration)));
  p.step_xyz = rate(exponentialLr(o.position_lr_init * s.extent, o.position_lr_final * s.extent, iteration,
                                  o.iterations));
  p.step_dc = rate(o.feature_lr);
  p.step_opacity = rate(o.opacity_lr);
  p.step_scaling = rate(lr_scaling);
  p.step_rotation = rate(exponentialLr(o.rotation_lr_init, o.rotation_lr_final, iteration, o.iterations));
  p.step_sh = rate(o.feature_rest_lr);
  p.lr_opacity = float(o.opacity_lr); p.lr_scaling = float(lr_scaling);
  p.scale_reg = set.scale_reg;
  p.entropy_weight = float(set.entropy_weight);

  p.iteration = uint32_t(iteration);
  if (model.packed) {
    p.limit = float(momentRatioLimit(o.adam_beta1, o.adam_beta2, false));
    p.limit_sh = float(momentRatioLimit(o.adam_beta1, o.adam_beta2, true));
  }

  p.counts = s.counts;  // never null: drivers may read it speculatively
  if (p.entropy_weight != 0.0f) {
    cmd.fill(s.counts, 0);
#ifdef __EMSCRIPTEN__
    cmd.copy(gate, s.counts, sizeof(Gate), 0, kCountBytes);  // saves a binding, see Context::allocateTogether
    p.gate = s.counts.addr + kCountBytes;
#endif
    cmd.barrier();
    cmd.dispatch("optim/count_visible", CountParams{f.visible, s.counts, model.count, views},
                 groups(uint64_t((model.count + 31) / 32) * views, 64));
    cmd.barrier();
  }

  if (s.ema_start >= 0 && iteration > s.ema_start) {
    const int offset = iteration - s.ema_start - 1, in_segment = offset % s.ema_segment;
    if (offset > 0 && in_segment == 0)
      s.ema(cmd, model, &gate, 0, float(std::pow(s.ema_beta, s.ema_segment)));
    p.ema = 1;
    p.ema_opacity = s.ema_residuals; p.ema_scaling = s.ema_scaling;
    p.ema_weight = float(std::pow(s.ema_beta, -in_segment));
    s.ema_last = iteration;
  }
  dispatchElements(cmd, "optim/step", p, model.count, 128,
                   packedSpec(model.packed, {views, uint32_t(in.sh_degree), p.collect_stats, p.ema,
                                             uint32_t(p.entropy_weight != 0)}));  // the last three: WebGPU only
}

void Optimizer::startEma(Cmd& cmd, int iteration, Model& model) {
  Impl& s = *impl;
  if (s.ema_beta <= 0) return;
  s.reserveEma(model.count);
  s.ema_start = s.ema_last = iteration;
  cmd.barrier();
  cmd.fill(s.ema_residuals, 0);
  cmd.barrier();
}

void Optimizer::finishEma(Cmd& cmd, Model& model) {
  Impl& s = *impl;
  const int steps = s.ema_last - s.ema_start;
  if (s.ema_start >= 0 && steps > 0) {
    cmd.barrier();
    s.ema(cmd, model, nullptr, 1, float(std::pow(s.ema_beta, (steps - 1) % s.ema_segment + 1)));
  }
  s.ema_start = s.ema_last = -1;
}

}  // namespace igs
