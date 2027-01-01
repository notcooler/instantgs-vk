// Optimizer::step against a double-precision CPU model: parameter gradients come from central differences of a CPU
// projection + SH function, the update from a straightforward CPU Adam.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include "together.h"
#include "train/optimizer.h"
#include "train/packed.h"
using namespace igs;

constexpr int kP = 14;   // xyz 0-2, scaling 3-5, rotation 6-9, opacity 10, dc 11-13; then 45 SH
constexpr int kAll = kP + 45;
static std::mt19937 rng(7);
static double uni(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }

struct Gauss { double p[kAll], m[kAll] = {}, v[kP] = {}, sh_v[16] = {}; };

static void shValues(const double* d, double* b) {
  const double x = d[0], y = d[1], z = d[2];
  const double k[] = {-0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x,
      1.0925484305920792 * x * y, -1.0925484305920792 * y * z, 0.31539156525252005 * (2 * z * z - x * x - y * y),
      -1.0925484305920792 * x * z, 0.5462742152960396 * (x * x - y * y),
      -0.5900435899266435 * y * (3 * x * x - y * y), 2.890611442640554 * x * y * z,
      -0.4570457994644658 * y * (4 * z * z - x * x - y * y),
      0.3731763325901154 * z * (2 * z * z - 3 * x * x - 3 * y * y),
      -0.4570457994644658 * x * (4 * z * z - x * x - y * y), 1.445305721320277 * z * (x * x - y * y),
      -0.5900435899266435 * x * (x * x - 3 * y * y)};
  std::copy(k, k + 15, b);
}

// Linear functional of one splat whose derivative is the projected gradient record (conic.y is half of it).
static double splatLoss(const double* p, const GpuCamera& c, const ProjGrad& g, uint32_t clamped, int degree) {
  double t[3];
  for (int r = 0; r < 3; ++r)
    t[r] = c.view[r] * p[0] + c.view[4 + r] * p[1] + c.view[8 + r] * p[2] + c.view[12 + r];
  const double fx = c.width / (2.0 * c.tan_fovx), fy = c.height / (2.0 * c.tan_fovy);
  double loss = g.mean[0] * (fx * t[0] / t[2]) + g.mean[1] * (fy * t[1] / t[2]);
  // Sigma = R S S^T R^T, projected by J W.
  const double n = std::sqrt(p[6] * p[6] + p[7] * p[7] + p[8] * p[8] + p[9] * p[9]);
  const double w = p[6] / n, x = p[7] / n, y = p[8] / n, z = p[9] / n;
  const double R[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)},
                          {2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)},
                          {2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}};
  const double lx = 1.3 * c.tan_fovx, ly = 1.3 * c.tan_fovy;
  const double rx = std::clamp(t[0] / t[2], -lx, lx), ry = std::clamp(t[1] / t[2], -ly, ly);
  const double J[2][3] = {{fx / t[2], 0, -fx * rx / t[2]}, {0, fy / t[2], -fy * ry / t[2]}};
  double A[2][3] = {};  // J W R S
  for (int i = 0; i < 2; ++i)
    for (int k = 0; k < 3; ++k) {
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) A[i][k] += J[i][a] * c.view[b * 4 + a] * R[b][k];
      A[i][k] *= std::exp(p[3 + k]);
    }
  double xx = 0.1, xy = 0, yy = 0.1;
  for (int k = 0; k < 3; ++k) { xx += A[0][k] * A[0][k]; xy += A[0][k] * A[1][k]; yy += A[1][k] * A[1][k]; }
  const double det = xx * yy - xy * xy;
  loss += g.conic[0] * yy / det - 2 * g.conic[1] * xy / det + g.conic[2] * xx / det;
  double d[3] = {p[0] - c.campos[0], p[1] - c.campos[1], p[2] - c.campos[2]}, basis[15];
  const double len = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  for (double& v : d) v /= len;
  shValues(d, basis);
  for (int ch = 0; ch < 3; ++ch) {
    if (clamped >> ch & 1) continue;
    double color = 0.28209479177387814 * p[11 + ch];
    for (int k = 0; k < (degree + 1) * (degree + 1) - 1; ++k) color += basis[k] * p[kP + k * 3 + ch];
    loss += g.color[ch] * color;
  }
  return loss + g.opacity / (1 + std::exp(-p[10]));
}

struct Scene {
  Context& ctx;
  Model model;
  RasterFrame f;
  RasterInput in;
  Buffer gate;
  std::vector<Gauss> cpu;
  std::vector<uint32_t> visible;
  std::vector<uint8_t> clamped;
  std::vector<ProjGrad> grads;
  std::vector<float> abs;
  uint32_t n;

  Scene(Context& c, uint32_t count, int views, int degree, bool packed = false) : ctx(c), cpu(count), n(count) {
    in.model = &model;
    in.sh_degree = degree;
    for (int v = 0; v < views; ++v) {
      GpuCamera cam{};
      const double a = uni(-0.4, 0.4), b = uni(-0.3, 0.3), ca = std::cos(a), sa = std::sin(a), cb = std::cos(b),
                   sb = std::sin(b);
      const double R[3][3] = {{ca, 0, sa}, {sb * sa, cb, -sb * ca}, {-cb * sa, sb, cb * ca}};
      const double t[3] = {uni(-0.3, 0.3), uni(-0.3, 0.3), 5};
      for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 3; ++k) cam.view[k * 4 + r] = float(R[r][k]);
        cam.view[12 + r] = float(t[r]);
      }
      cam.view[15] = 1;
      for (int k = 0; k < 3; ++k) cam.campos[k] = float(-(R[0][k] * t[0] + R[1][k] * t[1] + R[2][k] * t[2]));
      cam.tan_fovx = 0.6f; cam.tan_fovy = 0.4f; cam.width = 200; cam.height = 130;
      in.cameras.push_back(cam);
    }
    for (auto& g : cpu) {
      for (int k = 0; k < 3; ++k) g.p[k] = float(uni(-4, 4) * (k == 2 ? 0.4 : 1));  // some beyond the frustum guard
      for (int k = 3; k < 6; ++k) g.p[k] = float(uni(-3.5, -1));
      for (int k = 6; k < 10; ++k) g.p[k] = float(uni(-1.5, 1.5));
      g.p[10] = float(uni(-3, 3));
      for (int k = 11; k < kAll; ++k) g.p[k] = float(uni(-0.5, 0.5));
    }
    model.count = model.capacity = n;
    auto pick = [&](int first, int size) {
      std::vector<float> o;
      for (auto& g : cpu) for (int k = 0; k < size; ++k) o.push_back(float(g.p[first + k]));
      return o;
    };
    const auto xyz = pick(0, 3), scaling = pick(3, 3), opacity = pick(10, 1), dc = pick(11, 3);
    uploadTogether(ctx, {{&model.g.xyz, xyz}, {&model.g.scaling, scaling}, {&model.g.opacity, opacity}, {&model.g.dc, dc}});
    model.g.rotation = ctx.bufferFrom(pick(6, 4)); model.g.sh_rest = ctx.bufferFrom(pick(kP, 45));
    model.packed = packed;
    auto zeros = [&](int words) { return ctx.bufferFrom(std::vector<uint32_t>(size_t(n) * words)); };
    model.adam.geometry = zeros(2 * kGeometryMoments); model.adam.sh = zeros(64);
    if (packed) {  // start the reference from the same decoded codes
      std::vector<uint32_t> words(size_t(n) * kPackedRestWords);
      for (uint32_t i = 0; i < n; ++i) {
        float rest[kShRest];
        for (int k = 0; k < kShRest; ++k) rest[k] = float(cpu[i].p[kP + k]);
        packRest(rest, &words[size_t(i) * kPackedRestWords]);
        unpackRest(&words[size_t(i) * kPackedRestWords], rest);
        for (int k = 0; k < kShRest; ++k) cpu[i].p[kP + k] = rest[k];
      }
      model.g.sh_rest = ctx.bufferFrom(words);
    }
    std::vector<DensificationStats> st(n, {0, 0, 5u << 17});
    model.stats.densification = ctx.bufferFrom(st);
    gate = ctx.bufferFrom(std::vector<uint32_t>(4));
  }

  void randomGrads() {
    const size_t views = in.cameras.size(), s = views * n;
    visible.assign((s + 31) / 32, 0); clamped.assign(s, 0); grads.assign(s, {}); abs.assign(s * 2, 0);
    for (size_t i = 0; i < s; ++i) {
      if (uni(0, 1) < 0.35) continue;
      visible[i / 32] |= 1u << (i % 32);
      clamped[i] = uni(0, 1) < 0.2 ? uint8_t(rng() % 8) : 0;
      if (i % n % 5 == 0) continue;   // visible with an all-zero gradient in every view
      ProjGrad& g = grads[i];
      for (float& v : g.mean) v = float(uni(-1e-3, 1e-3));
      for (float& v : g.conic) v = float(uni(-1e-2, 1e-2));
      for (float& v : g.color) v = float(uni(-1e-3, 1e-3));
      g.opacity = float(uni(-1e-3, 1e-3));
      abs[i * 2] = float(uni(0, 1e-3)); abs[i * 2 + 1] = float(uni(0, 1e-3));
    }
    uploadTogether(ctx, {{&f.visible, visible}, {&f.clamped, clamped}});
    f.grads = ctx.bufferFrom(grads);
    f.grads_abs = ctx.bufferFrom(abs);
  }

  std::vector<float> state() {
    std::vector<float> all;
    auto add = [&](const Buffer& b, int w) {
      auto v = ctx.read<float>(b, size_t(n) * w);
      all.insert(all.end(), v.begin(), v.end());
    };
    add(model.g.xyz, 3); add(model.g.scaling, 3); add(model.g.rotation, 4); add(model.g.opacity, 1); add(model.g.dc, 3);
    add(model.g.sh_rest, 45);
    const auto moments = ctx.read<float>(model.adam.geometry, size_t(n) * 2 * kGeometryMoments);
    for (auto [first, size] : {std::pair{0, 3}, {3, 3}, {6, 4}, {kOpacityMoment, 1}})  // one attribute after another
      for (size_t i = 0; i < n; ++i)
        for (int k = 0; k < 2 * size; ++k) all.push_back(moments[(i * kGeometryMoments + first) * 2 + k]);
    add(model.adam.sh, 64); add(model.stats.densification, 3);
    return all;
  }
};

static double expLr(double a, double b, double t) {
  return a == b ? a : std::exp(std::log(a) * (1 - t) + std::log(b) * t);
}

static void cpuStep(Scene& s, const TrainOptions& o, const IterationSettings& set, double extent, int it,
                    double* max_grad_error, const std::vector<float>* gpu_m) {
  const size_t views = s.in.cameras.size();
  std::vector<double> count(views);
  for (size_t v = 0; v < views; ++v)
    for (size_t i = 0; i < s.n; ++i) count[v] += s.visible[(v * s.n + i) / 32] >> ((v * s.n + i) % 32) & 1;
  const double t = double(it) / o.iterations, c1 = 1 - std::pow(o.adam_beta1, it),
               c2 = std::sqrt(1 - std::pow(o.adam_beta2, it));
  const double lr_scale = expLr(o.scaling_lr_init, o.scaling_lr_final, t);
  for (size_t i = 0; i < s.n; ++i) {
    Gauss& g = s.cpu[i];
    bool any = false, zero = true;
    double inv_counts = 0, grad[kAll] = {};
    for (size_t v = 0; v < views; ++v) {
      const size_t sp = v * s.n + i;
      if (!(s.visible[sp / 32] >> (sp % 32) & 1)) continue;
      any = true;
      inv_counts += 1 / count[v];
      zero &= s.grads[sp].opacity == 0 && s.grads[sp].mean[0] == 0;
      for (int k = 0; k < kAll; ++k) {
        const double h = 1e-5, keep = g.p[k];
        g.p[k] = keep + h; const double a = splatLoss(g.p, s.in.cameras[v], s.grads[sp], s.clamped[sp], s.in.sh_degree);
        g.p[k] = keep - h; const double b = splatLoss(g.p, s.in.cameras[v], s.grads[sp], s.clamped[sp], s.in.sh_degree);
        g.p[k] = keep;
        grad[k] += (a - b) / (2 * h);
      }
    }
    if (set.use_sparse_adam && !any) continue;
    const double a = 1 / (1 + std::exp(-g.p[10]));
    const double entropy = set.entropy_weight * inv_counts * a * (1 - a) * -g.p[10];
    const bool skip = set.use_sparse_adam && zero;
    const double old_scale[3] = {std::exp(g.p[3]), std::exp(g.p[4]), std::exp(g.p[5])};
    auto lim = [](double v) { return std::clamp(v, -10.0, 10.0); };
    for (int k = 0; k < 11; ++k) {
      if (skip && (k != 10 || entropy == 0)) continue;
      const double lr = k < 3 ? expLr(o.position_lr_init * extent, o.position_lr_final * extent, t) : k < 6 ? lr_scale
          : k < 10 ? expLr(o.rotation_lr_init, o.rotation_lr_final, t) : o.opacity_lr;
      g.m[k] = o.adam_beta1 * g.m[k] + (1 - o.adam_beta1) * grad[k];
      g.v[k] = o.adam_beta2 * g.v[k] + (1 - o.adam_beta2) * grad[k] * grad[k];
      const double inv = 1 / (std::sqrt(g.v[k]) / c2 + o.adam_eps);
      g.p[k] -= lr / c1 * g.m[k] * inv;
      if (k >= 3 && k < 6) g.p[k] -= lr_scale * lim(set.scale_reg * old_scale[k - 3] * inv);
      if (k == 10 && entropy != 0) g.p[k] -= o.opacity_lr * lim(entropy * inv);
    }
    if (!skip)
      for (int c = 0; c < (any ? (s.in.sh_degree + 1) * (s.in.sh_degree + 1) : 1); ++c) {
        const double* q = grad + 11 + c * 3;
        g.sh_v[c] = o.adam_beta2 * g.sh_v[c] + (1 - o.adam_beta2) * (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]) / 3;
        const double inv = 1 / (std::sqrt(g.sh_v[c]) / c2 + o.adam_eps);
        for (int k = 0; k < 3; ++k) {
          double& m = g.m[11 + c * 3 + k];
          m = o.adam_beta1 * m + (1 - o.adam_beta1) * q[k];
          g.p[11 + c * 3 + k] -= (c ? o.feature_rest_lr : o.feature_lr) / c1 * m * inv;
        }
      }
    if (max_grad_error && !skip && any) {  // first step: first moments are (1 - beta1) * gradient
      const size_t base[4] = {59 * size_t(s.n), 65 * size_t(s.n), 71 * size_t(s.n), 81 * size_t(s.n)};
      const int first[3] = {0, 3, 6}, size[3] = {3, 3, 4};
      for (int grp = 0; grp < 4; ++grp) {  // xyz, scaling, rotation, SH
        double scale = 1e-12, err = 0;
        const int w = grp < 3 ? size[grp] : 48;
        for (int k = 0; k < w; ++k) {
          const double want = grp < 3 ? grad[first[grp] + k] : grad[11 + k];
          const size_t at = grp < 3 ? base[grp] + (i * w + k) * 2 : base[3] + i * 64 + k / 3 * 4 + k % 3;
          scale = std::max(scale, std::abs(want));
          err = std::max(err, std::abs((*gpu_m)[at] / (1 - o.adam_beta1) - want));
        }
        max_grad_error[grp] = std::max(max_grad_error[grp], err / scale);
      }
    }
  }
}

static double paramError(Scene& s, const std::vector<float>& st) {
  double e = 0;
  const int first[] = {0, 3, 6, 10, 11, kP}, size[] = {3, 3, 4, 1, 3, 45};
  size_t at = 0;
  for (int g = 0; g < 6; ++g)
    for (size_t i = 0; i < s.n; ++i)
      for (int k = 0; k < size[g]; ++k) e = std::max(e, std::abs(st[at++] - s.cpu[i].p[first[g] + k]));
  return e;
}

int main() {
  Context ctx;
  bool ok = true;
  auto check = [&](const char* what, double value, double limit) {
    const bool pass = value <= limit;
    ok &= pass;
    printf("  %-58s %.3e (limit %.0e) %s\n", what, value, limit, pass ? "ok" : "FAIL");
  };
  TrainOptions o;
  const double extent = 3.5;
  struct Case { const char* name; int views, degree; bool sparse; double entropy; float reg; };
  for (Case c : {Case{"1 view, degree 0, sparse", 1, 0, true, 0, 0},
                 Case{"4 views, degree 3, sparse, entropy, reg", 4, 3, true, 0.03,
                 1e-7f},
                 Case{"2 views, degree 2, dense, entropy, strong reg", 2, 2, false, 0.03, 1e-3f},
                 Case{"8 views, degree 1, sparse", 8, 1, true, 0, 1e-7f}}) {
    puts(c.name);
    Scene s(ctx, 150, c.views, c.degree);
    CompiledSchedule sch;
    IterationSettings set;
    set.collect_densification_stats = true; set.use_sparse_adam = c.sparse; set.entropy_weight = c.entropy;
    set.scale_reg = c.reg; set.sh_degree = c.degree;
    sch.settings.assign(o.iterations + 1, set);
    Optimizer opt(ctx, o, float(extent), sch);
    double grad_error[4] = {}, accum = 0, accum_abs = 0;
    std::vector<float> st;
    std::vector<double> want(s.n), want_abs(s.n);
    std::vector<uint32_t> denom(s.n);
    for (int it = 1; it <= 6; ++it) {
      s.randomGrads();
      ctx.run([&](Cmd& m) { opt.step(m, it, s.model, s.f, s.in, s.gate); });
      st = s.state();
      cpuStep(s, o, set, extent, it, it == 1 ? grad_error : nullptr, &st);
      for (size_t i = 0; i < s.visible.size() * 32 && i < size_t(s.n) * c.views; ++i)
        if (s.visible[i / 32] >> (i % 32) & 1) {
          ++denom[i % s.n];
          want[i % s.n] += std::hypot(s.grads[i].mean[0] * 100, s.grads[i].mean[1] * 65);
          want_abs[i % s.n] += std::hypot(s.abs[i * 2] * 100, s.abs[i * 2 + 1] * 65);
        }
    }
    const char* names[] = {"xyz gradient vs finite differences", "scaling gradient", "rotation gradient",
                           "SH + DC gradient"};
    for (int g = 0; g < 4; ++g) check(names[g], grad_error[g], 2e-3);
    check("parameters after 6 steps, max abs error", paramError(s, st), 2e-4);
    auto stats = ctx.read<DensificationStats>(s.model.stats.densification, s.n);
    bool meta = true;
    for (size_t i = 0; i < s.n; ++i) {
      accum = std::max(accum, std::abs(stats[i].grad_accum - want[i]));
      accum_abs = std::max(accum_abs, std::abs(stats[i].grad_accum_abs - want_abs[i]));
      meta &= stats[i].meta == (denom[i] | (denom[i] ? 1u << 16 : 0) | 5u << 17);
    }
    check("densification accumulators", std::max(accum, accum_abs), 1e-5);
    check("densification metadata mismatches", !meta, 0);
  }

  puts("packed state, 4 views, degree 3, sparse, entropy, reg: 20 steps against the exact optimizer");
  {
    Scene s(ctx, 150, 4, 3, true);
    CompiledSchedule sch;
    IterationSettings set;
    set.entropy_weight = 0.03; set.scale_reg = 1e-7f; set.sh_degree = 3;
    sch.settings.assign(o.iterations + 1, set);
    Optimizer opt(ctx, o, float(extent), sch);
    for (int it = 1; it <= 20; ++it) {
      s.randomGrads();
      ctx.run([&](Cmd& m) { opt.step(m, it, s.model, s.f, s.in, s.gate); });
      cpuStep(s, o, set, extent, it, nullptr, nullptr);
    }
    const int first[] = {0, 3, 6, 10, 11}, size[] = {3, 3, 4, 1, 3};
    const double rate[] = {o.position_lr_init * extent, o.scaling_lr_init, o.rotation_lr_init, o.opacity_lr, o.feature_lr};
    const Buffer* buffers[] = {&s.model.g.xyz, &s.model.g.scaling, &s.model.g.rotation, &s.model.g.opacity, &s.model.g.dc};
    const char* names[] = {"xyz error / learning rate", "scaling error / learning rate", "rotation error / learning rate",
                           "opacity error / learning rate", "DC error / learning rate"};
    for (int g = 0; g < 5; ++g) {
      const auto v = ctx.read<float>(*buffers[g], size_t(s.n) * size[g]);
      double e = 0;
      for (size_t i = 0; i < v.size(); ++i) e = std::max(e, std::abs(v[i] - s.cpu[i / size[g]].p[first[g] + i % size[g]]));
      check(names[g], e / rate[g], g < 4 ? 0.05 : 0.5);
    }
    const auto words = ctx.read<uint32_t>(s.model.g.sh_rest, size_t(s.n) * kPackedRestWords);
    double sum = 0, square = 0;
    for (size_t i = 0; i < s.n; ++i) {
      float rest[kShRest];
      unpackRest(&words[i * kPackedRestWords], rest);
      for (int k = 0; k < kShRest; ++k) { const double d = rest[k] - s.cpu[i].p[kP + k]; sum += d; square += d * d; }
    }
    const double count = s.n * kShRest, rms = std::sqrt(square / count);
    check("SH rest rms error (one code is 7.8e-3 here)", rms, 1.2e-2);
    check("SH rest mean error / its standard error", std::abs(sum / count) / (rms / std::sqrt(count)), 4);
  }

  puts("gate, replay and EMA (decay 0.5: 20-step segments, 30 steps)");
  {
    TrainOptions oe = o;
    oe.ema_decay = 0.5;
    CompiledSchedule sch;
    IterationSettings set;
    set.entropy_weight = 0.03; set.collect_densification_stats = true; set.scale_reg = 1e-7f; set.sh_degree = 1;
    sch.settings.assign(oe.iterations + 1, set);
    // As in every schedule, the statistics end before the EMA starts: WebGPU on Macs has no binding left for both.
    for (size_t i = 2; i < sch.settings.size(); ++i) sch.settings[i].collect_densification_stats = false;
    std::vector<float> finals[2];
    for (int replay = 0; replay < 2; ++replay) {
      rng.seed(99);
      Scene s(ctx, 150, 2, 1);
      Optimizer opt(ctx, oe, float(extent), sch);
      std::vector<RasterFrame> frames(31);
      for (int it = 0; it <= 30; ++it) { s.randomGrads(); frames[it] = std::move(s.f); }
      auto step = [&](int it) { ctx.run([&](Cmd& m) { opt.step(m, it + 1, s.model, frames[it], s.in, s.gate); }); };
      auto gated = [&](int it) {
        const auto before = s.state();
        uint32_t on[4] = {1, uint32_t(it), 0, 0}, off[4] = {};
        ctx.upload(s.gate, on, 16);
        step(it); if (it) step(it + 1);
        check("gated steps changed state", before != s.state(), 0);
        ctx.upload(s.gate, off, 16);
      };
      if (replay) gated(0);  // with statistics
      step(0);
      ctx.run([&](Cmd& m) { opt.startEma(m, 1, s.model); });
      auto params = [&] {
        auto a = ctx.read<float>(s.model.g.opacity, s.n), b = ctx.read<float>(s.model.g.scaling, s.n * 3);
        a.insert(a.end(), b.begin(), b.end());
        return a;
      };
      auto p0 = params();
      std::vector<double> ema(p0.begin(), p0.end());
      for (int it = 1; it <= 30; ++it) {
        if (replay && (it == 5 || it == 21)) gated(it);  // 21 starts a segment
        step(it);
        auto q = params();
        for (size_t k = 0; k < q.size(); ++k) ema[k] = 0.5 * ema[k] + 0.5 * q[k];
      }
      ctx.run([&](Cmd& m) { opt.finishEma(m, s.model); });
      auto q = params();
      double e = 0;
      for (size_t k = 0; k < q.size(); ++k) e = std::max(e, std::abs(ema[k] - q[k]));
      check("EMA of opacity and scaling, max abs error", e, 1e-5);
      finals[replay] = s.state();
    }
    check("replayed run differs bitwise", finals[0] != finals[1], 0);
  }
  puts(ok ? "optimizer: ok" : "optimizer: FAIL");
  return !ok;
}
