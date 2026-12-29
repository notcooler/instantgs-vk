// Every density event against an independent, sequential CPU implementation of the upstream rules.
#include <bit>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include "train/densify.h"
using namespace igs;

namespace {

struct Gauss {
  std::array<float, 3> xyz, scaling, dc;
  float opacity;
  std::array<float, 4> rotation;
  std::array<float, 45> rest;
  std::array<float, 6> m_xyz, m_scaling;
  std::array<float, 2> m_opacity;
  std::array<float, 8> m_rotation;
  std::array<float, 64> m_sh;
  float accum, accum_abs;
  uint32_t views, seen, start;
  std::array<uint16_t, 6> freq;
  int slot;
  void zeroMoments() { m_xyz = {}; m_scaling = {}; m_opacity = {}; m_rotation = {}; m_sh = {}; }
};
struct Probe { std::array<uint16_t, 54> count{}; std::array<float, 27> loss{}; };  // count: seen, high pairs

struct Cpu {
  std::vector<Gauss> g;
  std::vector<Probe> probes;  // one per capacity slot
  uint32_t capacity, probe_slots;
  int zeroed_step = 0;
  bool use_probes = true, has_structure_stats = true;
};

double sig(double x) { return 1 / (1 + std::exp(-x)); }
double logitd(double y) { return std::log(y / (1 - y)); }
uint32_t cap128(uint32_t n) { return (n + 127) / 128 * 128; }

std::array<std::array<double, 3>, 3> rotationOf(const std::array<float, 4>& q) {
  double n = std::sqrt(double(q[0]) * q[0] + double(q[1]) * q[1] + double(q[2]) * q[2] + double(q[3]) * q[3]);
  double w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
  return {{{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)},
           {2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)},
           {2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}}};
}

void mortonSort(std::vector<Gauss>& g) {
  float lo[3], hi[3];
  for (int c = 0; c < 3; ++c) {
    lo[c] = hi[c] = g[0].xyz[c];
    for (auto& a : g) { lo[c] = std::min(lo[c], a.xyz[c]); hi[c] = std::max(hi[c], a.xyz[c]); }
  }
  std::vector<std::pair<uint64_t, uint32_t>> keys;
  for (uint32_t i = 0; i < g.size(); ++i) {
    uint64_t code = 0;
    for (int c = 0; c < 3; ++c) {
      float q = (g[i].xyz[c] - lo[c]) * (2097151.0f * (1.0f / std::max(hi[c] - lo[c], 1e-12f)));
      uint64_t v = uint64_t(std::clamp(q, 0.0f, 2097151.0f));
      for (int b = 0; b < 21; ++b) code |= (v >> b & 1) << (3 * b + c);
    }
    keys.push_back({code, i});
  }
  std::stable_sort(keys.begin(), keys.end(), [](auto& a, auto& b) { return a.first < b.first; });
  std::vector<Gauss> out;
  for (auto& k : keys) out.push_back(g[k.second]);
  g = std::move(out);
}

struct Tally { uint32_t clones = 0, children = 0, pruned = 0, optimizer_pruned = 0; };

bool lowOpacityOrLarge(const Gauss& a, double min_opacity, double max_scale) {
  const double s = std::exp(std::max({a.scaling[0], a.scaling[1], a.scaling[2]}));
  return sig(a.opacity) < min_opacity || (max_scale > 0 && s > max_scale);
}

void decay(Cpu& m, const TrainOptions& o, int it, bool clear) {
  for (auto& a : m.g) {
    if (clear) a.zeroMoments();
    a.opacity = float(logitd(sig(a.opacity) * o.opacity_reset_decay));
  }
  if (clear) m.zeroed_step = it;
}

void growTo(Cpu& m, uint32_t need) {
  m.capacity = cap128(std::max(m.capacity + m.capacity / 2, need));
  m.probes.resize(m.capacity);
}

void compactProbes(Cpu& m) {
  std::vector<Probe> next(m.capacity);
  for (uint32_t i = 0; i < m.g.size(); ++i) { next[i] = m.probes[m.g[i].slot]; m.g[i].slot = int(i); }
  m.probes = next;
  m.probe_slots = uint32_t(m.g.size());
}

void structureEvent(Cpu& m, const TrainOptions& o, const CompiledSchedule& s, int it, Tally& t) {
  const DensityStep& step = s.steps[it];
  const size_t n = m.g.size();
  std::vector<int> clone(n), split(n), prune(n), protect(n);
  for (size_t i = 0; i < n; ++i) {
    const Gauss& a = m.g[i];
    double grad = a.views ? a.accum / double(a.views) : 0, grad_abs = a.views ? a.accum_abs / double(a.views) : 0;
    double fv = a.freq[0], high = fv ? a.freq[1] / fv : 0, low = fv ? a.freq[2] / fv : 0;
    bool hr = high > o.split_ratio_threshold && std::abs(grad) >= o.split_ratio_grad_threshold;
    bool big = std::exp(std::max({a.scaling[0], a.scaling[1], a.scaling[2]})) > o.percent_dense * s.extent;
    bool important = fv > o.importance_score_threshold;
    clone[i] = important && !big && (hr || std::abs(grad) >= o.structure_grad_threshold);
    split[i] = important && big && (hr || std::abs(grad_abs) >= o.structure_grad_abs_threshold);
    prune[i] = (fv > 0 && low > o.prune_ratio_threshold) || !a.seen;
    protect[i] = hr || clone[i] || split[i];
  }
  if (step.kind == DensityKind::StructureWithOptimizerPrune) {
    std::vector<std::pair<double, size_t>> score;
    for (size_t i = 0; i < n; ++i) {
      const Gauss& a = m.g[i];
      double age = std::max(it - std::max(int(a.start), m.zeroed_step), 1);
      double moment = double(a.m_opacity[1]) * a.m_opacity[1] / (1 - std::pow(double(float(o.adam_beta2)), age));
      double op = sig(a.opacity);
      if (!prune[i] && !protect[i] && op >= o.prune_min_opacity && moment > 0)
        score.push_back({moment / std::max((1 - op) * (1 - op), 1e-6), i});
    }
    std::stable_sort(score.begin(), score.end(), [](auto& a, auto& b) { return a.first < b.first; });
    int take = std::min({int(n * step.optimizer_prune_fraction), int(n) - 1, int(score.size()) - 1});
    for (int j = 0; j < take; ++j) { prune[score[j].second] = 1; ++t.optimizer_pruned; }
  }
  std::vector<Gauss> clones, children;
  std::vector<int> replaced(n);
  for (size_t i = 0; i < n; ++i) {
    const Gauss& a = m.g[i];
    if (clone[i]) clones.push_back(a);
    if (!split[i]) continue;
    int k[3];
    for (int c = 0; c < 3; ++c) k[c] = std::max<int>(a.freq[3 + c], 1);
    bool keep[27];
    if (m.use_probes) {
      const Probe& p = m.probes[a.slot];
      double sum = 0, cells = 0;
      for (int c = 0; c < 27; ++c) if (p.count[2 * c]) { sum += p.loss[c] / double(p.count[2 * c]); ++cells; }
      double mean = sum / std::max(cells, 1.0);
      for (int c = 0; c < 27; ++c) {
        double seen = p.count[2 * c];
        keep[c] = seen > 0 && p.count[2 * c + 1] / seen > o.probe_split_ratio_threshold &&
                  (mean > 1e-12 ? p.loss[c] / seen / mean : 1.0) >= o.probe_loss_ratio_threshold;
      }
    } else {
      std::fill(keep, keep + 27, true);
    }
    // Which probe third a grid index belongs to: the middle one only exists for odd counts.
    const auto third = [](int at, int count) { return at < count / 2 ? 0 : (count & 1) && at == count / 2 ? 1 : 2; };
    auto R = rotationOf(a.rotation);
    for (int x = 0; x < k[0]; ++x)
      for (int y = 0; y < k[1]; ++y)
        for (int z = 0; z < k[2]; ++z) {
          if (!keep[9 * third(x, k[0]) + 3 * third(y, k[1]) + third(z, k[2])]) continue;
          Gauss b = a;
          const int at[3] = {x, y, z};
          double local[3];
          for (int c = 0; c < 3; ++c) {
            local[c] = std::sqrt(12.0) * (at[c] - (k[c] - 1) * 0.5) * std::exp(double(a.scaling[c])) / k[c];
            b.scaling[c] = float(a.scaling[c] - o.structure_child_scale_power * std::log(double(k[c])));
          }
          for (int c = 0; c < 3; ++c)
            b.xyz[c] = float(a.xyz[c] + R[c][0] * local[0] + R[c][1] * local[1] + R[c][2] * local[2]);
          if (o.structure_child_opacity_scale != 1.0)
            b.opacity = float(logitd(sig(a.opacity) * o.structure_child_opacity_scale));
          children.push_back(b);
          replaced[i] = 1;
        }
  }
  t.clones = uint32_t(clones.size());
  t.children = uint32_t(children.size());
  const uint32_t added = t.clones + t.children;
  while (n + added > m.capacity || (m.use_probes && m.probe_slots + added > m.capacity)) {
    if (n + added > m.capacity) growTo(m, uint32_t(n) + added); else compactProbes(m);
  }
  std::vector<Gauss> next;
  const double max_scale = o.prune_max_scale * s.extent;
  for (size_t i = 0; i < n; ++i)
    if (!prune[i] && !replaced[i] && !lowOpacityOrLarge(m.g[i], o.prune_min_opacity, max_scale)) next.push_back(m.g[i]);
  for (auto* list : {&clones, &children})
    for (auto& a : *list) if (!lowOpacityOrLarge(a, o.prune_min_opacity, max_scale)) next.push_back(a);
  t.pruned = uint32_t(n + added - next.size());
  mortonSort(next);
  m.g = next;
  m.zeroed_step = it;
  for (size_t i = 0; i < m.g.size(); ++i) {
    Gauss& a = m.g[i];
    a.zeroMoments();
    a.opacity = float(logitd(std::min(sig(a.opacity), 0.8)));
    a.accum = a.accum_abs = 0; a.views = a.seen = a.start = 0;
    a.freq = {};
    a.slot = int(i);
  }
  if (step.decay == OpacityDecay::AfterStructureCap) decay(m, o, it, false);
  std::fill(m.probes.begin(), m.probes.end(), Probe{});
  m.has_structure_stats = it < s.structure_stats_until;
  m.probe_slots = m.use_probes && m.has_structure_stats ? uint32_t(m.g.size()) : 0;
}

void longAxisEvent(Cpu& m, const TrainOptions& o, const CompiledSchedule& s, int it, Tally& t) {
  const DensityStep& step = s.steps[it];
  const size_t n = m.g.size();
  std::vector<size_t> parents;
  for (size_t i = 0; i < n; ++i) {
    const Gauss& a = m.g[i];
    double grad = a.views ? a.accum / double(a.views) : 0, grad_abs = a.views ? a.accum_abs / double(a.views) : 0;
    double r = std::clamp((grad + 1e-8) / (grad_abs + 1e-8), 0.0, 1.0);
    bool sel = std::abs(grad_abs) * (0.8 + 25 * std::pow(1 - r, 15)) >=
               o.densify_grad_abs_threshold * o.densify_grad_consistency_threshold_mult;
    if (step.kind == DensityKind::LongAxisWithOpacityGate)
      sel = sel && sig(a.opacity) * o.densify_child_opacity_scale >= o.prune_min_opacity;
    if (sel) parents.push_back(i);
  }
  const uint32_t K = uint32_t(parents.size());
  t.children = K;
  const bool probes = m.use_probes && it < s.structure_stats_until;
  if (n + K > m.capacity) growTo(m, uint32_t(n) + K);
  if (probes && m.probe_slots + K > m.capacity) compactProbes(m);
  const double shrink = o.densify_child_shrink;
  for (uint32_t j = 0; j < K; ++j) {
    Gauss& a = m.g[parents[j]];
    int axis = int(std::max_element(a.scaling.begin(), a.scaling.end()) - a.scaling.begin());
    auto R = rotationOf(a.rotation);
    double offset = std::exp(double(a.scaling[axis])) * o.densify_child_offset;
    for (int c = 0; c < 3; ++c)
      a.scaling[c] = float(a.scaling[c] + (c == axis ? std::log(1 - shrink) : 0.5 * std::log(1 - shrink * shrink)));
    a.opacity = float(logitd(sig(a.opacity) * o.densify_child_opacity_scale));
    a.zeroMoments();
    a.accum = a.accum_abs = 0; a.views = a.seen = 0; a.start = uint32_t(it);
    a.freq = {};
    if (probes) m.probes[a.slot] = Probe{};
    Gauss b = a;
    for (int c = 0; c < 3; ++c) {
      b.xyz[c] = float(a.xyz[c] - R[c][axis] * offset);
      a.xyz[c] = float(a.xyz[c] + R[c][axis] * offset);
    }
    b.slot = int(m.probe_slots + j);
    m.g.push_back(b);
  }
  if (probes) m.probe_slots += K;
  std::vector<Gauss> next;
  for (auto& a : m.g) {
    a.accum = a.accum_abs = 0; a.views = 0;
    if (!lowOpacityOrLarge(a, o.densify_prune_min_opacity, o.prune_max_scale * s.extent)) next.push_back(a);
  }
  t.pruned = uint32_t(m.g.size() - next.size());
  mortonSort(next);
  m.g = next;
  if (step.decay == OpacityDecay::DuringLongAxisRebind) decay(m, o, it, true);
}

void runCpu(Cpu& m, const TrainOptions& o, const CompiledSchedule& s, int it, Tally& t) {
  const DensityStep& step = s.steps[it];
  if (step.kind == DensityKind::Structure || step.kind == DensityKind::StructureWithOptimizerPrune)
    structureEvent(m, o, s, it, t);
  else if (step.kind != DensityKind::None) longAxisEvent(m, o, s, it, t);
  else if (step.decay == OpacityDecay::Standalone) decay(m, o, it, true);
  if (step.opacity_prune) {
    std::vector<Gauss> next;
    for (auto& a : m.g)
      if (!lowOpacityOrLarge(a, o.prune_min_opacity, o.prune_max_scale * s.extent)) next.push_back(a);
    t.pruned += uint32_t(m.g.size() - next.size());
    if (next.size() == m.g.size() && step.reuse_morton_order_if_unchanged) return;
    mortonSort(next);
    m.g = next;
  }
}

template <class T, class F> std::vector<T> column(const Cpu& m, int width, F&& get) {
  std::vector<T> v(m.g.size() * width);
  for (size_t i = 0; i < m.g.size(); ++i) for (int k = 0; k < width; ++k) v[i * width + k] = get(m.g[i], k);
  return v;
}

struct Column { const char* name; Buffer* buffer; int width; std::vector<float> values; };
std::vector<Column> floatColumns(const Cpu& c, Model& m) {
#define COL(b, w, e) {#b, &m.b, w, column<float>(c, w, [](const Gauss& a, int k) -> float { (void)k; return e; })}
  return {COL(g.xyz, 3, a.xyz[k]), COL(g.scaling, 3, a.scaling[k]), COL(g.dc, 3, a.dc[k]), COL(g.opacity, 1, a.opacity),
          COL(g.rotation, 4, a.rotation[k]), COL(g.sh_rest, 45, a.rest[k]),
          COL(adam.geometry, 22, k < 6 ? a.m_xyz[k] : k < 12 ? a.m_scaling[k - 6] : k < 20 ? a.m_rotation[k - 12]
                                                                                 : a.m_opacity[k - 20]),
          COL(adam.sh, 64, a.m_sh[k])};
#undef COL
}
std::vector<uint32_t> statWords(const Cpu& c) {
  return column<uint32_t>(c, 3, [](const Gauss& a, int k) {
    return k == 0 ? std::bit_cast<uint32_t>(a.accum) : k == 1 ? std::bit_cast<uint32_t>(a.accum_abs)
                  : a.views | a.seen << 16 | a.start << 17; });
}
std::vector<uint32_t> freqWords(const Cpu& c) {
  return column<uint32_t>(c, 3, [](const Gauss& a, int k) { return uint32_t(a.freq[2 * k] | a.freq[2 * k + 1] << 16); });
}

void uploadAll(Context& ctx, const Cpu& c, Model& m) {
  m = Model{};
  m.probes = c.use_probes;
  allocateModel(ctx, m, c.capacity, true);
  m.count = uint32_t(c.g.size());
  m.probe_slots = c.probe_slots;
  m.moments_zeroed_step = c.zeroed_step;
  for (auto& f : floatColumns(c, m)) ctx.upload(*f.buffer, f.values.data(), f.values.size() * 4);
  auto stats = statWords(c), freq = freqWords(c);
  ctx.upload(m.stats.densification, stats.data(), stats.size() * 4);
  ctx.upload(m.stats.freq, freq.data(), freq.size() * 4);
  auto slots = column<int>(c, 1, [](const Gauss& a, int) { return a.slot; });
  ctx.upload(m.stats.probe_slot, slots.data(), slots.size() * 4);
  if (!c.use_probes) return;
  std::vector<uint16_t> count;
  std::vector<float> loss;
  for (auto& p : c.probes) {
    count.insert(count.end(), p.count.begin(), p.count.end());
    loss.insert(loss.end(), p.loss.begin(), p.loss.end());
  }
  ctx.upload(m.stats.probe_count, count.data(), count.size() * 2);
  ctx.upload(m.stats.probe_lossgrad, loss.data(), loss.size() * 4);
}

bool compare(Context& ctx, const Cpu& c, Model& m, bool stats, bool structure) {
  if (m.count != c.g.size() || m.capacity != c.capacity || m.probe_slots != c.probe_slots ||
      m.moments_zeroed_step != c.zeroed_step) {
    printf("  count %u/%zu capacity %u/%u slots %u/%u zeroed %d/%d (gpu/cpu)\n", m.count, c.g.size(), m.capacity,
           c.capacity, m.probe_slots, c.probe_slots, m.moments_zeroed_step, c.zeroed_step);
    return false;
  }
  bool ok = true;
  double worst = 0;
  for (auto& f : floatColumns(c, m)) {
    auto v = ctx.read<float>(*f.buffer, f.values.size());
    size_t bad = 0;
    for (size_t i = 0; i < v.size(); ++i) {
      const double e = std::abs(double(v[i]) - f.values[i]) / (1 + std::abs(double(f.values[i])));
      worst = std::max(worst, e);
      if (!(e < 2e-5)) ++bad;
    }
    if (bad) { printf("  %s: %zu of %zu differ\n", f.name, bad, v.size()); ok = false; }
  }
  const auto exact = [&](const char* name, const Buffer& b, const std::vector<uint32_t>& want) {
    if (ctx.read<uint32_t>(b, want.size()) != want) { printf("  %s differs\n", name); ok = false; }
  };
  if (stats) exact("densification", m.stats.densification, statWords(c));
  if (structure) {
    exact("freq", m.stats.freq, freqWords(c));
    if (c.use_probes) {
      exact("probe_slot", m.stats.probe_slot, column<uint32_t>(c, 1, [](const Gauss& a, int) { return uint32_t(a.slot); }));
      std::vector<uint32_t> count, loss;
      for (auto& p : c.probes)
        for (int k = 0; k < 27; ++k) {
          count.push_back(p.count[2 * k] | uint32_t(p.count[2 * k + 1]) << 16);
          loss.push_back(std::bit_cast<uint32_t>(p.loss[k]));
        }
      exact("probe_count", m.stats.probe_count, count);
      exact("probe_lossgrad", m.stats.probe_lossgrad, loss);
    }
  } else if (m.stats.freq || m.stats.probe_slot) {
    printf("  structure statistics were not released\n");
    ok = false;
  }
  printf("  worst relative error %.1e\n", worst);
  return ok;
}

struct Case {
  const char* name;
  int n;
  uint32_t capacity, extra_slots;
  int degree;
  bool probes;
  DensityStep step;
  bool retain = true;
  double max_scale = 0, child_opacity = 1;
  bool opaque = false, stale = false;  // stale: moments restarted earlier for some Gaussians
};

Cpu randomModel(const Case& t, std::mt19937& rng) {
  std::normal_distribution<float> normal;
  std::uniform_real_distribution<float> uni(0, 1);
  Cpu m;
  m.capacity = t.capacity;
  m.use_probes = t.probes;
  m.zeroed_step = 90;
  m.probes.resize(t.capacity);
  m.probe_slots = t.probes ? t.n + t.extra_slots : 0;
  std::vector<int> slots(t.n + t.extra_slots);
  for (size_t i = 0; i < slots.size(); ++i) slots[i] = int(i);
  std::shuffle(slots.begin(), slots.end(), rng);
  const int coefficients = (t.degree + 1) * (t.degree + 1) - 1;
  m.g.resize(t.n);
  for (int i = 0; i < t.n; ++i) {
    Gauss& a = m.g[i];
    a = Gauss{};
    for (auto& v : a.xyz) v = normal(rng) * 3;
    for (auto& v : a.scaling) v = -4.0f + normal(rng);
    for (auto& v : a.dc) v = normal(rng);
    for (auto& v : a.rotation) v = normal(rng);
    a.opacity = t.opaque ? 1 + uni(rng) : normal(rng) * 2.5f - 0.5f;
    for (int k = 0; k < coefficients * 3; ++k) a.rest[k] = normal(rng);
    for (int k = 0; k < (coefficients + 1) * 4; ++k) a.m_sh[k] = normal(rng);
    for (auto& v : a.m_xyz) v = normal(rng);
    for (auto& v : a.m_scaling) v = normal(rng);
    for (auto& v : a.m_rotation) v = normal(rng);
    a.m_opacity = {normal(rng), uni(rng) < 0.05f ? 0.0f : std::floor(uni(rng) * 40) / 40};
    a.views = rng() % 8;
    a.seen = uni(rng) < 0.95f;
    a.start = t.stale && rng() % 2 ? 150 : 0;
    a.accum_abs = a.views * uni(rng) * 0.002f;
    a.accum = a.accum_abs * uni(rng);
    const int views = int(rng() % 6);
    a.freq = {uint16_t(views), uint16_t(views ? rng() % (views + 1) : 0), uint16_t(views ? rng() % (views + 1) : 0),
              uint16_t(rng() % 5), uint16_t(rng() % 4), uint16_t(rng() % 6)};
    a.slot = t.probes ? slots[i] : 0;
    if (t.probes) {
      Probe& p = m.probes[a.slot];
      for (int c = 0; c < 27; ++c) {
        const int seen = int(rng() % 5);
        p.count[2 * c] = uint16_t(seen);
        p.count[2 * c + 1] = uint16_t(seen ? rng() % (seen + 1) : 0);
        p.loss[c] = seen * uni(rng) * 0.01f;
      }
    }
  }
  return m;
}

DensityStep makeStep(DensityKind kind, OpacityDecay decay = OpacityDecay::None, bool prune = false, double fraction = 0) {
  DensityStep s;
  s.kind = kind;
  s.decay = decay;
  s.opacity_prune = prune;
  s.scheduled = true;
  s.reuse_morton_order_if_unchanged = kind != DensityKind::None;
  s.optimizer_prune_fraction = fraction;
  return s;
}

}  // namespace

int main() {
  Context ctx;
  std::mt19937 rng(7);
  using K = DensityKind;
  using D = OpacityDecay;
  const Case cases[] = {
      {"structure, probes, optimizer prune", 3000, 40000, 100, 3, true, makeStep(K::StructureWithOptimizerPrune, D::None, false, 0.25), true, 0, 1, false, true},
      {"structure, probes, growth", 3000, 3072, 0, 2, true, makeStep(K::Structure)},
      {"structure, probes, slots exhausted", 3000, 20000, 16900, 1, true, makeStep(K::Structure, D::AfterStructureCap)},
      {"structure, full grid, release, max scale, prune", 2000, 60000, 0, 3, false, makeStep(K::StructureWithOptimizerPrune, D::AfterStructureCap, true, 0.25), false, 0.05, 0.7},
      {"long axis, history", 3000, 8192, 200, 3, true, makeStep(K::LongAxis)},
      {"long axis, growth", 3000, 3072, 10, 2, true, makeStep(K::LongAxis), true, 0.1},
      {"long axis, probe slots exhausted", 3000, 6016, 3000, 1, true, makeStep(K::LongAxis)},
      {"long axis, gate, decay, prune", 3000, 8192, 200, 3, true, makeStep(K::LongAxisWithOpacityGate, D::DuringLongAxisRebind, true)},
      {"long axis, no structure statistics", 3000, 8192, 0, 0, false, makeStep(K::LongAxis)},
      {"standalone decay", 1000, 1024, 0, 3, true, makeStep(K::None, D::Standalone)},
      {"opacity prune", 3000, 3072, 0, 3, true, makeStep(K::None, D::None, true)},
      {"opacity prune, nothing to remove", 3000, 3072, 0, 3, true, makeStep(K::None, D::None, true), true, 0, 1, true},
      {"structure, tiny", 40, 128, 0, 3, true, makeStep(K::StructureWithOptimizerPrune, D::None, false, 0.25)},
  };
  bool all = true;
  for (const Case& t : cases) {
    TrainOptions o;
    o.prune_max_scale = t.max_scale;
    o.structure_child_opacity_scale = t.child_opacity;
    CompiledSchedule s;
    s.extent = 20;  // dense extent 0.02
    s.steps.resize(401);
    s.settings.resize(401);
    for (auto& v : s.settings) v.sh_degree = t.degree;
    s.steps[200] = t.step;
    // A second event of another kind checks that buffers and counters stay consistent after the first.
    s.steps[240] = t.step.kind == K::LongAxis ? makeStep(K::Structure) : makeStep(K::LongAxis);
    s.structure_stats_until = s.densification_stats_until = t.retain ? 400 : 200;
    Cpu cpu = randomModel(t, rng);
    Model gpu;
    uploadAll(ctx, cpu, gpu);
    Densifier densifier(ctx, o, s);
    Tally tally;
    runCpu(cpu, o, s, 200, tally);
    densifier.run(200, gpu);
    printf("%s: %d -> %zu (clones %u, children %u, optimizer pruned %u, pruned %u), capacity %u\n", t.name, t.n,
           cpu.g.size(), tally.clones, tally.children, tally.optimizer_pruned, tally.pruned, cpu.capacity);
    bool ok = compare(ctx, cpu, gpu, t.retain, t.retain);
    if (ok && t.retain) {
      Case refill = t;
      refill.n = int(cpu.g.size());
      refill.capacity = uint32_t(refill.n) + refill.extra_slots;
      Cpu fresh = randomModel(refill, rng);  // new statistics for the surviving Gaussians, kept in place
      for (size_t i = 0; i < cpu.g.size(); ++i) {
        cpu.g[i].accum = fresh.g[i].accum; cpu.g[i].accum_abs = fresh.g[i].accum_abs; cpu.g[i].views = fresh.g[i].views;
        cpu.g[i].seen = fresh.g[i].seen; cpu.g[i].freq = fresh.g[i].freq;
      }
      auto stats = statWords(cpu), freq = freqWords(cpu);
      ctx.upload(gpu.stats.densification, stats.data(), stats.size() * 4);
      ctx.upload(gpu.stats.freq, freq.data(), freq.size() * 4);
      Tally second;
      runCpu(cpu, o, s, 240, second);
      densifier.run(240, gpu);
      printf("  then %s: -> %zu (clones %u, children %u, pruned %u)\n",
             s.steps[240].kind == K::Structure ? "structure" : "long axis", cpu.g.size(), second.clones,
             second.children, second.pruned);
      ok = compare(ctx, cpu, gpu, true, true);
    }
    printf("  %s\n", ok ? "ok" : "FAIL");
    all &= ok;
  }

  {  // initial Morton order
    Case t{"initial order", 5000, 5120, 0, 0, true, makeStep(K::None)};
    Cpu cpu = randomModel(t, rng);
    for (auto& a : cpu.g) { a.zeroMoments(); a.accum = a.accum_abs = 0; a.views = a.seen = a.start = 0; a.freq = {}; }
    Model gpu;
    uploadAll(ctx, cpu, gpu);
    TrainOptions o;
    CompiledSchedule s;
    Densifier(ctx, o, s).orderInitial(gpu);
    mortonSort(cpu.g);
    const bool ok = compare(ctx, cpu, gpu, true, true);
    printf("initial order: %s\n", ok ? "ok" : "FAIL");
    all &= ok;
  }
  printf("densify: %s\n", all ? "ok" : "FAIL");
  return !all;
}
