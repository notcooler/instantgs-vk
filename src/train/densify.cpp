#include "train/densify.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include "core/primitives.h"
#include "train/packed.h"

namespace igs {

namespace {

constexpr uint32_t kLocal = 256;
constexpr uint32_t kProbeCells = 27;
constexpr uint32_t kNone = ~0u;

struct Field { Buffer* buffer; uint32_t words; };

std::vector<Field> parameterFields(Model& m) {
  return {{&m.g.xyz, 3}, {&m.g.dc, 3}, {&m.g.sh_rest, uint32_t(m.packed ? kPackedRestWords : kShRest)}, {&m.g.opacity, 1}, {&m.g.scaling, 3},
          {&m.g.rotation, 4}};
}
// Those of the parameters that are allocated together, each followed by its spare.
std::vector<Field> sharedFields(Model& m) {
  return {{&m.g.xyz, 3}, {&m.g.dc, 3}, {&m.g.scaling, 3}, {&m.g.spare_vec3, 3}, {&m.g.opacity, 1},
          {&m.g.spare_float, 1}};
}
bool isSpare(const Model& m, const Buffer* b) { return b == &m.g.spare_vec3 || b == &m.g.spare_float; }
bool isShared(Model& m, const Buffer* b) {
  for (auto& f : sharedFields(m)) if (f.buffer == b) return true;
  return false;
}
std::vector<Field> momentFields(Model& m) {
  const uint32_t pair = m.packed ? 1 : 2, sh = m.packed ? 1 : 4;
  return {{&m.adam.geometry, kGeometryMoments * pair}, {&m.adam.sh, kShStateRows * sh}};
}
std::vector<Field> statisticFields(Model& m) {
  return {{&m.stats.densification, 3}, {&m.stats.freq, 3}, {&m.stats.probe_slot, 1}};
}
std::vector<Field> probeFields(Model& m) {
  return {{&m.stats.probe_count, kProbeCells}, {&m.stats.probe_lossgrad, kProbeCells}};
}

}  // namespace

void allocateModel(Context& ctx, Model& m, uint32_t capacity, bool training) {
  m.capacity = capacity;
  std::vector<Field> fields = parameterFields(m);
  if (training) {
    for (auto& f : momentFields(m)) fields.push_back(f);
    for (auto& f : statisticFields(m)) fields.push_back(f);
    if (m.probes) for (auto& f : probeFields(m)) fields.push_back(f);
  } else {
    m.adam = {};
    m.stats = {};
  }
  std::vector<Context::Part> shared;
  for (auto& f : sharedFields(m)) {
    if (training || !isSpare(m, f.buffer)) shared.push_back({f.buffer, DeviceSize(capacity) * f.words * 4});
    else *f.buffer = Buffer{};
  }
  ctx.allocateTogether(shared);
  for (auto& f : fields)
    if (!isShared(m, f.buffer)) *f.buffer = ctx.buffer(DeviceSize(capacity) * f.words * 4);
  ctx.run([&](Cmd& c) { for (auto& f : fields) c.fill(*f.buffer, 0); });
}

uint64_t trainingRowBytes(bool packed, bool probes) {
  Model m;
  m.packed = packed;
  uint64_t words = 0;
  std::set<uint32_t> widths;  // gather keeps one spare buffer per row width, apart from the shared ones
  for (auto& f : sharedFields(m)) words += f.words;
  for (const auto& fields : {parameterFields(m), momentFields(m), statisticFields(m)})
    for (auto& f : fields) if (!isShared(m, f.buffer)) { words += f.words; widths.insert(f.words); }
  for (uint32_t w : widths) words += w;
  if (probes) for (auto& f : probeFields(m)) words += f.words;
  return words * 4;
}

struct Densifier::Impl {
  Context& ctx;
  const TrainOptions opt;
  const CompiledSchedule& schedule;
  Primitives prim;
  Buffer counts, readback;                      // 16 uints each
  std::map<std::string, Buffer> scratch;        // grow-only, by name
  std::map<uint32_t, Buffer> spare;             // gather destinations by row width; unused SH rows are zero

  Impl(Context& c, const TrainOptions& o, const CompiledSchedule& s) : ctx(c), opt(o), schedule(s), prim(c) {
    counts = ctx.buffer(64);
    readback = ctx.buffer(64, Mem::Readback);
  }

  enum { kClones, kChildren, kTooLarge, kSurvivors, kIneligible, kBounds /* 6 words */ };
  Addr count(int i) const { return counts.addr + 4 * i; }

  // At least `words` uints; contents are lost when it grows.
  const Buffer& tmp(const char* name, uint64_t words) {
    Buffer& b = scratch[name];
    if (b.size < words * 4) { b = Buffer{}; b = ctx.buffer(words * 4); }
    return b;
  }

  // Submits, waits and returns the counters.
  template <class F> const uint32_t* runAndRead(F&& record) {
    ctx.run([&](Cmd& c) {
      record(c);
      c.barrier();
      c.copy(counts, readback, 64);
    });
    return readback.as<uint32_t>();
  }

  void grow(Model& m, uint64_t need) {
    const uint32_t old = m.capacity;
    const uint64_t wanted = (std::max<uint64_t>(uint64_t(old) + old / 2, need) + 127) & ~uint64_t(127);
    if (wanted >= 0x7fffffffu) throw std::runtime_error("densification needs too many Gaussians");
    spare.clear();
    const auto move = [&](const Field& f, uint32_t rows) {
      if (!*f.buffer) return;
      const DeviceSize used = DeviceSize(rows) * f.words * 4;
      Buffer next = ctx.buffer(wanted * f.words * 4);
      ctx.run([&](Cmd& c) {
        c.copy(*f.buffer, next, used);
        if (used < next.size) c.fill(next, 0, used);
      });
      *f.buffer = std::move(next);
    };
    Model next;  // for its shared buffers
    std::vector<Context::Part> parts;
    m.g.spare_vec3 = Buffer{};
    m.g.spare_float = Buffer{};
    const std::vector<Field> from = sharedFields(m), to = sharedFields(next);
    for (auto& f : to) parts.push_back({f.buffer, wanted * f.words * 4});
    ctx.allocateTogether(parts);
    ctx.run([&](Cmd& c) {
      for (size_t i = 0; i < to.size(); ++i) {
        const DeviceSize used = *from[i].buffer ? DeviceSize(m.count) * to[i].words * 4 : 0;
        if (used) c.copy(*from[i].buffer, *to[i].buffer, used);
        if (used < to[i].buffer->size) c.fill(*to[i].buffer, 0, used);
      }
    });
    for (size_t i = 0; i < to.size(); ++i) *from[i].buffer = std::move(*to[i].buffer);
    for (auto& f : parameterFields(m)) if (!isShared(m, f.buffer)) move(f, m.count);
    for (auto& f : momentFields(m)) move(f, m.count);
    for (auto& f : statisticFields(m)) move(f, m.count);
    for (auto& f : probeFields(m)) move(f, m.probe_slots);
    m.capacity = uint32_t(wanted);
  }

  enum Mode : uint32_t { kCopy, kZeroReset, kGradientWindow };
  struct GatherField { Buffer* buffer; uint32_t words, live_words; Mode mode = kCopy; bool append_map = false; };
  struct GatherParams { Addr src, dst, order, parent; uint32_t n, copy_words, mode, append_start, reset_meta; };

  Buffer& spareFor(Cmd& c, uint32_t words, uint32_t capacity) {
    Buffer& s = spare[words];
    if (s.size < DeviceSize(capacity) * words * 4) {
      s = Buffer{};
      s = ctx.buffer(DeviceSize(capacity) * words * 4);
      c.fill(s, 0);
      c.barrier();
    }
    return s;
  }

  // Rewrites every field in the given order. A field takes the spare buffer of its width as its new storage and leaves
  // its old one as the spare, so fields of one width follow each other in waves. The shared fields have spares of their
  // own, so that they stay in the GPU buffer they share.
  void gather(Cmd& c, Model& m, std::vector<GatherField> fields, Addr order, uint32_t n, uint32_t reset_meta = 0,
              uint32_t append_start = kNone, Addr parent = 0) {
    std::erase_if(fields, [](const GatherField& f) { return !*f.buffer || f.live_words == 0; });
    while (!fields.empty()) {
      std::vector<GatherField> later;
      std::set<Buffer*> used;
      for (auto& f : fields) {
        Buffer& s = !isShared(m, f.buffer) ? spareFor(c, f.words, m.capacity)
                    : f.words == 3 ? m.g.spare_vec3 : m.g.spare_float;
        if (!used.insert(&s).second) { later.push_back(f); continue; }
        c.dispatch("densify/gather", GatherParams{*f.buffer, s, order, parent, n, f.live_words, f.mode,
            f.append_map ? append_start : kNone, reset_meta}, groups(n, kLocal), 1, 1, {f.words});
        f.buffer->swap(s);
      }
      c.barrier();
      fields = std::move(later);
    }
  }

  std::vector<GatherField> parameterGather(Model& m, uint32_t coefficients) {
    std::vector<GatherField> out;
    for (auto& f : parameterFields(m)) {
      const bool rest = f.buffer == &m.g.sh_rest;
      out.push_back({f.buffer, f.words, rest && !m.packed ? coefficients * 3 : f.words, kCopy, rest});
    }
    return out;
  }
  void addMoments(Model& m, uint32_t coefficients, Mode mode, std::vector<GatherField>& out) {
    for (auto& f : momentFields(m))
      out.push_back({f.buffer, f.words, f.buffer == &m.adam.sh ? (coefficients + 1) * (m.packed ? 1 : 4) : f.words, mode});
  }

  void zeroMoments(Cmd& c, Model& m) {
    for (auto& f : momentFields(m)) c.fill(*f.buffer, 0, 0, DeviceSize(m.count) * f.words * 4);
  }

  struct OpacityParams { Addr opacity; uint32_t n, cap; float value; };
  void opacityUpdate(Cmd& c, Model& m, bool cap, float value) {
    if (!cap && value == 1.0f) return;
    c.dispatch("densify/opacity", OpacityParams{m.g.opacity, m.count, cap, value}, groups(m.count, kLocal));
    c.barrier();
  }
  void decayOpacity(Cmd& c, Model& m, int iteration, bool clear_moments) {
    if (clear_moments) {
      zeroMoments(c, m);
      m.moments_zeroed_step = iteration;
    }
    opacityUpdate(c, m, false, float(opt.opacity_reset_decay));
  }

  // Morton-sorts the `n` Gaussians listed in ids; returns the buffer with their new order.
  Addr mortonOrder(Cmd& c, const Model& m, Addr ids, uint32_t n) {
    struct BoundsParams { Addr xyz, ids, bounds; uint32_t n; };
    struct KeyParams { Addr xyz, ids, bounds, keys; uint32_t n; };
    const Buffer& keys = tmp("morton_keys", 2ull * n);
    const Buffer& keys_alt = tmp("morton_keys_alt", 2ull * n);
    const Buffer& alt = tmp("morton_ids_alt", n);
    c.barrier();
    c.fill(counts, ~0u, 4 * kBounds, 12);
    c.fill(counts, 0u, 4 * (kBounds + 3), 12);
    c.barrier();
    c.dispatch("densify/bounds", BoundsParams{m.g.xyz, ids, count(kBounds), n}, groups(n, kLocal));
    c.barrier();
    c.dispatch("densify/morton_keys", KeyParams{m.g.xyz, ids, count(kBounds), keys, n}, groups(n, kLocal));
    return prim.sort(c, keys, keys_alt, ids, alt, {n}, 0, 63, 2) ? alt.addr : ids;
  }

  struct SurvivorParams { Addr opacity, scaling, prune, has_children, keep; uint32_t n, masked; float min_opacity, max_scale; };
  // Lists the survivors among the first n Gaussians in ascending order and counts them.
  Addr selectSurvivors(Cmd& c, const Model& m, uint32_t n, double min_opacity, uint32_t masked = 0, Addr prune = 0,
                       Addr has_children = 0) {
    const Buffer& keep = tmp("keep", n);
    const Buffer& kept = tmp("kept", n);
    c.barrier();
    c.dispatch("densify/survivors", SurvivorParams{m.g.opacity, m.g.scaling, prune, has_children, keep, n, masked,
        float(min_opacity), float(opt.prune_max_scale * schedule.extent)}, groups(n, kLocal));
    prim.compact(c, keep, kept, {n}, count(kSurvivors));
    return kept;
  }
  static void requireSurvivors(uint32_t n) {
    if (n == 0) throw std::runtime_error("densification pruned every Gaussian");
  }

  void structure(int iteration, Model& m, const DensityStep& step, uint32_t coefficients, bool retain_structure,
                 bool retain_densification) {
    const uint32_t n = m.count;
    const Buffer& clone_flags = tmp("clone_flags", n);
    const Buffer& split_flags = tmp("split_flags", n);
    const Buffer& prune = tmp("prune", n);
    const Buffer& protect = tmp("protect", n);
    const Buffer& clone_ids = tmp("clone_ids", n);
    const Buffer& split_k = tmp("split_k", 3ull * n);
    const Buffer& keep_bits = tmp("keep_bits", n);
    const Buffer& starts = tmp("starts", n);
    const int max_remove = std::min(int(n * step.optimizer_prune_fraction), int(n) - 1);
    const bool optimizer_prune = step.kind == DensityKind::StructureWithOptimizerPrune && max_remove > 0;

    const uint32_t* host = runAndRead([&](Cmd& c) {
      struct Select { Addr dens, freq, scaling, clone_flags, split_flags, prune, protect; uint32_t n;
        float ratio_grad, split_ratio, prune_ratio, grad, grad_abs, dense_extent, importance; };
      c.fill(counts, 0);
      c.barrier();
      c.dispatch("densify/select_structure", Select{m.stats.densification, m.stats.freq, m.g.scaling, clone_flags,
          split_flags, prune, protect, n, float(opt.split_ratio_grad_threshold), float(opt.split_ratio_threshold),
          float(opt.prune_ratio_threshold), float(opt.structure_grad_threshold),
          float(opt.structure_grad_abs_threshold), float(opt.percent_dense * schedule.extent),
          float(opt.importance_score_threshold)}, groups(n, kLocal));
      c.barrier();
      if (optimizer_prune) {
        struct Score { Addr dens, opacity, moments, prune, protect, keys, ids, ineligible; uint32_t n;
          int32_t zeroed_step, step; float log2_beta2, min_opacity, denominator_floor; };
        struct Mark { Addr ids, ineligible, prune; uint32_t n, max_remove; };
        const Buffer& keys = tmp("prune_keys", n);
        const Buffer& keys_alt = tmp("prune_keys_alt", n);
        const Buffer& ids = tmp("prune_ids", n);
        const Buffer& ids_alt = tmp("prune_ids_alt", n);
        c.dispatch("densify/prune_score", Score{m.stats.densification, m.g.opacity, m.adam.geometry, prune, protect,
            keys, ids, count(kIneligible), n, m.moments_zeroed_step, iteration, std::log2(float(opt.adam_beta2)),
            float(opt.prune_min_opacity), 1.0e-6f}, groups(n, kLocal), 1, 1, packedSpec(m.packed));
        const bool swapped = prim.sort(c, keys, keys_alt, ids, ids_alt, {n}, 0, 32);
        c.dispatch("densify/prune_mark", Mark{swapped ? ids_alt : ids, count(kIneligible), prune, n,
            uint32_t(max_remove)}, groups(uint32_t(max_remove), kLocal));
        c.barrier();
      }
      struct Plan { Addr split_flags, freq, probe_slot, probe_count, probe_lossgrad, split_k, keep_bits, repeats,
        too_large; uint32_t n, probes; float split_ratio, loss_ratio, loss_eps; };
      c.dispatch("densify/plan_split", Plan{split_flags, m.stats.freq, m.stats.probe_slot, m.stats.probe_count,
          m.stats.probe_lossgrad, split_k, keep_bits, starts, count(kTooLarge), n, m.probes,
          float(opt.probe_split_ratio_threshold), float(opt.probe_loss_ratio_threshold), 1.0e-12f}, groups(n, kLocal));
      prim.compact(c, clone_flags, clone_ids, {n}, count(kClones));
      prim.scan(c, starts, starts, {n}, count(kChildren));
    });
    const uint32_t clones = host[kClones], children = host[kChildren];
    if (host[kTooLarge]) throw std::runtime_error("structure densification: a split grid has too many cells");
    const uint64_t added = uint64_t(clones) + children;

    // Probe data was consumed above, so compacting it, as upstream does when its slots run out, only resets the use.
    while (n + added > m.capacity || (m.probes && m.probe_slots + added > m.capacity)) {
      if (n + added > m.capacity) grow(m, n + added);
      else m.probe_slots = n;
    }

    const uint32_t total = uint32_t(n + added);
    const Buffer& parent = tmp("parent", added);
    const Buffer& has_children = tmp("has_children", n);
    Addr kept = 0;
    host = runAndRead([&](Cmd& c) {
      struct Append { Addr xyz, scaling, dc, rotation, opacity, clone_ids, starts, split_k, keep_bits, parent,
        has_children; uint32_t n, clones, children, probes; float scale_power, opacity_scale; };
      c.fill(has_children, 0);
      c.barrier();
      c.dispatch("densify/append_structure", Append{m.g.xyz, m.g.scaling, m.g.dc, m.g.rotation, m.g.opacity,
          clone_ids, starts, split_k, keep_bits, parent, has_children, n, clones, children, m.probes,
          float(opt.structure_child_scale_power), float(opt.structure_child_opacity_scale)}, groups(added, kLocal));
      kept = selectSurvivors(c, m, total, opt.prune_min_opacity, n, prune, has_children);
    });
    const uint32_t live = host[kSurvivors];
    requireSurvivors(live);

    ctx.run([&](Cmd& c) {
      const Addr order = mortonOrder(c, m, kept, live);
      gather(c, m, parameterGather(m, coefficients), order, live, 0, n, parent);
      m.count = live;
      zeroMoments(c, m);
      m.moments_zeroed_step = iteration;
      opacityUpdate(c, m, true, 0.8f);
      if (step.decay == OpacityDecay::AfterStructureCap) decayOpacity(c, m, iteration, false);
      if (retain_densification) c.fill(m.stats.densification, 0);
      m.probe_slots = 0;
      if (retain_structure) {
        c.fill(m.stats.freq, 0);
        if (m.probes) {
          for (auto& f : probeFields(m)) c.fill(*f.buffer, 0);
          struct Ramp { Addr dst; uint32_t n; };
          c.dispatch("densify/ramp", Ramp{m.stats.probe_slot, live}, groups(live, kLocal));
          m.probe_slots = live;
        }
      } else {
        for (Buffer* b : {&m.stats.freq, &m.stats.probe_slot, &m.stats.probe_count, &m.stats.probe_lossgrad})
          *b = Buffer{};
      }
    });
  }

  // Moves the probe data of Gaussian i to slot i.
  void compactProbes(Cmd& c, Model& m) {
    for (auto& f : probeFields(m)) {
      Buffer next = ctx.buffer(f.buffer->size);
      c.fill(next, 0);
      c.barrier();
      c.dispatch("densify/gather", GatherParams{*f.buffer, next, m.stats.probe_slot, 0, m.count, f.words, kCopy, kNone,
          0}, groups(m.count, kLocal), 1, 1, {f.words});
      c.barrier();
      *f.buffer = std::move(next);
    }
    struct Ramp { Addr dst; uint32_t n; };
    c.dispatch("densify/ramp", Ramp{m.stats.probe_slot, m.count}, groups(m.count, kLocal));
    c.barrier();
    m.probe_slots = m.count;
  }

  void longAxis(int iteration, Model& m, const DensityStep& step, uint32_t coefficients, bool retain_structure,
                bool retain_densification) {
    const uint32_t n = m.count;
    const bool gate = step.kind == DensityKind::LongAxisWithOpacityGate;
    const bool resets_moments = step.decay == OpacityDecay::DuringLongAxisRebind;
    const bool probes = m.probes && retain_structure && m.stats.probe_slot;
    const Buffer& flags = tmp("parent_flags", n);
    const Buffer& parents = tmp("parents", n);
    const uint32_t* host = runAndRead([&](Cmd& c) {
      struct Select { Addr dens, opacity, flags; uint32_t n, gate; float threshold, child_opacity_scale, min_opacity; };
      c.dispatch("densify/select_long_axis", Select{m.stats.densification, m.g.opacity, flags, n, gate,
          float(opt.densify_grad_abs_threshold * opt.densify_grad_consistency_threshold_mult),
          float(opt.densify_child_opacity_scale), float(opt.prune_min_opacity)}, groups(n, kLocal));
      prim.compact(c, flags, parents, {n}, count(kChildren));
    });
    const uint32_t children = host[kChildren];
    if (uint64_t(n) + children > m.capacity) grow(m, uint64_t(n) + children);

    Addr kept = 0;
    host = runAndRead([&](Cmd& c) {
      if (probes && uint64_t(m.probe_slots) + children > m.capacity) compactProbes(c, m);
      struct Split { Addr xyz, scaling, dc, rotation, opacity, parents, probe_slot, probe_count, probe_lossgrad;
        uint32_t n, count, probes, first_slot; float log_long, log_other, opacity_scale, offset; };
      const float shrink = float(opt.densify_child_shrink);
      c.dispatch("densify/split_long_axis", Split{m.g.xyz, m.g.scaling, m.g.dc, m.g.rotation, m.g.opacity, parents,
          m.stats.probe_slot, m.stats.probe_count, m.stats.probe_lossgrad, n, children, probes, m.probe_slots,
          std::log(std::fmax(1.0f - shrink, 1e-6f)), 0.5f * std::log(std::fmax(std::fma(-shrink, shrink, 1.0f), 1e-6f)),
          float(opt.densify_child_opacity_scale), float(opt.densify_child_offset)}, groups(children, kLocal));
      if (probes) m.probe_slots += children;
      kept = selectSurvivors(c, m, n + children, opt.densify_prune_min_opacity);
    });
    const uint32_t live = host[kSurvivors];
    requireSurvivors(live);

    ctx.run([&](Cmd& c) {
      const Addr order = mortonOrder(c, m, kept, live);
      struct Mark { Addr order, mask; uint32_t n, reset_from; };
      c.dispatch("densify/mark_reset", Mark{order, flags, live, n}, groups(live, kLocal));
      c.barrier();
      auto fields = parameterGather(m, coefficients);
      if (retain_densification) fields.push_back({&m.stats.densification, 3, 3, kGradientWindow});
      if (retain_structure) {
        fields.push_back({&m.stats.freq, 3, 3, kZeroReset});
        fields.push_back({&m.stats.probe_slot, 1, 1});
      }
      if (!resets_moments) addMoments(m, coefficients, kZeroReset, fields);
      gather(c, m, fields, order, live, uint32_t(iteration) << 17, n, parents);
      m.count = live;
      if (resets_moments) decayOpacity(c, m, iteration, true);
    });
  }

  void gatherWithHistory(Cmd& c, Model& m, Addr order, uint32_t n, uint32_t coefficients, bool retain_structure,
                         bool retain_densification, bool moments) {
    auto fields = parameterGather(m, coefficients);
    if (retain_densification) fields.push_back({&m.stats.densification, 3, 3});
    if (retain_structure) {
      fields.push_back({&m.stats.freq, 3, 3});
      fields.push_back({&m.stats.probe_slot, 1, 1});
    }
    if (moments) addMoments(m, coefficients, kCopy, fields);
    gather(c, m, fields, order, n);
    m.count = n;
  }

  void opacityPrune(Model& m, const DensityStep& step, uint32_t coefficients, bool retain_structure,
                    bool retain_densification) {
    Addr kept = 0;
    const uint32_t* host = runAndRead([&](Cmd& c) { kept = selectSurvivors(c, m, m.count, opt.prune_min_opacity); });
    const uint32_t live = host[kSurvivors];
    if (step.reuse_morton_order_if_unchanged && live == m.count) return;
    requireSurvivors(live);
    ctx.run([&](Cmd& c) {
      const Addr order = mortonOrder(c, m, kept, live);
      gatherWithHistory(c, m, order, live, coefficients, retain_structure, retain_densification, true);
    });
  }
};

Densifier::Densifier(Context& ctx, const TrainOptions& opt, const CompiledSchedule& schedule)
    : impl(std::make_unique<Impl>(ctx, opt, schedule)) {}
Densifier::~Densifier() = default;

void Densifier::run(int iteration, Model& m) {
  Impl& d = *impl;
  const DensityStep& step = d.schedule.steps.at(iteration);
  if (!step.scheduled) return;
  const int degree = d.schedule.settings.at(iteration).sh_degree;
  const uint32_t coefficients = uint32_t((degree + 1) * (degree + 1) - 1);
  const bool structure = iteration < d.schedule.structure_stats_until;
  const bool densification = iteration < d.schedule.densification_stats_until;
  switch (step.kind) {
    case DensityKind::Structure:
    case DensityKind::StructureWithOptimizerPrune:
      d.structure(iteration, m, step, coefficients, structure, densification);
      break;
    case DensityKind::LongAxis:
    case DensityKind::LongAxisWithOpacityGate:
      d.longAxis(iteration, m, step, coefficients, structure, densification);
      break;
    case DensityKind::None:
      if (step.decay == OpacityDecay::Standalone)
        d.ctx.run([&](Cmd& c) { d.decayOpacity(c, m, iteration, true); });
      break;
  }
  if (step.opacity_prune) d.opacityPrune(m, step, coefficients, structure, densification);
}

void Densifier::orderInitial(Model& m) {
  if (m.count == 0) return;
  Impl& d = *impl;
  struct Ramp { Addr dst; uint32_t n; };
  const Buffer& ids = d.tmp("kept", m.count);
  d.ctx.run([&](Cmd& c) {
    c.dispatch("densify/ramp", Ramp{ids, m.count}, groups(m.count, kLocal));
    const Addr order = d.mortonOrder(c, m, ids, m.count);
    // SH-rest values, moments and statistics are still zero.
    d.gatherWithHistory(c, m, order, m.count, 0, true, false, false);
  });
}

}  // namespace igs
