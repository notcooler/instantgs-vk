#include "train/trainer.h"
#include <algorithm>
#include <chrono>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include "raster/raster.h"
#include "train/densify.h"
#include "train/init.h"
#include "train/loss.h"
#include "train/optimizer.h"
#include "train/stats.h"

namespace igs {
namespace {

using Clock = std::chrono::steady_clock;
double secondsSince(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Target { Buffer rgba; int width = 0, height = 0; Buffer structure; };

// RGB8 -> RGBA8 through one staging buffer.
Buffer uploadTarget(Context& ctx, const Image& image) {
  const size_t n = size_t(image.width) * image.height;
  Buffer staging = ctx.buffer(n * 4, Mem::Upload), out = ctx.buffer(n * 4);
  auto* d = staging.as<uint8_t>();
  const uint8_t* s = image.rgb.data();
  for (size_t i = 0; i < n; ++i, s += 3, d += 4) { d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = 255; }
  Cmd& cmd = ctx.begin();
  cmd.copy(staging, out, n * 4);
  ctx.submit(cmd);
  return out;
}

struct Pending { uint64_t value; int slot; };

}  // namespace

TrainResult trainModel(Context& ctx, Model& model, const TrainOptions& opt, const PointCloud& points, double extent,
                       std::vector<TrainView> views, PyRandom& rng,
                       const std::function<bool(const TrainStep&)>& after_step) {
  TrainResult result;
  const CompiledSchedule schedule = compileSchedule(opt, extent);
  const int iterations = opt.iterations;

  std::map<std::pair<int, int>, int> shape_ids;
  std::vector<int> shapes;
  for (auto& v : views)
    shapes.push_back(shape_ids.try_emplace({v.image.height, v.image.width}, int(shape_ids.size())).first->second);
  const auto batches = sampleCameraBatches(shapes, schedule, iterations, rng);

  // Only the (resolution, view) pairs that the plan draws are kept.
  const size_t levels = schedule.resolution_schedule.size() + 1;
  std::vector<std::vector<char>> used(levels, std::vector<char>(views.size(), 0)), need_map = used;
  for (int i = 1; i < iterations; ++i) {
    const auto& s = schedule.settings[i];
    for (int row : batches[i]) {
      used[s.resolution_index][row] = 1;
      if (s.collect_frequency_stats) need_map[s.resolution_index][row] = 1;
    }
  }
  std::vector<std::vector<Target>> targets(levels);
  for (auto& t : targets) t.resize(views.size());
  for (size_t row = 0; row < views.size(); ++row) {
    Image image = std::move(views[row].image);
    Buffer full = uploadTarget(ctx, image);
    for (size_t level = 1; level < levels; ++level) {
      if (!used[level][row]) continue;
      Target& t = targets[level][row];
      t.rgba = downscaleImage(ctx, full, image.width, image.height, float(schedule.resolution_schedule[level - 1].first),
                              t.width, t.height);
    }
    if (used[0][row]) targets[0][row] = {std::move(full), image.width, image.height, {}};
  }

  initGaussians(ctx, model, points, opt);
  Densifier densifier(ctx, opt, schedule);
  densifier.orderInitial(model);
  Optimizer optimizer(ctx, opt, float(extent), schedule);
  FreqStats freq(ctx, opt);
  Loss loss(ctx);
  Rasterizer raster(ctx);
  ctx.run([&](Cmd& cmd) { raster.clearGate(cmd); });

  auto structure_start = Clock::now();
  for (size_t level = 0; level < levels; ++level)
    for (size_t row = 0; row < views.size(); ++row)
      if (need_map[level][row]) {
        Target& t = targets[level][row];
        t.structure = freq.structureTensor(t.rgba, t.width, t.height);
      }
  ctx.waitIdle();
  result.structure_tensor_seconds = secondsSince(structure_start);

  std::set<std::tuple<int, int, int>> draws;
  for (int i = 1; i < iterations; ++i) {
    const Target& t = targets[schedule.settings[i].resolution_index][batches[i][0]];
    draws.insert({int(batches[i].size()), t.height, t.width});
  }
  const auto reserve = [&] {
    // Sized for the live Gaussians: they change only at density events, which come back here.
    const uint32_t gaussians = std::min(model.capacity, model.count + model.count / 8);
    for (auto [n, h, w] : draws) { raster.reserve(gaussians, n, w, h, true); loss.reserve(n, w, h); }
    optimizer.reserve(model.capacity);
  };
  reserve();

  // The gate is copied to a host slot after every step and checked as steps finish.
  Buffer readback = ctx.buffer(sizeof(Gate) * Context::kFramesInFlight, Mem::Readback);
  std::deque<Pending> pending;
  // Returns the iteration to replay from, if a finished step overflowed the pair capacity.
  const auto check = [&](bool all) -> std::optional<int> {
    while (!pending.empty()) {
      const Pending p = pending.front();
      if (all) ctx.wait(p.value);
      else if (pending.size() < size_t(Context::kFramesInFlight) && !ctx.done(p.value)) break;
      else ctx.wait(p.value);
      const Gate gate = readback.as<Gate>()[p.slot];
      pending.pop_front();
      if (!gate.overflow) continue;
      ctx.waitIdle();
      uint32_t need = gate.pairs;
      for (auto& q : pending) need = std::max(need, readback.as<Gate>()[q.slot].pairs);
      pending.clear();
      raster.growPairs(need);
      ctx.run([&](Cmd& cmd) { raster.clearGate(cmd); });
      ++result.replays;
      return int(gate.step);
    }
    return {};
  };

  const auto record = [&](int i) {
    const auto& s = schedule.settings[i];
    const auto& rows = batches[i];
    RasterInput in;
    in.model = &model;
    in.sh_degree = s.sh_degree;
    in.compact_box_mult = float(opt.compact_box_mult);
    if (opt.white_background) in.background[0] = in.background[1] = in.background[2] = 1;
    in.training = true;
    in.stats = s.collect_frequency_stats;
    in.extent = float(extent);
    in.step = uint32_t(i);
    std::vector<Addr> images;
    std::vector<const Buffer*> maps;
    int w = 0, h = 0;
    for (int row : rows) {
      const Target& t = targets[s.resolution_index][row];
      w = t.width; h = t.height;
      in.cameras.push_back(gpuCamera(views[row].info, w, h));
      images.push_back(t.rgba.addr);
      if (in.stats) maps.push_back(&t.structure);
    }
    Cmd& cmd = ctx.begin();
    cmd.zone("forward");
    raster.forward(cmd, in);
    cmd.barrier();
    cmd.zone("loss");
    loss.record(cmd, raster.frame(), images, w, h, {float(opt.lambda_dssim), float(opt.lambda_l2)});
    cmd.barrier();
    cmd.zone("backward");
    raster.backward(cmd, in, s.collect_densification_stats, float(opt.freq_transmittance_threshold));
    cmd.barrier();
    cmd.zone("adam");
    optimizer.step(cmd, i, model, raster.frame(), in, raster.gate());
    cmd.barrier();
    // As upstream, the statistics read the parameters that this Adam step just wrote.
    if (in.stats) {
      cmd.zone("freq stats");
      freq.update(cmd, model, raster.frame(), in, maps, opt.seed, i, raster.gate());
      cmd.barrier();
    }
    const int slot = i % Context::kFramesInFlight;
    cmd.copy(raster.gate(), readback, sizeof(Gate), 0, slot * sizeof(Gate));
    pending.push_back({ctx.submit(cmd), slot});
  };

  const auto start = Clock::now();
  for (int i = 1; i < iterations; ++i) {
    // A slot is reused only after its step was checked.
    if (auto replay = check(false)) i = *replay;
    record(i);
    const DensityStep& step = schedule.steps[i];
    if (step.scheduled || step.ema_order != EmaOrder::None || i + 1 == iterations) {
      // These change state in ways that a replay cannot repeat, so settle every step first.
      if (auto replay = check(true)) { i = *replay - 1; continue; }
    }
    if (step.ema_order == EmaOrder::AfterAdamWithoutDensity) ctx.run([&](Cmd& c) { optimizer.startEma(c, i, model); });
    if (step.scheduled) {
      if (i == schedule.downscaled_release_iteration)
        for (size_t level = 1; level < levels; ++level) targets[level].clear();
      densifier.run(i, model);
      reserve();
      if (step.ema_order == EmaOrder::AfterDensity) ctx.run([&](Cmd& c) { optimizer.startEma(c, i, model); });
      if (i == schedule.structure_stats_until)
        for (auto& level : targets) for (auto& t : level) t.structure = Buffer{};
    }
    if (after_step && !after_step({i, schedule.settings[i].sh_degree})) {
      check(true);  // steps after an overflow changed nothing, so there is nothing to repeat
      result.stopped = true;
      break;
    }
  }
  ctx.run([&](Cmd& cmd) { optimizer.finishEma(cmd, model); });
  result.train_seconds = secondsSince(start);
  result.peak_bytes = ctx.peak_allocated;
  model.adam = {};
  model.stats = {};
  return result;
}

}  // namespace igs
