#include "train/init.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "core/primitives.h"
#include "train/densify.h"
#include "train/packed.h"

namespace igs {

namespace {

constexpr uint32_t kLevels = 12, kFan = 8;

struct KnnParams {
  Addr points, order, sorted, boxes, distances;
  uint32_t n, level, top, count[kLevels], offset[kLevels];
};

// Mean squared distance of every point to its three nearest neighbours.
std::vector<float> meanSquaredNeighborDistance(Context& ctx, const std::vector<float>& xyz) {
  const uint32_t n = uint32_t(xyz.size() / 3);
  Primitives prim(ctx);
  Buffer points = ctx.bufferFrom(xyz), ids = ctx.buffer(n * 4ull), ids_alt = ctx.buffer(n * 4ull);
  Buffer keys = ctx.buffer(n * 8ull), keys_alt = ctx.buffer(n * 8ull), bounds = ctx.buffer(24);
  Buffer sorted = ctx.buffer(n * 16ull), distances = ctx.buffer(n * 4ull);
  KnnParams k{};
  k.n = n;
  k.count[0] = groups(n, kFan);
  while (k.count[k.top] > 1) {
    k.offset[k.top + 1] = k.offset[k.top] + k.count[k.top];
    k.count[k.top + 1] = groups(k.count[k.top], kFan);
    ++k.top;
  }
  Buffer boxes = ctx.buffer((k.offset[k.top] + 1) * 24ull);
  ctx.run([&](Cmd& c) {
    struct Ramp { Addr dst; uint32_t n; };
    struct Bounds { Addr xyz, ids, bounds; uint32_t n; };
    struct Keys { Addr xyz, ids, bounds, keys; uint32_t n; };
    c.fill(bounds, ~0u, 0, 12);
    c.fill(bounds, 0u, 12, 12);
    c.dispatch("densify/ramp", Ramp{ids, n}, groups(n, 256));
    c.barrier();
    c.dispatch("densify/bounds", Bounds{points, ids, bounds, n}, groups(n, 256));
    c.barrier();
    c.dispatch("densify/morton_keys", Keys{points, ids, bounds, keys, n}, groups(n, 256));
    const bool swapped = prim.sort(c, keys, keys_alt, ids, ids_alt, {n}, 0, 63, 2);
    k.points = points; k.order = swapped ? ids_alt : ids; k.sorted = sorted; k.boxes = boxes; k.distances = distances;
    c.dispatch("init/knn_sort", k, groups(n, 256));
    for (k.level = 0; k.level <= k.top; ++k.level) {
      c.barrier();
      c.dispatch("init/knn_build", k, groups(k.count[k.level], 64));
    }
    c.barrier();
    c.dispatch("init/knn_query", k, groups(n, 64));
  });
  return ctx.read<float>(distances, n);
}

float linspaceAt(float start, float end, float step, int steps, int i) {
  return i < steps / 2 ? std::fma(step, float(i), start) : std::fma(-step, float(steps - 1 - i), end);
}

float logitOf(float opacity) { return std::log(opacity / (1.0f - opacity)); }

struct Initial { std::vector<float> xyz, dc, scaling, opacity; };

// 16 x 16 nearly transparent Gaussians on each face of the bounding box of the points.
void appendBoxFaces(Initial& g, const std::vector<float>& points) {
  constexpr int kGrid = 16, kCells = kGrid * kGrid;
  float lo[3], hi[3];
  for (int a = 0; a < 3; ++a) {
    lo[a] = hi[a] = points[a];
    for (size_t i = a; i < points.size(); i += 3) {
      lo[a] = std::min(lo[a], points[i]);
      hi[a] = std::max(hi[a], points[i]);
    }
  }
  const float mean = ((hi[0] - lo[0]) + (hi[2] - lo[2]) + (hi[1] - lo[1])) * (1.0f / 3.0f);
  const float cell_size = mean * (1.0f / float(kGrid));
  const float scale = std::log(std::sqrt(cell_size * cell_size)), opacity = logitOf(0.05f);
  for (int t = 0; t < 6 * kCells; ++t) {
    const int face = t / kCells, cell = t % kCells, axis = face >> 1;
    const int a = axis == 0 ? 1 : 0, b = axis == 2 ? 1 : 2;
    float p[3];
    p[axis] = face & 1 ? hi[axis] : lo[axis];
    p[a] = linspaceAt(lo[a], hi[a], (hi[a] - lo[a]) / float(kGrid - 1), kGrid, cell / kGrid);
    p[b] = linspaceAt(lo[b], hi[b], (hi[b] - lo[b]) / float(kGrid - 1), kGrid, cell % kGrid);
    for (int k = 0; k < 3; ++k) {
      g.xyz.push_back(p[k]);
      g.dc.push_back(0.0f);
      g.scaling.push_back(scale);
    }
    g.opacity.push_back(opacity);
  }
}

}  // namespace

static uint64_t roundCapacity(uint64_t v) { return (v + 127) & ~uint64_t(127); }

uint64_t initialCapacity(size_t n, const TrainOptions& opt) {
  return roundCapacity(std::max<uint64_t>(uint64_t(std::max(opt.initial_capacity, 0)), (3 * uint64_t(n) + 1) / 2));
}

bool usesProbes(const TrainOptions& opt) {
  const int interval = opt.structure_densification_interval;
  const int first_structure = std::max(1, opt.densify_from_iter / interval + 1) * interval;
  const bool structure = first_structure < std::min(opt.densify_until_iter, opt.iterations);
  return structure && opt.probe_split_ratio_threshold > 0.0;
}

void initGaussians(Context& ctx, Model& model, const PointCloud& pcd, const TrainOptions& opt) {
  const size_t n = pcd.size();
  if (n < 4) throw std::runtime_error("point count must be at least 4, got " + std::to_string(n));
  const std::vector<float> dist2 = meanSquaredNeighborDistance(ctx, pcd.xyz);

  Initial g;
  g.xyz = pcd.xyz;
  g.dc.resize(3 * n);
  g.scaling.resize(3 * n);
  g.opacity.assign(n, logitOf(float(opt.pcd_init_opacity)));
  const float inv_c0 = 1.0f / float(0.5 / std::sqrt(3.14159265358979323846));
  for (size_t i = 0; i < n; ++i) {
    const float scale = std::log(std::sqrt(std::isnan(dist2[i]) ? dist2[i] : std::max(dist2[i], 1e-7f)));
    for (int k = 0; k < 3; ++k) {
      g.dc[3 * i + k] = (pcd.rgb[3 * i + k] - 0.5f) * inv_c0;
      g.scaling[3 * i + k] = scale;
    }
  }
  if (!opt.no_sample_bbox_faces) appendBoxFaces(g, pcd.xyz);

  const uint64_t live = g.opacity.size();
  uint64_t capacity = initialCapacity(n, opt);
  if (live > capacity) capacity = roundCapacity(std::max(capacity + capacity / 2, live));
  model.packed = opt.precision == "packed" && canPack(opt.adam_beta1, opt.adam_beta2);
  model.probes = usesProbes(opt);
  allocateModel(ctx, model, uint32_t(capacity), true);
  model.count = uint32_t(live);
  model.probe_slots = model.probes ? model.count : 0;
  model.moments_zeroed_step = 0;

  std::vector<float> rotation(4 * live, 0.0f);
  std::vector<int32_t> slots(live);
  for (size_t i = 0; i < live; ++i) {
    rotation[4 * i] = 1.0f;
    slots[i] = int32_t(i);
  }
  ctx.upload(model.g.xyz, g.xyz.data(), g.xyz.size() * 4);
  ctx.upload(model.g.dc, g.dc.data(), g.dc.size() * 4);
  ctx.upload(model.g.scaling, g.scaling.data(), g.scaling.size() * 4);
  ctx.upload(model.g.opacity, g.opacity.data(), g.opacity.size() * 4);
  ctx.upload(model.g.rotation, rotation.data(), rotation.size() * 4);
  if (model.probes) ctx.upload(model.stats.probe_slot, slots.data(), slots.size() * 4);
}

Buffer downscaleImage(Context& ctx, const Buffer& rgba8, int width, int height, float scale, int& out_w, int& out_h) {
  out_w = int(std::max(1.0, std::nearbyint(width / double(scale))));
  out_h = int(std::max(1.0, std::nearbyint(height / double(scale))));
  Buffer out = ctx.buffer(DeviceSize(out_w) * out_h * 4);
  struct Params { Addr src, dst; int32_t in_w, in_h, out_w, out_h; float sx, sy; };
  ctx.run([&](Cmd& c) {
    c.dispatch("init/downscale", Params{rgba8, out, width, height, out_w, out_h, float(width) / float(out_w),
        float(height) / float(out_h)}, groups(out_w, 8), groups(out_h, 8));
  });
  return out;
}

}  // namespace igs
