#include "raster/raster.h"
#include <algorithm>
#include <bit>
#include "core/primitives.h"
#include "train/packed.h"

namespace igs {

namespace {

// Mirrors shaders/raster/params.glsl.
struct RasterParams {
  Addr xyz, opacity, scaling, rotation, dc, sh_rest, cams;
  Addr geometry, appearance, visible, clamped, cov2d;
  Addr tile_count, depth_key, order, keys, offsets, counters, large, gate;
  Addr pair_tile, pair_splat, ranges;
  Addr color, total, pixel_grad, grads, grads_abs;
  uint32_t count, views, tiles_x, tiles_y, width, height, pair_cap, step;
  int32_t degree;
  uint32_t depth_bits, training, stats;
  float box_mult, extent, inv_grad_scale, transmittance_gate;
  float background[3];
};

enum Counter { kSplats, kPairs, kLiveSplats, kLivePairs };
// Byte offsets of indirect arguments in the counter buffer; kArgsLarge is C_LARGE_ARGS.
constexpr DeviceSize kArgsSplats = 32, kArgsLarge = 48, kArgsPairs = 64, kCounterBytes = 80;
constexpr uint32_t kMinPairs = 1u << 20, kPairsPerSplat = 3, kPairsPerPixel = 4;

}  // namespace

float pixelGradientScale(int pixels) {
  int shift = -8;
  for (int p = pixels; p > 1; p >>= 1) ++shift;
  return float(1 << std::max(shift, 0));
}

struct Rasterizer::Impl {
  Context& ctx;
  Primitives prims;
  RasterFrame frame;
  Buffer gate, counters, tile_count, depth_key, keys[2], ids[2], offsets, large;
  Buffer pair_tile[2], pair_splat[2], ranges, total;
  uint32_t pair_cap = 0;
  RasterParams p{};  // of the last forward, reused by backward

  explicit Impl(Context& c) : ctx(c), prims(c) {}

  void grow(Buffer& b, DeviceSize bytes) {
    if (b.size >= bytes) return;
    b = Buffer{};  // release first: the old and new storage need not fit together
    b = ctx.buffer(bytes);
  }

  void growTogether(const std::vector<Context::Part>& parts) {
    if (std::any_of(parts.begin(), parts.end(), [](auto& p) { return p.buffer->size < p.bytes; }))
      ctx.allocateTogether(parts);
  }

  void setPairs(uint32_t cap) {
    for (Buffer* b : {&pair_tile[0], &pair_tile[1], &pair_splat[0], &pair_splat[1]}) *b = Buffer{};
    for (Buffer* b : {&pair_tile[0], &pair_tile[1], &pair_splat[0], &pair_splat[1]}) *b = ctx.buffer(uint64_t(cap) * 4);
    pair_cap = cap;
  }
};

Rasterizer::Rasterizer(Context& ctx) : impl(std::make_unique<Impl>(ctx)) {
  impl->gate = ctx.buffer(sizeof(Gate));
  impl->counters = ctx.buffer(kCounterBytes);
  ctx.run([&](Cmd& c) { c.fill(impl->gate); });
}
Rasterizer::~Rasterizer() = default;

const RasterFrame& Rasterizer::frame() const { return impl->frame; }
const Buffer& Rasterizer::gate() const { return impl->gate; }
uint32_t Rasterizer::pairCapacity() const { return impl->pair_cap; }

void Rasterizer::growPairs(uint32_t needed) {
  const uint64_t cap = std::min<uint64_t>(uint64_t(needed) + needed / 4, 1u << 30);
  if (cap > impl->pair_cap) impl->setPairs(uint32_t(cap));
}

void Rasterizer::clearGate(Cmd& cmd) {
  cmd.barrier();
  cmd.fill(impl->gate);
  cmd.barrier();
}

void Rasterizer::reserve(uint32_t gaussians, int views, int width, int height, bool training) {
  Impl& s = *impl;
  const uint64_t splats = uint64_t(gaussians) * views, pixels = uint64_t(width) * height * views;
  const uint64_t tiles = uint64_t(groups(width, kTileW)) * groups(height, kTileH) * views;
  RasterFrame& f = s.frame;
  s.grow(f.means_conic_opacity, splats * 16);
  s.grow(f.rgb_opacity, splats * 8);
  for (Buffer* b : {&s.keys[0], &s.keys[1], &s.ids[0], &s.ids[1], &s.offsets, &s.large})
    s.grow(*b, splats * 4);
  s.growTogether({{&s.tile_count, splats * 4}, {&s.depth_key, splats * 4}});
  s.grow(s.ranges, tiles * 8);
  s.grow(f.color, pixels * 8);
  if (training) {
    s.growTogether({{&f.visible, (splats + 31) / 32 * 4}, {&f.clamped, splats}});
    s.grow(s.total, pixels * 12);
    s.grow(f.pixel_grad, pixels * 8);
    s.grow(f.grads, splats * sizeof(ProjGrad));
    s.grow(f.grads_abs, splats * 8);
  }
  // An overflow in training replays several steps, so that starts with what a trained scene needs.
  const uint64_t pairs = std::clamp<uint64_t>(std::max(splats * kPairsPerSplat, training ? pixels * kPairsPerPixel : 0),
                                              kMinPairs, 1u << 28);
  if (!s.pair_cap || (training && s.pair_cap < pairs)) s.setPairs(uint32_t(pairs));
}

void Rasterizer::forward(Cmd& cmd, const RasterInput& in) {
  Impl& s = *impl;
  RasterFrame& f = s.frame;
  const Model& m = *in.model;
  const uint32_t views = uint32_t(in.cameras.size());
  if (views < 1 || views > uint32_t(kMaxBatchViews)) throw std::runtime_error("a draw takes 1 to 8 cameras");
  const int width = in.cameras[0].width, height = in.cameras[0].height;
  reserve(m.count, int(views), width, height, in.training);
  const uint32_t splats = m.count * views;
  if (in.stats) s.grow(f.cov2d_depth, uint64_t(splats) * 20);
  const uint32_t tiles_x = groups(width, kTileW), tiles_y = groups(height, kTileH), tiles = tiles_x * tiles_y * views;
  const uint32_t tile_bits = std::bit_width(tiles);  // tile keys go up to `tiles`, the discard value

  RasterParams& p = s.p;
  p = {};
  p.xyz = m.g.xyz; p.opacity = m.g.opacity; p.scaling = m.g.scaling; p.rotation = m.g.rotation; p.dc = m.g.dc;
  p.sh_rest = m.g.sh_rest;
  p.cams = cmd.pushArray(in.cameras);
  p.geometry = f.means_conic_opacity; p.appearance = f.rgb_opacity; p.visible = f.visible; p.clamped = f.clamped;
  p.cov2d = f.cov2d_depth;
  p.tile_count = s.tile_count; p.depth_key = s.depth_key; p.order = s.ids[0]; p.keys = s.keys[0];
  p.offsets = s.offsets; p.counters = s.counters; p.large = s.large; p.gate = s.gate;
  p.pair_tile = s.pair_tile[0]; p.pair_splat = s.pair_splat[0]; p.ranges = s.ranges;
  p.color = f.color; p.total = s.total; p.pixel_grad = f.pixel_grad; p.grads = f.grads; p.grads_abs = f.grads_abs;
  p.count = m.count; p.views = views; p.tiles_x = tiles_x; p.tiles_y = tiles_y;
  p.width = width; p.height = height; p.pair_cap = s.pair_cap; p.step = in.step;
  p.degree = in.sh_degree; p.depth_bits = 32 - tile_bits; p.training = in.training; p.stats = in.stats;
  p.box_mult = in.compact_box_mult; p.extent = in.extent; p.inv_grad_scale = 1.0f / pixelGradientScale(width * height);
  std::copy_n(in.background, 3, p.background);

  const auto args = [&](uint32_t counter, uint32_t max, uint32_t per_group, DeviceSize at) {
    s.prims.indirectArgs(cmd, {max, s.counters.addr + counter * 4}, per_group, s.counters.addr + at);
  };
  cmd.zone("project");
  cmd.barrier();
  cmd.fill(s.counters);
  cmd.fill(s.ranges, 0, 0, DeviceSize(tiles) * 8);
  if (in.training) cmd.fill(f.visible, 0, 0, DeviceSize(splats + 31) / 32 * 4);
  cmd.barrier();
  cmd.dispatch("raster/project", p, groups(m.count, 256), views, 1, packedSpec(m.packed));

  // Covered splats in (depth, index) order. Expanding them in this order and sorting the pairs stably by tile alone
  // gives upstream's (tile, depth, index) order without sorting pairs by depth.
  cmd.zone("depth sort");
  s.prims.compact(cmd, s.tile_count, s.ids[0], {splats}, s.counters.addr + kSplats * 4);
  args(kSplats, splats, 256, kArgsSplats);
  cmd.dispatchIndirect("raster/gather", p, s.counters, kArgsSplats, {0});
  const Count covered{splats, s.counters.addr + kSplats * 4};
  if (s.prims.sort(cmd, s.keys[0], s.keys[1], s.ids[0], s.ids[1], covered, 0, p.depth_bits)) p.order = s.ids[1];
  cmd.dispatchIndirect("raster/gather", p, s.counters, kArgsSplats, {1});
  s.prims.scan(cmd, s.offsets, s.offsets, covered, s.counters.addr + kPairs * 4);
  cmd.dispatch("raster/gate", p, 1);
  cmd.barrier();

  cmd.zone("expand");
  args(kLiveSplats, splats, 256, kArgsSplats);
  cmd.dispatchIndirect("raster/expand", p, s.counters, kArgsSplats);
  cmd.barrier();
  cmd.dispatch("raster/large_args", p, 1);
  cmd.barrier();
  cmd.dispatchIndirect("raster/expand_large", p, s.counters, kArgsLarge);
  cmd.zone("tile sort");
  const Count pairs{s.pair_cap, s.counters.addr + kLivePairs * 4};
  if (s.prims.sort(cmd, s.pair_tile[0], s.pair_tile[1], s.pair_splat[0], s.pair_splat[1], pairs, 0, tile_bits)) {
    p.pair_tile = s.pair_tile[1];
    p.pair_splat = s.pair_splat[1];
  }
  args(kLivePairs, s.pair_cap, 1024, kArgsPairs);
  cmd.dispatchIndirect("raster/ranges", p, s.counters, kArgsPairs);
  cmd.barrier();
  cmd.zone("blend");
  cmd.dispatch("raster/blend", p, tiles_x, tiles_y, views);
  cmd.barrier();
}

void Rasterizer::backward(Cmd& cmd, const RasterInput& in, bool abs_grad, float freq_transmittance_threshold) {
  Impl& s = *impl;
  if (!s.p.training) throw std::logic_error("Rasterizer::backward needs a training forward");
  s.p.transmittance_gate = freq_transmittance_threshold;
  cmd.zone("backward");
  cmd.barrier();
  cmd.dispatch("raster/clear_grads", s.p, groups(s.p.count, 256), s.p.views, 1, {abs_grad});
  cmd.barrier();
  cmd.dispatch(s.ctx.subgroup_clusters ? "raster/backward_subgroup" : "raster/backward", s.p, s.p.tiles_x, s.p.tiles_y, s.p.views, {abs_grad, in.stats});
  cmd.barrier();
}

void Rasterizer::chainTest(Cmd& cmd, Addr dst) const {
  RasterParams p = impl->p;
  p.cov2d = dst;
  cmd.dispatch("raster/chain_test", p, groups(p.count, 64));
}

std::vector<uint8_t> Rasterizer::renderRgb8(const RasterInput& in) {
  Impl& s = *impl;
  const uint32_t pixels = uint32_t(in.cameras.at(0).width) * in.cameras[0].height * uint32_t(in.cameras.size());
  const uint32_t words = groups(pixels, 4) * 3;
  Buffer packed = s.ctx.buffer(uint64_t(words) * 4), host = s.ctx.buffer(uint64_t(words) * 4 + 16, Mem::Readback);
  const DeviceSize gate_at = uint64_t(words) * 4;
  for (;;) {
    s.ctx.run([&](Cmd& cmd) {
      clearGate(cmd);
      forward(cmd, in);
      struct { Addr color, dst; uint32_t pixels; } q{s.frame.color, packed, pixels};
      cmd.dispatch("raster/quantize", q, groups(pixels, 1024));
      cmd.barrier();
      cmd.copy(packed, host, gate_at);
      cmd.copy(s.gate, host, sizeof(Gate), 0, gate_at);
    });
    const Gate& g = *reinterpret_cast<const Gate*>(host.as<uint8_t>() + gate_at);
    if (!g.overflow) break;
    growPairs(g.pairs);
  }
  s.ctx.run([&](Cmd& cmd) { clearGate(cmd); });
  return {host.as<uint8_t>(), host.as<uint8_t>() + uint64_t(pixels) * 3};
}

}  // namespace igs
