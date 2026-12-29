#include "eval/metrics.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include "core/platform.h"
#include "eval/lpips_weights.h"

namespace igs {
namespace {
constexpr int kSsimTile = 16;
constexpr int kPools = 4;                   // before convolutions 2, 4, 7 and 10
constexpr int kTileAlign = 1 << kPools;     // tile origins keep the pooling grid of the whole image
constexpr int kTileMargin = 7 * kTileAlign; // covers the receptive radius of conv5_3 (98 px)
constexpr int kFeatureBytes = 64 * 4 * 2;   // per pixel of the two largest activations of both images: 64 channels

bool poolBefore(int conv) { return conv == 2 || conv == 4 || conv == 7 || conv == 10; }
}  // namespace

struct ImageMetrics::Impl {
  Context& ctx;
  Buffer images[2], staging, partial, readback;
  struct Conv { Buffer weights, bias; uint32_t in_groups, out_groups; };
  std::vector<Conv> convs;
  Buffer lin[5], features[2];

  explicit Impl(Context& c) : ctx(c) {}

  void grow(Buffer& b, VkDeviceSize bytes, Mem mem = Mem::Device) {
    if (b.size < bytes) { b = {}; b = ctx.buffer(bytes, mem); }
  }

  void loadWeights(const std::string& path) {
    const LpipsWeights w = readLpips(path);
    for (int i = 0; i < 13; ++i) {
      const int in = kVggChannels[i], out = kVggChannels[i + 1], ig = (in + 3) / 4, og = out / 4;
      std::vector<float> m(size_t(og) * 9 * ig * 16, 0.0f);
      for (int o = 0; o < out; ++o)
        for (int c = 0; c < in; ++c)
          for (int t = 0; t < 9; ++t)
            m[((size_t(o / 4) * 9 + t) * ig + c / 4) * 16 + (c % 4) * 4 + o % 4] =
                w.conv[i].weight[(size_t(o) * in + c) * 9 + t];
      convs.push_back({ctx.bufferFrom(m), ctx.bufferFrom(w.conv[i].bias), uint32_t(ig), uint32_t(og)});
    }
    for (int i = 0; i < 5; ++i) lin[i] = ctx.bufferFrom(w.lin[i]);
  }

  void uploadImages(const uint8_t* a, const uint8_t* b, size_t n) {
    grow(staging, n * 8, Mem::Upload);
    for (auto& image : images) grow(image, n * 4);
    auto* out = staging.as<uint32_t>();
    for (const uint8_t* rgb : {a, b})
      for (size_t i = 0; i < n; ++i, rgb += 3) *out++ = rgb[0] | uint32_t(rgb[1]) << 8 | uint32_t(rgb[2]) << 16;
    ctx.run([&](Cmd& cmd) {
      cmd.copy(staging, images[0], n * 4);
      cmd.copy(staging, images[1], n * 4, n * 4);
    });
  }

  ImageScores scoreSsim(int width, int height) {
    struct P { Addr a, b, partial; int32_t width, height; float w[11]; } p{};
    double sum = 0;
    double taps[11];
    for (int i = 0; i < 11; ++i) sum += taps[i] = std::exp(-(i - 5) * (i - 5) / (2 * 1.5 * 1.5));
    for (int i = 0; i < 11; ++i) p.w[i] = float(taps[i] / sum);
    const uint32_t gx = groups(width, kSsimTile), gy = groups(height, kSsimTile);
    const size_t tiles = size_t(gx) * gy;
    grow(partial, tiles * 8);
    grow(readback, tiles * 8, Mem::Readback);
    p.a = images[0]; p.b = images[1]; p.partial = partial; p.width = width; p.height = height;
    ctx.run([&](Cmd& cmd) {
      cmd.dispatch("eval/ssim", p, gx, gy);
      cmd.barrier();
      cmd.copy(partial, readback, tiles * 8);
    });
    struct Tile { float ssim; uint32_t squared; };
    double ssim = 0, squared = 0;
    for (size_t i = 0; i < tiles; ++i) {
      ssim += readback.as<Tile>()[i].ssim;
      squared += readback.as<Tile>()[i].squared;
    }
    const double values = 3.0 * width * height, mse = squared / (255.0 * 255.0) / values;
    ImageScores s;
    s.ssim = ssim / values;
    s.psnr = mse > 0 ? -10 * std::log10(mse) : std::numeric_limits<double>::infinity();
    return s;
  }

  // Two feature buffers bounded by a share of device memory; larger images are scored in overlapping tiles whose
  // margins cover the network's receptive field, which gives the same result.
  size_t tilePixels() const {
    VkDeviceSize heap = 0;
    for (uint32_t i = 0; i < ctx.mem_props.memoryHeapCount; ++i)
      if (ctx.mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
        heap = std::max(heap, ctx.mem_props.memoryHeaps[i].size);
    VkDeviceSize budget = std::min<VkDeviceSize>(heap / 4, VkDeviceSize(3) << 30);
    if (const char* e = getenv("INSTANTGS_LPIPS_BUDGET_MB")) budget = VkDeviceSize(std::max(1, atoi(e))) << 20;
    return size_t(budget / (2 * kFeatureBytes));
  }

  double scoreLpips(int width, int height) {
    if (width < kTileAlign || height < kTileAlign)
      throw std::runtime_error("LPIPS needs images of at least 16x16 px");
    // Fewest core tiles whose size with margins fits.
    const auto core = [](int size, int n) { return ((size + n - 1) / n + kTileAlign - 1) / kTileAlign * kTileAlign; };
    const size_t limit = std::max<size_t>(tilePixels(), size_t(3 * kTileMargin) * (3 * kTileMargin));
    int nx = 1, ny = 1, cx = 0, cy = 0;
    for (;;) {
      cx = core(width, nx);
      cy = core(height, ny);
      const size_t w = std::min(width, cx + (nx > 1 ? 2 * kTileMargin : 0)),
                   h = std::min(height, cy + (ny > 1 ? 2 * kTileMargin : 0));
      if (w * h <= limit) break;
      if (cx >= cy) ++nx; else ++ny;
    }
    std::array<double, 5> sums{};
    for (int y = 0; y < height; y += cy)
      for (int x = 0; x < width; x += cx)
        addTile(x, y, std::min(x + cx, width), std::min(y + cy, height), width, height, sums);
    double total = 0;
    for (int i = 0; i < 5; ++i) total += sums[i] / (double(width >> i) * (height >> i));
    return total;
  }

  void addTile(int x0, int y0, int x1, int y1, int width, int height, std::array<double, 5>& sums) {
    const int ox = std::max(0, x0 - kTileMargin), oy = std::max(0, y0 - kTileMargin);
    struct Size { int32_t w, h; } size{std::min(width, x1 + kTileMargin) - ox, std::min(height, y1 + kTileMargin) - oy};
    for (auto& f : features) grow(f, size_t(size.w) * size.h * kFeatureBytes);
    size_t offsets[6] = {};
    for (int i = 0; i < 5; ++i)
      offsets[i + 1] = offsets[i] + size_t(groups(size.w >> i, 8)) * groups(size.h >> i, 8);
    grow(partial, offsets[5] * 4);
    grow(readback, offsets[5] * 4, Mem::Readback);

    int current = 0, level = 0;
    {
      struct P { Addr image[2], dst; Size origin, size; int32_t width; };
      Cmd& cmd = ctx.begin();
      cmd.dispatch("eval/vgg_input", P{{images[0], images[1]}, features[0], {ox, oy}, size, width}, groups(size.w, 8),
                   groups(size.h, 8), 2);
      ctx.submit(cmd);
    }
    size_t counts[5] = {};
    for (int i = 0; i < 13; ++i) {
      const Conv& c = convs[i];
      Cmd& cmd = ctx.begin();  // one submission per layer keeps each one short
      if (poolBefore(i)) {
        struct P { Addr src, dst; Size size; uint32_t channel_groups; };
        cmd.dispatch("eval/vgg_pool", P{features[current], features[1 - current], size, c.in_groups},
                     groups(size.w / 2, 8), groups(size.h / 2, 8), 2);
        cmd.barrier();
        size = {size.w / 2, size.h / 2};
        current = 1 - current;
        ++level;
      }
      struct P { Addr src, dst, weights, bias; Size size; };
      cmd.dispatch("eval/vgg_conv", P{features[current], features[1 - current], c.weights, c.bias, size},
                   groups(size.w, 8), groups(size.h, 8), 2 * c.out_groups, {c.in_groups, c.out_groups});
      current = 1 - current;
      if (i == kLpipsTaps[level]) {
        struct TapP { Addr features, lin, partial; Size size, lo, hi; uint32_t channel_groups; } t{
            features[current], lin[level], partial.addr + offsets[level] * 4, size,
            {(x0 - ox) >> level, (y0 - oy) >> level}, {}, c.out_groups};
        // An image border that is not a multiple of the stride ends at the pooled size.
        t.hi = {x1 == width ? size.w : (x1 - ox) >> level, y1 == height ? size.h : (y1 - oy) >> level};
        const uint32_t gx = groups(std::max(0, t.hi.w - t.lo.w), 8), gy = groups(std::max(0, t.hi.h - t.lo.h), 8);
        counts[level] = size_t(gx) * gy;
        cmd.barrier();
        cmd.dispatch("eval/lpips_tap", t, gx, gy);
      }
      ctx.submit(cmd);
    }
    ctx.run([&](Cmd& cmd) { cmd.copy(partial, readback, offsets[5] * 4); });
    for (int i = 0; i < 5; ++i)
      for (size_t k = 0; k < counts[i]; ++k) sums[i] += readback.as<float>()[offsets[i] + k];
  }
};

ImageMetrics::ImageMetrics(Context& ctx, const std::string& lpips_weights) : impl(std::make_unique<Impl>(ctx)) {
  if (!lpips_weights.empty()) impl->loadWeights(lpips_weights);
}
ImageMetrics::~ImageMetrics() = default;

ImageScores ImageMetrics::score(const uint8_t* a, const uint8_t* b, int width, int height) {
  if (width < 1 || height < 1) throw std::runtime_error("cannot score an empty image");
  impl->uploadImages(a, b, size_t(width) * height);
  ImageScores s = impl->scoreSsim(width, height);
  if (!impl->convs.empty()) s.lpips = impl->scoreLpips(width, height);
  return s;
}

std::string findLpipsWeights() {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (const char* e = getenv("INSTANTGS_LPIPS"); e && *e) return e;
  std::vector<fs::path> candidates;
  if (const fs::path folder = executableFolder(); !folder.empty()) candidates.push_back(folder / "lpips_vgg.igs");
  if (const fs::path home = homeFolder(); !home.empty()) candidates.push_back(home / ".cache/instantgs/lpips_vgg.igs");
  for (const auto& c : candidates)
    if (fs::is_regular_file(c, ec)) return c.string();
  return "";
}

}  // namespace igs
