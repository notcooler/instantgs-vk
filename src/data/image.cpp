// Image decoding and Pillow-compatible resizing. stb_image parses the files; for YCbCr JPEGs the inverse DCT, chroma
// upsampling and colour conversion are those of libjpeg(-turbo), so that pixels equal upstream's byte for byte.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#include "stb/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#include "stb/stb_image_write.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include "data/dataset.h"
#include "data/json.h"

namespace igs {
namespace {

uint8_t clip(int v) { return uint8_t(std::clamp(v, 0, 255)); }

// jidctint.c, the accurate integer inverse DCT, on dequantized coefficients.
void inverseDct(stbi_uc* out, int stride, short in[64]) {
  constexpr int kBits = 13, kPass1 = 2;
  int work[64];
  const auto transform = [](const auto* s, int step, int shift, int* d, int dstep) {
    const int z = (s[2 * step] + s[6 * step]) * 4433;
    const int t2 = z - s[6 * step] * 15137, t3 = z + s[2 * step] * 6270;
    const int t0 = (s[0] + s[4 * step]) * (1 << kBits), t1 = (s[0] - s[4 * step]) * (1 << kBits);
    const int e0 = t0 + t3, e3 = t0 - t3, e1 = t1 + t2, e2 = t1 - t2;
    const int a = s[7 * step], b = s[5 * step], c = s[3 * step], f = s[step];
    const int z5 = (a + c + b + f) * 9633;
    const int z1 = (a + f) * -7373, z2 = (b + c) * -20995;
    const int z3 = (a + c) * -16069 + z5, z4 = (b + f) * -3196 + z5;
    const int o0 = a * 2446 + z1 + z3, o1 = b * 16819 + z2 + z4;
    const int o2 = c * 25172 + z2 + z3, o3 = f * 12299 + z1 + z4;
    const int half = 1 << (shift - 1);
    d[0] = (e0 + o3 + half) >> shift; d[7 * dstep] = (e0 - o3 + half) >> shift;
    d[dstep] = (e1 + o2 + half) >> shift; d[6 * dstep] = (e1 - o2 + half) >> shift;
    d[2 * dstep] = (e2 + o1 + half) >> shift; d[5 * dstep] = (e2 - o1 + half) >> shift;
    d[3 * dstep] = (e3 + o0 + half) >> shift; d[4 * dstep] = (e3 - o0 + half) >> shift;
  };
  for (int c = 0; c < 8; ++c) transform(in + c, 8, kBits - kPass1, work + c, 8);
  for (int r = 0; r < 8; ++r) {
    int row[8];
    transform(work + 8 * r, 1, kBits + kPass1 + 3, row, 1);
    for (int c = 0; c < 8; ++c) out[r * stride + c] = clip(row[c] + 128);
  }
}

// One output row of a chroma plane, jdsample.c with fancy upsampling.
void upsampleRow(const stbi_uc* data, int stride, int cw, int ch, int hs, int vs, int y, int width, stbi_uc* out,
                 std::vector<int>& sums) {
  const int cy = y / vs;
  const stbi_uc* row = data + size_t(cy) * stride;
  if ((hs == 2 && cw > 2 && vs <= 2) || (hs == 1 && vs == 2)) {
    sums.resize(cw);
    if (vs == 2) {
      const int near = std::clamp(y % 2 ? cy + 1 : cy - 1, 0, ch - 1);
      const stbi_uc* other = data + size_t(near) * stride;
      for (int x = 0; x < cw; ++x) sums[x] = row[x] * 3 + other[x];
    } else for (int x = 0; x < cw; ++x) sums[x] = row[x];
    if (hs == 1) {
      const int bias = y % 2 ? 2 : 1;
      for (int x = 0; x < width; ++x) out[x] = stbi_uc((sums[x] + bias) >> 2);
      return;
    }
    const int left = vs == 2 ? 8 : 1, right = vs == 2 ? 7 : 2, shift = vs == 2 ? 4 : 2;
    for (int x = 0; x < width; ++x) {
      const int c = x / 2, s = sums[c];
      const int near = x % 2 ? (c + 1 < cw ? sums[c + 1] : s) : (c ? sums[c - 1] : s);
      out[x] = stbi_uc((s * 3 + near + (x % 2 ? right : left)) >> shift);
    }
    return;
  }
  for (int x = 0; x < width; ++x) out[x] = row[x / hs];
}

// Grey and YCbCr files; false leaves RGB, CMYK and unusual samplings to stb_image.
bool decodeJpeg(const std::string& file, Image& out) {
  auto s = std::make_unique<stbi__context>();
  auto z = std::make_unique<stbi__jpeg>();
  memset(z.get(), 0, sizeof(stbi__jpeg));
  stbi__start_mem(s.get(), reinterpret_cast<const stbi_uc*>(file.data()), int(file.size()));
  z->s = s.get();
  s->img_n = 0;
  stbi__setup_jpeg(z.get());
  z->idct_block_kernel = inverseDct;
  const bool ok = stbi__decode_jpeg_image(z.get()) != 0;
  const bool rgb = z->rgb == 3 || (z->app14_color_transform == 0 && !z->jfif);
  const bool grey = s->img_n == 1;
  if (!ok || (!grey && (s->img_n != 3 || rgb)) || z->img_comp[0].h != z->img_h_max || z->img_comp[0].v != z->img_v_max) {
    stbi__cleanup_jpeg(z.get());
    return false;
  }
  out.width = int(s->img_x);
  out.height = int(s->img_y);
  out.rgb.resize(size_t(out.width) * out.height * 3);
  int red[256], blue[256], green_r[256], green_b[256];
  for (int i = 0; i < 256; ++i) {
    const int x = i - 128;
    red[i] = (91881 * x + 32768) >> 16;
    blue[i] = (116130 * x + 32768) >> 16;
    green_r[i] = -46802 * x;
    green_b[i] = -22554 * x + 32768;
  }
  std::vector<stbi_uc> chroma[2] = {std::vector<stbi_uc>(out.width, 128), std::vector<stbi_uc>(out.width, 128)};
  std::vector<int> sums;
  uint8_t* d = out.rgb.data();
  for (int y = 0; y < out.height; ++y) {
    for (int k = 0; k < 2 && !grey; ++k) {
      const auto& c = z->img_comp[k + 1];
      upsampleRow(c.data, c.w2, c.x, c.y, z->img_h_max / c.h, z->img_v_max / c.v, y, out.width, chroma[k].data(),
                  sums);
    }
    const stbi_uc* luma = z->img_comp[0].data + size_t(y) * z->img_comp[0].w2;
    for (int x = 0; x < out.width; ++x, d += 3) {
      const int l = luma[x], cb = chroma[0][x], cr = chroma[1][x];
      d[0] = clip(l + red[cr]);
      d[1] = clip(l + ((green_b[cb] + green_r[cr]) >> 16));
      d[2] = clip(l + blue[cb]);
    }
  }
  stbi__cleanup_jpeg(z.get());
  return true;
}

Image decode(const std::string& path) {
  const std::string file = readTextFile(path);
  Image image;
  if (file.size() > 2 && uint8_t(file[0]) == 0xFF && uint8_t(file[1]) == 0xD8 && decodeJpeg(file, image))
    return image;
  int channels = 0;
  stbi_uc* data = stbi_load_from_memory(reinterpret_cast<const stbi_uc*>(file.data()), int(file.size()), &image.width,
                                        &image.height, &channels, 3);
  if (!data) throw std::runtime_error(path + ": cannot decode image: " + stbi_failure_reason());
  image.rgb.assign(data, data + size_t(image.width) * image.height * 3);
  stbi_image_free(data);
  return image;
}

// Pillow's bicubic resampling with 8-bit intermediate and 22-bit weights.
constexpr int kWeightBits = 22;

struct Weights {
  int size;                          // stride of values
  std::vector<int> start, count, values;
  Weights(int input, int output) : start(output), count(output) {
    const double scale = double(input) / output, filter = std::max(scale, 1.0), support = 2.0 * filter;
    size = int(std::ceil(support)) * 2 + 1;
    values.resize(size_t(output) * size);
    std::vector<double> w(size);
    const double inverse = 1.0 / filter;
    for (int i = 0; i < output; ++i) {
      const double center = (i + 0.5) * scale;
      const int first = std::max(int(center - support + 0.5), 0), end = std::min(int(center + support + 0.5), input);
      double sum = 0;
      for (int k = first; k < end; ++k) sum += w[k - first] = bicubic((k - center + 0.5) * inverse);
      start[i] = first;
      count[i] = end - first;
      for (int k = 0; k < end - first; ++k) {
        const double v = w[k] / sum * (1 << kWeightBits);
        values[size_t(i) * size + k] = int(v + std::copysign(0.5, v));
      }
    }
  }
  static double bicubic(double x) {
    constexpr double a = -0.5;
    x = std::abs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    return x < 2.0 ? (((x - 5.0) * x + 8.0) * x - 4.0) * a : 0.0;
  }
};

Image resize(const Image& in, int width, int height) {
  if (in.width == width && in.height == height) return in;
  const Weights h(in.width, width), v(in.height, height);
  std::vector<uint8_t> middle(size_t(width) * in.height * 3);
  constexpr int half = 1 << (kWeightBits - 1);
  for (int y = 0; y < in.height; ++y) {
    const uint8_t* s = &in.rgb[size_t(y) * in.width * 3];
    uint8_t* d = &middle[size_t(y) * width * 3];
    for (int x = 0; x < width; ++x, d += 3) {
      int sum[3] = {half, half, half};
      const int* w = &h.values[size_t(x) * h.size];
      const uint8_t* p = s + size_t(h.start[x]) * 3;
      for (int k = 0; k < h.count[x]; ++k, p += 3)
        for (int c = 0; c < 3; ++c) sum[c] += p[c] * w[k];
      for (int c = 0; c < 3; ++c) d[c] = clip(sum[c] >> kWeightBits);
    }
  }
  Image out{width, height, std::vector<uint8_t>(size_t(width) * height * 3)};
  const int row = width * 3;
  std::vector<int> sum(row);
  for (int y = 0; y < height; ++y) {
    std::fill(sum.begin(), sum.end(), half);
    for (int k = 0; k < v.count[y]; ++k) {
      const int w = v.values[size_t(y) * v.size + k];
      const uint8_t* s = &middle[size_t(v.start[y] + k) * row];
      for (int x = 0; x < row; ++x) sum[x] += s[x] * w;
    }
    uint8_t* d = &out.rgb[size_t(y) * row];
    for (int x = 0; x < row; ++x) d[x] = clip(sum[x] >> kWeightBits);
  }
  return out;
}

}  // namespace

std::array<double, 2> Lens::source(double u, double v) const {
  const double x = (u - 0.5 * width) / (fx * zoom), y = (v - 0.5 * height) / (fy * zoom);
  const double r2 = x * x + y * y, radial = 1 + r2 * (k1 + r2 * k2);
  return {fx * (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + cx,
          fy * (y * radial + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)) + cy};
}

static Image undistort(const Image& in, const Lens& lens) {
  Image out{in.width, in.height, std::vector<uint8_t>(in.rgb.size())};
  const double sx = double(lens.width) / in.width, sy = double(lens.height) / in.height;
  uint8_t* d = out.rgb.data();
  for (int y = 0; y < in.height; ++y)
    for (int x = 0; x < in.width; ++x, d += 3) {
      const auto [u, v] = lens.source((x + 0.5) * sx, (y + 0.5) * sy);
      const float fx = std::clamp(float(u / sx - 0.5), 0.0f, float(in.width - 1));
      const float fy = std::clamp(float(v / sy - 0.5), 0.0f, float(in.height - 1));
      const int x0 = int(fx), y0 = int(fy), right = x0 + 1 < in.width ? 3 : 0;
      const size_t down = y0 + 1 < in.height ? size_t(in.width) * 3 : 0;
      const float wx = fx - float(x0), wy = fy - float(y0);
      const uint8_t* s = &in.rgb[(size_t(y0) * in.width + x0) * 3];
      for (int c = 0; c < 3; ++c) {
        const float top = s[c] + wx * (s[c + right] - s[c]);
        const float bottom = s[down + c] + wx * (s[down + c + right] - s[down + c]);
        d[c] = uint8_t(top + wy * (bottom - top) + 0.5f);
      }
    }
  return out;
}

Image loadImage(const std::string& path, int resolution, const Lens& lens) {
  Image image = decode(path);
  if (lens.active) image = undistort(image, lens);  // before the downscale, which hides the interpolation
  int w, h;
  if (resolution == 1 || resolution == 2 || resolution == 4 || resolution == 8) {
    h = std::max(1, int(std::nearbyint(double(image.height) / resolution)));  // ties to even, as Python's round
    w = std::max(1, int(std::nearbyint(double(image.width) / resolution)));
  } else {
    const double scale = resolution != -1 ? double(image.width) / resolution : std::max(1.0, image.width / 1600.0);
    h = std::max(1, int(image.height / scale));
    w = int(image.width / scale);
  }
  return resize(image, w, h);
}

static std::vector<Image> loadAll(const std::vector<std::string>& paths, const std::vector<Lens>& lenses, int resolution) {
  std::vector<Image> images(paths.size());
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  std::mutex mutex;
  const auto work = [&] {
    for (size_t i; (i = next++) < paths.size();) {
      try {
        images[i] = loadImage(paths[i], resolution, lenses.empty() ? Lens{} : lenses[i]);
      } catch (...) {
        const std::lock_guard<std::mutex> lock(mutex);
        if (!error) error = std::current_exception();
        next = paths.size();
      }
    }
  };
  const size_t n = std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), paths.size());
  std::vector<std::thread> threads;
  for (size_t i = 1; i < n; ++i) threads.emplace_back(work);
  work();
  for (auto& t : threads) t.join();
  if (error) std::rethrow_exception(error);
  return images;
}

std::vector<Image> loadImages(const std::vector<std::string>& paths, int resolution) {
  return loadAll(paths, {}, resolution);
}

std::vector<Image> loadImages(const SceneInfo& s, const std::vector<int>& cameras, int resolution) {
  std::vector<std::string> paths;
  std::vector<Lens> lenses;
  for (int i : cameras) { paths.push_back(s.cameras[i].image_path); lenses.push_back(s.cameras[i].lens); }
  return loadAll(paths, lenses, resolution);
}

void writePng(const std::string& path, int width, int height, const uint8_t* rgb) {
  if (!stbi_write_png(path.c_str(), width, height, 3, rgb, width * 3))
    throw std::runtime_error("cannot write " + path);
}

}  // namespace igs
