#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include "train/init.h"
using namespace igs;

int main() {
  Context ctx;
  std::mt19937 rng(3);
  std::normal_distribution<float> normal;
  bool all = true;
  for (int n : {4, 9, 65, 6000}) {
    PointCloud pcd;
    for (int i = 0; i < n; ++i) {
      const bool outlier = i % 500 == 499, duplicate = i % 97 == 96;
      for (int k = 0; k < 3; ++k) {
        const float cluster = float(i % 5) * 4;
        pcd.xyz.push_back(duplicate ? pcd.xyz[3 * (i - 1) + k] : cluster + normal(rng) * (outlier ? 200.0f : 0.5f));
      }
      for (int k = 0; k < 3; ++k) pcd.rgb.push_back(float(rng() % 256) / 255.0f);
    }
    TrainOptions o;
    o.initial_capacity = 1000;
    Model m;
    initGaussians(ctx, m, pcd, o);
    const uint32_t live = uint32_t(n) + 1536;
    uint32_t capacity = (std::max(1000u, uint32_t(std::ceil(1.5 * n))) + 127) / 128 * 128;
    if (live > capacity) capacity = (std::max(capacity + capacity / 2, live) + 127) / 128 * 128;
    bool ok = m.count == live && m.capacity == capacity && m.probes && m.probe_slots == live;
    auto scaling = ctx.read<float>(m.g.scaling, 3 * live), dc = ctx.read<float>(m.g.dc, 3 * live);
    auto opacity = ctx.read<float>(m.g.opacity, live), xyz = ctx.read<float>(m.g.xyz, 3 * live);
    auto rotation = ctx.read<float>(m.g.rotation, 4 * live);
    auto slot = ctx.read<int>(m.stats.probe_slot, live);
    double worst = 0;
    for (int i = 0; i < n; ++i) {
      std::vector<double> d;
      for (int j = 0; j < n; ++j) {
        if (j == i) continue;
        double s = 0;
        for (int k = 0; k < 3; ++k) s += std::pow(double(pcd.xyz[3 * i + k]) - pcd.xyz[3 * j + k], 2);
        d.push_back(s);
      }
      std::partial_sort(d.begin(), d.begin() + 3, d.end());
      const double want = 0.5 * std::log(std::max((d[0] + d[1] + d[2]) / 3, 1e-7));
      worst = std::max(worst, std::abs(want - scaling[3 * i + 1]));
      ok &= std::abs(dc[3 * i] - (pcd.rgb[3 * i] - 0.5) / 0.28209479177387814) < 1e-5;
      ok &= std::abs(opacity[i] - std::log(0.25)) < 1e-6 && xyz[3 * i + 2] == pcd.xyz[3 * i + 2];
    }
    float lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
      lo[k] = hi[k] = pcd.xyz[k];
      for (int i = 0; i < n; ++i) { lo[k] = std::min(lo[k], pcd.xyz[3 * i + k]); hi[k] = std::max(hi[k], pcd.xyz[3 * i + k]); }
    }
    const double box_scale = std::log((double(hi[0]) - lo[0] + hi[1] - lo[1] + hi[2] - lo[2]) / 3 / 16);
    for (uint32_t i = n; i < live; ++i) {
      const int face = int(i - n) / 256, axis = face / 2;
      ok &= xyz[3 * i + axis] == (face % 2 ? hi : lo)[axis];
      for (int k = 0; k < 3; ++k) ok &= xyz[3 * i + k] >= lo[k] - 1e-3f && xyz[3 * i + k] <= hi[k] + 1e-3f;
      ok &= std::abs(scaling[3 * i] - box_scale) < 1e-4 && std::abs(opacity[i] - std::log(0.05 / 0.95)) < 1e-5;
    }
    for (uint32_t i = 0; i < live; ++i) ok &= slot[i] == int(i) && rotation[4 * i] == 1 && rotation[4 * i + 3] == 0;
    ok &= worst < 1e-4;
    printf("init n=%d: worst log-scale error against brute force %.1e, count %u, capacity %u: %s\n", n, worst, m.count,
           m.capacity, ok ? "ok" : "FAIL");
    all &= ok;
  }

  const int w = 131, h = 77;
  std::vector<uint32_t> image(w * h);
  for (auto& p : image) p = uint32_t(rng());
  Buffer src = ctx.bufferFrom(image);
  for (float scale : {4.0f, 2.0f, 1.7f}) {
    int ow, oh;
    Buffer low = downscaleImage(ctx, src, w, h, scale, ow, oh);
    auto got = ctx.read<uint32_t>(low, ow * oh);
    bool ok = ow == int(std::nearbyint(w / double(scale))) && oh == int(std::nearbyint(h / double(scale)));
    int off_by_one = 0;
    const double sx = double(w) / ow, sy = double(h) / oh;
    for (int y = 0; y < oh; ++y)
      for (int x = 0; x < ow; ++x)
        for (int c = 0; c < 3; ++c) {
          double sum = 0, weights = 0;
          for (int j = 0; j < h; ++j)
            for (int i = 0; i < w; ++i) {
              const double k = std::max(0.0, 1 - std::abs(i + 0.5 - (x + 0.5) * sx) / sx) *
                               std::max(0.0, 1 - std::abs(j + 0.5 - (y + 0.5) * sy) / sy);
              sum += k * (image[j * w + i] >> (8 * c) & 255);
              weights += k;
            }
          const int want = int(sum / weights + 0.5), have = int(got[y * ow + x] >> (8 * c) & 255);
          off_by_one += want != have;
          ok &= std::abs(want - have) <= 1;
        }
    ok &= off_by_one * 500 < ow * oh * 3;
    printf("downscale %.1f -> %dx%d: %d of %d values off by one: %s\n", scale, ow, oh, off_by_one, ow * oh * 3,
           ok ? "ok" : "FAIL");
    all &= ok;
  }
  printf("init: %s\n", all ? "ok" : "FAIL");
  return !all;
}
