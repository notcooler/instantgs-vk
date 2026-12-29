#include "cli/synthetic.h"
#include <algorithm>
#include <cmath>
#include "raster/raster.h"

namespace igs {
namespace {
constexpr double kPi = 3.14159265358979323846;

// The standard distributions differ between C++ libraries, so numbers are drawn from the raw generator.
struct Random {
  PyRandom rng;
  explicit Random(uint64_t seed) : rng(seed) {}
  double uniform(double lo, double hi) { return lo + (hi - lo) * (rng.bits32() / 4294967296.0); }
  double normal() { return std::sqrt(-2 * std::log(uniform(1e-9, 1))) * std::cos(uniform(0, 2 * kPi)); }
};

void add(HostModel& m, const double p[3], double scale, const double rgb[3], double opacity) {
  for (int k = 0; k < 3; ++k) {
    m.xyz.push_back(float(p[k]));
    m.scaling.push_back(float(std::log(scale)));
    m.dc.push_back(float((rgb[k] - 0.5) / 0.28209479177387814));
  }
  m.opacity.push_back(float(std::log(opacity / (1 - opacity))));
  m.rotation.insert(m.rotation.end(), {1, 0, 0, 0});
  m.sh_rest.insert(m.sh_rest.end(), kShRest, 0.0f);
  ++m.count;
}
}

HostModel randomModel(int gaussians, uint32_t seed) {
  Random r(seed);
  HostModel m;
  m.count = size_t(gaussians);
  for (int i = 0; i < gaussians; ++i) {
    for (double extent : {1.6, 1.3, 1.5}) m.xyz.push_back(float(r.uniform(-extent, extent)));
    m.opacity.push_back(float(1.5 * r.normal()));
    for (int k = 0; k < 3; ++k) m.scaling.push_back(float(-2.2 + 0.6 * r.normal()));
    for (int k = 0; k < 4; ++k) m.rotation.push_back(float(r.normal()));
    for (int k = 0; k < 3; ++k) m.dc.push_back(float(r.normal()));
    for (int k = 0; k < kShRest; ++k) m.sh_rest.push_back(float(0.12 * r.normal()));
  }
  return m;
}

CameraInfo orbitCamera(double angle, double height, double distance, int width, int image_height) {
  // y points down, as in COLMAP; the camera looks at the origin.
  const double p[3] = {distance * std::sin(angle), -height, -distance * std::cos(angle)};
  const double n = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]), flat = std::hypot(p[0], p[2]);
  const double f[3] = {-p[0] / n, -p[1] / n, -p[2] / n};
  const double right[3] = {f[2] * n / flat, 0, -f[0] * n / flat};
  const double down[3] = {f[1] * right[2], f[2] * right[0] - f[0] * right[2], -f[1] * right[0]};
  CameraInfo c;
  c.width = width; c.height = image_height;
  c.fovx = 2 * std::atan(0.6); c.fovy = 2 * std::atan(0.6 * image_height / width);
  const double* rows[3] = {right, down, f};
  for (int r = 0; r < 3; ++r) {
    c.T[r] = 0;
    for (int k = 0; k < 3; ++k) { c.R[k * 3 + r] = rows[r][k]; c.T[r] -= rows[r][k] * p[k]; }
  }
  return c;
}

SyntheticScene makeSyntheticScene(Context& ctx, int gaussians, int views, int width, int height) {
  Random r(1);
  HostModel truth;
  const double ground_area = kPi * 16;
  const double spheres[3][4] = {{-1.1, -0.7, 0.2, 0.7}, {0.9, -0.5, -0.6, 0.5}, {0.5, -0.35, 1.2, 0.35}};
  const double colours[3][3] = {{0.85, 0.25, 0.2}, {0.2, 0.6, 0.3}, {0.25, 0.4, 0.9}};
  double area = ground_area;
  for (auto& s : spheres) area += 4 * kPi * s[3] * s[3];
  const double scale = 0.6 * std::sqrt(area / gaussians);
  for (int i = 0; i < gaussians; ++i) {
    double pick = r.uniform(0, area), p[3], rgb[3];
    if (pick < ground_area) {
      const double a = r.uniform(0, 2 * kPi), d = 4 * std::sqrt(r.uniform(0, 1));
      p[0] = d * std::cos(a); p[1] = 0; p[2] = d * std::sin(a);
      const bool odd = (int(std::floor(p[0] * 2)) + int(std::floor(p[2] * 2))) & 1;
      const double grain = 0.12 * std::sin(17 * p[0]) * std::sin(23 * p[2]);
      for (int k = 0; k < 3; ++k) rgb[k] = (odd ? 0.7 : 0.3) + grain + 0.03 * k;
    } else {
      pick -= ground_area;
      int s = 0;
      for (double a; s < 2 && pick >= (a = 4 * kPi * spheres[s][3] * spheres[s][3]); ++s) pick -= a;
      const double y = r.uniform(-1, 1), a = r.uniform(0, 2 * kPi), h = std::sqrt(1 - y * y);
      const double normal[3] = {h * std::cos(a), y, h * std::sin(a)};
      const double stripes = 0.8 + 0.2 * std::sin(12 * a) * std::sin(10 * y);
      for (int k = 0; k < 3; ++k) {
        p[k] = spheres[s][k] + spheres[s][3] * normal[k];
        rgb[k] = colours[s][k] * stripes * (0.75 - 0.25 * y);
      }
    }
    add(truth, p, scale, rgb, 0.95);
  }

  SyntheticScene out;
  SceneInfo& scene = out.scene;
  double mean[3] = {}, radius = 0;
  for (int v = 0; v < views; ++v) {
    CameraInfo c = orbitCamera(2 * kPi * v / views, v % 3 == 0 ? 1.2 : v % 3 == 1 ? 2.0 : 2.8, 4.2, width, height);
    c.name = "view" + std::to_string(v);
    (v % 8 ? scene.train : scene.test).push_back(v);
    scene.cameras.push_back(c);
  }
  // cameras_extent as upstream: 1.1 x the largest distance of a training camera from their mean.
  for (int v : scene.train) for (int k = 0; k < 3; ++k)
    mean[k] += gpuCamera(scene.cameras[v], width, height).campos[k] / double(scene.train.size());
  for (int v : scene.train) {
    const GpuCamera g = gpuCamera(scene.cameras[v], width, height);
    radius = std::max(radius, std::hypot(g.campos[0] - mean[0], g.campos[1] - mean[1], g.campos[2] - mean[2]));
  }
  scene.radius = 1.1 * radius;
  for (size_t i = 0; i < truth.count; i += 6)
    for (int k = 0; k < 3; ++k) {
      scene.points.xyz.push_back(float(truth.xyz[i * 3 + k] + 0.3 * scale * r.normal()));
      scene.points.rgb.push_back(float(std::clamp(0.5 + 0.28209479177387814 * truth.dc[i * 3 + k], 0.0, 1.0)));
    }

  Model model;
  uploadModel(ctx, truth, model);
  Rasterizer raster(ctx);
  for (int v = 0; v < views; ++v) {
    RasterInput in;
    in.model = &model;
    in.cameras = {gpuCamera(scene.cameras[v], width, height)};
    in.extent = float(scene.radius);
    Image image{width, height, raster.renderRgb8(in)};
    if (v % 8) out.train.push_back({scene.cameras[v], width, height});
    (v % 8 ? out.train_images : out.test).push_back(std::move(image));
  }
  return out;
}
}  // namespace igs
