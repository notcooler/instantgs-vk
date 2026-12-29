#include "eval/cpu_reference.h"
#include <algorithm>
#include <cmath>

namespace igs {
namespace {
constexpr double kLog2e = 1.4426950408889634;

double toHalf(double x) {  // nearest binary16 value
  if (x == 0) return 0;
  const int e = std::max(std::ilogb(x), -14);
  return std::ldexp(std::nearbyint(std::ldexp(x, 10 - e)), e - 10);
}

struct Splat {
  double x, y, z, a, b, c, opacity, rgb[3];  // a, b, c: inverse covariance
  double power(double px, double py) const {
    const double dx = px - x, dy = py - y;
    return a * dx * dx + 2 * b * dx * dy + c * dy * dy;
  }
  // Does the ellipse power() <= limit reach the closed rectangle?
  bool touches(double limit, double x0, double y0, double x1, double y1) const {
    if (x >= x0 && x <= x1 && y >= y0 && y <= y1) return true;
    double best = INFINITY;
    for (double e : {x0, x1}) best = std::min(best, power(e, std::clamp(y - b / c * (e - x), y0, y1)));
    for (double e : {y0, y1}) best = std::min(best, power(std::clamp(x - b / a * (e - y), x0, x1), e));
    return best <= limit;
  }
};

void shBasis(double x, double y, double z, double out[15]) {
  const double v[15] = {-0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x,
      1.0925484305920792 * x * y, -1.0925484305920792 * y * z, 0.31539156525252005 * (3 * z * z - 1),
      -1.0925484305920792 * x * z, 0.5462742152960396 * (x * x - y * y),
      -0.5900435899266435 * y * (3 * x * x - y * y), 2.890611442640554 * x * y * z,
      -0.4570457994644658 * y * (5 * z * z - 1), 0.3731763325901154 * z * (5 * z * z - 3),
      -0.4570457994644658 * x * (5 * z * z - 1), 1.445305721320277 * z * (x * x - y * y),
      -0.5900435899266435 * x * (x * x - 3 * y * y)};
  std::copy(v, v + 15, out);
}

bool project(const HostModel& m, size_t i, const GpuCamera& cam, Splat& s) {
  const float *p = &m.xyz[i * 3], *q = &m.rotation[i * 4], *view = cam.view;
  double v[3];
  for (int r = 0; r < 3; ++r) v[r] = double(view[r]) * p[0] + view[4 + r] * p[1] + view[8 + r] * p[2] + view[12 + r];
  if (v[2] <= 0.2) return false;
  const double fx = cam.width / (2.0 * cam.tan_fovx), fy = cam.height / (2.0 * cam.tan_fovy), z = v[2];
  s.z = z;
  s.x = fx * v[0] / z + (cam.width - 1) / 2.0;
  s.y = fy * v[1] / z + (cam.height - 1) / 2.0;
  const double n = std::sqrt(double(q[0]) * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  const double w = q[0] / n, a = q[1] / n, b = q[2] / n, c = q[3] / n;
  const double R[3][3] = {{1 - 2 * (b * b + c * c), 2 * (a * b - w * c), 2 * (a * c + w * b)},
                          {2 * (a * b + w * c), 1 - 2 * (a * a + c * c), 2 * (b * c - w * a)},
                          {2 * (a * c - w * b), 2 * (b * c + w * a), 1 - 2 * (a * a + b * b)}};
  const double rx = std::clamp(v[0] / z, -1.3 * cam.tan_fovx, 1.3 * cam.tan_fovx);
  const double ry = std::clamp(v[1] / z, -1.3 * cam.tan_fovy, 1.3 * cam.tan_fovy);
  double xx = 0, xy = 0, yy = 0;
  for (int k = 0; k < 3; ++k) {
    double e[3];
    for (int r = 0; r < 3; ++r)
      e[r] = std::exp(double(m.scaling[i * 3 + k])) *
             (view[r] * R[0][k] + view[4 + r] * R[1][k] + view[8 + r] * R[2][k]);
    const double du = fx / z * (e[0] - rx * e[2]), dv = fy / z * (e[1] - ry * e[2]);
    xx += du * du; xy += du * dv; yy += dv * dv;
  }
  const double raw = std::max(1e-6, xx * yy - xy * xy);
  xx += 0.1; yy += 0.1;
  const double det = xx * yy - xy * xy, k = 0.5 * kLog2e;
  s.a = toHalf(yy / det * k) / k; s.b = toHalf(-xy / det * k) / k; s.c = toHalf(xx / det * k) / k;
  s.opacity = toHalf(std::sqrt(raw / det) / (1 + std::exp(-double(m.opacity[i]))));
  double d[3], length = 0, basis[15];
  for (int r = 0; r < 3; ++r) { d[r] = double(p[r]) - cam.campos[r]; length += d[r] * d[r]; }
  length = std::sqrt(length);
  shBasis(d[0] / length, d[1] / length, d[2] / length, basis);
  for (int ch = 0; ch < 3; ++ch) {
    double sum = 0.5 + 0.28209479177387814 * m.dc[i * 3 + ch];
    for (int j = 0; j < 15; ++j) sum += basis[j] * m.sh_rest[i * 45 + j * 3 + ch];
    s.rgb[ch] = toHalf(std::max(sum, 0.0));
  }
  return true;
}
}

std::vector<double> renderReference(const HostModel& model, const GpuCamera& cam, const float background[3]) {
  std::vector<Splat> splats;
  for (size_t i = 0; i < model.count; ++i) if (Splat s; project(model, i, cam, s)) splats.push_back(s);
  std::stable_sort(splats.begin(), splats.end(), [](const Splat& a, const Splat& b) { return a.z < b.z; });
  std::vector<double> out(size_t(cam.width) * cam.height * 3);
  for (int ty = 0; ty < cam.height; ty += 8)
    for (int tx = 0; tx < cam.width; tx += 16) {
      std::vector<const Splat*> tile;
      for (const Splat& s : splats) {
        const double limit = 2 / kLog2e * std::log2(s.opacity * 256);
        if (limit >= 0 && s.touches(limit, tx, ty, tx + 16, ty + 8)) tile.push_back(&s);
      }
      for (int y = ty; y < std::min(ty + 8, cam.height); ++y)
        for (int x = tx; x < std::min(tx + 16, cam.width); ++x) {
          double T = 1, *rgb = &out[(size_t(y) * cam.width + x) * 3];
          for (const Splat* s : tile) {
            if (T <= 1.0 / 8192) break;
            const double alpha = std::min(s->opacity, 255.0 / 256) * std::exp(-0.5 * s->power(x, y));
            if (alpha < 1.0 / 256) continue;
            for (int c = 0; c < 3; ++c) rgb[c] += T * alpha * s->rgb[c];
            T *= 1 - alpha;
          }
          for (int c = 0; c < 3; ++c) rgb[c] += T * background[c];
        }
    }
  return out;
}
}  // namespace igs
