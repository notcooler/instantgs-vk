// Compares the rasterizer with a brute-force double-precision CPU renderer, and its gradients with finite differences
// of that renderer.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include "raster/raster.h"
#include "train/packed.h"
using namespace igs;

namespace {
constexpr double kLog2e = 1.4426950408889634;
int fails = 0;
void expect(bool ok, const char* what) { if (!ok) { ++fails; printf("  FAIL: %s\n", what); } }

double toHalf(double x) {  // nearest binary16 value (normal range and subnormals)
  if (x == 0) return 0;
  const int e = std::max(std::ilogb(x), -14);
  return std::ldexp(std::nearbyint(std::ldexp(x, 10 - e)), e - 10);
}
double fromHalf(uint32_t h) {
  const int e = h >> 10 & 31, m = h & 1023;
  const double v = e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
  return h & 0x8000 ? -v : v;
}
uint32_t halfBits(double x) {
  if (x == 0) return 0;
  const double a = std::fabs(toHalf(x));
  const int e = std::max(std::ilogb(a), -14);
  const int m = int(std::ldexp(a, 10 - e));
  return (x < 0 ? 0x8000u : 0u) | (m >= 1024 ? uint32_t(e + 15) << 10 | uint32_t(m - 1024) : uint32_t(m));
}

struct Host { uint32_t n; std::vector<float> xyz, op, sc, rot, dc, rest; };

Host randomScene(uint32_t n, uint32_t seed, float scale_mean) {
  std::mt19937 r(seed);
  std::uniform_real_distribution<float> u(-1, 1);
  std::normal_distribution<float> g;
  Host h{n, {}, {}, {}, {}, {}, {}};
  for (uint32_t i = 0; i < n; ++i) {
    h.xyz.insert(h.xyz.end(), {u(r) * 1.6f, u(r) * 1.3f, u(r) * 1.5f});
    h.op.push_back(g(r) * 1.5f);
    for (int k = 0; k < 3; ++k) h.sc.push_back(scale_mean + 0.6f * g(r));
    for (int k = 0; k < 4; ++k) h.rot.push_back(g(r));
    for (int k = 0; k < 3; ++k) h.dc.push_back(g(r));
    for (int k = 0; k < 45; ++k) h.rest.push_back(0.12f * g(r));
  }
  return h;
}

GpuCamera orbit(float angle, int w, int h) {
  GpuCamera c{};
  const float cs = std::cos(angle), sn = std::sin(angle), dist = 4;
  const float R[3][3] = {{cs, 0, -sn}, {0, 1, 0}, {sn, 0, cs}};  // rows: world -> camera
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) c.view[j * 4 + i] = R[i][j];
  c.view[14] = dist; c.view[15] = 1;
  for (int j = 0; j < 3; ++j) c.campos[j] = -R[2][j] * dist;
  c.tan_fovx = 0.5f; c.tan_fovy = 0.5f * h / w; c.width = w; c.height = h;
  return c;
}

struct Splat { bool ok = false; double mx, my, a, b, c, op, rgb[3], z; };  // a, b, c: true conic (positive)

void shBasis(const double d[3], double o[15]) {
  const double x = d[0], y = d[1], z = d[2];
  const double v[15] = {-0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x,
      1.0925484305920792 * x * y, -1.0925484305920792 * y * z, 0.31539156525252005 * (3 * z * z - 1),
      -1.0925484305920792 * x * z, 0.5462742152960396 * (x * x - y * y), -0.5900435899266435 * y * (3 * x * x - y * y),
      2.890611442640554 * x * y * z, -0.4570457994644658 * y * (5 * z * z - 1),
      0.3731763325901154 * z * (5 * z * z - 3),
      -0.4570457994644658 * x * (5 * z * z - 1), 1.445305721320277 * z * (x * x - y * y),
      -0.5900435899266435 * x * (x * x - 3 * y * y)};
  std::copy(v, v + 15, o);
}

struct Params { double xyz[3], sc[3], rot[4]; };
Params paramsOf(const Host& h, uint32_t i) {
  Params p;
  for (int k = 0; k < 3; ++k) { p.xyz[k] = h.xyz[i * 3 + k]; p.sc[k] = h.sc[i * 3 + k]; }
  for (int k = 0; k < 4; ++k) p.rot[k] = h.rot[i * 4 + k];
  return p;
}

Splat project(const Host& h, uint32_t i, const Params& q, const GpuCamera& cam, int degree, bool halves) {
  Splat s;
  double pv[3];
  for (int r = 0; r < 3; ++r)
    pv[r] = cam.view[r] * q.xyz[0] + cam.view[4 + r] * q.xyz[1] + cam.view[8 + r] * q.xyz[2] + cam.view[12 + r];
  if (pv[2] <= 0.2) return s;
  const double fx = cam.width / (2.0 * cam.tan_fovx), fy = cam.height / (2.0 * cam.tan_fovy), z = pv[2];
  s.z = z;
  s.mx = fx * pv[0] / z + (cam.width - 1) / 2.0;
  s.my = fy * pv[1] / z + (cam.height - 1) / 2.0;
  double n = 0;
  for (double x : q.rot) n += x * x;
  n = std::sqrt(n);
  const double w = q.rot[0] / n, x = q.rot[1] / n, y = q.rot[2] / n, t = q.rot[3] / n;
  const double R[3][3] = {{1 - 2 * (y * y + t * t), 2 * (x * y - w * t), 2 * (x * t + w * y)},
      {2 * (x * y + w * t), 1 - 2 * (x * x + t * t), 2 * (y * t - w * x)},
      {2 * (x * t - w * y), 2 * (y * t + w * x), 1 - 2 * (x * x + y * y)}};
  const double rx = std::clamp(pv[0] / z, -1.3 * cam.tan_fovx, 1.3 * cam.tan_fovx);
  const double ry = std::clamp(pv[1] / z, -1.3 * cam.tan_fovy, 1.3 * cam.tan_fovy);
  double cov[3] = {};
  for (int k = 0; k < 3; ++k) {  // project each scaled axis
    double a[3];
    for (int r = 0; r < 3; ++r)
      a[r] = std::exp(q.sc[k]) * (cam.view[r] * R[0][k] + cam.view[4 + r] * R[1][k] + cam.view[8 + r] * R[2][k]);
    const double u = fx / z * (a[0] - rx * a[2]), v = fy / z * (a[1] - ry * a[2]);
    cov[0] += u * u; cov[1] += u * v; cov[2] += v * v;
  }
  const double raw = std::max(1e-6, cov[0] * cov[2] - cov[1] * cov[1]);
  cov[0] += 0.1; cov[2] += 0.1;
  const double det = cov[0] * cov[2] - cov[1] * cov[1];
  s.a = cov[2] / det; s.b = -cov[1] / det; s.c = cov[0] / det;
  s.op = 1 / (1 + std::exp(-double(h.op[i]))) * std::sqrt(raw / det);
  if (halves) {
    const double k = 0.5 * kLog2e;
    s.a = toHalf(s.a * k) / k; s.b = toHalf(s.b * k) / k; s.c = toHalf(s.c * k) / k; s.op = toHalf(s.op);
  }
  double d[3], len = 0, basis[15];
  for (int k = 0; k < 3; ++k) { d[k] = q.xyz[k] - cam.campos[k]; len += d[k] * d[k]; }
  for (double& e : d) e /= std::sqrt(len);
  shBasis(d, basis);
  for (int c = 0; c < 3; ++c) {
    double v = 0.5 + 0.28209479177387814 * h.dc[i * 3 + c];
    for (int k = 0; k < (degree + 1) * (degree + 1) - 1; ++k) v += basis[k] * h.rest[i * 45 + k * 3 + c];
    s.rgb[c] = std::max(v, 0.0);
    if (halves) s.rgb[c] = toHalf(s.rgb[c]);
  }
  s.ok = true;
  return s;
}

// Does the ellipse d^T conic d <= limit reach the closed tile rectangle?
bool tileTouched(const Splat& s, double limit, double x0, double y0, double x1, double y1) {
  if (s.mx >= x0 && s.mx <= x1 && s.my >= y0 && s.my <= y1) return true;
  auto f = [&](double x, double y) {
    const double dx = x - s.mx, dy = y - s.my;
    return s.a * dx * dx + 2 * s.b * dx * dy + s.c * dy * dy;
  };
  double best = 1e300;
  for (double x : {x0, x1}) best = std::min(best, f(x, std::clamp(s.my - s.b / s.c * (x - s.mx), y0, y1)));
  for (double y : {y0, y1}) best = std::min(best, f(std::clamp(s.mx - s.b / s.a * (y - s.my), x0, x1), y));
  return best <= limit;
}

using Lists = std::vector<std::vector<int>>;  // contributing splats of each pixel, front to back

Lists contributors(const std::vector<Splat>& s, const GpuCamera& cam, double mult) {
  std::vector<int> order;
  for (size_t i = 0; i < s.size(); ++i) if (s[i].ok) order.push_back(int(i));
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a].z < s[b].z; });
  Lists out(cam.width * cam.height);
  for (int ty = 0; ty * 8 < cam.height; ++ty)
    for (int tx = 0; tx * 16 < cam.width; ++tx) {
      std::vector<int> tile;
      for (int i : order) {
        const double limit = 2 / kLog2e * mult * std::log2(s[i].op * 256);
        if (limit >= 0 && tileTouched(s[i], limit, tx * 16, ty * 8, tx * 16 + 16, ty * 8 + 8)) tile.push_back(i);
      }
      for (int y = ty * 8; y < std::min(ty * 8 + 8, cam.height); ++y)
        for (int x = tx * 16; x < std::min(tx * 16 + 16, cam.width); ++x) {
          double T = 1;
          for (int i : tile) {
            if (T <= 1.0 / 8192) break;
            const Splat& q = s[i];
            const double dx = x - q.mx, dy = y - q.my, op = std::min(q.op, 255.0 / 256);
            const double a = op * std::exp(-0.5 * (q.a * dx * dx + 2 * q.b * dx * dy + q.c * dy * dy));
            if (a < 1.0 / 256) continue;
            out[y * cam.width + x].push_back(i);
            T *= 1 - a;
          }
        }
    }
  return out;
}

void shade(const std::vector<Splat>& s, const std::vector<int>& list, int x, int y, const float* bg, double rgb[3]) {
  double T = 1;
  rgb[0] = rgb[1] = rgb[2] = 0;
  for (int i : list) {
    const Splat& q = s[i];
    const double dx = x - q.mx, dy = y - q.my, op = std::min(q.op, 255.0 / 256);
    const double a = op * std::exp(-0.5 * (q.a * dx * dx + 2 * q.b * dx * dy + q.c * dy * dy));
    for (int c = 0; c < 3; ++c) rgb[c] += T * a * q.rgb[c];
    T *= 1 - a;
  }
  for (int c = 0; c < 3; ++c) rgb[c] += T * bg[c];
}

Model upload(Context& ctx, const Host& h) {
  Model m;
  m.count = m.capacity = h.n;
  m.g.xyz = ctx.bufferFrom(h.xyz); m.g.opacity = ctx.bufferFrom(h.op); m.g.scaling = ctx.bufferFrom(h.sc);
  m.g.rotation = ctx.bufferFrom(h.rot); m.g.dc = ctx.bufferFrom(h.dc); m.g.sh_rest = ctx.bufferFrom(h.rest);
  return m;
}

// Relative RMS difference; prints one line.
double compare(const char* name, const std::vector<double>& got, const std::vector<double>& want, double limit) {
  double e = 0, n = 0;
  for (size_t i = 0; i < got.size(); ++i) { e += (got[i] - want[i]) * (got[i] - want[i]); n += want[i] * want[i]; }
  const double r = std::sqrt(e / std::max(n, 1e-300));
  printf("  %-14s relative error %.2e (rms %.3g)\n", name, r, std::sqrt(n / got.size()));
  expect(r < limit, name);
  return r;
}

// Moves splats until no two are at nearly the same depth in any view: which one a GPU draws first then depends on how it
// rounds, and both orders are right.
void separateDepths(Host& h, const std::vector<GpuCamera>& cams) {
  for (int pass = 0; pass < 100; ++pass) {
    bool tied = false;
    for (const GpuCamera& c : cams) {
      std::vector<std::pair<double, uint32_t>> z;
      for (uint32_t i = 0; i < h.n; ++i) {
        const float* p = &h.xyz[i * 3];
        z.push_back({double(c.view[2]) * p[0] + double(c.view[6]) * p[1] + double(c.view[10]) * p[2] + c.view[14], i});
      }
      std::sort(z.begin(), z.end());
      for (size_t k = 1; k < z.size(); ++k)
        if (z[k].first - z[k - 1].first < 5e-6 * std::fabs(z[k].first)) {
          tied = true;
          for (int a = 0; a < 3; ++a) h.xyz[z[k].second * 3 + a] += 1e-3f * float(1 + (z[k].second + a + pass) % 5);
        }
    }
    if (!tied) return;
  }
  expect(false, "the scene has splats at the same depth");
}

void testForward(Context& ctx, const char* name, uint32_t n, float scale, int w, int h, int views, float mult,
                 int degree, bool packed = false) {
  printf("forward %s: %u gaussians, %dx%d, %d views, box %.2f\n", name, n, w, h, views, mult);
  Host host = randomScene(n, 7 + n, scale);
  std::vector<GpuCamera> cams;
  for (int v = 0; v < views; ++v) cams.push_back(orbit(0.8f * v, w, h));
  separateDepths(host, cams);
  std::vector<uint32_t> words(n * kPackedRestWords);
  if (packed) for (uint32_t i = 0; i < n; ++i) {  // the reference uses the decoded values
    packRest(&host.rest[i * 45], &words[i * kPackedRestWords]);
    unpackRest(&words[i * kPackedRestWords], &host.rest[i * 45]);
  }
  Model model = upload(ctx, host);
  if (packed) { model.packed = true; model.g.sh_rest = ctx.bufferFrom(words); }
  RasterInput in;
  in.model = &model; in.sh_degree = degree; in.compact_box_mult = mult; in.training = true; in.stats = true;
  in.background[0] = 0.3f; in.background[2] = 0.7f; in.extent = 3;
  in.cameras = cams;
  Rasterizer r(ctx);
  r.reserve(n, views, w, h, true);
  ctx.run([&](Cmd& c) { r.forward(c, in); });
  auto color = ctx.read<uint32_t>(r.frame().color, size_t(w) * h * views * 2);
  auto bits = ctx.read<uint32_t>(r.frame().visible, (n * views + 31) / 32);
  double worst = 0, sum = 0, off = 0;
  int bad = 0;
  size_t missing = 0;
  for (int v = 0; v < views; ++v) {
    std::vector<Splat> s;
    for (uint32_t i = 0; i < n; ++i) s.push_back(project(host, i, paramsOf(host, i), in.cameras[v], degree, true));
    const Lists lists = contributors(s, in.cameras[v], mult);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        double want[3];
        shade(s, lists[y * w + x], x, y, in.background, want);
        for (int i : lists[y * w + x]) {
          const uint32_t k = v * n + i;
          missing += !(bits[k >> 5] >> (k & 31) & 1);
        }
        const uint32_t* c = &color[(size_t(v) * h * w + y * w + x) * 2];
        const double got[3] = {fromHalf(c[0] & 0xffff), fromHalf(c[0] >> 16), fromHalf(c[1] & 0xffff)};
        double e = 0;
        for (int k = 0; k < 3; ++k) e = std::max(e, std::fabs(got[k] - want[k]));
        worst = std::max(worst, e); sum += e; bad += e > 5e-3;
        off += want[0];
      }
  }
  const double pixels = double(w) * h * views;
  printf("  mean abs error %.2e, max %.2e, pixels off by > 0.005: %d of %.0f, mean red %.3f\n", sum / pixels, worst, bad,
         pixels, off / pixels);
  // A pixel may differ by up to about 1/256 of a colour when a splat sits on the alpha cutoff.
  expect(sum / pixels < 5e-4 && worst < 2e-2, "image");
  expect(missing == 0, "a contributing splat is not marked visible");
}

void testBackward(Context& ctx, const float (&bg)[3], uint32_t n, int w, int h, int views, float scale,
                  float opacity) {
  const int degree = 3;
  printf("backward: %u gaussians, %dx%d, %d views, background %.1f %.1f %.1f\n", n, w, h, views, bg[0], bg[1], bg[2]);
  Host host = randomScene(n, 99, scale);
  for (float& o : host.op) o += opacity;
  Model model = upload(ctx, host);
  RasterInput in;
  in.model = &model; in.sh_degree = degree; in.training = true; in.stats = true; in.extent = 3;
  std::copy(bg, bg + 3, in.background);
  for (int v = 0; v < views; ++v) in.cameras.push_back(orbit(0.5f * v, w, h));
  Rasterizer r(ctx);
  r.reserve(n, views, w, h, true);
  // L = sum over pixels of weight . colour with smooth, sign-changing weights
  const auto weight = [&](int v, int x, int y, int c) { return toHalf(std::sin(0.13 * x + 0.21 * y + c + 2 * v)); };
  const float gs = pixelGradientScale(w * h);
  std::vector<uint32_t> pg;
  for (int v = 0; v < views; ++v) for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
    pg.push_back(halfBits(weight(v, x, y, 0) * gs) | halfBits(weight(v, x, y, 1) * gs) << 16);
    pg.push_back(halfBits(weight(v, x, y, 2) * gs));
  }
  ctx.upload(r.frame().pixel_grad, pg.data(), pg.size() * 4);
  const double gate = 0.9;
  Buffer chain = ctx.buffer(n * 40);
  ctx.run([&](Cmd& c) {
    r.forward(c, in);
    r.backward(c, in, true, float(gate));
    r.chainTest(c, chain);
  });
  const auto bits = ctx.read<uint32_t>(r.frame().visible, (n * views + 31) / 32);
  const auto grads = ctx.read<ProjGrad>(r.frame().grads, n * views);
  const auto gabs = ctx.read<float>(r.frame().grads_abs, n * views * 2);
  const auto cov = ctx.read<float>(r.frame().cov2d_depth, n * views * 5);
  const auto got_chain = ctx.read<float>(chain, n * 10);
  const auto clamped = ctx.read<uint8_t>(r.frame().clamped, n * views);
  {  // the shader variant without statistics and absolute gradients
    in.stats = false;
    ctx.run([&](Cmd& c) { r.forward(c, in); r.backward(c, in, false, float(gate)); });
    const auto plain = ctx.read<ProjGrad>(r.frame().grads, n * views);
    std::vector<double> a, b;
    for (uint32_t k = 0; k < n * views; ++k) if (bits[k >> 5] >> (k & 31) & 1)
      for (int q = 0; q < 9; ++q) {
        a.push_back(reinterpret_cast<const float*>(&plain[k])[q]);
        b.push_back(reinterpret_cast<const float*>(&grads[k])[q]);
      }
    compare("without stats", a, b, 1e-5);
  }

  size_t deepest = 0;
  std::vector<double> got[4], want[4], gc[3], wc[3], ga, wa;
  std::vector<double> chain_want(n * 10);
  int flag_errors = 0, flags = 0, clamps = 0;
  for (int v = 0; v < views; ++v) {
    const GpuCamera& cam = in.cameras[v];
    std::vector<Splat> s;
    for (uint32_t i = 0; i < n; ++i) s.push_back(project(host, i, paramsOf(host, i), cam, degree, true));
    const Lists lists = contributors(s, cam, 1);
    for (auto& l : lists) deepest = std::max(deepest, l.size());
    // Pixels of each splat, so a perturbed splat only needs those (membership frozen).
    std::vector<std::vector<int>> pixels(n);
    for (int p = 0; p < w * h; ++p) for (int i : lists[p]) pixels[i].push_back(p);
    const auto loss = [&](const std::vector<Splat>& q, int i) {
      double L = 0, rgb[3];
      for (int p : pixels[i]) {
        shade(q, lists[p], p % w, p / w, bg, rgb);
        for (int c = 0; c < 3; ++c) L += rgb[c] * weight(v, p % w, p / w, c);
      }
      return L;
    };
    std::vector<double> flag(n, 0);
    for (int p = 0; p < w * h; ++p) {
      double T = 1;
      for (int i : lists[p]) {
        if (T > gate) flag[i] = 1;
        const double dx = p % w - s[i].mx, dy = p / w - s[i].my;
        T *= 1 - std::min(s[i].op, 255.0 / 256) *
                     std::exp(-0.5 * (s[i].a * dx * dx + 2 * s[i].b * dx * dy + s[i].c * dy * dy));
      }
    }
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t k = v * n + i;
      if (!(bits[k >> 5] >> (k & 31) & 1)) continue;
      if (!pixels[i].empty()) clamps += clamped[k] != 0;
      flags += flag[i] != 0;
      flag_errors += cov[k * 5 + 4] != float(flag[i]);
      const auto fd = [&](double Splat::* field, double e) {
        std::vector<Splat> q = s;
        q[i].*field += e; const double hi = loss(q, i);
        q[i].*field -= 2 * e;
        return (hi - loss(q, i)) / (2 * e);
      };
      const ProjGrad& g = grads[k];
      for (auto [slot, a, b] : {std::tuple{0, double(g.mean[0]), fd(&Splat::mx, 1e-4)},
               {0, double(g.mean[1]), fd(&Splat::my, 1e-4)}, {1, double(g.conic[0]), fd(&Splat::a, 1e-6)},
               {1, 2.0 * g.conic[1], fd(&Splat::b, 1e-6)}, {1, double(g.conic[2]), fd(&Splat::c, 1e-6)}}) {
        got[slot].push_back(a); want[slot].push_back(b);
      }
      // d min(op, 255/256) passes through, as upstream
      if (s[i].op < 0.995) { got[2].push_back(g.opacity); want[2].push_back(fd(&Splat::op, 1e-6)); }
      for (int c = 0; c < 3; ++c) {
        std::vector<Splat> q = s;
        q[i].rgb[c] += 1e-3; const double hi = loss(q, i);
        q[i].rgb[c] -= 2e-3;
        got[3].push_back(g.color[c]); want[3].push_back((hi - loss(q, i)) / 2e-3);
      }
      // sum over pixels of |dL/dmean of that pixel|
      double ax = 0, ay = 0;
      for (int p : pixels[i]) {
        double d[2];
        int o = 0;
        for (auto f : {&Splat::mx, &Splat::my}) {
          std::vector<Splat> q = s;
          double a[3], b[3];
          q[i].*f += 1e-4; shade(q, lists[p], p % w, p / w, bg, a);
          q[i].*f -= 2e-4; shade(q, lists[p], p % w, p / w, bg, b);
          d[o] = 0;
          for (int c = 0; c < 3; ++c) d[o] += (a[c] - b[c]) / 2e-4 * weight(v, p % w, p / w, c);
          ++o;
        }
        ax += std::fabs(d[0]); ay += std::fabs(d[1]);
      }
      ga.push_back(gabs[k * 2]); wa.push_back(ax);
      ga.push_back(gabs[k * 2 + 1]); wa.push_back(ay);
      // Through the projection to the model parameters. The filtered opacity is held constant, as upstream does.
      for (int q = 0; q < 10; ++q) {
        double L[2];
        for (int side = 0; side < 2; ++side) {
          Params pr = paramsOf(host, i);
          (q < 3 ? pr.xyz[q] : q < 6 ? pr.sc[q - 3] : pr.rot[q - 6]) += side ? -1e-5 : 1e-5;
          std::vector<Splat> t = s;
          t[i] = project(host, i, pr, cam, degree, false);
          t[i].op = s[i].op;
          L[side] = loss(t, i);
        }
        chain_want[i * 10 + q] += (L[0] - L[1]) / 2e-5;
      }
    }
  }
  compare("mean", got[0], want[0], 1e-2);
  compare("conic", got[1], want[1], 1e-2);
  compare("opacity", got[2], want[2], 1e-2);
  compare("colour", got[3], want[3], 1e-2);
  compare("abs mean", ga, wa, 1e-2);
  const char* names[] = {"xyz", "log scale", "quaternion"};
  for (uint32_t i = 0; i < n; ++i) for (int q = 0; q < 10; ++q) {
    const int slot = q < 3 ? 0 : q < 6 ? 1 : 2;
    gc[slot].push_back(got_chain[i * 10 + q]); wc[slot].push_back(chain_want[i * 10 + q]);
  }
  for (int k = 0; k < 3; ++k) compare(names[k], gc[k], wc[k], 2e-2);
  printf("  max-T flags: %d set, %d mismatches; %d splats with clamped colour; deepest pixel %zu\n", flags, flag_errors,
         clamps, deepest);
  expect(flag_errors == 0, "max-T flags");
}

void testOverflow(Context& ctx) {
  printf("overflow\n");
  const uint32_t n = 60000;
  Host host = randomScene(n, 5, -3.0f);
  Model model = upload(ctx, host);
  RasterInput in;
  in.model = &model; in.training = true; in.background[1] = 0.5f; in.extent = 3;
  for (int v = 0; v < 2; ++v) in.cameras.push_back(orbit(0.4f * v, 640, 480));
  Rasterizer r(ctx);
  // Reserved for a tiny draw first, so the capacity is the minimum.
  r.reserve(1, 1, 16, 8, true);
  const uint32_t cap = r.pairCapacity();
  for (uint32_t step : {11u, 12u}) {
    in.step = step;
    ctx.run([&](Cmd& c) { r.forward(c, in); r.backward(c, in, false, 0.9f); });
  }
  Gate g = ctx.read<Gate>(r.gate(), 1)[0];
  printf("  capacity %u, needed %u, overflow %u at step %u\n", cap, g.pairs, g.overflow, g.step);
  expect(g.overflow == 1 && g.step == 11 && g.pairs > cap, "gate latches the first step");
  auto c0 = ctx.read<uint32_t>(r.frame().color, 2);
  expect(fromHalf(c0[0] >> 16) == 0.5 && (c0[0] & 0xffff) == 0, "an overflowing draw shows the background");
  r.growPairs(g.pairs);
  expect(r.pairCapacity() >= g.pairs, "growth");
  in.step = 13;
  ctx.run([&](Cmd& c) { r.clearGate(c); r.forward(c, in); });
  Gate g2 = ctx.read<Gate>(r.gate(), 1)[0];
  expect(!g2.overflow && g2.pairs == g.pairs, "replay fits");
  // The render helper grows by itself and gives the same picture.
  RasterInput one = in;
  one.cameras.resize(1); one.training = false;
  Rasterizer fresh(ctx);
  fresh.reserve(1, 1, 16, 8, false);
  const auto a = r.renderRgb8(one), b = fresh.renderRgb8(one);
  auto color = ctx.read<uint32_t>(r.frame().color, 640 * 480 * 2);
  int wrong = 0;
  for (int i = 0; i < 640 * 480; ++i)
    wrong += std::abs(int(a[i * 3]) - int(std::clamp(fromHalf(color[i * 2] & 0xffff), 0.0, 1.0) * 255 + 0.5)) > 0;
  expect(a == b && wrong == 0, "renderRgb8");
}
}  // namespace

int main() {
  Context ctx;
  printf("%s, float atomics: %d\n", ctx.device_name.c_str(), ctx.float_atomics);
  testForward(ctx, "small splats", 3000, -3.5f, 150, 101, 3, 1.0f, 3);
  testForward(ctx, "packed SH", 1000, -3.0f, 150, 101, 2, 1.0f, 3, true);
  testForward(ctx, "large splats", 300, -1.0f, 200, 133, 1, 1.0f, 2);
  testForward(ctx, "compact box", 2000, -2.8f, 160, 96, 2, 0.25f, 0);
  testForward(ctx, "huge splats", 40, 0.5f, 640, 480, 1, 0.7f, 1);
  testBackward(ctx, {0, 0, 0}, 40, 57, 43, 3, -2.0f, 0);
  testBackward(ctx, {1, 0.5f, 0.2f}, 40, 57, 43, 3, -2.0f, 0);
  testBackward(ctx, {0, 0, 0}, 300, 33, 17, 1, -0.5f, -3);  // more than two fetch rounds per tile
  testOverflow(ctx);
  printf("raster: %s\n", fails ? "FAIL" : "ok");
  return fails != 0;
}
