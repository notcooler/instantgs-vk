#include "data/dataset.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <set>
#include <stdexcept>
#include "data/json.h"
#include "data/options.h"
#include "data/ply.h"
#include "train/packed.h"

namespace igs {
namespace fs = std::filesystem;
namespace {

struct Reader {
  std::string data, path;
  size_t at = 0;
  explicit Reader(const std::string& p) : data(readTextFile(p)), path(p) {}
  void need(size_t n) const {
    if (n > data.size() - at) throw std::runtime_error(path + ": file is truncated");
  }
  template <class T> T get() { need(sizeof(T)); T v; memcpy(&v, data.data() + at, sizeof v); at += sizeof v; return v; }
  void skip(uint64_t count, size_t size) {
    if (count > data.size() / size) throw std::runtime_error(path + ": file is truncated");
    need(count * size);
    at += count * size;
  }
};

struct Intrinsics { std::string model; int width, height; std::vector<double> params; };

std::map<int, Intrinsics> readIntrinsics(const std::string& path) {
  static const std::pair<const char*, int> models[] = {
      {"SIMPLE_PINHOLE", 3}, {"PINHOLE", 4}, {"SIMPLE_RADIAL", 4}, {"RADIAL", 5}, {"OPENCV", 8}, {"OPENCV_FISHEYE", 8},
      {"FULL_OPENCV", 12}, {"FOV", 5}, {"SIMPLE_RADIAL_FISHEYE", 4}, {"RADIAL_FISHEYE", 5}, {"THIN_PRISM_FISHEYE", 12}};
  Reader r(path);
  std::map<int, Intrinsics> cameras;
  for (uint64_t n = r.get<uint64_t>(); n--;) {
    const int id = r.get<int32_t>(), model = r.get<int32_t>();
    const uint64_t width = r.get<uint64_t>(), height = r.get<uint64_t>();
    if (model < 0 || model >= int(std::size(models)))
      throw std::runtime_error(path + ": camera model must be PINHOLE or SIMPLE_PINHOLE, got model id " +
                               std::to_string(model));
    Intrinsics c{models[model].first, int(width), int(height), {}};
    for (int k = 0; k < models[model].second; ++k) c.params.push_back(r.get<double>());
    cameras[id] = std::move(c);
  }
  return cameras;
}

std::array<double, 9> inverse3(const std::array<double, 9>& m) {
  const auto cof = [&](int a, int b, int c, int d) { return m[a] * m[d] - m[b] * m[c]; };
  const double c0 = cof(4, 5, 7, 8), c1 = cof(5, 3, 8, 6), c2 = cof(3, 4, 6, 7);
  const double d = 1.0 / (m[0] * c0 + m[1] * c1 + m[2] * c2);
  return {c0 * d, cof(2, 1, 8, 7) * d, cof(1, 2, 4, 5) * d, c1 * d, cof(0, 2, 6, 8) * d, cof(2, 0, 5, 3) * d,
          c2 * d, cof(1, 0, 7, 6) * d, cof(0, 1, 3, 4) * d};
}

std::array<double, 9> transposed(const std::array<double, 9>& m) {
  return {m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]};
}

// Rotation and position of the camera-to-world matrix, the inverse of [R^T | T].
std::pair<std::array<double, 9>, std::array<double, 3>> cameraToWorld(const CameraInfo& c) {
  const auto r = inverse3(transposed(c.R));
  std::array<double, 3> p;
  for (int i = 0; i < 3; ++i) p[i] = -(r[i * 3] * c.T[0] + r[i * 3 + 1] * c.T[1] + r[i * 3 + 2] * c.T[2]);
  return {r, p};
}

double sceneRadius(const SceneInfo& s) {
  std::vector<std::array<float, 3>> centers;
  double mean[3] = {};
  for (int i : s.train) {
    const auto p = cameraToWorld(s.cameras[i]).second;
    centers.push_back({float(p[0]), float(p[1]), float(p[2])});
    for (int k = 0; k < 3; ++k) mean[k] += centers.back()[k];
  }
  if (centers.empty()) throw std::runtime_error("scene has no training cameras");
  for (double& m : mean) m /= double(centers.size());
  const auto farthest = [&](const float* p, size_t n) {
    double best = 0;
    for (size_t i = 0; i < n; ++i, p += 3)
      best = std::max(best, std::hypot(p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]));
    return double(float(best * 1.1));
  };
  const double radius = farthest(centers[0].data(), centers.size());
  return radius > 0 || !s.points.size() ? radius : farthest(s.points.xyz.data(), s.points.size());
}

PlyElement pointVertices(const float* xyz, const uint8_t* rgb, size_t count) {
  PlyElement e = plyVertices(count, {{"x", kPlyFloat}, {"y", kPlyFloat}, {"z", kPlyFloat}, {"nx", kPlyFloat},
      {"ny", kPlyFloat}, {"nz", kPlyFloat}, {"red", kPlyUchar}, {"green", kPlyUchar}, {"blue", kPlyUchar}});
  for (size_t i = 0; i < count; ++i) {
    memcpy(&e.data[i * e.stride], xyz + i * 3, 12);
    memcpy(&e.data[i * e.stride + 24], rgb + i * 3, 3);
  }
  return e;
}

PointCloud readPoints(const std::string& sparse, std::string& ply_path) {
  PointCloud out;
  if (!fs::exists(ply_path)) {
    printf("Converting points3D.bin to points3D.ply (first load of this scene)\n");
    Reader r(sparse + "/points3D.bin");
    std::vector<float> xyz;
    std::vector<uint8_t> rgb;
    for (uint64_t n = r.get<uint64_t>(); n--;) {
      r.get<uint64_t>();
      for (int k = 0; k < 3; ++k) xyz.push_back(float(r.get<double>()));
      for (int k = 0; k < 3; ++k) rgb.push_back(r.get<uint8_t>());
      r.get<double>();
      r.skip(r.get<uint64_t>(), 8);
    }
    if (!writePly(ply_path, {pointVertices(xyz.data(), rgb.data(), xyz.size() / 3)}, true)) {
      printf("Training without the points3D.ply cache: cannot write %s\n", ply_path.c_str());
      ply_path.clear();
      for (uint8_t c : rgb) out.rgb.push_back(float(c / 255.0));
      out.xyz = std::move(xyz);
      return out;
    }
  }
  const PlyFile file = readPly(ply_path);
  const PlyElement* v = file.find("vertex");
  if (!v) throw std::runtime_error(ply_path + ": no vertex element");
  const PlyProperty* p[6];
  const char* names[] = {"x", "y", "z", "red", "green", "blue"};
  for (int k = 0; k < 6; ++k)
    if (!(p[k] = v->property(names[k]))) throw std::runtime_error(ply_path + ": vertex has no property " + names[k]);
  out.xyz.resize(v->count * 3);
  out.rgb.resize(v->count * 3);
  for (size_t i = 0; i < v->count; ++i)
    for (int k = 0; k < 3; ++k) {
      out.xyz[i * 3 + k] = float(v->value(i, *p[k]));
      out.rgb[i * 3 + k] = float(v->value(i, *p[k + 3]) / 255.0);
    }
  return out;
}

// The lens with the smallest zoom, from 1, whose undistorted image lies inside the file.
Lens lensOf(const Intrinsics& in, const std::string& path) {
  const auto& p = in.params;
  Lens l;
  l.active = true;
  l.width = in.width; l.height = in.height;
  if (in.model == "OPENCV") {
    l.fx = p[0]; l.fy = p[1]; l.cx = p[2]; l.cy = p[3]; l.k1 = p[4]; l.k2 = p[5]; l.p1 = p[6]; l.p2 = p[7];
  } else {
    l.fx = l.fy = p[0]; l.cx = p[1]; l.cy = p[2]; l.k1 = p[3];
    if (in.model == "RADIAL") l.k2 = p[4];
  }
  const auto inside = [&](double u, double v) {
    const auto [x, y] = l.source(u, v);
    return x >= 0 && y >= 0 && x <= l.width && y <= l.height;
  };
  constexpr int kSteps = 256;
  for (; l.zoom < 2; l.zoom *= 1.0005) {
    bool ok = true;
    for (int i = 0; i <= kSteps && ok; ++i) {
      const double u = double(l.width) * i / kSteps, v = double(l.height) * i / kSteps;
      ok = inside(u, 0) && inside(u, l.height) && inside(0, v) && inside(l.width, v);
    }
    if (ok) return l;
  }
  throw std::runtime_error(path + ": the lens distortion is too strong; undistort the images first");
}

Json loadJson(const std::string& path) {
  return fs::is_regular_file(path) ? Json::parse(readTextFile(path)) : Json::object();
}

}  // namespace

SceneInfo readColmapScene(const std::string& path, const std::string& images, bool eval, bool need_points) {
  std::string sparse = path + "/sparse";
  if (fs::exists(sparse + "/0/images.bin")) sparse += "/0";
  const std::string cameras_path = sparse + "/cameras.bin", images_path = sparse + "/images.bin";
  const std::string folder = (fs::path(path) / images).string();
  SceneInfo s;
  Reader r(images_path);
  const uint64_t count = r.get<uint64_t>();
  const auto intrinsics = readIntrinsics(cameras_path);
  std::set<std::string> stems;
  for (uint64_t i = 0; i < count; ++i) {
    r.get<int32_t>();
    double q[4];
    for (double& v : q) v = r.get<double>();
    CameraInfo c;
    for (double& v : c.T) v = r.get<double>();
    const int camera = r.get<int32_t>();
    const size_t end = r.data.find('\0', r.at);
    if (end == std::string::npos) throw std::runtime_error(images_path + ": file is truncated");
    const std::string name = r.data.substr(r.at, end - r.at);
    r.at = end + 1;
    r.skip(r.get<uint64_t>(), 24);
    // Folders below the image folder are fine; anything that could lead out of it is not.
    bool inside = !name.empty() && name.find_first_of("\\:") == std::string::npos;
    for (size_t at = 0; inside && at <= name.size();) {
      const size_t slash = std::min(name.find('/', at), name.size());
      const std::string part = name.substr(at, slash - at);
      inside = !part.empty() && part != "." && part != "..";
      at = slash + 1;
    }
    if (!inside)
      throw std::runtime_error(images_path + ": image name must be a relative path below the image folder, got '" +
                               name + "'");
    const auto found = intrinsics.find(camera);
    if (found == intrinsics.end())
      throw std::runtime_error(cameras_path + ": no camera " + std::to_string(camera) + " for image " + name);
    const Intrinsics& in = found->second;
    const bool pinhole = in.model == "SIMPLE_PINHOLE" || in.model == "PINHOLE";
    if (!pinhole && in.model != "OPENCV" && in.model != "RADIAL" && in.model != "SIMPLE_RADIAL")
      throw std::runtime_error(cameras_path + ": camera model must be PINHOLE, SIMPLE_PINHOLE, SIMPLE_RADIAL, RADIAL or "
                               "OPENCV, got " + in.model + "; undistort the images first");
    if (!pinhole) c.lens = lensOf(in, cameras_path);
    const auto [w, x, y, z] = q;
    c.R = transposed({1 - 2 * (y * y) - 2 * (z * z), 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y,
                      2 * x * y + 2 * w * z, 1 - 2 * (x * x) - 2 * (z * z), 2 * y * z - 2 * w * x,
                      2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * (x * x) - 2 * (y * y)});
    c.width = in.width;
    c.height = in.height;
    const bool two_focals = in.model == "PINHOLE" || in.model == "OPENCV";
    c.fovx = 2 * std::atan(in.width / (2 * in.params[0] * c.lens.zoom));
    c.fovy = 2 * std::atan(in.height / (2 * in.params[two_focals ? 1 : 0] * c.lens.zoom));
    c.image_path = folder + "/" + name;
    const size_t file = name.rfind('/') + 1, dot = name.rfind('.');  // no slash: npos + 1 = 0
    c.name = dot == std::string::npos || dot < file || name.find_first_not_of('.', file) > dot ? name
                                                                                             : name.substr(0, dot);
    if (!stems.insert(c.name).second)
      throw std::runtime_error(folder + ": image name stems must be unique, got several images named '" + c.name + "'");
    s.cameras.push_back(std::move(c));
  }
  std::vector<int> rows(s.cameras.size());
  std::iota(rows.begin(), rows.end(), 0);
  std::sort(rows.begin(), rows.end(), [&](int a, int b) { return s.cameras[a].name < s.cameras[b].name; });
  for (size_t i = 0; i < rows.size(); ++i) (eval && i % 8 == 0 ? s.test : s.train).push_back(rows[i]);
  if (need_points) {
    s.ply_path = sparse + "/points3D.ply";
    s.points = readPoints(sparse, s.ply_path);
  }
  s.radius = sceneRadius(s);
  if (!need_points && !(s.radius > 0))
    throw std::runtime_error(path + ": training camera positions must be at least 2, got 1");
  return s;
}

GpuCamera gpuCamera(const CameraInfo& c, int width, int height) {
  GpuCamera g{};
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) g.view[col * 4 + row] = float(c.R[col * 3 + row]);  // R^T
    g.view[12 + row] = float(c.T[row]);
    g.campos[row] = float(-(c.R[row * 3] * c.T[0] + c.R[row * 3 + 1] * c.T[1] + c.R[row * 3 + 2] * c.T[2]));
  }
  g.view[15] = 1;
  g.tan_fovx = float(std::tan(c.fovx / 2));
  g.tan_fovy = float(std::tan(c.fovy / 2));
  g.width = width;
  g.height = height;
  return g;
}

void uploadModel(Context& ctx, const HostModel& h, Model& model) {
  model = Model{};
  model.count = model.capacity = uint32_t(h.count);
  ctx.allocateTogether({{&model.g.xyz, h.xyz.size() * 4}, {&model.g.opacity, h.opacity.size() * 4},
                        {&model.g.scaling, h.scaling.size() * 4}, {&model.g.dc, h.dc.size() * 4}});
  const auto put = [&](const std::vector<float>& v, Buffer& b) {
    const size_t bytes = v.size() * 4, chunk = size_t(64) << 20;
    if (!b) b = ctx.buffer(bytes);
    for (size_t at = 0; at < bytes; at += chunk)
      ctx.upload(b, reinterpret_cast<const char*>(v.data()) + at, std::min(chunk, bytes - at), at);
  };
  put(h.xyz, model.g.xyz);
  put(h.opacity, model.g.opacity);
  put(h.scaling, model.g.scaling);
  put(h.rotation, model.g.rotation);
  put(h.dc, model.g.dc);
  put(h.sh_rest, model.g.sh_rest);
}

HostModel downloadModel(Context& ctx, const Model& model) { return downloadModel(ctx, model, 0, model.count); }

HostModel downloadModel(Context& ctx, const Model& model, size_t begin, size_t count) {
  HostModel h;
  h.count = count;
  const auto get = [&](const Buffer& b, std::vector<float>& v, size_t width) {
    v.resize(h.count * width);
    const size_t bytes = v.size() * 4, chunk = size_t(64) << 20;
    for (size_t at = 0; at < bytes; at += chunk)
      ctx.download(b, reinterpret_cast<char*>(v.data()) + at, std::min(chunk, bytes - at), begin * width * 4 + at);
  };
  get(model.g.xyz, h.xyz, 3);
  get(model.g.opacity, h.opacity, 1);
  get(model.g.scaling, h.scaling, 3);
  get(model.g.rotation, h.rotation, 4);
  get(model.g.dc, h.dc, 3);
  if (!model.packed) {
    get(model.g.sh_rest, h.sh_rest, kShRest);
    return h;
  }
  const auto words = ctx.read<uint32_t>(model.g.sh_rest, h.count * kPackedRestWords,
                                        begin * kPackedRestWords * 4);
  h.sh_rest.resize(h.count * kShRest);
  for (size_t i = 0; i < h.count; ++i) unpackRest(&words[i * kPackedRestWords], &h.sh_rest[i * kShRest]);
  return h;
}

// ---- Python's random ----

PyRandom::PyRandom(uint64_t seed) {
  uint32_t key[2] = {uint32_t(seed), uint32_t(seed >> 32)};
  const int length = key[1] ? 2 : 1;
  state[0] = 19650218u;
  for (int i = 1; i < 624; ++i) state[i] = 1812433253u * (state[i - 1] ^ (state[i - 1] >> 30)) + uint32_t(i);
  int i = 1, j = 0;
  const auto advance = [&] { if (++i >= 624) { state[0] = state[623]; i = 1; } };
  for (int k = 624; k; --k) {
    state[i] = (state[i] ^ ((state[i - 1] ^ (state[i - 1] >> 30)) * 1664525u)) + key[j] + uint32_t(j);
    advance();
    if (++j >= length) j = 0;
  }
  for (int k = 623; k; --k) {
    state[i] = (state[i] ^ ((state[i - 1] ^ (state[i - 1] >> 30)) * 1566083941u)) - uint32_t(i);
    advance();
  }
  state[0] = 0x80000000u;
}

uint32_t PyRandom::bits32() {
  if (index >= 624) {
    for (int k = 0; k < 624; ++k) {
      const uint32_t y = (state[k] & 0x80000000u) | (state[(k + 1) % 624] & 0x7fffffffu);
      state[k] = state[(k + 397) % 624] ^ (y >> 1) ^ (y & 1 ? 0x9908b0dfu : 0u);
    }
    index = 0;
  }
  uint32_t y = state[index++];
  y ^= y >> 11;
  y ^= (y << 7) & 0x9d2c5680u;
  y ^= (y << 15) & 0xefc60000u;
  return y ^ (y >> 18);
}

uint32_t PyRandom::below(uint32_t n) {
  int bits = 0;
  while (bits < 32 && n >> bits) ++bits;
  uint32_t r;
  do r = bits32() >> (32 - bits); while (r >= n);
  return r;
}

void PyRandom::shuffle(std::vector<int>& v) {
  for (size_t i = v.size(); i-- > 1;) std::swap(v[i], v[below(uint32_t(i + 1))]);
}

std::vector<std::vector<int>> sampleCameraBatches(const std::vector<int>& shapes, const CompiledSchedule& s,
                                                  int iterations, PyRandom& rng) {
  std::vector<int> rows(shapes.size());
  std::iota(rows.begin(), rows.end(), 0);
  if (rows.empty()) throw std::runtime_error("no training cameras to sample");
  std::vector<int> stack(rows.rbegin(), rows.rend());
  const auto shuffled = [&] {
    auto v = rows;
    rng.shuffle(v);
    std::reverse(v.begin(), v.end());
    return v;
  };
  std::map<int, size_t> counts;
  for (int shape : shapes) ++counts[shape];
  std::vector<std::vector<int>> batches(std::max(iterations, 1));
  for (int iteration = 1; iteration < iterations; ++iteration) {
    auto& batch = batches[iteration];
    const size_t size = size_t(s.settings.at(iteration).batch_size);
    while (batch.size() < size) {
      if (stack.empty()) stack = shuffled();
      if (batch.empty()) {
        batch.push_back(stack.back());
        stack.pop_back();
        continue;
      }
      const int shape = shapes[batch[0]];
      if (batch.size() == counts[shape]) break;
      size_t j = stack.size();
      while (j-- > 0)
        if (shapes[stack[j]] == shape && std::find(batch.begin(), batch.end(), stack[j]) == batch.end()) break;
      if (j == size_t(-1)) {
        const auto more = shuffled();
        stack.insert(stack.begin(), more.begin(), more.end());
        continue;
      }
      batch.push_back(stack[j]);
      stack[j] = stack.back();
      stack.pop_back();
    }
  }
  return batches;
}

// ---- model folder ----

void writeConfig(const TrainOptions& o) {
  Json j = Json::object();
  for (auto& spec : optionSpecs())
    std::visit([&](auto member) {
      const auto& v = o.*member;
      using T = std::decay_t<decltype(v)>;
      Json& f = j[spec.name];
      if constexpr (std::is_same_v<T, int>) f = Json::of((long long)v);
      else if constexpr (std::is_same_v<T, std::vector<int>>) {
        f = Json::array();
        for (int x : v) f.items.push_back(Json::of((long long)x));
      } else if constexpr (std::is_same_v<T, std::vector<double>>) {
        f = Json::array();
        for (double x : v) f.items.push_back(Json::of(x));
      } else f = Json::of(v);
    }, spec.member);
  fs::create_directories(o.model_path);
  replaceTextFile(o.model_path + "/config.json", j.dump(2));
}

TrainOptions readConfig(const std::string& model_path) {
  const std::string path = (fs::path(model_path) / "config.json").string();
  const Json j = Json::parse(readTextFile(path));
  TrainOptions o;
  for (auto& spec : optionSpecs()) {
    const Json* f = j.find(spec.name);
    if (!f) continue;
    std::visit([&](auto member) {
      auto& v = o.*member;
      using T = std::decay_t<decltype(v)>;
      if constexpr (std::is_same_v<T, bool>) v = f->number() != 0;
      else if constexpr (std::is_same_v<T, std::string>) v = f->text;
      else if constexpr (std::is_same_v<T, std::vector<int>> || std::is_same_v<T, std::vector<double>>) {
        v.clear();
        for (auto& x : f->items) v.push_back(typename T::value_type(x.number()));
      } else v = T(f->number());
    }, spec.member);
  }
  return o;
}

void writeCamerasJson(const std::string& model_path, const SceneInfo& s) {
  // Test views first, each split sorted by name, whatever order the indices have been shuffled into.
  std::vector<int> rows = s.test, train = s.train;
  const auto by_name = [&](int a, int b) { return s.cameras[a].name < s.cameras[b].name; };
  std::sort(rows.begin(), rows.end(), by_name);
  std::sort(train.begin(), train.end(), by_name);
  rows.insert(rows.end(), train.begin(), train.end());
  Json out = Json::array();
  for (size_t id = 0; id < rows.size(); ++id) {
    const CameraInfo& c = s.cameras[rows[id]];
    const auto [r, p] = cameraToWorld(c);
    Json j = Json::object();
    j["id"] = Json::of((long long)id);
    j["img_name"] = Json::of(c.name);
    j["width"] = Json::of((long long)c.width);
    j["height"] = Json::of((long long)c.height);
    Json position = Json::array(), rotation = Json::array();
    for (int i = 0; i < 3; ++i) {
      position.items.push_back(Json::of(p[i]));
      Json row = Json::array();
      for (int k = 0; k < 3; ++k) row.items.push_back(Json::of(r[i * 3 + k]));
      rotation.items.push_back(std::move(row));
    }
    j["position"] = std::move(position);
    j["rotation"] = std::move(rotation);
    j["fy"] = Json::of(c.height / (2 * std::tan(c.fovy / 2)));
    j["fx"] = Json::of(c.width / (2 * std::tan(c.fovx / 2)));
    out.items.push_back(std::move(j));
  }
  replaceTextFile(model_path + "/cameras.json", out.dump());
}

void writeInputPly(const std::string& model_path, const SceneInfo& s) {
  const std::string path = model_path + "/input.ply";
  if (!s.ply_path.empty()) {
    fs::copy_file(s.ply_path, path, fs::copy_options::overwrite_existing);
    return;
  }
  std::vector<uint8_t> rgb;
  for (float c : s.points.rgb) rgb.push_back(uint8_t(std::nearbyint(c * 255.0)));
  if (!writePly(path, {pointVertices(s.points.xyz.data(), rgb.data(), s.points.size())}, false))
    throw std::runtime_error("cannot write " + path);
}

std::string pointCloudPath(const std::string& model_path, int iteration) {
  return model_path + "/point_cloud/iteration_" + std::to_string(iteration) + "/point_cloud.ply";
}

int findMaxIteration(const std::string& model_path) {
  const std::string root = model_path + "/point_cloud", prefix = "iteration_";
  int best = -1;
  if (fs::is_directory(root))
    for (auto& e : fs::directory_iterator(root)) {
      const std::string name = e.path().filename().string();
      if (!name.starts_with(prefix)) continue;
      const std::string digits = name.substr(prefix.size());
      if (digits.empty() || digits.size() > 9 || digits.find_first_not_of("0123456789") != std::string::npos) continue;
      if (fs::is_regular_file(pointCloudPath(model_path, std::stoi(digits)))) best = std::max(best, std::stoi(digits));
    }
  if (best < 0) throw std::runtime_error("No saved Gaussian checkpoint: '" + root + "'");
  return best;
}

void updateResults(const std::string& model_path, const std::string& method,
                   const std::map<std::string, double>& values, bool replace, const std::vector<std::string>& clear_keys) {
  const std::string path = model_path + "/results.json";
  Json results = loadJson(path);
  if (values.empty() && !results.find(method)) return;
  Json& result = results[method];
  if (replace || result.kind != Json::Kind::Object) result = Json::object();
  for (auto& key : clear_keys) result.erase(key);
  for (auto& [key, value] : values) {
    const bool integer = key == "gaussian_number" || key.ends_with("_bytes");
    result[key] = integer ? Json::of((long long)value) : Json::of(value);
  }
  replaceTextFile(path, results.dump(1));
}

std::map<std::string, double> readResults(const std::string& model_path, const std::string& method) {
  const std::string path = model_path + "/results.json";
  const Json results = Json::parse(readTextFile(path));
  const Json* result = results.find(method);
  if (!result) throw std::runtime_error(path + ": no results for " + method);
  std::map<std::string, double> out;
  for (auto& [key, value] : result->fields)
    if (value.kind == Json::Kind::Number || (value.kind == Json::Kind::String && value.text == "Infinity"))
      out[key] = value.number();
  return out;
}

void updatePerView(const std::string& model_path, const std::string& method, const std::vector<std::string>& names,
                   const std::map<std::string, std::vector<double>>& scores) {
  const std::string path = model_path + "/per_view.json";
  Json all = loadJson(path);
  if (scores.empty()) all.erase(method);
  else {
    Json& entry = all[method] = Json::object();
    for (auto& [metric, values] : scores) {
      if (values.size() != names.size()) throw std::logic_error("updatePerView: one score per name is required");
      Json& m = entry[metric] = Json::object();
      for (size_t i = 0; i < names.size(); ++i) m[names[i]] = Json::of(values[i]);
    }
  }
  replaceTextFile(path, all.dump(1));
}

}  // namespace igs
