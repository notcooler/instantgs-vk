// PLY files: COLMAP point clouds and trained models.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include "core/platform.h"
#include "data/dataset.h"
#include "data/ply.h"

namespace igs {
namespace {
constexpr int kBlock = 32;             // Gaussians per SH exponent
constexpr int kMinExponent = -126;
constexpr const char* kExponentElement = "f_rest_exponent";

struct Type { const char* name; const char* alias; int size; };
constexpr Type kTypes[] = {{"char", "int8", 1}, {"uchar", "uint8", 1}, {"short", "int16", 2}, {"ushort", "uint16", 2},
                           {"int", "int32", 4}, {"uint", "uint32", 4}, {"float", "float32", 4},
                           {"double", "float64", 8}};
constexpr int kChar = 0, kFloat = 6;

[[noreturn]] void refuse(const std::string& path, const std::string& what, const std::string& expected,
                         const std::string& got) {
  throw std::runtime_error(path + ": " + what + " must be " + expected + ", got '" + got.substr(0, 80) + "'");
}
template <class T> T load(const uint8_t* p) { T v; memcpy(&v, p, sizeof v); return v; }

double scalar(const uint8_t* p, int type) {
  switch (type) {
    case 0: return int8_t(*p);
    case 1: return *p;
    case 2: return load<int16_t>(p);
    case 3: return load<uint16_t>(p);
    case 4: return load<int32_t>(p);
    case 5: return load<uint32_t>(p);
    case 6: return load<float>(p);
    default: return load<double>(p);
  }
}

std::vector<std::string> restNames() {
  std::vector<std::string> v;
  for (int i = 0; i < kShRest; ++i) v.push_back("f_rest_" + std::to_string(i));
  return v;
}
}  // namespace

const PlyElement* PlyFile::find(const std::string& name) const {
  for (auto& e : elements) if (e.name == name) return &e;
  return nullptr;
}

const PlyProperty* PlyElement::property(const std::string& n) const {
  for (auto& p : properties) if (p.name == n) return &p;
  return nullptr;
}

PlyFile readPly(const std::string& path) {
  std::vector<char> buffer(1 << 20);  // large reads, see readTextFile
  std::ifstream f;
  f.rdbuf()->pubsetbuf(buffer.data(), std::streamsize(buffer.size()));
  f.open(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  const auto line = [&] {
    std::string s;
    if (!std::getline(f, s) || s.size() > 4096) refuse(path, "header line", "an element or a scalar property", s);
    return s;
  };
  if (auto s = line(); s != "ply") refuse(path, "first line", "'ply'", s);
  if (auto s = line(); s != "format binary_little_endian 1.0")
    refuse(path, "format line", "'format binary_little_endian 1.0'", s);
  PlyFile out;
  for (;;) {
    const std::string s = line();
    std::vector<std::string> w;
    for (size_t i = 0; i < s.size();) {
      const size_t b = s.find_first_not_of(" \t\r", i);
      if (b == std::string::npos) break;
      i = std::min(s.find_first_of(" \t\r", b), s.size());
      w.push_back(s.substr(b, i - b));
    }
    if (w.size() == 1 && w[0] == "end_header") break;
    if (!w.empty() && (w[0] == "comment" || w[0] == "obj_info")) continue;
    if (w.size() == 3 && w[0] == "element" && w[2].find_first_not_of("0123456789") == std::string::npos) {
      out.elements.push_back({w[1], size_t(std::stoull(w[2])), 0, {}, {}});
      continue;
    }
    int type = -1;
    if (w.size() == 3 && w[0] == "property" && !out.elements.empty())
      for (int t = 0; t < int(std::size(kTypes)); ++t) if (w[1] == kTypes[t].name || w[1] == kTypes[t].alias) type = t;
    if (type < 0) refuse(path, "header line", "an element or a scalar property", s);
    auto& e = out.elements.back();
    e.properties.push_back({w[2], type, e.stride});
    e.stride += kTypes[type].size;
  }
  const auto begin = f.tellg();
  f.seekg(0, std::ios::end);
  size_t left = size_t(f.tellg() - begin);
  f.seekg(begin);
  for (auto& e : out.elements) {
    if (e.stride && e.count > left / e.stride) throw std::runtime_error(path + ": file is truncated");
    e.data.resize(e.count * e.stride);
    left -= e.data.size();
    f.read(reinterpret_cast<char*>(e.data.data()), std::streamsize(e.data.size()));
    if (!f) throw std::runtime_error(path + ": cannot read element " + e.name);
  }
  return out;
}

static std::string plyHeader(const std::vector<PlyElement>& elements) {
  std::string header = "ply\nformat binary_little_endian 1.0\n";
  for (auto& e : elements) {
    header += "element " + e.name + " " + std::to_string(e.count) + "\n";
    for (auto& p : e.properties) header += "property " + std::string(kTypes[p.type].name) + " " + p.name + "\n";
  }
  return header + "end_header\n";
}

bool writePly(const std::string& path, const std::vector<PlyElement>& elements, bool create_only) {
  const std::string header = plyHeader(elements);
  const std::string staged = path + "." + std::to_string(processId()) + ".tmp";
  std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(staged.c_str(), "wb"), &fclose);
  bool ok = f && fwrite(header.data(), 1, header.size(), f.get()) == header.size();
  for (auto& e : elements) ok = ok && fwrite(e.data.data(), 1, e.data.size(), f.get()) == e.data.size();
  if (f) ok = fclose(f.release()) == 0 && ok;
  std::error_code error;
  if (ok && create_only) {
    std::filesystem::create_hard_link(staged, path, error);
    if (error == std::errc::file_exists) error.clear();  // another loader finished first
  } else if (ok) std::filesystem::rename(staged, path, error);
  std::error_code ignored;
  std::filesystem::remove(staged, ignored);
  return ok && !error;
}

PlyElement plyVertices(size_t count, const std::vector<std::pair<std::string, int>>& properties) {
  PlyElement e{"vertex", count, 0, {}, {}};
  for (auto& [name, type] : properties) {
    e.properties.push_back({name, type, e.stride});
    e.stride += kTypes[type].size;
  }
  e.data.resize(count * e.stride);
  return e;
}

double PlyElement::value(size_t row, const PlyProperty& p) const {
  return scalar(data.data() + row * stride + p.offset, p.type);
}

static void saveModelPly(const std::string& path, const std::vector<PlyElement>& elements) {
  const auto folder = std::filesystem::path(path).parent_path();
  if (!folder.empty()) std::filesystem::create_directories(folder);
  if (!writePly(path, elements, false)) throw std::runtime_error("cannot write " + path);
}

static std::vector<PlyElement> standardElements(const HostModel& m) {
  std::vector<std::pair<std::string, int>> properties;
  for (auto n : {"x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"}) properties.push_back({n, kFloat});
  for (auto& n : restNames()) properties.push_back({n, kFloat});
  for (auto n : {"opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"})
    properties.push_back({n, kFloat});
  PlyElement v = plyVertices(m.count, properties);
  for (size_t i = 0; i < m.count; ++i) {
    float row[62] = {};  // the normals stay zero, as in 3DGS
    float* d = row;
    const auto put = [&](const float* s, int n) { d = std::copy_n(s, n, d); };
    put(&m.xyz[i * 3], 3);
    d += 3;
    put(&m.dc[i * 3], 3);
    for (int channel = 0; channel < 3; ++channel)
      for (int c = 0; c < 15; ++c) *d++ = m.sh_rest[i * kShRest + c * 3 + channel];
    put(&m.opacity[i], 1);
    put(&m.scaling[i * 3], 3);
    const float* q = &m.rotation[i * 4];
    const float norm = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (int k = 0; k < 4; ++k) *d++ = norm > 0 ? q[k] / norm : float(k == 0);
    memcpy(v.data.data() + i * v.stride, row, sizeof row);
  }
  return {std::move(v)};
}

static std::vector<PlyElement> packedElements(const HostModel& m, const std::string& name) {
  std::vector<std::pair<std::string, int>> properties;
  const auto add = [&](std::initializer_list<const char*> names) {
    for (auto n : names) properties.push_back({n, kFloat});
  };
  const auto rest = restNames();
  add({"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"});
  for (auto& n : rest) properties.push_back({n, kChar});
  add({"opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"});
  PlyElement v = plyVertices(m.count, properties);
  PlyElement x{kExponentElement, (m.count + kBlock - 1) / kBlock, kShRest, {}, {}};
  for (int i = 0; i < kShRest; ++i) x.properties.push_back({rest[i], kChar, size_t(i)});
  x.data.resize(x.count * x.stride);

  for (size_t b = 0; b < x.count; ++b) {
    const size_t begin = b * kBlock, end = std::min(begin + kBlock, m.count);
    float scale[kShRest];
    for (int channel = 0; channel < 3; ++channel)
      for (int c = 0; c < 15; ++c) {
        float largest = 0;
        for (size_t i = begin; i < end; ++i)
          largest = std::max(largest, std::abs(m.sh_rest[i * kShRest + c * 3 + channel]));
        const uint32_t bits = std::bit_cast<uint32_t>(largest);
        const int e = std::max(int(bits >> 23) - 127 - ((bits & 0x7fffff) <= 0x7e0000 ? 6 : 5), kMinExponent);
        const int column = channel * 15 + c;
        if (!std::isfinite(largest) || e > 127) throw std::runtime_error(name + ": SH coefficients must be finite");
        x.data[b * kShRest + column] = uint8_t(int8_t(e));
        scale[column] = std::ldexp(1.0f, -e);
      }
    for (size_t i = begin; i < end; ++i) {
      uint8_t* d = v.data.data() + i * v.stride;
      const auto put = [&](const float* s, int n) { memcpy(d, s, size_t(n) * 4); d += n * 4; };
      put(&m.xyz[i * 3], 3);
      put(&m.dc[i * 3], 3);
      for (int channel = 0; channel < 3; ++channel)
        for (int c = 0; c < 15; ++c)
          *d++ = uint8_t(int8_t(std::nearbyint(m.sh_rest[i * kShRest + c * 3 + channel] * scale[channel * 15 + c])));
      put(&m.opacity[i], 1);
      put(&m.scaling[i * 3], 3);
      put(&m.rotation[i * 4], 4);
    }
  }
  return {std::move(v), std::move(x)};
}

void saveStandardPly(const std::string& path, const HostModel& m) { saveModelPly(path, standardElements(m)); }

void savePly(const std::string& path, const HostModel& m) { saveModelPly(path, packedElements(m, path)); }

void streamPly(size_t count, bool standard, const std::function<HostModel(size_t, size_t)>& rows,
               const std::function<void(const void*, size_t)>& write) {
  constexpr size_t kRows = 2048 * kBlock;  // a multiple of kBlock, so that the exponents are those of the whole model
  std::vector<uint8_t> exponents;
  for (size_t begin = 0; begin == 0 || begin < count; begin += kRows) {
    const HostModel m = rows(begin, std::min(kRows, count - begin));
    const auto part = standard ? standardElements(m) : packedElements(m, "the model");
    if (!begin) {
      auto whole = part;
      whole[0].count = count;
      if (!standard) whole[1].count = (count + kBlock - 1) / kBlock;
      const std::string header = plyHeader(whole);
      write(header.data(), header.size());
    }
    if (count) write(part[0].data.data(), part[0].data.size());
    if (!standard) exponents.insert(exponents.end(), part[1].data.begin(), part[1].data.end());
  }
  if (!exponents.empty()) write(exponents.data(), exponents.size());
}

HostModel loadPly(const std::string& path) {
  const PlyFile file = readPly(path);
  const PlyElement* v = file.find("vertex");
  if (!v) throw std::runtime_error(path + ": no vertex element");
  const auto columns = [&](const PlyElement& e, const std::vector<std::string>& names, bool allow_float,
                           bool allow_char) {
    std::vector<size_t> offsets;
    int type = -1;
    for (auto& n : names) {
      const PlyProperty* p = e.property(n);
      if (!p || !((allow_float && p->type == kFloat) || (allow_char && p->type == kChar)) ||
          (type >= 0 && p->type != type))
        throw std::runtime_error(path + ": " + e.name + " " + names.front() + ".." + names.back() + " must be " +
            (allow_float ? "all float32" : "") + (allow_float && allow_char ? " or " : "") +
            (allow_char ? "all signed bytes" : "") + ", got " + n + " " + (p ? kTypes[p->type].alias : "missing"));
      type = p->type;
      offsets.push_back(p->offset);
    }
    return std::make_pair(offsets, type);
  };
  HostModel m;
  m.count = v->count;
  const auto floats = [&](const std::vector<std::string>& names, std::vector<float>& out) {
    const auto at = columns(*v, names, true, false).first;
    out.resize(m.count * names.size());
    for (size_t i = 0; i < m.count; ++i)
      for (size_t k = 0; k < at.size(); ++k) out[i * at.size() + k] = load<float>(&v->data[i * v->stride + at[k]]);
  };
  floats({"x", "y", "z"}, m.xyz);
  floats({"f_dc_0", "f_dc_1", "f_dc_2"}, m.dc);
  floats({"opacity"}, m.opacity);
  floats({"scale_0", "scale_1", "scale_2"}, m.scaling);
  floats({"rot_0", "rot_1", "rot_2", "rot_3"}, m.rotation);
  const auto [at, type] = columns(*v, restNames(), true, true);
  const PlyElement* x = nullptr;
  std::vector<size_t> exponent_at;
  if (type == kChar) {
    x = file.find(kExponentElement);
    if (!x) throw std::runtime_error(path + ": no " + kExponentElement + " element");
    exponent_at = columns(*x, restNames(), false, true).first;
    const size_t blocks = (m.count + kBlock - 1) / kBlock;
    if (x->count != blocks)
      throw std::runtime_error(path + ": " + kExponentElement + " count must be " + std::to_string(blocks) + ", got " +
                               std::to_string(x->count));
    for (size_t b = 0; b < blocks; ++b)
      for (size_t o : exponent_at)
        if (const int e = int8_t(x->data[b * x->stride + o]); e < kMinExponent)
          throw std::runtime_error(path + ": " + kExponentElement + " values must be at least -126, got " +
                                   std::to_string(e));
  }
  m.sh_rest.resize(m.count * kShRest);
  for (size_t i = 0; i < m.count; ++i)
    for (int k = 0; k < kShRest; ++k) {
      const uint8_t* p = &v->data[i * v->stride + at[k]];
      m.sh_rest[i * kShRest + (k % 15) * 3 + k / 15] =
          x ? std::ldexp(float(int8_t(*p)), int8_t(x->data[i / kBlock * x->stride + exponent_at[k]])) : load<float>(p);
    }
  return m;
}

}  // namespace igs
