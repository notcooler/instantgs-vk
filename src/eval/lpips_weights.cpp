#include "eval/lpips_weights.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>

namespace igs {
namespace {

[[noreturn]] void fail(const std::string& path, const std::string& what) { throw std::runtime_error(path + ": " + what); }

// ---- the part of the pickle machine that legacy PyTorch state dictionaries use ----
struct Value;
using Ref = std::shared_ptr<Value>;
struct Value {
  enum Kind { None, Mark, Int, Text, Global, List, Dict, Tensor } kind = None;
  int64_t number = 0;
  std::string text;
  std::vector<Ref> items;        // List (also tuples); Dict: key, value, key, value, ...
  std::vector<int64_t> shape;    // Tensor: text is the storage key, number the element offset
};
Ref make(Value::Kind k, int64_t n = 0, std::string s = {}) {
  auto v = std::make_shared<Value>();
  v->kind = k; v->number = n; v->text = std::move(s);
  return v;
}

class Reader {
public:
  Reader(const std::string& path) : path(path), file(path, std::ios::binary) {
    if (!file) fail(path, "cannot open");
  }
  void raw(void* out, size_t n) {
    if (!file.read(static_cast<char*>(out), std::streamsize(n))) fail(path, "unexpected end of file");
  }
  template <class T> T get() { T v; raw(&v, sizeof v); return v; }
  std::string text(size_t n) {
    if (n > 1 << 20) fail(path, "oversized string");
    std::string s(n, 0); raw(s.data(), n); return s;
  }
  std::string line() { std::string s; std::getline(file, s); return s; }

  Ref pickle() {
    std::vector<Ref> stack;
    std::map<uint32_t, Ref> memo;
    const auto pop = [&] {
      if (stack.empty()) fail(path, "malformed pickle");
      Ref v = stack.back(); stack.pop_back(); return v;
    };
    const auto top = [&]() -> Ref& { if (stack.empty()) fail(path, "malformed pickle"); return stack.back(); };
    const auto toMark = [&] {
      std::vector<Ref> items;
      for (Ref v = pop(); v->kind != Value::Mark; v = pop()) items.insert(items.begin(), v);
      return items;
    };
    const auto tuple = [&](size_t n) {
      Ref t = make(Value::List);
      while (n--) t->items.insert(t->items.begin(), pop());
      stack.push_back(t);
    };
    const auto extend = [&](const std::vector<Ref>& items) {
      auto& to = top()->items;
      to.insert(to.end(), items.begin(), items.end());
    };
    for (;;) {
      const uint8_t op = get<uint8_t>();
      switch (op) {
      case 0x80: get<uint8_t>(); break;                                                    // PROTO
      case '.': return pop();                                                              // STOP
      case '(': stack.push_back(make(Value::Mark)); break;
      case 'N': case 0x88: case 0x89: stack.push_back(make(Value::None, op == 0x88)); break;
      case 'K': stack.push_back(make(Value::Int, get<uint8_t>())); break;
      case 'M': stack.push_back(make(Value::Int, get<uint16_t>())); break;
      case 'J': stack.push_back(make(Value::Int, get<int32_t>())); break;
      case 0x8a: {                                                                         // LONG1
        const int n = get<uint8_t>();
        uint64_t v = 0;
        for (int i = 0; i < n; ++i) { const uint64_t b = get<uint8_t>(); if (i < 8) v |= b << (8 * i); }
        stack.push_back(make(Value::Int, int64_t(v)));
        break;
      }
      case 'U': stack.push_back(make(Value::Text, 0, text(get<uint8_t>()))); break;        // SHORT_BINSTRING
      case 'X': stack.push_back(make(Value::Text, 0, text(get<uint32_t>()))); break;       // BINUNICODE
      case ']': case ')': stack.push_back(make(Value::List)); break;
      case '}': stack.push_back(make(Value::Dict)); break;
      case 't': { Ref t = make(Value::List); t->items = toMark(); stack.push_back(t); break; }
      case 0x85: tuple(1); break;
      case 0x86: tuple(2); break;
      case 0x87: tuple(3); break;
      case 'a': case 's': {
        const Ref value = pop();
        if (op == 's') { const Ref key = pop(); extend({key, value}); }
        else extend({value});
        break;
      }
      case 'e': case 'u': extend(toMark()); break;
      case 'q': memo[get<uint8_t>()] = top(); break;
      case 'r': memo[get<uint32_t>()] = top(); break;
      case 'h': case 'j': {
        const auto it = memo.find(op == 'h' ? get<uint8_t>() : get<uint32_t>());
        if (it == memo.end()) fail(path, "malformed pickle");
        stack.push_back(it->second);
        break;
      }
      case 'c': { std::string m = line(); stack.push_back(make(Value::Global, 0, m + "." + line())); break; }
      case 'b': pop(); break;                                                              // BUILD: metadata only
      case 'Q': break;  // BINPERSID: the tuple ("storage", type, key, location, count, view) stands for the storage
      case 'R': {
        Ref args = pop(), fn = pop();
        stack.push_back(reduce(fn->text, *args));
        break;
      }
      default: fail(path, "unsupported pickle opcode " + std::to_string(op) + "; expected a legacy PyTorch checkpoint");
      }
    }
  }

private:
  std::string path;
  std::ifstream file;

  Ref reduce(const std::string& fn, const Value& args) {
    if (fn == "collections.OrderedDict") {
      Ref d = make(Value::Dict);
      if (!args.items.empty())
        for (const Ref& pair : args.items[0]->items) d->items.insert(d->items.end(), pair->items.begin(), pair->items.end());
      return d;
    }
    if (fn == "torch._utils._rebuild_tensor" || fn == "torch._utils._rebuild_tensor_v2") {
      if (args.items.size() < 4 || args.items[0]->items.size() < 5) fail(path, "malformed tensor");
      const Value& storage = *args.items[0];
      if (storage.items[1]->text != "torch.FloatStorage") fail(path, "tensors must be float32");
      Ref t = make(Value::Tensor, args.items[1]->number, storage.items[2]->text);
      int64_t dense = 1;
      for (const Ref& s : args.items[2]->items) t->shape.push_back(s->number);
      const auto& strides = args.items[3]->items;
      for (size_t i = t->shape.size(); i-- > 0; dense *= t->shape[i])
        if (strides.size() != t->shape.size() || (t->shape[i] != 1 && strides[i]->number != dense))
          fail(path, "tensors must be contiguous");
      return t;
    }
    fail(path, "unsupported object " + fn);
  }
};

struct TorchTensor { std::vector<int64_t> shape; std::vector<float> data; };

// Only tensors whose names start with `prefix` are kept; reading stops after the last of them.
std::map<std::string, TorchTensor> readCheckpoint(const std::string& path, const std::string& prefix) {
  Reader in(path);
  if (in.pickle()->text.size() || in.pickle()->number != 1001) fail(path, "not a legacy PyTorch checkpoint");
  in.pickle();  // system information
  const Ref state = in.pickle(), keys = in.pickle();
  if (state->kind != Value::Dict) fail(path, "not a state dictionary");
  std::map<std::string, std::vector<float>> storages;
  std::map<std::string, bool> needed;
  for (size_t i = 0; i + 1 < state->items.size(); i += 2)
    if (state->items[i + 1]->kind == Value::Tensor && state->items[i]->text.starts_with(prefix))
      needed[state->items[i + 1]->text] = true;
  size_t remaining = needed.size();
  for (const Ref& key : keys->items) {
    if (!remaining) break;
    const int64_t count = in.get<int64_t>();
    if (count < 0 || count > int64_t(1) << 28) fail(path, "bad storage size");
    std::vector<float> data(size_t(count), 0.0f);
    in.raw(data.data(), data.size() * 4);
    if (needed.count(key->text)) { storages[key->text] = std::move(data); --remaining; }
  }
  std::map<std::string, TorchTensor> out;
  for (size_t i = 0; i + 1 < state->items.size(); i += 2) {
    const Value& t = *state->items[i + 1];
    if (t.kind != Value::Tensor || !needed.count(t.text)) continue;
    const auto& s = storages[t.text];
    int64_t n = 1;
    for (int64_t d : t.shape) n *= d;
    if (t.number < 0 || n < 0 || t.number + n > int64_t(s.size())) fail(path, "tensor outside its storage");
    out[state->items[i]->text] = {t.shape, {s.begin() + t.number, s.begin() + t.number + n}};
  }
  return out;
}

std::vector<float> take(const std::string& path, std::map<std::string, TorchTensor>& from, const std::string& name,
                        const std::vector<int64_t>& shape) {
  const auto it = from.find(name);
  if (it == from.end()) fail(path, "missing tensor " + name);
  if (it->second.shape != shape) fail(path, "unexpected shape of " + name);
  return std::move(it->second.data);
}

uint16_t toHalf(float f) {  // round to nearest even
  uint32_t x;
  memcpy(&x, &f, 4);
  const uint32_t sign = x >> 16 & 0x8000;
  const float a = std::fabs(f);
  if (a >= 65520.0f) return uint16_t(sign | 0x7c00);
  int e = 0;
  std::frexp(a, &e);
  const int shift = std::max(e, -13) - 11;  // unit in the last place
  const uint32_t m = uint32_t(std::nearbyint(std::ldexp(a, -shift)));
  return uint16_t(sign | (m < 1024 ? m : m + (uint32_t(shift + 24) << 10)));
}
float fromHalf(uint16_t h) {
  const int e = h >> 10 & 31, m = h & 1023;
  const float v = e == 31 ? (m ? NAN : INFINITY) : e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m + 1024), e - 25);
  return h & 0x8000 ? -v : v;
}

constexpr char kMagic[9] = "IGSLPIP1";

}  // namespace

LpipsWeights readTorchLpips(const std::string& vgg_path, const std::string& lin_path) {
  LpipsWeights w;
  auto vgg = readCheckpoint(vgg_path, "features.");
  constexpr int kLayer[13] = {0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28};  // index in torchvision's `features`
  for (int i = 0; i < 13; ++i) {
    const std::string name = "features." + std::to_string(kLayer[i]);
    const int64_t in = kVggChannels[i], out = kVggChannels[i + 1];
    w.conv[i].weight = take(vgg_path, vgg, name + ".weight", {out, in, 3, 3});
    w.conv[i].bias = take(vgg_path, vgg, name + ".bias", {out});
  }
  auto lin = readCheckpoint(lin_path, "lin");
  for (int i = 0; i < 5; ++i)
    w.lin[i] = take(lin_path, lin, "lin" + std::to_string(i) + ".model.1.weight", {1, kVggChannels[kLpipsTaps[i] + 1], 1, 1});
  return w;
}

void writeLpips(const std::string& path, const LpipsWeights& w, bool half) {
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  std::ofstream f(path, std::ios::binary);
  const auto floats = [&](const std::vector<float>& v) { f.write((const char*)v.data(), std::streamsize(v.size() * 4)); };
  const uint32_t half_flag = half;
  f.write(kMagic, 8);
  f.write((const char*)&half_flag, 4);
  for (const auto& c : w.conv) {
    if (half) {
      std::vector<uint16_t> h(c.weight.size());
      for (size_t i = 0; i < h.size(); ++i) h[i] = toHalf(c.weight[i]);
      f.write((const char*)h.data(), std::streamsize(h.size() * 2));
    } else {
      floats(c.weight);
    }
    floats(c.bias);
  }
  for (const auto& l : w.lin) floats(l);
  f.close();
  if (!f) fail(path, "cannot write");
}

LpipsWeights readLpips(const std::string& path) {
  Reader in(path);
  if (in.text(8) != kMagic) fail(path, "not an LPIPS weight file; create it with `instantgs lpips`");
  const bool half = in.get<uint32_t>() != 0;
  LpipsWeights w;
  const auto floats = [&](std::vector<float>& v, size_t n) { v.resize(n); in.raw(v.data(), n * 4); };
  for (int i = 0; i < 13; ++i) {
    const size_t n = size_t(kVggChannels[i]) * kVggChannels[i + 1] * 9;
    if (half) {
      std::vector<uint16_t> h(n);
      in.raw(h.data(), n * 2);
      w.conv[i].weight.resize(n);
      for (size_t k = 0; k < n; ++k) w.conv[i].weight[k] = fromHalf(h[k]);
    } else {
      floats(w.conv[i].weight, n);
    }
    floats(w.conv[i].bias, kVggChannels[i + 1]);
  }
  for (int i = 0; i < 5; ++i) floats(w.lin[i], kVggChannels[kLpipsTaps[i] + 1]);
  return w;
}

}  // namespace igs
