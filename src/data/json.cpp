#include "data/json.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <iterator>
#include <stdexcept>
#include "core/platform.h"

namespace igs {

std::string pyFloat(double v) {
  if (std::isnan(v)) return "nan";
  if (std::isinf(v)) return v < 0 ? "-inf" : "inf";
  if (v == 0) return std::signbit(v) ? "-0.0" : "0.0";
  char buf[40];
  auto r = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::scientific);
  std::string s(buf, r.ptr);
  const int exponent = atoi(s.c_str() + s.find('e') + 1);
  if (exponent < -4 || exponent >= 16) return s;
  r = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::fixed);
  s.assign(buf, r.ptr);
  return s.find('.') == std::string::npos ? s + ".0" : s;
}

std::string readTextFile(const std::string& path) {
  // In one piece: every read call is slow for files that a browser hands to the web version.
  const std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), "rb"), &fclose);
  std::error_code error;
  const auto bytes = std::filesystem::file_size(path, error);
  if (!f || error) throw std::runtime_error("cannot open " + path);
  std::string text(size_t(bytes), '\0');
  text.resize(fread(text.data(), 1, text.size(), f.get()));
  return text;
}

void replaceTextFile(const std::string& path, const std::string& text) {
  const std::string staged = path + "." + std::to_string(processId()) + ".tmp";
  {
    std::ofstream f(staged, std::ios::binary);
    f << text;
    f.close();
    if (!f) { std::remove(staged.c_str()); throw std::runtime_error("cannot write " + path); }
  }
  std::filesystem::rename(staged, path);
}

Json Json::of(bool v) { Json j; j.kind = Kind::Bool; j.boolean = v; return j; }
Json Json::of(long long v) { Json j; j.kind = Kind::Number; j.text = std::to_string(v); return j; }
Json Json::of(const std::string& v) { Json j; j.kind = Kind::String; j.text = v; return j; }
Json Json::of(double v) {
  if (v == INFINITY) return of(std::string("Infinity"));
  if (!std::isfinite(v)) throw std::runtime_error("JSON number must be finite, got " + pyFloat(v));
  Json j; j.kind = Kind::Number; j.text = pyFloat(v); return j;
}

const Json* Json::find(std::string_view key) const {
  for (auto& f : fields) if (f.first == key) return &f.second;
  return nullptr;
}
Json& Json::operator[](const std::string& key) {
  for (auto& f : fields) if (f.first == key) return f.second;
  return fields.emplace_back(key, Json{}).second;
}
void Json::erase(std::string_view key) { std::erase_if(fields, [&](auto& f) { return f.first == key; }); }

double Json::number() const {
  if (kind == Kind::Bool) return boolean;
  if (kind == Kind::Number) return strtod(text.c_str(), nullptr);
  if (kind == Kind::String) {
    if (text == "Infinity") return INFINITY;
    if (text == "-Infinity") return -INFINITY;
    if (text == "NaN") return NAN;
  }
  throw std::runtime_error("JSON value is not a number");
}

namespace {
struct Parser {
  std::string_view s;
  size_t i = 0;
  int depth = 0;
  [[noreturn]] void fail() { throw std::runtime_error("invalid JSON at byte " + std::to_string(i)); }
  void space() { while (i < s.size() && std::string_view(" \t\r\n").find(s[i]) != std::string_view::npos) ++i; }
  bool take(std::string_view w) { if (s.substr(i, w.size()) != w) return false; i += w.size(); return true; }
  char peek() { space(); if (i >= s.size()) fail(); return s[i]; }
  unsigned hex4() {
    unsigned v = 0;
    if (i + 4 > s.size()) fail();
    auto r = std::from_chars(s.data() + i, s.data() + i + 4, v, 16);
    if (r.ptr != s.data() + i + 4) fail();
    i += 4;
    return v;
  }
  std::string string() {
    std::string out;
    ++i;
    for (;;) {
      if (i >= s.size()) fail();
      char c = s[i++];
      if (c == '"') return out;
      if (c != '\\') { out += c; continue; }
      if (i >= s.size()) fail();
      switch (c = s[i++]) {
        case 'n': out += '\n'; break;
        case 't': out += '\t'; break;
        case 'r': out += '\r'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case '"': case '\\': case '/': out += c; break;
        case 'u': {
          unsigned u = hex4();
          if (u >= 0xD800 && u < 0xDC00 && take("\\u")) u = 0x10000 + ((u - 0xD800) << 10) + (hex4() - 0xDC00);
          if (u < 0x80) out += char(u);
          else if (u < 0x800) { out += char(0xC0 | u >> 6); out += char(0x80 | (u & 63)); }
          else {
            if (u < 0x10000) out += char(0xE0 | u >> 12);
            else { out += char(0xF0 | u >> 18); out += char(0x80 | (u >> 12 & 63)); }
            out += char(0x80 | (u >> 6 & 63)); out += char(0x80 | (u & 63));
          }
          break;
        }
        default: fail();
      }
    }
  }
  Json value() {
    if (++depth > 200) fail();
    const char c = peek();
    Json j;
    if (c == '{') {
      j.kind = Json::Kind::Object;
      ++i;
      if (peek() == '}') ++i;
      else for (;;) {
        if (peek() != '"') fail();
        const std::string key = string();
        if (peek() != ':') fail();
        ++i;
        j[key] = value();
        const char d = peek();
        ++i;
        if (d == '}') break;
        if (d != ',') fail();
      }
    } else if (c == '[') {
      j.kind = Json::Kind::Array;
      ++i;
      if (peek() == ']') ++i;
      else for (;;) {
        j.items.push_back(value());
        const char d = peek();
        ++i;
        if (d == ']') break;
        if (d != ',') fail();
      }
    } else if (c == '"') j = Json::of(string());
    else if (take("true")) j = Json::of(true);
    else if (take("false")) j = Json::of(false);
    else if (take("null")) {}
    else if (take("NaN")) j = Json::of(std::string("NaN"));
    else if (take("Infinity")) j = Json::of(std::string("Infinity"));
    else if (take("-Infinity")) j = Json::of(std::string("-Infinity"));
    else {
      const size_t b = i;
      while (i < s.size() && std::string_view("+-0123456789.eE").find(s[i]) != std::string_view::npos) ++i;
      if (b == i) fail();
      j.kind = Json::Kind::Number;
      j.text = std::string(s.substr(b, i - b));
    }
    --depth;
    return j;
  }
};

void quote(std::string& out, const std::string& v) {  // ensure_ascii
  out += '"';
  char buf[16];
  for (size_t i = 0; i < v.size();) {
    const unsigned char c = v[i];
    if (c < 0x80) {
      ++i;
      if (c == '"' || c == '\\') { out += '\\'; out += char(c); }
      else if (c == '\n') out += "\\n";
      else if (c == '\t') out += "\\t";
      else if (c == '\r') out += "\\r";
      else if (c == '\b') out += "\\b";
      else if (c == '\f') out += "\\f";
      else if (c < 0x20) { snprintf(buf, sizeof buf, "\\u%04x", c); out += buf; }
      else out += char(c);
      continue;
    }
    const int n = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2;
    unsigned u = c & (0xFF >> (n + 1));
    for (int k = 1; k < n && i + k < v.size(); ++k) u = u << 6 | (v[i + k] & 63);
    i += n;
    if (u >= 0x10000)
      snprintf(buf, sizeof buf, "\\u%04x\\u%04x", 0xD800 + ((u - 0x10000) >> 10 & 1023), 0xDC00 + (u & 1023));
    else snprintf(buf, sizeof buf, "\\u%04x", u & 0xFFFF);
    out += buf;
  }
  out += '"';
}

void write(std::string& out, const Json& j, int indent, int level) {
  const auto line = [&](int l) { if (indent >= 0) { out += '\n'; out.append(size_t(indent * l), ' '); } };
  const char* comma = indent >= 0 ? "," : ", ";
  switch (j.kind) {
    case Json::Kind::Null: out += "null"; break;
    case Json::Kind::Bool: out += j.boolean ? "true" : "false"; break;
    case Json::Kind::Number: out += j.text; break;
    case Json::Kind::String: quote(out, j.text); break;
    case Json::Kind::Array:
      out += '[';
      for (size_t i = 0; i < j.items.size(); ++i) {
        if (i) out += comma;
        line(level + 1);
        write(out, j.items[i], indent, level + 1);
      }
      if (!j.items.empty()) line(level);
      out += ']';
      break;
    case Json::Kind::Object:
      out += '{';
      for (size_t i = 0; i < j.fields.size(); ++i) {
        if (i) out += comma;
        line(level + 1);
        quote(out, j.fields[i].first);
        out += ": ";
        write(out, j.fields[i].second, indent, level + 1);
      }
      if (!j.fields.empty()) line(level);
      out += '}';
      break;
  }
}
}  // namespace

Json Json::parse(std::string_view text) {
  Parser p{text};
  Json j = p.value();
  p.space();
  if (p.i != text.size()) p.fail();
  return j;
}

std::string Json::dump(int indent) const {
  std::string out;
  write(out, *this, indent, 0);
  return out;
}

}  // namespace igs
