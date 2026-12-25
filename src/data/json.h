// Small ordered JSON document, printing numbers and strings as Python's json module does.
#pragma once
#include <string>
#include <string_view>
#include <utility>
#include <vector>
namespace igs {

std::string pyFloat(double v);  // repr(float)
std::string readTextFile(const std::string& path);
void replaceTextFile(const std::string& path, const std::string& text);  // staged write, then rename

struct Json {
  enum class Kind { Null, Bool, Number, String, Array, Object } kind = Kind::Null;
  bool boolean = false;
  std::string text;                                  // string value, or the literal of a number
  std::vector<Json> items;
  std::vector<std::pair<std::string, Json>> fields;

  static Json of(bool v);
  static Json of(double v);                          // infinity becomes "Infinity" as upstream json_value
  static Json of(long long v);
  static Json of(const std::string& v);
  static Json array() { Json j; j.kind = Kind::Array; return j; }
  static Json object() { Json j; j.kind = Kind::Object; return j; }
  static Json parse(std::string_view text);          // bare NaN / Infinity / -Infinity become strings

  const Json* find(std::string_view key) const;
  Json& operator[](const std::string& key);          // inserts at the end
  void erase(std::string_view key);
  double number() const;                             // also accepts the strings of parse()'s constants
  std::string dump(int indent = -1) const;           // -1: one line with ", " and ": "
};
}
