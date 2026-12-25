// Binary little-endian PLY with scalar properties.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
namespace igs {
enum PlyType { kPlyChar, kPlyUchar, kPlyShort, kPlyUshort, kPlyInt, kPlyUint, kPlyFloat, kPlyDouble };
struct PlyProperty { std::string name; int type; size_t offset; };
struct PlyElement {
  std::string name;
  size_t count = 0, stride = 0;
  std::vector<PlyProperty> properties;
  std::vector<uint8_t> data;
  const PlyProperty* property(const std::string& name) const;
  double value(size_t row, const PlyProperty& p) const;
};
struct PlyFile {
  std::vector<PlyElement> elements;
  const PlyElement* find(const std::string& name) const;
};
PlyFile readPly(const std::string& path);
// Staged write; create_only links the file and leaves an existing one alone. False if it cannot be written.
bool writePly(const std::string& path, const std::vector<PlyElement>& elements, bool create_only);
PlyElement plyVertices(size_t count, const std::vector<std::pair<std::string, int>>& properties);
}
