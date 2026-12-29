// embed <out.cpp> <manifest>: manifest lines are "name path" (the path may hold spaces); emits a table of 32-bit word arrays.
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  std::ifstream manifest(argv[2]);
  FILE* out = fopen(argv[1], "w");
  if (!manifest || !out) return 1;
  fprintf(out, "#include \"core/embedded.h\"\nnamespace igs {\n");
  std::string name, path, table;
  int n = 0;
  while (manifest >> name && std::getline(manifest >> std::ws, path)) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(f)), {});
    if (bytes.empty()) { fprintf(stderr, "embed: cannot read %s\n", path.c_str()); return 1; }
    const size_t size = bytes.size();
    bytes.resize((size + 3) / 4 * 4);
    const auto* w = reinterpret_cast<const uint32_t*>(bytes.data());
    fprintf(out, "static const uint32_t e%d[] = {", n);
    for (size_t i = 0; i < bytes.size() / 4; ++i) fprintf(out, "%s0x%x,", i % 16 ? "" : "\n", w[i]);
    fprintf(out, "};\n");
    table += "  {\"" + name + "\", e" + std::to_string(n) + ", " + std::to_string(size) + "},\n";
    ++n;
  }
  fprintf(out, "const Embedded kEmbedded[] = {\n%s};\nconst size_t kEmbeddedCount = %d;\n}\n", table.c_str(), n);
  return fclose(out) != 0;
}
