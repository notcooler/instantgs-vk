#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include "cli/commands.h"
#include "data/dataset.h"

namespace igs {
namespace {
constexpr char kHelp[] = R"(usage: instantgs export -m MODEL [-o FILE] [--iteration N]

Writes a trained model as a standard 3D Gaussian Splatting PLY (all float32), which SuperSplat, PlayCanvas, Spark and
most other tools read. Models are saved with 8-bit SH coefficients in InstantGS's own layout, which they
misread, some without an error.

  -m, --model_path DIR   folder written by `instantgs train`
  -o, --output FILE      default MODEL/export.ply
  --iteration N          default: the latest saved one

InstantGS trains with a screen-space filter and opacity compensation, so turn antialiasing on in the other renderer,
in PlayCanvas: app.scene.gsplat.antiAlias = true. Small differences remain, because --compact_box_mult below 1 cuts
splats off closer to their centre than others do.
)";
}

int cmdExport(const Args& a) {
  std::string model, out, iteration;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] == "--help" || a[i] == "-h") { fputs(kHelp, stdout); return 0; }
    std::string* to = a[i] == "-m" || a[i] == "--model_path" ? &model : a[i] == "-o" || a[i] == "--output" ? &out
                      : a[i] == "--iteration" ? &iteration : nullptr;
    if (!to || i + 1 == a.size()) { fprintf(stderr, "%serror: bad argument %s\n", kHelp, a[i].c_str()); return 2; }
    *to = a[++i];
  }
  if (model.empty()) { fprintf(stderr, "%serror: -m is required\n", kHelp); return 2; }
  char* end = nullptr;
  const long wanted = std::strtol(iteration.c_str(), &end, 10);
  if (*end || wanted < 0) throw std::runtime_error("argument --iteration: must be a nonnegative integer, got " + iteration);
  const std::string in = pointCloudPath(model, iteration.empty() ? findMaxIteration(model) : int(wanted));
  if (out.empty()) out = (std::filesystem::path(model) / "export.ply").string();
  std::error_code ec;
  if (std::filesystem::equivalent(in, out, ec)) throw std::runtime_error("the output would replace the model itself");
  const HostModel m = loadPly(in);
  saveStandardPly(out, m);
  printf("Wrote %s: %zu Gaussians, %.0f MB\n", out.c_str(), m.count, double(std::filesystem::file_size(out)) / 1e6);
  return 0;
}
}  // namespace igs
