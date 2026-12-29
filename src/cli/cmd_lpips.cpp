#include <cstdio>
#include <stdexcept>
#include "cli/commands.h"
#include "core/platform.h"
#include "eval/lpips_weights.h"

namespace igs {
namespace {
constexpr char kHelp[] = R"(usage: instantgs lpips --vgg vgg16-397923af.pth --lin vgg.pth [-o FILE] [--fp16]

Converts the public LPIPS v0.1 (VGG16) checkpoints into the single file that scoring uses. Get them with:
  curl -LO https://download.pytorch.org/models/vgg16-397923af.pth
  curl -LO https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/master/lpips/weights/v0.1/vgg.pth

  --vgg FILE   torchvision VGG16 checkpoint
  --lin FILE   LPIPS v0.1 linear layers
  -o FILE      output, default ~/.cache/instantgs/lpips_vgg.igs
  --fp16       16-bit convolution weights: 29 MB instead of 59 MB, scores change by up to 1e-4

The file is found automatically at $INSTANTGS_LPIPS, as lpips_vgg.igs beside the executable, or at the default output.
)";
}

int cmdLpips(const Args& a) {
  std::string vgg, lin, out;
  bool half = false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i] == "--help" || a[i] == "-h") { fputs(kHelp, stdout); return 0; }
    if (a[i] == "--fp16") { half = true; continue; }
    std::string* to = a[i] == "--vgg" ? &vgg : a[i] == "--lin" ? &lin : a[i] == "-o" ? &out : nullptr;
    if (!to || i + 1 == a.size()) { fprintf(stderr, "%serror: bad argument %s\n", kHelp, a[i].c_str()); return 2; }
    *to = a[++i];
  }
  if (vgg.empty() || lin.empty()) { fprintf(stderr, "%serror: --vgg and --lin are required\n", kHelp); return 2; }
  if (out.empty()) {
    const auto home = homeFolder();
    if (home.empty()) throw std::runtime_error("no home folder found; pass -o FILE");
    out = (home / ".cache/instantgs/lpips_vgg.igs").string();
  }
  writeLpips(out, readTorchLpips(vgg, lin), half);
  printf("Wrote %s\n", out.c_str());
  return 0;
}
}  // namespace igs
