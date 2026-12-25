#pragma once
#include <array>
#include <string>
#include <vector>
namespace igs {
// Channels of the VGG16 convolutions up to conv5_3; an LPIPS tap follows convolutions 1, 3, 6, 9 and 12 (0-based).
constexpr std::array<int, 14> kVggChannels{3, 64, 64, 128, 128, 256, 256, 256, 512, 512, 512, 512, 512, 512};
constexpr std::array<int, 5> kLpipsTaps{1, 3, 6, 9, 12};

struct LpipsWeights {
  struct Conv { std::vector<float> weight /* [out][in][3][3] */, bias; };
  std::array<Conv, 13> conv;
  std::array<std::vector<float>, 5> lin;
};
// Reads the two PyTorch checkpoints LPIPS v0.1 is made of (legacy, non-zip torch.save format; no code is executed).
LpipsWeights readTorchLpips(const std::string& vgg_path, const std::string& lin_path);
// One file: "IGSLPIP1", then for each convolution weight and bias, then the linear weights, all little-endian; the
// convolution weights are fp16 when `half`, everything else fp32.
void writeLpips(const std::string& path, const LpipsWeights& w, bool half);
LpipsWeights readLpips(const std::string& path);
}
