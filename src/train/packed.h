// CPU side of shaders/common/packed.glsl.
#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include "train/types.h"
namespace igs {

constexpr int kPackedRestWords = 12;

// Specialization constants for shaders including packed.glsl: `first` are ids 0.., PACKED is id 7.
inline std::vector<uint32_t> packedSpec(bool packed, std::vector<uint32_t> first = {}) {
  if (!packed) return first;
  first.resize(8, 0);
  first[7] = 1;
  return first;
}

// Largest |first moment| / sqrt(second moment) that Adam can reach, with a margin for the rounding of the root.
// For SH the root covers the mean square of three channels. Infinite when beta1^2 >= beta2: packing is then impossible.
inline double momentRatioLimit(double beta1, double beta2, bool sh) {
  const double q = beta1 * beta1 / beta2;
  if (q >= 1) return INFINITY;
  return (sh ? 1.05 * std::sqrt(3.0) : 1.01) * (1 - beta1) / std::sqrt((1 - beta2) * (1 - q));
}
inline bool canPack(double beta1, double beta2) { return momentRatioLimit(beta1, beta2, true) < 1000; }

inline int restBand(int value) { return value < 9 ? 0 : value < 24 ? 1 : 2; }

inline void unpackRest(const uint32_t* words, float* rest) {
  const auto* codes = reinterpret_cast<const int8_t*>(words);
  for (int i = 0; i < kShRest; ++i) rest[i] = std::ldexp(float(codes[i]), codes[kShRest + restBand(i)]);
}

inline void packRest(const float* rest, uint32_t* words) {
  auto* codes = reinterpret_cast<int8_t*>(words);
  int exponent[3];
  for (int b = 0; b < 3; ++b) {
    float largest = 0;
    for (int i = 0; i < kShRest; ++i) if (restBand(i) == b) largest = std::max(largest, std::abs(rest[i]));
    const uint32_t bits = std::bit_cast<uint32_t>(largest);
    exponent[b] = std::max(int(bits >> 23) - 127 - ((bits & 0x7fffffu) <= 0x7e0000u ? 6 : 5), -100);
    codes[kShRest + b] = int8_t(exponent[b]);
  }
  for (int i = 0; i < kShRest; ++i) codes[i] = int8_t(std::lrint(std::ldexp(rest[i], -exponent[restBand(i)])));
}

}  // namespace igs
