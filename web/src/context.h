// WebGPU part of core/gpu.h, which includes this. The work is done by web/src/gpu.ts.
#pragma once
#include <cstdint>
#include <vector>

namespace igs {

struct NativeBuffer {
  uint32_t handle = 0;  // number of the buffer in gpu.ts; for host buffers `mapped` is C++ memory
};
struct NativeCmd {};
struct NativeContext {
  struct Dead { uint32_t handle; void* mapped; uint64_t size; };
  std::vector<Dead> dead;  // dropped while a command was being recorded
};

}  // namespace igs
