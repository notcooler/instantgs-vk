// WebGPU part of core/gpu.h, which includes this. The work is done by web/src/gpu.ts.
#pragma once
#include <cstdint>
#include <memory>
#include <vector>

namespace igs {

struct Buffer;
struct NativeBuffer {
  uint32_t handle = 0;  // number of the buffer in gpu.ts; for host buffers `mapped` is C++ memory
  uint64_t offset = 0;  // of a slice in that buffer
  std::shared_ptr<Buffer> whole;  // what a slice is part of, and keeps alive
};
struct NativeCmd {};
struct NativeContext {
  struct Dead { uint32_t handle; void* mapped; uint64_t size; };
  std::vector<Dead> dead;  // dropped while a command was being recorded
};

}  // namespace igs
