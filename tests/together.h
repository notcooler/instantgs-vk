// Uploads test data into buffers that are allocated together, as training allocates them (Context::allocateTogether).
#pragma once
#include <vector>
#include "core/gpu.h"

struct Upload {
  igs::Buffer* buffer;
  const void* data;
  size_t bytes;
  template <class T> Upload(igs::Buffer* b, const std::vector<T>& v)
      : buffer(b), data(v.data()), bytes(v.size() * sizeof(T)) {}
};

inline void uploadTogether(igs::Context& ctx, const std::vector<Upload>& uploads) {
  std::vector<igs::Context::Part> parts;
  for (auto& u : uploads) parts.push_back({u.buffer, u.bytes});
  ctx.allocateTogether(parts);
  for (auto& u : uploads) if (u.bytes) ctx.upload(*u.buffer, u.data, u.bytes);
}
