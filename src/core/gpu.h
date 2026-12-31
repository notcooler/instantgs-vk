// The GPU interface that every module uses. Two implementations: Vulkan (core/vk.*) and WebGPU (web/src/context.*).
// A shader receives one parameter block, a C++ struct that holds the addresses of its buffers and its scalars; see
// shaders/common/base.glsl and web/PLAN.md. The backend headers define NativeBuffer, NativeCmd and NativeContext.
#pragma once
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace igs {

using DeviceSize = uint64_t;
using Addr = uint64_t;  // of a byte in a device buffer; 0 is null
constexpr DeviceSize kWholeSize = ~DeviceSize(0);
struct Context;

}  // namespace igs
#ifdef __EMSCRIPTEN__
#include "context.h"
#else
#include "core/vk.h"
#endif
namespace igs {

enum class Mem { Device, Upload /* host visible, write */, Readback /* host visible, cached if available */ };

// Movable owner. Destruction is deferred until all work submitted so far has finished, so dropping or replacing a
// buffer that an earlier submission uses is safe (one that a still-recording Cmd uses is safe too).
struct Buffer : NativeBuffer {
  Context* ctx = nullptr;
  Addr addr = 0;
  DeviceSize size = 0;
  void* mapped = nullptr;
  Buffer() = default;
  Buffer(Buffer&& o) noexcept { swap(o); }
  Buffer& operator=(Buffer&& o) noexcept { if (this != &o) { Buffer t(std::move(o)); swap(t); } return *this; }
  ~Buffer();
  explicit operator bool() const { return handle != 0; }
  operator Addr() const { return addr; }  // lets a Buffer be assigned to an Addr field of a parameter block
  template <class T> T* as() const { return static_cast<T*>(mapped); }
  void swap(Buffer& o) noexcept {
    std::swap(static_cast<NativeBuffer&>(*this), static_cast<NativeBuffer&>(o)); std::swap(ctx, o.ctx);
    std::swap(addr, o.addr); std::swap(size, o.size); std::swap(mapped, o.mapped);
  }
};

// One command buffer being recorded.
struct Cmd : NativeCmd {
  Context* ctx = nullptr;
  Buffer arena;  // parameter blocks and pushed data
  DeviceSize arena_used = 0;
  uint64_t value = 0;  // timeline value this command buffer signals (valid from begin())

  // Copies bytes into the arena and returns their device address (16-byte aligned).
  Addr push(const void* data, size_t bytes);
  template <class T> Addr push(const T& v) { return push(&v, sizeof v); }
  template <class T> Addr pushArray(const std::vector<T>& v) { return push(v.data(), v.size() * sizeof(T)); }

  // name is the shader path under shaders/ without ".comp", e.g. "raster/project". spec sets specialization constants
  // 0..n-1. Dispatch counts are workgroups.
  template <class P> void dispatch(const std::string& name, const P& params, uint32_t x, uint32_t y = 1, uint32_t z = 1,
                                   const std::vector<uint32_t>& spec = {}) {
    static_assert(std::is_trivially_copyable_v<P>);
    dispatchRaw(name, &params, sizeof params, x, y, z, spec);
  }
  template <class P> void dispatchIndirect(const std::string& name, const P& params, const Buffer& args,
                                           DeviceSize offset = 0, const std::vector<uint32_t>& spec = {}) {
    dispatchIndirectRaw(name, &params, sizeof params, args, offset, spec);
  }
  void dispatchRaw(const std::string& name, const void* params, size_t bytes, uint32_t x, uint32_t y, uint32_t z,
                   const std::vector<uint32_t>& spec);
  void dispatchIndirectRaw(const std::string& name, const void* params, size_t bytes, const Buffer& args,
                           DeviceSize offset, const std::vector<uint32_t>& spec);

  // Full memory barrier among compute, indirect-argument reads, transfer and host reads. Dispatches are NOT ordered
  // implicitly: call this between any two that depend on each other.
  void barrier();
  void fill(const Buffer& b, uint32_t value = 0, DeviceSize offset = 0, DeviceSize bytes = kWholeSize);  // transfer
  void copy(const Buffer& src, const Buffer& dst, DeviceSize bytes, DeviceSize src_off = 0, DeviceSize dst_off = 0);

  // Optional GPU timing: time from this call to the next zone()/submit is added to ctx.zone_ms[name] when
  // ctx.profile is set (no-op otherwise). Implies a barrier when profiling.
  void zone(const char* name);
  std::vector<const char*> zones;
};

struct ContextOptions {
  bool validation = false;          // also enabled by env INSTANTGS_VALIDATION=1
  int device_index = -1;            // -1: best discrete GPU; also env INSTANTGS_DEVICE
  std::vector<const char*> instance_extensions;  // the viewer adds surface extensions
  bool swapchain = false;
};

struct Context : NativeContext {
  std::string device_name;
  DeviceSize device_memory = 0;     // 0: unknown
  uint32_t subgroup_size = 0;       // device default; shaders must not assume a specific size
  bool subgroup_clusters = false;   // shaders named *_subgroup may be used: clustered arithmetic, full subgroups >= 16
  bool float_atomics = false;       // else shaders including atomic_float.glsl use their CAS build automatically
  uint64_t submitted = 0;           // last submitted timeline value
  DeviceSize allocated = 0, peak_allocated = 0;
  bool spilled = false;             // a device buffer had to be placed in system memory
  bool profile = false;
  std::map<std::string, double> zone_ms;

  explicit Context(const ContextOptions& o = {});
  ~Context();
  Context(const Context&) = delete;

  Buffer buffer(DeviceSize bytes, Mem mem = Mem::Device);  // bytes==0 is allocated as 16; contents undefined
  // Allocates several device buffers and assigns them; what they held is released first. In WebGPU they are slices of
  // one GPU buffer, so a shader needs only one binding for all of them (Chrome allows 10 on Macs). Shaders must then
  // see one element type: f32 and vec3f go together, as do u32 and atomic u32.
  struct Part { Buffer* buffer; DeviceSize bytes; };
  void allocateTogether(const std::vector<Part>& parts);

  // Asynchronous path. begin() blocks only when kFramesInFlight submissions are still running.
  static constexpr int kFramesInFlight = 4;
  Cmd& begin();
  uint64_t submit(Cmd& cmd);        // returns the timeline value it signals
  bool done(uint64_t value);
  void wait(uint64_t value);
  void waitIdle();
  // Synchronous helper: records, submits and waits.
  void run(const std::function<void(Cmd&)>& record);

  // Synchronous staging copies.
  void upload(const Buffer& dst, const void* data, size_t bytes, DeviceSize dst_off = 0);
  void download(const Buffer& src, void* data, size_t bytes, DeviceSize src_off = 0);
  template <class T> Buffer bufferFrom(const std::vector<T>& v) {
    Buffer b = buffer(v.size() * sizeof(T)); if (!v.empty()) upload(b, v.data(), v.size() * sizeof(T)); return b;
  }
  template <class T> std::vector<T> read(const Buffer& b, size_t count, DeviceSize off = 0) {
    std::vector<T> v(count); if (count) download(b, v.data(), count * sizeof(T), off); return v;
  }

private:
  friend struct Buffer;
  std::vector<std::unique_ptr<Cmd>> ring;
  size_t ring_next = 0;
  bool recording = false;
  void collect();
  void readZones(Cmd& c);
};

inline uint32_t groups(uint64_t n, uint32_t local) { return uint32_t((n + local - 1) / local); }

}  // namespace igs
