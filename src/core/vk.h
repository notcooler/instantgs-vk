// Minimal Vulkan 1.3 compute layer. No descriptor sets: every shader receives ONE push constant, the device address
// of its parameter block (copied by Cmd::dispatch into a per-submission arena), and reaches buffers through
// buffer_reference pointers stored in that block. See shaders/common/base.glsl.
#pragma once
#include <volk.h>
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

using Addr = VkDeviceAddress;
struct Context;

enum class Mem { Device, Upload /* host visible, write */, Readback /* host visible, cached if available */ };

// Movable owner. Destruction is deferred until all work submitted so far has finished, so dropping or replacing a
// buffer that an earlier submission uses is safe (one that a still-recording Cmd uses is safe too).
struct Buffer {
  Context* ctx = nullptr;
  VkBuffer handle = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  Addr addr = 0;
  VkDeviceSize size = 0;
  void* mapped = nullptr;
  Buffer() = default;
  Buffer(Buffer&& o) noexcept { swap(o); }
  Buffer& operator=(Buffer&& o) noexcept { if (this != &o) { Buffer t(std::move(o)); swap(t); } return *this; }
  ~Buffer();
  explicit operator bool() const { return handle != VK_NULL_HANDLE; }
  operator Addr() const { return addr; }  // lets a Buffer be assigned to an Addr field of a parameter block
  template <class T> T* as() const { return static_cast<T*>(mapped); }
  void swap(Buffer& o) noexcept {
    std::swap(ctx, o.ctx); std::swap(handle, o.handle); std::swap(memory, o.memory);
    std::swap(addr, o.addr); std::swap(size, o.size); std::swap(mapped, o.mapped);
  }
};

struct Pipeline { VkPipeline handle = VK_NULL_HANDLE; };

// One command buffer being recorded.
struct Cmd {
  Context* ctx = nullptr;
  VkCommandBuffer cb = VK_NULL_HANDLE;
  VkCommandPool pool = VK_NULL_HANDLE;
  Buffer arena;
  VkDeviceSize arena_used = 0;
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
    dispatchRaw(name, push(params), x, y, z, spec);
  }
  template <class P> void dispatchIndirect(const std::string& name, const P& params, const Buffer& args,
                                           VkDeviceSize offset = 0, const std::vector<uint32_t>& spec = {}) {
    dispatchIndirectRaw(name, push(params), args, offset, spec);
  }
  void dispatchRaw(const std::string& name, Addr params, uint32_t x, uint32_t y, uint32_t z, const std::vector<uint32_t>& spec);
  void dispatchIndirectRaw(const std::string& name, Addr params, const Buffer& args, VkDeviceSize offset,
                           const std::vector<uint32_t>& spec);

  // Full memory barrier among compute, indirect-argument reads, transfer and host reads. Dispatches are NOT ordered
  // implicitly: call this between any two that depend on each other.
  void barrier();
  void fill(const Buffer& b, uint32_t value = 0, VkDeviceSize offset = 0, VkDeviceSize bytes = VK_WHOLE_SIZE);  // transfer
  void copy(const Buffer& src, const Buffer& dst, VkDeviceSize bytes, VkDeviceSize src_off = 0, VkDeviceSize dst_off = 0);

  // Optional GPU timing: time from this call to the next zone()/submit is added to ctx.zone_ms[name] when
  // ctx.profile is set (no-op otherwise). Implies a barrier when profiling.
  void zone(const char* name);
  std::vector<const char*> zones;
  VkQueryPool queries = VK_NULL_HANDLE;
};

struct ContextOptions {
  bool validation = false;          // also enabled by env INSTANTGS_VALIDATION=1
  int device_index = -1;            // -1: best discrete GPU; also env INSTANTGS_DEVICE
  std::vector<const char*> instance_extensions;  // the viewer adds surface extensions
  bool swapchain = false;
};

struct Context {
  VkInstance instance = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
  VkPhysicalDevice physical = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  uint32_t queue_family = 0;        // graphics + compute + transfer
  VkQueue queue = VK_NULL_HANDLE;
  VkSemaphore timeline = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipelineCache cache = VK_NULL_HANDLE;
  VkPhysicalDeviceProperties props{};
  VkPhysicalDeviceMemoryProperties mem_props{};
  uint32_t subgroup_size = 0;       // device default; shaders must not assume a specific size
  bool subgroup_clusters = false;   // shaders named *_subgroup may be used: clustered arithmetic, full subgroups >= 16
  bool float_atomics = false;       // else shaders including atomic_float.glsl use their CAS build automatically
  uint64_t submitted = 0;           // last submitted timeline value
  VkDeviceSize allocated = 0, peak_allocated = 0;
  bool spilled = false;             // a device buffer had to be placed in system memory
  bool profile = false;
  std::map<std::string, double> zone_ms;

  explicit Context(const ContextOptions& o = {});
  ~Context();
  Context(const Context&) = delete;

  Buffer buffer(VkDeviceSize bytes, Mem mem = Mem::Device);  // bytes==0 is allocated as 16; contents undefined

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
  void upload(const Buffer& dst, const void* data, size_t bytes, VkDeviceSize dst_off = 0);
  void download(const Buffer& src, void* data, size_t bytes, VkDeviceSize src_off = 0);
  template <class T> Buffer bufferFrom(const std::vector<T>& v) {
    Buffer b = buffer(v.size() * sizeof(T)); if (!v.empty()) upload(b, v.data(), v.size() * sizeof(T)); return b;
  }
  template <class T> std::vector<T> read(const Buffer& b, size_t count, VkDeviceSize off = 0) {
    std::vector<T> v(count); if (count) download(b, v.data(), count * sizeof(T), off); return v;
  }

  VkPipeline pipeline(const std::string& name, const std::vector<uint32_t>& spec = {});  // cached
  VkShaderModule shaderModule(const std::string& file);  // e.g. "viewer/point.vert"; caller destroys

private:
  friend struct Buffer;
  struct Dead { VkBuffer b; VkDeviceMemory m; VkDeviceSize size; uint64_t value; };
  std::vector<Dead> dead;
  std::vector<std::unique_ptr<Cmd>> ring;
  size_t ring_next = 0;
  bool recording = false;
  std::map<std::pair<std::string, std::vector<uint32_t>>, VkPipeline> pipelines;
  void collect();
  void readZones(Cmd& c);
};

void vkCheck(VkResult r, const char* what);
inline uint32_t groups(uint64_t n, uint32_t local) { return uint32_t((n + local - 1) / local); }

}  // namespace igs
