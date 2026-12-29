// Vulkan 1.3 part of core/gpu.h, which includes this. No descriptor sets: every shader receives ONE push constant, the
// device address of its parameter block (copied into a per-submission arena), and reaches buffers through
// buffer_reference pointers stored in that block. See shaders/common/base.glsl.
#pragma once
#include <volk.h>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace igs {

struct NativeBuffer {
  VkBuffer handle = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
};

struct NativeCmd {
  VkCommandBuffer cb = VK_NULL_HANDLE;
  VkCommandPool pool = VK_NULL_HANDLE;
  VkQueryPool queries = VK_NULL_HANDLE;
};

struct NativeContext {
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
  struct Dead { VkBuffer b; VkDeviceMemory m; VkDeviceSize size; uint64_t value; };
  std::vector<Dead> dead;
  std::map<std::pair<std::string, std::vector<uint32_t>>, VkPipeline> pipelines;
  VkPipeline pipeline(const std::string& name, const std::vector<uint32_t>& spec = {});  // cached
  VkShaderModule shaderModule(const std::string& file);  // e.g. "viewer/point.vert"; caller destroys
  bool cas_shaders = false;         // no float atomics: use the CAS builds
};

void vkCheck(VkResult r, const char* what);

}  // namespace igs
