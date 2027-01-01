#include "core/gpu.h"
#include "core/embedded.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace igs {

namespace {
constexpr VkDeviceSize kArenaBytes = 1 << 20;
constexpr uint32_t kMaxZones = 256;
VKAPI_ATTR VkBool32 VKAPI_CALL onMessage(VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* d, void*) {
  fprintf(stderr, "[vulkan] %s\n", d->pMessage);
  return VK_FALSE;
}
bool hasExtension(const std::vector<VkExtensionProperties>& e, const char* n) {
  return std::any_of(e.begin(), e.end(), [&](auto& p) { return !strcmp(p.extensionName, n); });
}
}

void vkCheck(VkResult r, const char* what) {
  if (r < 0) throw std::runtime_error(std::string(what) + " failed: VkResult " + std::to_string(int(r)));
}

Buffer::~Buffer() {
  if (!handle) return;
  // A Cmd that is being recorded signals submitted + 1.
  ctx->dead.push_back({handle, memory, size, ctx->submitted + (ctx->recording ? 1 : 0)});
}

Context::Context(const ContextOptions& o) {
  if (volkInitialize() != VK_SUCCESS)
    throw std::runtime_error("no Vulkan loader found (libvulkan.so.1); install a Vulkan driver");
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.pApplicationName = "instantgs";
  app.apiVersion = VK_API_VERSION_1_3;
  const char* env = getenv("INSTANTGS_VALIDATION");
  const bool validation = o.validation || (env && *env == '1');
  std::vector<const char*> layers, iext = o.instance_extensions;
  if (validation) { layers.push_back("VK_LAYER_KHRONOS_validation"); iext.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME); }
  VkDebugUtilsMessengerCreateInfoEXT dbg{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
  dbg.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
  dbg.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
  dbg.pfnUserCallback = onMessage;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  ici.enabledLayerCount = uint32_t(layers.size()); ici.ppEnabledLayerNames = layers.data();
  ici.enabledExtensionCount = uint32_t(iext.size()); ici.ppEnabledExtensionNames = iext.data();
  if (validation) ici.pNext = &dbg;
  vkCheck(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");
  volkLoadInstance(instance);
  if (validation) vkCheck(vkCreateDebugUtilsMessengerEXT(instance, &dbg, nullptr, &messenger), "debug messenger");

  uint32_t n = 0;
  vkEnumeratePhysicalDevices(instance, &n, nullptr);
  std::vector<VkPhysicalDevice> devices(n);
  vkEnumeratePhysicalDevices(instance, &n, devices.data());
  int index = o.device_index;
  if (const char* e = getenv("INSTANTGS_DEVICE"); e && index < 0) index = atoi(e);
  if (index >= int(n)) throw std::runtime_error("device index out of range");
  if (index < 0) {
    int best = -1;
    for (uint32_t i = 0; i < n; ++i) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(devices[i], &p);
      if (p.apiVersion < VK_API_VERSION_1_3) continue;
      const int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3
          : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? 1 : 0;
      if (score > best) { best = score; index = int(i); }
    }
  }
  if (index < 0) throw std::runtime_error("no Vulkan 1.3 device found");
  physical = devices[index];
  vkGetPhysicalDeviceMemoryProperties(physical, &mem_props);
  VkPhysicalDeviceSubgroupProperties sub{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
  VkPhysicalDeviceSubgroupSizeControlProperties sizes{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
                                                      &sub};
  VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sizes};
  vkGetPhysicalDeviceProperties2(physical, &p2);
  props = p2.properties;
  device_name = props.deviceName;
  for (uint32_t i = 0; i < mem_props.memoryHeapCount; ++i)
    if (mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
      device_memory = std::max(device_memory, mem_props.memoryHeaps[i].size);
  subgroup_size = sub.subgroupSize;

  vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, nullptr);
  std::vector<VkQueueFamilyProperties> fam(n);
  vkGetPhysicalDeviceQueueFamilyProperties(physical, &n, fam.data());
  queue_family = ~0u;
  for (uint32_t i = 0; i < n && queue_family == ~0u; ++i)
    if ((fam[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (fam[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) queue_family = i;
  for (uint32_t i = 0; i < n && queue_family == ~0u; ++i)
    if (fam[i].queueFlags & VK_QUEUE_COMPUTE_BIT) queue_family = i;
  if (queue_family == ~0u) throw std::runtime_error("no compute queue");

  vkEnumerateDeviceExtensionProperties(physical, nullptr, &n, nullptr);
  std::vector<VkExtensionProperties> ext(n);
  vkEnumerateDeviceExtensionProperties(physical, nullptr, &n, ext.data());
  std::vector<const char*> dext;
  if (o.swapchain) dext.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);

  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
  VkPhysicalDeviceVulkan13Features s13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &af};
  VkPhysicalDeviceVulkan12Features s12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &s13};
  VkPhysicalDeviceVulkan11Features s11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &s12};
  VkPhysicalDeviceFeatures2 s2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &s11};
  const bool ext_af = hasExtension(ext, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
  if (!ext_af) s13.pNext = nullptr;
  vkGetPhysicalDeviceFeatures2(physical, &s2);
  float_atomics = ext_af && af.shaderBufferFloat32AtomicAdd && !getenv("INSTANTGS_NO_FLOAT_ATOMICS");
  cas_shaders = !float_atomics;
  constexpr VkSubgroupFeatureFlags kClusters = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_CLUSTERED_BIT;
  subgroup_clusters = s13.computeFullSubgroups && s13.subgroupSizeControl && sizes.minSubgroupSize >= 16 &&
                      sizes.maxSubgroupSize <= 128 && (sub.supportedOperations & kClusters) == kClusters &&
                      (sub.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) && !getenv("INSTANTGS_NO_SUBGROUPS");
  const struct { VkBool32 ok; const char* name; } need[] = {
      {s2.features.shaderInt16, "shaderInt16"}, {s11.storageBuffer16BitAccess, "storageBuffer16BitAccess"},
      {s12.storageBuffer8BitAccess, "storageBuffer8BitAccess"}, {s12.shaderInt8, "shaderInt8"},
      {s12.scalarBlockLayout, "scalarBlockLayout"}, {s12.bufferDeviceAddress, "bufferDeviceAddress"},
      {s12.timelineSemaphore, "timelineSemaphore"}, {s12.vulkanMemoryModel, "vulkanMemoryModel"},
      {s13.synchronization2, "synchronization2"}};
  for (auto& r : need)
    if (!r.ok) throw std::runtime_error(std::string(props.deviceName) + " lacks required feature " + r.name);

  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT eaf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
  eaf.shaderBufferFloat32AtomicAdd = eaf.shaderBufferFloat32Atomics = VK_TRUE;
  VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  if (float_atomics) { e13.pNext = &eaf; dext.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME); }
  e13.synchronization2 = VK_TRUE; e13.dynamicRendering = s13.dynamicRendering; e13.maintenance4 = s13.maintenance4;
  e13.subgroupSizeControl = s13.subgroupSizeControl; e13.computeFullSubgroups = s13.computeFullSubgroups;
  VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &e13};
  e12.storageBuffer8BitAccess = e12.shaderInt8 = e12.scalarBlockLayout = e12.bufferDeviceAddress = VK_TRUE;
  e12.timelineSemaphore = e12.vulkanMemoryModel = VK_TRUE;
  e12.vulkanMemoryModelDeviceScope = s12.vulkanMemoryModelDeviceScope;
  e12.shaderFloat16 = s12.shaderFloat16; e12.shaderSubgroupExtendedTypes = s12.shaderSubgroupExtendedTypes;
  e12.hostQueryReset = s12.hostQueryReset;
  VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &e12};
  e11.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 e2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &e11};
  e2.features.shaderInt16 = VK_TRUE; e2.features.shaderInt64 = s2.features.shaderInt64;
  e2.features.largePoints = s2.features.largePoints; e2.features.wideLines = s2.features.wideLines;
  e2.features.fillModeNonSolid = s2.features.fillModeNonSolid;

  const float prio = 1;
  VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  qci.queueFamilyIndex = queue_family; qci.queueCount = 1; qci.pQueuePriorities = &prio;
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &e2};
  dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = uint32_t(dext.size()); dci.ppEnabledExtensionNames = dext.data();
  vkCheck(vkCreateDevice(physical, &dci, nullptr, &device), "vkCreateDevice");
  volkLoadDevice(device);
  vkGetDeviceQueue(device, queue_family, 0, &queue);

  VkSemaphoreTypeCreateInfo st{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &st};
  vkCheck(vkCreateSemaphore(device, &sci, nullptr, &timeline), "vkCreateSemaphore");
  VkPushConstantRange range{VK_SHADER_STAGE_ALL, 0, 8};
  VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pl.pushConstantRangeCount = 1; pl.pPushConstantRanges = &range;
  vkCheck(vkCreatePipelineLayout(device, &pl, nullptr, &layout), "vkCreatePipelineLayout");
  VkPipelineCacheCreateInfo pc{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  vkCheck(vkCreatePipelineCache(device, &pc, nullptr, &cache), "vkCreatePipelineCache");
  profile = getenv("INSTANTGS_PROFILE") != nullptr;
}

Context::~Context() {
  if (device) {
    vkDeviceWaitIdle(device);
    for (auto& c : ring) {
      if (c->queries) vkDestroyQueryPool(device, c->queries, nullptr);
      vkDestroyCommandPool(device, c->pool, nullptr);
    }
    ring.clear();
    for (auto& d : dead) { vkDestroyBuffer(device, d.b, nullptr); vkFreeMemory(device, d.m, nullptr); }
    dead.clear();
    for (auto& p : pipelines) vkDestroyPipeline(device, p.second, nullptr);
    vkDestroyPipelineCache(device, cache, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroySemaphore(device, timeline, nullptr);
    vkDestroyDevice(device, nullptr);
  }
  if (messenger) vkDestroyDebugUtilsMessengerEXT(instance, messenger, nullptr);
  if (instance) vkDestroyInstance(instance, nullptr);
}

void Context::collect() {
  if (dead.empty()) return;
  uint64_t v = 0;
  vkGetSemaphoreCounterValue(device, timeline, &v);
  std::erase_if(dead, [&](Dead& d) {
    if (d.value > v) return false;
    vkDestroyBuffer(device, d.b, nullptr); vkFreeMemory(device, d.m, nullptr);
    allocated -= d.size;
    return true;
  });
}

Buffer Context::buffer(VkDeviceSize bytes, Mem mem) {
  if (bytes > (VkDeviceSize(16) << 20)) collect();  // large: first free what finished work no longer uses
  Buffer b;
  b.ctx = this;
  b.size = std::max<VkDeviceSize>(16, (bytes + 15) & ~VkDeviceSize(15));
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = b.size;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
             VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
             VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
  vkCheck(vkCreateBuffer(device, &bi, nullptr, &b.handle), "vkCreateBuffer");
  VkMemoryRequirements req;
  vkGetBufferMemoryRequirements(device, b.handle, &req);
  using F = VkMemoryPropertyFlags;
  const F host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
  const std::vector<F> wanted = mem == Mem::Device ? std::vector<F>{VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0}
      : mem == Mem::Upload ? std::vector<F>{host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host}
                           : std::vector<F>{host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, host};
  VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &fi};
  ai.allocationSize = req.size;
  VkResult r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
  for (int attempt = 0; attempt < 2 && !b.memory; ++attempt) {
    if (attempt) { waitIdle(); collect(); }  // release deferred buffers, then retry
    for (F f : wanted)
      for (uint32_t i = 0; i < mem_props.memoryTypeCount && !b.memory; ++i)
        if ((req.memoryTypeBits >> i & 1) && (mem_props.memoryTypes[i].propertyFlags & f) == f) {
          ai.memoryTypeIndex = i;
          r = vkAllocateMemory(device, &ai, nullptr, &b.memory);
          if (r != VK_SUCCESS) b.memory = VK_NULL_HANDLE;
          else if (mem == Mem::Device && !f && !spilled &&
                   !(mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            spilled = true;
            fprintf(stderr, "warning: GPU memory is full; continuing in system memory, which is much slower\n");
          }
        }
  }
  if (!b.memory) {
    vkDestroyBuffer(device, b.handle, nullptr);
    b.handle = VK_NULL_HANDLE;
    throw std::runtime_error("cannot allocate a " + std::to_string(b.size >> 20) + " MiB buffer (VkResult " +
                             std::to_string(int(r)) + ", " + std::to_string(allocated >> 20) + " MiB in use)");
  }
  allocated += b.size; peak_allocated = std::max(peak_allocated, allocated);
  vkCheck(vkBindBufferMemory(device, b.handle, b.memory, 0), "vkBindBufferMemory");
  if (mem != Mem::Device) vkCheck(vkMapMemory(device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped), "vkMapMemory");
  VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
  bda.buffer = b.handle;
  b.addr = vkGetBufferDeviceAddress(device, &bda);
  return b;
}

Cmd& Context::begin() {
  if (recording) throw std::logic_error("Context::begin: a command buffer is already being recorded");
  if (ring.empty())
    for (int i = 0; i < kFramesInFlight; ++i) {
      auto c = std::make_unique<Cmd>();
      c->ctx = this;
      VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
      pi.queueFamilyIndex = queue_family;
      vkCheck(vkCreateCommandPool(device, &pi, nullptr, &c->pool), "vkCreateCommandPool");
      VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
      ai.commandPool = c->pool; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
      vkCheck(vkAllocateCommandBuffers(device, &ai, &c->cb), "vkAllocateCommandBuffers");
      c->arena = buffer(kArenaBytes, Mem::Upload);
      ring.push_back(std::move(c));
    }
  Cmd& c = *ring[ring_next];
  ring_next = (ring_next + 1) % ring.size();
  wait(c.value);
  readZones(c);
  collect();
  vkCheck(vkResetCommandPool(device, c.pool, 0), "vkResetCommandPool");
  c.arena_used = 0;
  c.value = submitted + 1;
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkCheck(vkBeginCommandBuffer(c.cb, &bi), "vkBeginCommandBuffer");
  recording = true;
  c.barrier();  // order against earlier submissions
  if (profile) {
    if (!c.queries) {
      VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
      qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = kMaxZones + 1;
      vkCheck(vkCreateQueryPool(device, &qi, nullptr, &c.queries), "vkCreateQueryPool");
    }
    vkCmdResetQueryPool(c.cb, c.queries, 0, kMaxZones + 1);
  }
  return c;
}

uint64_t Context::submit(Cmd& c) {
  c.barrier();
  if (profile && !c.zones.empty())
    vkCmdWriteTimestamp2(c.cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, c.queries, uint32_t(c.zones.size()));
  vkCheck(vkEndCommandBuffer(c.cb), "vkEndCommandBuffer");
  VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  ci.commandBuffer = c.cb;
  VkSemaphoreSubmitInfo sig{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  sig.semaphore = timeline; sig.value = c.value; sig.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  si.commandBufferInfoCount = 1; si.pCommandBufferInfos = &ci;
  si.signalSemaphoreInfoCount = 1; si.pSignalSemaphoreInfos = &sig;
  vkCheck(vkQueueSubmit2(queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit2");
  submitted = c.value;
  recording = false;
  return c.value;
}

bool Context::done(uint64_t value) {
  uint64_t v = 0;
  vkCheck(vkGetSemaphoreCounterValue(device, timeline, &v), "vkGetSemaphoreCounterValue");
  return v >= value;
}

void Context::wait(uint64_t value) {
  VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
  wi.semaphoreCount = 1; wi.pSemaphores = &timeline; wi.pValues = &value;
  vkCheck(vkWaitSemaphores(device, &wi, UINT64_MAX), "vkWaitSemaphores");
}

void Context::waitIdle() { wait(submitted); }

void Context::run(const std::function<void(Cmd&)>& record) {
  Cmd& c = begin();
  try { record(c); } catch (...) { submit(c); waitIdle(); throw; }
  wait(submit(c));
}

void Context::allocateTogether(const std::vector<Part>& parts) {  // no bindings here, so nothing to save
  for (auto& p : parts) *p.buffer = Buffer{};
  for (auto& p : parts) *p.buffer = buffer(p.bytes);
}

void Context::upload(const Buffer& dst, const void* data, size_t bytes, VkDeviceSize off) {
  if (!bytes) return;
  Buffer s = buffer(bytes, Mem::Upload);
  memcpy(s.mapped, data, bytes);
  run([&](Cmd& c) { c.copy(s, dst, bytes, 0, off); });
}

void Context::download(const Buffer& src, void* data, size_t bytes, VkDeviceSize off) {
  if (!bytes) return;
  Buffer s = buffer(bytes, Mem::Readback);
  run([&](Cmd& c) { c.copy(src, s, bytes, off, 0); });
  memcpy(data, s.mapped, bytes);
}

VkShaderModule NativeContext::shaderModule(const std::string& file) {
  const Embedded* found = nullptr;
  for (size_t i = 0; i < kEmbeddedCount; ++i) {
    if (!found && file == kEmbedded[i].name) found = &kEmbedded[i];
    if (cas_shaders && file + "@cas" == kEmbedded[i].name) { found = &kEmbedded[i]; break; }
  }
  if (!found) throw std::logic_error("no embedded shader " + file);
  VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  mi.codeSize = found->bytes; mi.pCode = found->words;
  VkShaderModule m;
  vkCheck(vkCreateShaderModule(device, &mi, nullptr, &m), "vkCreateShaderModule");
  return m;
}

VkPipeline NativeContext::pipeline(const std::string& name, const std::vector<uint32_t>& spec) {
  auto key = std::make_pair(name, spec);
  if (auto it = pipelines.find(key); it != pipelines.end()) return it->second;
  VkShaderModule m = shaderModule(name + ".comp");
  std::vector<VkSpecializationMapEntry> entries;
  for (uint32_t i = 0; i < spec.size(); ++i) entries.push_back({i, i * 4, 4});
  VkSpecializationInfo si{uint32_t(entries.size()), entries.data(), spec.size() * 4, spec.data()};
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  if (name.ends_with("_subgroup")) ci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
  ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; ci.stage.module = m; ci.stage.pName = "main";
  ci.stage.pSpecializationInfo = spec.empty() ? nullptr : &si;
  ci.layout = layout;
  VkPipeline p = VK_NULL_HANDLE;
  const VkResult r = vkCreateComputePipelines(device, cache, 1, &ci, nullptr, &p);
  vkDestroyShaderModule(device, m, nullptr);
  vkCheck(r, ("pipeline " + name).c_str());
  return pipelines[key] = p;
}

Addr Cmd::push(const void* data, size_t bytes) {
  const VkDeviceSize at = (arena_used + 15) & ~VkDeviceSize(15);
  if (at + bytes > arena.size) {  // the old arena stays alive until this submission finishes
    arena = ctx->buffer(std::max<VkDeviceSize>(arena.size * 2, bytes * 2), Mem::Upload);
    arena_used = 0;
    return push(data, bytes);
  }
  memcpy(static_cast<char*>(arena.mapped) + at, data, bytes);
  arena_used = at + bytes;
  return arena.addr + at;
}

void Cmd::dispatchRaw(const std::string& name, const void* params, size_t bytes, uint32_t x, uint32_t y, uint32_t z,
                      const std::vector<uint32_t>& spec) {
  if (!x || !y || !z) return;
  const Addr at = push(params, bytes);
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipeline(name, spec));
  vkCmdPushConstants(cb, ctx->layout, VK_SHADER_STAGE_ALL, 0, 8, &at);
  vkCmdDispatch(cb, x, y, z);
}

void Cmd::dispatchIndirectRaw(const std::string& name, const void* params, size_t bytes, const Buffer& args,
                              DeviceSize offset, const std::vector<uint32_t>& spec) {
  const Addr at = push(params, bytes);
  vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipeline(name, spec));
  vkCmdPushConstants(cb, ctx->layout, VK_SHADER_STAGE_ALL, 0, 8, &at);
  vkCmdDispatchIndirect(cb, args.handle, offset);
}

void Cmd::barrier() {
  VkMemoryBarrier2 m{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  m.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  m.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
  m.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
  m.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT;
  VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  d.memoryBarrierCount = 1; d.pMemoryBarriers = &m;
  vkCmdPipelineBarrier2(cb, &d);
}

void Cmd::fill(const Buffer& b, uint32_t v, VkDeviceSize off, VkDeviceSize bytes) {
  if (bytes) vkCmdFillBuffer(cb, b.handle, off, bytes, v);
}

void Cmd::copy(const Buffer& s, const Buffer& d, VkDeviceSize bytes, VkDeviceSize so, VkDeviceSize to) {
  if (!bytes) return;
  VkBufferCopy r{so, to, bytes};
  vkCmdCopyBuffer(cb, s.handle, d.handle, 1, &r);
}

void Cmd::zone(const char* name) {
  if (!ctx->profile || zones.size() >= kMaxZones) return;
  barrier();
  vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries, uint32_t(zones.size()));
  zones.push_back(name);
}

void Context::readZones(Cmd& c) {
  if (c.zones.empty()) return;
  std::vector<uint64_t> t(c.zones.size() + 1);
  vkGetQueryPoolResults(device, c.queries, 0, uint32_t(t.size()), t.size() * 8, t.data(), 8,
                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
  for (size_t i = 0; i < c.zones.size(); ++i)
    zone_ms[c.zones[i]] += double(t[i + 1] - t[i]) * props.limits.timestampPeriod * 1e-6;
  c.zones.clear();
}

}  // namespace igs
