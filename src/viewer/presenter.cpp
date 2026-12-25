#include "viewer/presenter.h"

#include <algorithm>

#include "data/dataset.h"

namespace igs::viewer {
namespace {

void imageBarrier(VkCommandBuffer cb, VkImage image, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to,
                  VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
                  VkAccessFlags2 dst_access) {
  VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
  b.srcStageMask = src_stage;
  b.srcAccessMask = src_access;
  b.dstStageMask = dst_stage;
  b.dstAccessMask = dst_access;
  b.oldLayout = from;
  b.newLayout = to;
  b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  b.image = image;
  b.subresourceRange = {aspect, 0, 1, 0, 1};
  VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  d.imageMemoryBarrierCount = 1;
  d.pImageMemoryBarriers = &b;
  vkCmdPipelineBarrier2(cb, &d);
}

VkImageView makeView(VkDevice device, VkImage image, VkFormat format, VkImageAspectFlags aspect) {
  VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  vi.image = image;
  vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
  vi.format = format;
  vi.subresourceRange = {aspect, 0, 1, 0, 1};
  VkImageView view;
  vkCheck(vkCreateImageView(device, &vi, nullptr, &view), "vkCreateImageView");
  return view;
}

VkSemaphore makeSemaphore(VkDevice device) {
  VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  VkSemaphore s;
  vkCheck(vkCreateSemaphore(device, &si, nullptr, &s), "vkCreateSemaphore");
  return s;
}

constexpr auto kColorStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
constexpr auto kColorWrite = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
constexpr auto kDepthStages =
    VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;

}  // namespace

Presenter::Presenter(Context& ctx, VkSurfaceKHR surface, int width, int height) : ctx_(ctx), surface_(surface) {
  VkBool32 supported = VK_FALSE;
  vkGetPhysicalDeviceSurfaceSupportKHR(ctx.physical, ctx.queue_family, surface, &supported);
  if (!supported) throw std::runtime_error(std::string(ctx.props.deviceName) + " cannot present to this window");
  uint32_t n = 0;
  vkCheck(vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physical, surface, &n, nullptr), "surface formats");
  std::vector<VkSurfaceFormatKHR> formats(n);
  vkCheck(vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physical, surface, &n, formats.data()), "surface formats");
  for (const auto& f : formats)
    if (f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR && format_ == VK_FORMAT_UNDEFINED &&
        (f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM))
      format_ = f.format;
  if (format_ == VK_FORMAT_UNDEFINED) throw std::runtime_error("the window has no 8-bit UNORM surface format");

  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pi.queueFamilyIndex = ctx.queue_family;
  vkCheck(vkCreateCommandPool(ctx.device, &pi, nullptr, &pool_), "vkCreateCommandPool");
  for (Slot& slot : slots_) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    vkCheck(vkAllocateCommandBuffers(ctx.device, &ai, &slot.cb), "vkAllocateCommandBuffers");
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    vkCheck(vkCreateFence(ctx.device, &fi, nullptr, &slot.fence), "vkCreateFence");
    slot.acquired = makeSemaphore(ctx.device);
    slot.params = ctx.buffer(Graphics::kParamBytes, Mem::Upload);
  }
  createSwapchain(width, height);
}

Presenter::~Presenter() {
  vkDeviceWaitIdle(ctx_.device);
  destroySwapchain();
  for (Slot& slot : slots_) {
    vkDestroyFence(ctx_.device, slot.fence, nullptr);
    vkDestroySemaphore(ctx_.device, slot.acquired, nullptr);
  }
  vkDestroyCommandPool(ctx_.device, pool_, nullptr);
}

void Presenter::createSwapchain(int width, int height) {
  VkSurfaceCapabilitiesKHR caps;
  vkCheck(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx_.physical, surface_, &caps), "surface capabilities");
  extent_ = caps.currentExtent;
  if (extent_.width == 0xFFFFFFFFu) {
    extent_.width = std::clamp(uint32_t(width), caps.minImageExtent.width, caps.maxImageExtent.width);
    extent_.height = std::clamp(uint32_t(height), caps.minImageExtent.height, caps.maxImageExtent.height);
  }
  min_images_ = caps.minImageCount + 1;
  if (caps.maxImageCount > 0) min_images_ = std::min(min_images_, caps.maxImageCount);
  readable_ = caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
  ci.surface = surface_;
  ci.minImageCount = min_images_;
  ci.imageFormat = format_;
  ci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
  ci.imageExtent = extent_;
  ci.imageArrayLayers = 1;
  ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (readable_ ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0);
  ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
  ci.preTransform = caps.currentTransform;
  ci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
      ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
      : VkCompositeAlphaFlagBitsKHR(caps.supportedCompositeAlpha & (~caps.supportedCompositeAlpha + 1));
  ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
  ci.clipped = VK_TRUE;
  vkCheck(vkCreateSwapchainKHR(ctx_.device, &ci, nullptr, &swapchain_), "vkCreateSwapchainKHR");
  uint32_t n = 0;
  vkCheck(vkGetSwapchainImagesKHR(ctx_.device, swapchain_, &n, nullptr), "swapchain images");
  images_.resize(n);
  vkCheck(vkGetSwapchainImagesKHR(ctx_.device, swapchain_, &n, images_.data()), "swapchain images");
  for (VkImage image : images_) {
    views_.push_back(makeView(ctx_.device, image, format_, VK_IMAGE_ASPECT_COLOR_BIT));
    drawn_.push_back(makeSemaphore(ctx_.device));
  }

  VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  image.imageType = VK_IMAGE_TYPE_2D;
  image.format = kDepthFormat;
  image.extent = {extent_.width, extent_.height, 1};
  image.mipLevels = image.arrayLayers = 1;
  image.samples = VK_SAMPLE_COUNT_1_BIT;
  image.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
  vkCheck(vkCreateImage(ctx_.device, &image, nullptr, &depth_), "depth image");
  VkMemoryRequirements req;
  vkGetImageMemoryRequirements(ctx_.device, depth_, &req);
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.allocationSize = req.size;
  uint32_t type = 0;
  const auto& types = ctx_.mem_props;
  while (type < types.memoryTypeCount && !((req.memoryTypeBits >> type & 1) &&
         (types.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
    ++type;
  if (type == types.memoryTypeCount) throw std::runtime_error("no device memory for the depth image");
  ai.memoryTypeIndex = type;
  vkCheck(vkAllocateMemory(ctx_.device, &ai, nullptr, &depth_memory_), "depth memory");
  vkCheck(vkBindImageMemory(ctx_.device, depth_, depth_memory_, 0), "bind depth image");
  depth_view_ = makeView(ctx_.device, depth_, kDepthFormat, VK_IMAGE_ASPECT_DEPTH_BIT);
}

void Presenter::destroySwapchain() {
  for (VkImageView v : views_) vkDestroyImageView(ctx_.device, v, nullptr);
  for (VkSemaphore s : drawn_) vkDestroySemaphore(ctx_.device, s, nullptr);
  views_.clear();
  drawn_.clear();
  images_.clear();
  vkDestroyImageView(ctx_.device, depth_view_, nullptr);
  vkDestroyImage(ctx_.device, depth_, nullptr);
  vkFreeMemory(ctx_.device, depth_memory_, nullptr);
  vkDestroySwapchainKHR(ctx_.device, swapchain_, nullptr);
  depth_view_ = VK_NULL_HANDLE;
  depth_ = VK_NULL_HANDLE;
  depth_memory_ = VK_NULL_HANDLE;
  swapchain_ = VK_NULL_HANDLE;
}

void Presenter::resize(int width, int height) {
  vkDeviceWaitIdle(ctx_.device);
  destroySwapchain();
  createSwapchain(width, height);
}

bool Presenter::present(Graphics& graphics, const GraphicsFrame& frame, Addr splats,
                        const std::array<float, 3>& background, const OverlayFn& overlay, const std::string& save_png) {
  Slot& slot = slots_[frame_ % kFrames];
  vkCheck(vkWaitForFences(ctx_.device, 1, &slot.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
  uint32_t index = 0;
  VkResult r = vkAcquireNextImageKHR(ctx_.device, swapchain_, UINT64_MAX, slot.acquired, VK_NULL_HANDLE, &index);
  if (r == VK_ERROR_OUT_OF_DATE_KHR) return false;
  vkCheck(r, "vkAcquireNextImageKHR");
  ++frame_;
  vkCheck(vkResetFences(ctx_.device, 1, &slot.fence), "vkResetFences");
  graphics.prepare(frame, format_);
  Buffer shot;
  if (!save_png.empty()) {
    if (!readable_) throw std::runtime_error("this window's images cannot be read back");
    shot = ctx_.buffer(VkDeviceSize(extent_.width) * extent_.height * 4, Mem::Readback);
  }

  const VkCommandBuffer cb = slot.cb;
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkCheck(vkBeginCommandBuffer(cb, &bi), "vkBeginCommandBuffer");
  VkMemoryBarrier2 compute{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  compute.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  compute.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
  compute.dstStageMask = VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
  compute.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
  VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  d.memoryBarrierCount = 1;
  d.pMemoryBarriers = &compute;
  vkCmdPipelineBarrier2(cb, &d);
  const VkImage image = images_[index];
  imageBarrier(cb, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
               VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, kColorStage, 0, kColorStage,
               kColorWrite | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
  imageBarrier(cb, depth_, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
               kDepthStages, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, kDepthStages,
               VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

  VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  color.imageView = views_[index];
  color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  color.clearValue.color = {{background[0], background[1], background[2], 1.f}};
  VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  depth.imageView = depth_view_;
  depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
  depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  depth.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
  depth.clearValue.depthStencil.depth = 1.f;
  VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
  ri.renderArea.extent = extent_;
  ri.layerCount = 1;
  ri.colorAttachmentCount = 1;
  ri.pColorAttachments = &color;
  ri.pDepthAttachment = &depth;
  vkCmdBeginRendering(cb, &ri);
  graphics.record(cb, frame, extent_, slot.params, splats);
  vkCmdEndRendering(cb);
  if (overlay) {  // ImGui's pipeline has no depth attachment
    imageBarrier(cb, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, kColorStage, kColorWrite, kColorStage,
                 kColorWrite | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
    color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    ri.pDepthAttachment = nullptr;
    vkCmdBeginRendering(cb, &ri);
    overlay(cb);
    vkCmdEndRendering(cb);
  }
  if (shot) {
    imageBarrier(cb, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, kColorStage, kColorWrite, VK_PIPELINE_STAGE_2_COPY_BIT,
                 VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {extent_.width, extent_.height, 1};
    vkCmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, shot.handle, 1, &copy);
    VkMemoryBarrier2 host{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    host.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    host.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    d.pMemoryBarriers = &host;
    vkCmdPipelineBarrier2(cb, &d);
    imageBarrier(cb, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_PIPELINE_STAGE_2_COPY_BIT, 0, VK_PIPELINE_STAGE_2_NONE, 0);
  } else {
    imageBarrier(cb, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, kColorStage, kColorWrite, VK_PIPELINE_STAGE_2_NONE, 0);
  }
  vkCheck(vkEndCommandBuffer(cb), "vkEndCommandBuffer");

  VkSemaphoreSubmitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  wait.semaphore = slot.acquired;
  wait.stageMask = kColorStage;
  VkSemaphoreSubmitInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  signal.semaphore = drawn_[index];
  signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  ci.commandBuffer = cb;
  VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  si.waitSemaphoreInfoCount = si.signalSemaphoreInfoCount = si.commandBufferInfoCount = 1;
  si.pWaitSemaphoreInfos = &wait;
  si.pSignalSemaphoreInfos = &signal;
  si.pCommandBufferInfos = &ci;
  vkCheck(vkQueueSubmit2(ctx_.queue, 1, &si, slot.fence), "vkQueueSubmit2");

  if (shot) {
    vkCheck(vkWaitForFences(ctx_.device, 1, &slot.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    const auto* pixels = shot.as<uint8_t>();
    const size_t n = size_t(extent_.width) * extent_.height;
    std::vector<uint8_t> rgb(3 * n);
    const int red = format_ == VK_FORMAT_B8G8R8A8_UNORM ? 2 : 0;
    for (size_t i = 0; i < n; ++i) {
      rgb[3 * i] = pixels[4 * i + red];
      rgb[3 * i + 1] = pixels[4 * i + 1];
      rgb[3 * i + 2] = pixels[4 * i + 2 - red];
    }
    writePng(save_png, width(), height(), rgb.data());
  }
  VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
  pi.waitSemaphoreCount = 1;
  pi.pWaitSemaphores = &drawn_[index];
  pi.swapchainCount = 1;
  pi.pSwapchains = &swapchain_;
  pi.pImageIndices = &index;
  r = vkQueuePresentKHR(ctx_.queue, &pi);
  if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) return false;
  vkCheck(r, "vkQueuePresentKHR");
  return true;
}

}  // namespace igs::viewer
