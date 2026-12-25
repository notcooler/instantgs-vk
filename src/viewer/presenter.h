#pragma once
#include <functional>
#include <string>

#include "viewer/graphics.h"

namespace igs::viewer {

using OverlayFn = std::function<void(VkCommandBuffer cb)>;

// The swapchain and the graphics command buffers that draw into it. Compute work goes through Context on the same
// queue, so submission order plus a barrier at the start of each command buffer orders the two.
class Presenter {
public:
  static constexpr int kFrames = 3;
  Presenter(Context& ctx, VkSurfaceKHR surface, int width, int height);
  ~Presenter();
  // Draws one frame and presents it. False: the swapchain no longer matches the window (resize). save_png: also
  // writes the presented pixels, synchronously.
  bool present(Graphics& graphics, const GraphicsFrame& frame, Addr splats, const std::array<float, 3>& background,
               const OverlayFn& overlay, const std::string& save_png = {});
  void resize(int width, int height);

  int width() const { return int(extent_.width); }
  int height() const { return int(extent_.height); }
  VkFormat format() const { return format_; }
  uint32_t imageCount() const { return uint32_t(images_.size()); }
  uint32_t minImageCount() const { return min_images_; }

private:
  struct Slot {
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkSemaphore acquired = VK_NULL_HANDLE;
    Buffer params;
  };
  void createSwapchain(int width, int height);
  void destroySwapchain();
  Context& ctx_;
  VkSurfaceKHR surface_;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkFormat format_ = VK_FORMAT_UNDEFINED;
  VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
  VkExtent2D extent_{};
  uint32_t min_images_ = 0;
  bool readable_ = false;
  std::vector<VkImage> images_;
  std::vector<VkImageView> views_;
  std::vector<VkSemaphore> drawn_;   // per swapchain image
  VkImage depth_ = VK_NULL_HANDLE;
  VkDeviceMemory depth_memory_ = VK_NULL_HANDLE;
  VkImageView depth_view_ = VK_NULL_HANDLE;
  Slot slots_[kFrames];
  uint64_t frame_ = 0;
};

}  // namespace igs::viewer
