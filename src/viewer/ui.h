#pragma once

#include "viewer/graphics.h"
#include <string>

struct ImFont;

namespace igs::viewer {

enum class CameraMode { Free, Follow };
enum class Action { None, ToggleCamera, TogglePause, Snap, Previous, Next, Jump };

struct Panel {
  CameraMode camera = CameraMode::Free;
  GraphicsMode mode = GraphicsMode::Splats;
  bool hidden = false, expanded = true, help = false;
  bool cameras = false, points_available = false, paused = false;
  size_t camera_index = 0, camera_count = 0;
  float scale = 1;
  bool resetting_scale = false;
  double fps = 0;
  int64_t gaussians = 0;
};

struct OverlayFonts {
  ImFont* regular;
  ImFont* semibold;
};

}  // namespace igs::viewer


struct GLFWwindow;

namespace igs::viewer {

class Presenter;

class Overlay {
public:
  void init(GLFWwindow* window, Context& ctx, Presenter& presenter);
  void set_image_count(uint32_t min_images);
  Action build(Panel& panel, int width, int height, int fb_width, int fb_height, double elapsed);
  void record(VkCommandBuffer cb);
  bool wants_mouse() const;
  bool close_popup();
  void shutdown();
private:
  bool ready_ = false;
  VkFormat format_ = VK_FORMAT_UNDEFINED;
  OverlayFonts fonts_{};
};

}  // namespace igs::viewer
