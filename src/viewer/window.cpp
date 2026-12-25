#include "viewer/window.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <stdexcept>

#include "viewer/presenter.h"
#include "viewer/renderer.h"

namespace igs::viewer {
namespace {

// Register before ImGui so its backend chains the callbacks. Cache window geometry
// and cursor coordinates here to avoid per-frame window server queries.
struct Input {
  int w = 0, h = 0, fbw = 0, fbh = 0;
  int saved_x = 0, saved_y = 0, saved_w = 0, saved_h = 0;
  double x = 0, y = 0, wheel = 0;
  bool dirty = true, resize = false, looking = false;
  std::vector<int> keys;

  static Input& event(GLFWwindow* window) {
    auto& state = *static_cast<Input*>(glfwGetWindowUserPointer(window));
    state.dirty = true;
    return state;
  }

  void init(GLFWwindow* window) {
    glfwGetWindowSize(window, &w, &h);
    glfwGetFramebufferSize(window, &fbw, &fbh);
    glfwGetCursorPos(window, &x, &y);
    glfwSetWindowUserPointer(window, this);
    glfwSetWindowSizeCallback(window, [](GLFWwindow* win, int w, int h) {
      auto& i = event(win);
      i.w = w;
      i.h = h;
    });
    glfwSetFramebufferSizeCallback(window, [](GLFWwindow* win, int w, int h) {
      auto& i = event(win);
      i.fbw = w;
      i.fbh = h;
      i.resize = true;
    });
    glfwSetCursorPosCallback(window, [](GLFWwindow* win, double x, double y) {
      auto& i = event(win);
      i.x = x;
      i.y = y;
    });
    glfwSetKeyCallback(window, [](GLFWwindow* win, int key, int, int action, int mods) {
      auto& i = event(win);
      const int chord = GLFW_MOD_CONTROL | GLFW_MOD_ALT | GLFW_MOD_SUPER;
      if (action == GLFW_PRESS && !(mods & chord)) i.keys.push_back(key);
    });
    glfwSetScrollCallback(window, [](GLFWwindow* win, double, double dy) { event(win).wheel += dy; });
    glfwSetMouseButtonCallback(window, [](GLFWwindow* win, int, int, int) { event(win); });
    glfwSetWindowFocusCallback(window, [](GLFWwindow* win, int) { event(win); });
    glfwSetCursorEnterCallback(window, [](GLFWwindow* win, int) { event(win); });
  }

  void fullscreen(GLFWwindow* window) {
    if (glfwGetWindowMonitor(window)) {
      glfwSetWindowMonitor(window, nullptr, saved_x, saved_y, saved_w, saved_h, GLFW_DONT_CARE);
      return;
    }
    glfwGetWindowPos(window, &saved_x, &saved_y);
    glfwGetWindowSize(window, &saved_w, &saved_h);
    int count = 0;
    GLFWmonitor** monitors = glfwGetMonitors(&count);
    if (!count) return;
    auto overlap = [&](GLFWmonitor* monitor) {
      int mx, my, mw, mh;
      glfwGetMonitorWorkarea(monitor, &mx, &my, &mw, &mh);
      return std::max(std::min(saved_x + saved_w, mx + mw) - std::max(saved_x, mx), 0) *
           std::max(std::min(saved_y + saved_h, my + mh) - std::max(saved_y, my), 0);
    };
    GLFWmonitor* monitor = *std::max_element(monitors, monitors + count, [&](GLFWmonitor* a, GLFWmonitor* b) {
      return overlap(a) < overlap(b);
    });
    if (const auto* mode = glfwGetVideoMode(monitor))
      glfwSetWindowMonitor(window, monitor, 0, 0, mode->width, mode->height, mode->refreshRate);
  }

  bool drawable() const { return w > 0 && h > 0 && fbw > 0 && fbh > 0; }
};

struct Navigation {
  FreeCamera free;
  FollowCamera follow;

  void apply(Action action, Panel& panel) {
    const bool following = panel.camera == CameraMode::Follow;
    switch (action) {
      case Action::ToggleCamera:
        if (following) free.set_pose(follow.pose());
        panel.camera = following ? CameraMode::Free : CameraMode::Follow;
        break;
      case Action::TogglePause:
        if (following) follow.paused = !follow.paused;
        break;
      case Action::Previous:
      case Action::Next:
      case Action::Snap:
        if (!following || action == Action::Snap) follow.snap_nearest(following ? follow.pose() : free.pose);
        if (action != Action::Snap) follow.step(action == Action::Next ? 1 : -1);
        panel.camera = CameraMode::Follow;
        break;
      case Action::Jump: follow.jump_to(panel.camera_index); break;
      case Action::None: break;
    }
  }

  void keys(GLFWwindow* window, Input& input, Panel& panel, Overlay& overlay) {
    for (int key : input.keys) {
      switch (key) {
        case GLFW_KEY_ESCAPE: {
          const bool popup = overlay.close_popup();
          if (!popup && glfwGetWindowMonitor(window)) input.fullscreen(window);
          else glfwSetWindowShouldClose(window, !popup);
          break;
        }
        case GLFW_KEY_F11: input.fullscreen(window); break;
        case GLFW_KEY_H: panel.hidden = !panel.hidden; break;
        case GLFW_KEY_C: panel.cameras = !panel.cameras; break;
        case GLFW_KEY_V: apply(Action::ToggleCamera, panel); break;
        case GLFW_KEY_SPACE: apply(Action::TogglePause, panel); break;
        case GLFW_KEY_P: apply(Action::Snap, panel); break;
        case GLFW_KEY_LEFT: apply(Action::Previous, panel); break;
        case GLFW_KEY_RIGHT: apply(Action::Next, panel); break;
      }
    }
    input.keys.clear();
  }

  void advance(GLFWwindow* window, Input& input, const Panel& panel, bool mouse_taken, double dt,
         double prev_x, double prev_y) {
    const bool looking = panel.camera == CameraMode::Free && (input.looking || !mouse_taken) &&
               glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    if (looking != input.looking) {
      glfwSetInputMode(window, GLFW_CURSOR, looking ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
      glfwGetCursorPos(window, &input.x, &input.y);
      input.looking = looking;
    } else if (looking) {
      free.look(input.x - prev_x, input.y - prev_y);
    }
    if (looking && input.wheel) free.scale_speed(input.wheel);
    input.wheel = 0;
    if (panel.camera == CameraMode::Follow) {
      follow.advance(dt);
      return;
    }
    auto held = [&](int key) { return glfwGetKey(window, key) == GLFW_PRESS; };
    const bool chord = held(GLFW_KEY_LEFT_CONTROL) || held(GLFW_KEY_RIGHT_CONTROL) || held(GLFW_KEY_LEFT_ALT) ||
               held(GLFW_KEY_RIGHT_ALT) || held(GLFW_KEY_LEFT_SUPER) || held(GLFW_KEY_RIGHT_SUPER);
    auto down = [&](int key) { return !chord && held(key); };
    free.move(down(GLFW_KEY_W) - down(GLFW_KEY_S), down(GLFW_KEY_D) - down(GLFW_KEY_A),
          down(GLFW_KEY_E) - down(GLFW_KEY_Q), dt, down(GLFW_KEY_LEFT_SHIFT) || down(GLFW_KEY_RIGHT_SHIFT));
    const int roll = down(GLFW_KEY_O) - down(GLFW_KEY_U);
    if (roll) free.roll_by(roll * 0.8 * dt);
  }
};

[[noreturn]] void glfw_fail(const std::string& operation) {
  const char* text = nullptr;
  glfwGetError(&text);
  throw std::runtime_error(operation + ": " + (text ? text : "unknown GLFW error"));
}

struct GlfwWindow {
  GLFWwindow* handle = nullptr;
  GlfwWindow(int width, int height, bool visible) {
    if (!glfwInit()) glfw_fail("glfwInit");
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_VISIBLE, visible);
    handle = glfwCreateWindow(width, height, "instantgs-viewer", nullptr, nullptr);
    if (!handle) {
      const char* text = nullptr;
      glfwGetError(&text);
      const std::string error = text ? text : "unknown GLFW error";
      glfwTerminate();
      throw std::runtime_error("glfwCreateWindow: " + error);
    }
  }
  ~GlfwWindow() {
    glfwDestroyWindow(handle);
    glfwTerminate();
  }
};

struct Surface {
  Context& ctx;
  VkSurfaceKHR handle = VK_NULL_HANDLE;
  Surface(Context& c, GLFWwindow* window) : ctx(c) {
    if (glfwCreateWindowSurface(ctx.instance, window, nullptr, &handle) != VK_SUCCESS) glfw_fail("glfwCreateWindowSurface");
  }
  ~Surface() { vkDestroySurfaceKHR(ctx.instance, handle, nullptr); }
};

ContextOptions contextOptions(int device) {
  ContextOptions options;
  options.device_index = device;
  options.swapchain = true;
  uint32_t count = 0;
  const char** names = glfwGetRequiredInstanceExtensions(&count);
  if (!names) glfw_fail("glfwGetRequiredInstanceExtensions");
  options.instance_extensions.assign(names, names + count);
  return options;
}

// Shuts ImGui down before the presenter and context it uses, also when an exception unwinds.
struct OverlayOwner : Overlay {
  Context& ctx;
  explicit OverlayOwner(Context& c) : ctx(c) {}
  ~OverlayOwner() {
    vkDeviceWaitIdle(ctx.device);
    shutdown();
  }
};

// Mean GPU rate of the splat draws over 0.1 s windows.
struct RenderRate {
  double start = 0, ms = 0;
  int count = 0;

  void reset(Panel& panel) {
    panel.fps = 0;
    *this = {glfwGetTime()};
  }
  void add(double render_ms) {
    if (render_ms <= 0) return;
    ms += render_ms;
    ++count;
  }
  void update(Panel& panel, double now) {
    if (now - start < .1) return;
    if (count) panel.fps = 1000.0 * count / ms;
    *this = {now};
  }
};

}  // namespace

void run_window(const ModelFolder& model, const HostModel& host, const WindowSpec& spec) {
  Navigation nav;
  nav.follow.build(model.train_cameras, model.cameras_extent);
  nav.free.reset(model.train_cameras.front(), model.cameras_extent);
  nav.free.level_up(model.train_cameras);
  const auto path = model.model_path + "/input.ply";
  std::vector<Point> points;
  Panel panel = spec.panel;
  panel.gaussians = int64_t(host.count);
  panel.camera_count = model.train_cameras.size();
  std::error_code ec;
  panel.points_available = std::filesystem::is_regular_file(path, ec);
  if (spec.camera >= 0) {
    nav.follow.jump_to(size_t(spec.camera));
    panel.camera = CameraMode::Follow;
  }
  const auto load_cloud = [&] {
    if (!points.empty()) return;
    points = load_points(path);
    if (points.empty()) throw std::runtime_error(path + ": vertex count must be at least 1, got 0");
  };
  if (panel.mode == GraphicsMode::Points) load_cloud();

  const bool automated = !spec.screenshot.empty();
  GlfwWindow window(spec.width, spec.height, !automated);
  GLFWwindow* handle = window.handle;
  Input input;
  input.init(handle);
  Context ctx(contextOptions(spec.device));
  Surface surface(ctx, handle);
  Presenter presenter(ctx, surface.handle, input.fbw, input.fbh);
  Renderer renderer(ctx, model, host);
  Graphics graphics(ctx, model, renderer, points);
  OverlayOwner overlay(ctx);
  overlay.init(handle, ctx, presenter);

  RenderRate rate;
  rate.reset(panel);
  struct Pending {
    GraphicsFrame draw;
    int slot;                      // -1: no splats
    bool save;
  };
  std::optional<Pending> pending;
  const OverlayFn draw_overlay = [&](VkCommandBuffer cb) { overlay.record(cb); };
  const auto finish = [&] {
    if (!pending) return;
    const Pending frame = *pending;
    pending.reset();
    if (frame.slot >= 0) {
      renderer.resolve(frame.slot);
      if (panel.mode == GraphicsMode::Splats) rate.add(renderer.renderMs(frame.slot));
    }
    const bool shown = presenter.present(graphics, frame.draw, frame.slot >= 0 ? renderer.image(frame.slot).addr : 0,
                                         model.background, panel.hidden ? OverlayFn{} : draw_overlay,
                                         frame.save ? spec.screenshot : std::string{});
    if (!shown) input.resize = true;
    if (frame.save) glfwSetWindowShouldClose(handle, true);
  };

  double previous = glfwGetTime(), last_ui = previous;
  int frames = 0, slot = 0;
  while (!glfwWindowShouldClose(handle)) {
    const double x = input.x, y = input.y;
    glfwPollEvents();
    nav.keys(handle, input, panel, overlay);
    if (glfwWindowShouldClose(handle)) break;
    if (!input.drawable()) {
      finish();
      glfwWaitEvents();
      previous = glfwGetTime();
      continue;
    }
    if (input.resize) {
      pending.reset();             // drawn for the old size
      presenter.resize(input.fbw, input.fbh);
      overlay.set_image_count(presenter.minImageCount());
      rate.reset(panel);
      input.resize = false;
      input.dirty = true;
    }
    const double now = glfwGetTime();
    nav.advance(handle, input, panel, !panel.hidden && overlay.wants_mouse(), std::min(now - previous, .1), x, y);
    previous = now;
    if (input.dirty || now - last_ui >= 1.0 / 30) {
      panel.paused = nav.follow.paused;
      const auto key = nav.follow.paused ? nav.follow.at_key() : -1;
      panel.camera_index = key >= 0 ? size_t(key) : nav.follow.key_before();
      const float old_scale = panel.scale;
      const auto old_mode = panel.mode;
      const auto action = overlay.build(panel, input.w, input.h, presenter.width(), presenter.height(), now - last_ui);
      nav.apply(action, panel);
      input.dirty = action != Action::None;
      last_ui = now;
      if (old_scale != panel.scale || old_mode != panel.mode) {
        if (panel.mode == GraphicsMode::Points) {
          try {
            load_cloud();
          } catch (const std::exception& e) {
            std::fprintf(stderr, "Initial Points unavailable: %s\n", e.what());
            panel.points_available = false;
            panel.mode = old_mode;
          }
        }
        rate.reset(panel);
        input.dirty = true;
      }
    }

    Pending next{};
    next.draw.camera = camera_of(panel.camera == CameraMode::Free ? nav.free.pose : nav.follow.pose(),
                                 presenter.width(), presenter.height());
    next.draw.mode = panel.mode;
    next.draw.show_cameras = panel.cameras;
    next.draw.ellipsoid_scale = panel.scale;
    next.save = automated && ++frames == spec.frames;
    next.slot = -1;
    // Queue this render before waiting for the previous one's pair count.
    if (panel.mode == GraphicsMode::Splats) {
      next.slot = slot;
      slot = (slot + 1) % Renderer::kSlots;
      renderer.render(next.slot, {next.draw.camera, presenter.width(), presenter.height(), panel.scale});
    }
    finish();
    if (input.resize && !next.save) continue;
    pending = next;
    if (next.save) finish();
    rate.update(panel, now);
  }
  vkDeviceWaitIdle(ctx.device);
}

}  // namespace igs::viewer
