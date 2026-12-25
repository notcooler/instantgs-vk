#pragma once
#include "data/dataset.h"
#include "raster/raster.h"
#include "viewer/camera.h"

namespace igs::viewer {

struct SplatRequest {
  IgsCamera camera{};
  int width = 0, height = 0;
  float scale = 1;                 // multiplies every radius
};

// Draws the model into RGBA8 buffers, two of which can be in flight: render(N + 1) may be queued before resolve(N).
class Renderer {
public:
  static constexpr int kSlots = 2;
  Renderer(Context& ctx, const ModelFolder& folder, const HostModel& host);
  ~Renderer();
  void render(int slot, const SplatRequest& request);
  // Waits for the slot's draw and repeats it if it ran out of pair capacity. True if it did.
  bool resolve(int slot);
  const Buffer& image(int slot) const { return slots_[slot].image; }
  double renderMs(int slot) const { return slots_[slot].ms; }  // GPU time of the resolved draw, -1 if unknown
  const Model& model() const { return model_; }
  const Buffer& savedScaling() const { return saved_scaling_; }

private:
  struct Slot {
    Buffer image, gate;
    VkQueryPool queries = VK_NULL_HANDLE;
    uint64_t value = 0;
    SplatRequest request;
    double ms = -1;
  };
  void draw(Slot& slot, bool clear_gate);
  Context& ctx_;
  Rasterizer raster_;
  Model model_;
  Buffer saved_scaling_;
  Slot slots_[kSlots];
  float current_scale_ = 1, mult_, extent_;
  std::array<float, 3> background_;
};

}  // namespace igs::viewer
