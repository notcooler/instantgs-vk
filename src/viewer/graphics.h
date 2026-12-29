#pragma once
#include "core/gpu.h"
#include "viewer/camera.h"
#include "viewer/model.h"

namespace igs::viewer {

class Renderer;
enum class GraphicsMode { Splats, Points, Ellipsoids };

struct GraphicsFrame {
  IgsCamera camera{};
  GraphicsMode mode = GraphicsMode::Splats;
  bool show_cameras = false;
  float point_size = 2.f;
  float ellipsoid_scale = 1.f;
};

constexpr VkFormat kDepthFormat = VK_FORMAT_D32_SFLOAT;

// The scene inside one dynamic rendering pass (colour + depth): splat image, points, ellipsoids and camera frusta.
class Graphics {
public:
  Graphics(Context& ctx, const ModelFolder& model, const Renderer& renderer, const std::vector<Point>& points);
  ~Graphics();
  // Uploads what the frame needs and is not on the device yet. Call outside recording.
  void prepare(const GraphicsFrame& frame, VkFormat format);
  // params: a mapped buffer of kParamBytes owned by this frame in flight. splats: RGBA8 of size, for Splats.
  void record(VkCommandBuffer cb, const GraphicsFrame& frame, VkExtent2D size, const Buffer& params, Addr splats);
  static const size_t kParamBytes;

private:
  enum Layer { Splats, Cloud, Ellipsoids, Cameras, kLayers };
  Context& ctx_;
  const ModelFolder& model_;
  const Renderer& renderer_;
  const std::vector<Point>& points_;
  VkPipeline pipelines_[kLayers]{};
  Buffer cloud_, cameras_;
};

}  // namespace igs::viewer
