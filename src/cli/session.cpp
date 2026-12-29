#include "cli/session.h"

namespace igs {
std::vector<TrainView> trainViews(const SceneInfo& scene, const std::vector<int>& cameras,
                                  const std::vector<ImageSize>& files, int resolution) {
  std::vector<TrainView> views;
  for (size_t i = 0; i < cameras.size(); ++i) {
    const ImageSize size = targetSize(files[i], resolution);
    views.push_back({scene.cameras[cameras[i]], size.width, size.height});
  }
  return views;
}
}
