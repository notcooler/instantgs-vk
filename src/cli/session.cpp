#include "cli/session.h"

namespace igs {
std::vector<TrainView> loadTrainViews(const SceneInfo& scene, const std::vector<int>& cameras, int resolution) {
  std::vector<std::string> paths;
  for (int i : cameras) paths.push_back(scene.cameras[i].image_path);
  std::vector<Image> images = loadImages(paths, resolution);
  std::vector<TrainView> views;
  for (size_t i = 0; i < cameras.size(); ++i) views.push_back({scene.cameras[cameras[i]], std::move(images[i])});
  return views;
}
}
