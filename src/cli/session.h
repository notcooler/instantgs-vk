#pragma once
#include <vector>
#include "data/dataset.h"
#include "train/trainer.h"
namespace igs {
// Training views of the given cameras, in that order; files: the sizes of their image files.
std::vector<TrainView> trainViews(const SceneInfo& scene, const std::vector<int>& cameras,
                                  const std::vector<ImageSize>& files, int resolution);
}
