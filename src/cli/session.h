#pragma once
#include <vector>
#include "data/dataset.h"
#include "train/trainer.h"
namespace igs {
// Decodes the images of the given cameras into training views, in that order.
std::vector<TrainView> loadTrainViews(const SceneInfo& scene, const std::vector<int>& cameras, int resolution);
}
