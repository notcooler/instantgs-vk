#pragma once
#include <functional>
#include "data/dataset.h"
#include "data/schedule.h"
#include "train/types.h"
namespace igs {

struct TrainResult {
  double train_seconds = 0, structure_tensor_seconds = 0;
  uint64_t peak_bytes = 0;
  int replays = 0;
};

// One training camera: its full-size target. Downscaled targets are made on the GPU.
struct TrainView { CameraInfo info; Image image; };

// Upstream train(): initialises `model` from the point cloud and optimizes it. views are consumed (images freed after
// upload). progress(iteration) is called every 100 iterations.
TrainResult trainModel(Context& ctx, Model& model, const TrainOptions& opt, const PointCloud& points, double extent,
                       std::vector<TrainView> views, PyRandom& rng,
                       const std::function<void(int)>& progress);
}
