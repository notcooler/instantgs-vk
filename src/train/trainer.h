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
  bool stopped = false;            // by after_step
};

struct TrainStep { int iteration, sh_degree; };

// One training camera: its full-size target. Downscaled targets are made on the GPU.
struct TrainView { CameraInfo info; Image image; };

// Upstream train(): initialises `model` from the point cloud and optimizes it. views are consumed (images freed after
// upload). after_step runs after each iteration was submitted, with nothing being recorded; it may use ctx and read
// `model`, and stops the training by returning false.
TrainResult trainModel(Context& ctx, Model& model, const TrainOptions& opt, const PointCloud& points, double extent,
                       std::vector<TrainView> views, PyRandom& rng,
                       const std::function<bool(const TrainStep&)>& after_step);
}
