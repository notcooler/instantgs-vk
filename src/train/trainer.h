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

// One training camera and the size of its full-size target. Downscaled targets are made on the GPU.
struct TrainView { CameraInfo info; int width = 0, height = 0; };

// Returns the image of views[row]. Asked once for every row, in order; each image is freed after its upload.
using PhotoSource = std::function<Image(size_t row)>;

// Upstream train(): initialises `model` from the point cloud and optimizes it. after_step runs after each iteration
// was submitted, with nothing being recorded; it may use ctx and read `model`, and stops the training by returning
// false.
TrainResult trainModel(Context& ctx, Model& model, const TrainOptions& opt, const PointCloud& points, double extent,
                       const std::vector<TrainView>& views, const PhotoSource& photo, PyRandom& rng,
                       const std::function<bool(const TrainStep&)>& after_step);

// Expected TrainResult::peak_bytes. images: the full-size targets. How many Gaussians a scene grows to is a guess from
// the image size, which decides most of the error: 7% at most for truck, train, drjohnson and playroom at -r 1 to 8.
uint64_t estimatePeakBytes(const TrainOptions& opt, size_t points, const std::vector<ImageSize>& images);
}
