#pragma once
#include "data/dataset.h"
#include "data/schedule.h"
#include "train/types.h"
namespace igs {
// Upstream create_from_pcd + addInitialGaussians: kNN scales, SH DC from colours, bbox-face samples.
// Fills model (allocated through allocateModel with max(initial_capacity, needed)).
void initGaussians(Context& ctx, Model& model, const PointCloud& pcd, const TrainOptions& opt);
// How initGaussians sets a model up for n points.
uint64_t initialCapacity(size_t n, const TrainOptions& opt);
bool usesProbes(const TrainOptions& opt);
// Upstream camera_upload.downscale_camera_images: RGBA8 target -> smaller RGBA8 target.
Buffer downscaleImage(Context& ctx, const Buffer& rgba8, int width, int height, float scale, int& out_w, int& out_h);
}
