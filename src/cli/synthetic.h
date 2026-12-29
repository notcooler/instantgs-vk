#pragma once
#include "data/dataset.h"
#include "train/trainer.h"
namespace igs {
// A scene that needs no files: spheres on a textured ground seen by a ring of cameras. The images are renderings of a
// known model by our own rasterizer, the point cloud is a noisy subset of its centres.
struct SyntheticScene {
  SceneInfo scene;             // image paths are empty; every 8th camera is held out
  std::vector<TrainView> train;
  std::vector<Image> train_images, test;  // of scene.train and scene.test
};
SyntheticScene makeSyntheticScene(Context& ctx, int gaussians, int views, int width, int height);
HostModel randomModel(int gaussians, uint32_t seed);  // unstructured, all SH bands, for renderer checks
CameraInfo orbitCamera(double angle, double height, double distance, int width, int image_height);
}
