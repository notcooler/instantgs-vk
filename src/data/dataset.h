#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>
#include "data/schedule.h"
#include "train/types.h"
namespace igs {

struct PointCloud {
  std::vector<float> xyz, rgb;     // rgb in 0..1
  size_t size() const { return xyz.size() / 3; }
};

// COLMAP's OPENCV lens (RADIAL and SIMPLE_RADIAL are special cases) of an image file that is undistorted when loaded.
struct Lens {
  bool active = false;
  double fx = 0, fy = 0, cx = 0, cy = 0, k1 = 0, k2 = 0, p1 = 0, p2 = 0;  // in pixels of width x height
  int width = 0, height = 0;
  double zoom = 1;                 // the undistorted camera has focal lengths fx * zoom, fy * zoom and a central axis
  // Position in the file of the undistorted pixel position (u, v); pixel centres are at 0.5.
  std::array<double, 2> source(double u, double v) const;
};

struct CameraInfo {
  std::string name;                // image name without extension
  std::string image_path;
  Lens lens;
  int width = 0, height = 0;       // COLMAP size
  double fovx = 0, fovy = 0;
  std::array<double, 9> R{};       // as upstream (camera-to-world rotation, row-major)
  std::array<double, 3> T{};
};

struct ImageSize { int width = 0, height = 0; };
struct Image { int width = 0, height = 0; std::vector<uint8_t> rgb; };  // tightly packed RGB8

struct SceneInfo {
  std::vector<CameraInfo> cameras; // all, in COLMAP order
  std::vector<int> train, test;    // indices, sorted by name; test every 8th if eval
  PointCloud points;
  double radius = 0;               // cameras_extent
  std::string ply_path;            // points3D.ply used, or empty
};

SceneInfo readColmapScene(const std::string& path, const std::string& images, bool eval, bool need_points);
GpuCamera gpuCamera(const CameraInfo& info, int width, int height);
// Size that an image file of the given size is trained at, by the rule of upstream utils/image_prefetch.py.
ImageSize targetSize(ImageSize file, int resolution);
ImageSize readImageSize(const std::string& path);  // from the head of the file
std::vector<ImageSize> readImageSizes(const SceneInfo& s, const std::vector<int>& cameras);
// Decodes JPEG/PNG, undistorts and resizes to targetSize with PIL's resampling filter, as upstream. name is for errors.
Image decodeImage(std::span<const uint8_t> file, const std::string& name, int resolution, const Lens& lens = {});
Image loadImage(const std::string& path, int resolution, const Lens& lens = {});
std::vector<Image> loadImages(const std::vector<std::string>& paths, int resolution);  // thread pool
std::vector<Image> loadImages(const SceneInfo& s, const std::vector<int>& cameras, int resolution);  // undistorted

// The same images one after the other: decoded on all cores, at most twice as many ahead as there are cores.
class ImageStream {
public:
  ImageStream(const SceneInfo& scene, std::vector<int> cameras, int resolution);  // keeps a reference to the scene
  ~ImageStream();
  Image next();                    // throws here if that image is broken
private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
void writePng(const std::string& path, int width, int height, const uint8_t* rgb);

// Host copy of a trained model.
struct HostModel {
  size_t count = 0;
  std::vector<float> xyz, opacity, scaling, rotation, dc, sh_rest;  // layouts of GaussianBuffers
};
void savePly(const std::string& path, const HostModel& m);   // upstream format: int8 f_rest + f_rest_exponent element
void saveStandardPly(const std::string& path, const HostModel& m);  // float32 3DGS layout, unit quaternions
// The bytes of saveStandardPly or savePly in pieces of at most 16 MB. rows(begin, n) returns that part of the model.
void streamPly(size_t count, bool standard, const std::function<HostModel(size_t, size_t)>& rows,
               const std::function<void(const void*, size_t)>& write);
HostModel loadPly(const std::string& path);                  // upstream format or plain 3DGS float PLY
void uploadModel(Context& ctx, const HostModel& h, Model& model);    // render-only model
HostModel downloadModel(Context& ctx, const Model& model);
HostModel downloadModel(Context& ctx, const Model& model, size_t begin, size_t count);  // some of its Gaussians

// CPython's random.Random(seed). Upstream seeds it with 0 per scene and draws, in this order: shuffle(train indices),
// shuffle(test indices) in Scene.__init__ (done by cmdTrain), then the camera batches.
class PyRandom {
public:
  explicit PyRandom(uint64_t seed);
  uint32_t bits32();
  uint32_t below(uint32_t n);      // _randbelow, n >= 1
  void shuffle(std::vector<int>& v);
private:
  uint32_t state[624];
  int index = 624;
};

// Camera batches: port of CameraSet.sample_camera_batches. result[iteration] = train-camera rows (iteration >= 1).
// shapes[row] identifies the image size of that row.
std::vector<std::vector<int>> sampleCameraBatches(const std::vector<int>& shapes, const CompiledSchedule& s,
                                                  int iterations, PyRandom& rng);

// Model-folder files, compatible with upstream (config.json name and JSON keys, cameras.json, input.ply, results.json,
// point_cloud/iteration_N/point_cloud.ply).
void writeConfig(const TrainOptions& o);
TrainOptions readConfig(const std::string& model_path);
void writeCamerasJson(const std::string& model_path, const SceneInfo& s);
void writeInputPly(const std::string& model_path, const SceneInfo& s);
std::string pointCloudPath(const std::string& model_path, int iteration);
int findMaxIteration(const std::string& model_path);
void updateResults(const std::string& model_path, const std::string& method, const std::map<std::string, double>& values,
                   bool replace, const std::vector<std::string>& clear_keys = {});
// Numeric values of results.json[method]; "Infinity" reads as inf. Throws when the file or the method is missing.
std::map<std::string, double> readResults(const std::string& model_path, const std::string& method);
// per_view.json as upstream report_test_scores: scores[metric][i] belongs to names[i]; empty scores remove the method.
void updatePerView(const std::string& model_path, const std::string& method, const std::vector<std::string>& names,
                   const std::map<std::string, std::vector<double>>& scores);
}
