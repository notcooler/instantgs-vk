// The C++ behind the page. The worker (web/app/worker.ts) calls the app* functions one at a time and passes a host
// object as Module.app: event(json) for messages, view(pointer) for the camera, present(buffer, width, height).
#pragma once
#include <memory>
#include <string>
#include <vector>
#include "core/gpu.h"
#include "data/dataset.h"
#include "data/json.h"
#include "raster/raster.h"
#include "train/trainer.h"

namespace igs {

// Draws a model for the page's camera. At most one frame is under way, and nothing waits for it.
class LiveView {
public:
  explicit LiveView(Context& ctx) : ctx(ctx), raster(ctx), gate(ctx.buffer(sizeof(Gate), Mem::Readback)) {}
  enum : int { kDrawn = 0, kNothing = 2, kBusy = 3 };
  // Draws if the page wants a picture (its camera moved or the last one is old), or if the last one was incomplete.
  // kBusy: the last one is not finished.
  int draw(const Model& model, int sh_degree, const TrainOptions& opt, double extent);

private:
  Context& ctx;
  Rasterizer raster;
  Buffer gate;
  struct PageView { float view[16], centre[3], tan_x, tan_y; int width, height; } last{};
  bool repeat = false;  // the last picture had too little memory for its tile pairs
  uint64_t frame = 0;  // submission of the last picture, 0: none is under way
};

// The COLMAP files under /scene, kept from one training to the next.
struct LoadedScene {
  SceneInfo info;
  std::vector<ImageSize> files;  // sizes of the photo files, one per camera
  std::string images;            // the options it was read with
  bool eval = false;

  // Reads them unless that was done with the same options; again: the page has chosen other files.
  void read(const TrainOptions& opt, bool again);
  std::vector<ImageSize> filesOf(const std::vector<int>& cameras) const;
  void describeMemory(const TrainOptions& opt, Json& event) const;  // adds estimateBytes and estimates
};

struct LoadingStopped {};  // thrown when the page stops a training that is still loading photos

// The photos of the given cameras in order, decoded by the page's workers.
class PhotoReader {
public:
  PhotoReader(const LoadedScene& scene, const std::vector<int>& cameras, int resolution);
  ~PhotoReader();
  Image next();

private:
  size_t left;
};

struct App {
  std::unique_ptr<Context> ctx;
  TrainOptions opt;
  LoadedScene scene;
  Model model;           // the result of the last training
  int sh_degree = 0;
  std::unique_ptr<LiveView> view;
};
extern App app;

void sendPoints(const PointCloud& points);  // for finding what the user points at
void scoreHeldBack();                       // scores the photos held back, sends 'scores'; ends early on 'stop'
void sendEvent(const std::string& json);  // to the page, see FromWorker in web/app/protocol.ts

// Runs a step of the app; errors go to the page.
template <class F> int guarded(F&& work) {
  try {
    work();
    return 0;
  } catch (const std::exception& e) {
    Json j = Json::object();
    j["type"] = Json::of(std::string("error"));
    std::string message = e.what();
    for (size_t at; (at = message.find("/scene/")) != std::string::npos;) message.erase(at, 7);
    j["message"] = Json::of(message);
    sendEvent(j.dump(0));
    return 1;
  }
}
}  // namespace igs
