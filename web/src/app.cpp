#include "app.h"
#include <emscripten.h>
#include <cstdio>
#include "cli/session.h"
#include "core/version.h"
#include "data/json.h"

EM_JS(void, hostEvent, (const char* json), { Module.app.event(UTF8ToString(json)); });

namespace igs {

App app;
void sendEvent(const std::string& json) { hostEvent(json.c_str()); }

namespace {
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

void progress(const char* phase, double done, double total, uint32_t gaussians = 0) {
  Json j = Json::object();
  j["type"] = Json::of(std::string("progress"));
  j["phase"] = Json::of(std::string(phase));
  j["done"] = Json::of(done);
  j["total"] = Json::of(total);
  j["gaussians"] = Json::of(double(gaussians));
  sendEvent(j.dump(0));
}

// One option per line, as on the command line.
TrainOptions optionsOf(const char* lines) {
  std::vector<std::string> args{"-s", "/scene"};
  std::string line;
  for (const char* c = lines; *c; ++c)
    if (*c == '\n') { args.push_back(line); line.clear(); } else line += *c;
  if (!line.empty()) args.push_back(line);
  return parseTrainArgs(args).at(0);
}
}  // namespace
}  // namespace igs

using namespace igs;
extern "C" {

EMSCRIPTEN_KEEPALIVE int appOpen() {
  return guarded([] {
    app.ctx = std::make_unique<Context>();
    app.view = std::make_unique<LiveView>(*app.ctx);
    Json j = Json::object();
    j["type"] = Json::of(std::string("ready"));
    j["gpu"] = Json::of(app.ctx->device_name);
    j["version"] = Json::of(std::string(kVersion));
    sendEvent(j.dump(0));
  });
}

// Reads the COLMAP files under /scene.
EMSCRIPTEN_KEEPALIVE int appScene(const char* options) {
  return guarded([&] {
    // Not app.opt: a result may be on show, which is drawn with the options it was trained with.
    const TrainOptions opt = optionsOf(options);
    app.scene.read(opt, true);
    const SceneInfo& scene = app.scene.info;
    Json j = Json::object();
    j["type"] = Json::of(std::string("scene"));
    j["photos"] = Json::of(double(scene.cameras.size()));
    j["points"] = Json::of(double(scene.points.size()));
    j["width"] = Json::of(double(scene.cameras.empty() ? 0 : scene.cameras[0].width));
    j["height"] = Json::of(double(scene.cameras.empty() ? 0 : scene.cameras[0].height));
    j["radius"] = Json::of(scene.radius);
    Json cameras = Json::array();
    for (const CameraInfo& c : scene.cameras) {
      const GpuCamera g = gpuCamera(c, c.width, c.height);
      Json k = Json::object();
      k["name"] = Json::of(c.name);
      Json view = Json::array();
      for (float v : g.view) view.items.push_back(Json::of(double(v)));
      k["view"] = view;
      k["tanX"] = Json::of(double(g.tan_fovx));
      k["tanY"] = Json::of(double(g.tan_fovy));
      cameras.items.push_back(k);
    }
    j["cameras"] = cameras;
    app.scene.describeMemory(opt, j);
    sendPoints(scene.points);
    sendEvent(j.dump(0));
  });
}

EMSCRIPTEN_KEEPALIVE int appTrain(const char* options) {
  return guarded([&] {
    app.opt = optionsOf(options);
    app.model = Model{};
    app.scene.read(app.opt, false);
    const SceneInfo& scene = app.scene.info;
    PyRandom rng(app.opt.seed);
    std::vector<int> train = scene.train, test = scene.test;
    rng.shuffle(train);
    rng.shuffle(test);  // not used, but `instantgs train` draws these numbers too
    const double photos = double(train.size());
    progress("photos", 0, photos);
    const auto views = trainViews(scene, train, app.scene.filesOf(train), app.opt.resolution);
    PhotoReader reader(app.scene, train, app.opt.resolution);
    app.ctx->peak_allocated = app.ctx->allocated;
    TrainResult r;
    try {
      r = trainModel(*app.ctx, app.model, app.opt, scene.points, scene.radius, views, [&](size_t row) {
        Image image = reader.next();
        progress("photos", double(row + 1), photos);
        return image;
      }, rng, [&](const TrainStep& s) {
        app.sh_degree = s.sh_degree;
        app.view->draw(app.model, s.sh_degree, app.opt, scene.radius);
        if (s.iteration % 10 == 0) progress("training", s.iteration, app.opt.iterations, app.model.count);
        return !EM_ASM_INT({ return Module.app.stopping() ? 1 : 0; });
      });
    } catch (const LoadingStopped&) {
      r.stopped = true;
    }
    Json j = Json::object();
    j["type"] = Json::of(std::string("trained"));
    j["seconds"] = Json::of(r.train_seconds);
    j["gaussians"] = Json::of(double(app.model.count));
    j["peakBytes"] = Json::of(double(r.peak_bytes));
    j["stopped"] = Json::of(r.stopped);
    sendEvent(j.dump(0));
    if (app.opt.eval && !r.stopped && app.model.count) scoreHeldBack();
  });
}

// Draws the trained model if the page wants a picture. 0: drawn, 2: nothing to do, 3: the last one is not finished.
EMSCRIPTEN_KEEPALIVE int appRender() {
  int drawn = LiveView::kNothing;
  const int result = guarded([&] {
    if (app.model.count) drawn = app.view->draw(app.model, app.sh_degree, app.opt, app.scene.info.radius);
  });
  return result ? result : drawn;
}

// Writes /model.ply: the standard layout for other tools, or InstantGS's own.
EMSCRIPTEN_KEEPALIVE int appSave(int standard) {
  return guarded([&] {
    if (!app.model.count) throw std::runtime_error("there is no trained model yet");
    const HostModel m = downloadModel(*app.ctx, app.model);
    if (standard) saveStandardPly("/model.ply", m); else savePly("/model.ply", m);
  });
}
}
