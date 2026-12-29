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
    j["message"] = Json::of(std::string(e.what()));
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
    app.opt = optionsOf(options);
    app.scene = readColmapScene("/scene", app.opt.images, app.opt.eval, true);
    Json j = Json::object();
    j["type"] = Json::of(std::string("scene"));
    j["photos"] = Json::of(double(app.scene.cameras.size()));
    j["points"] = Json::of(double(app.scene.points.size()));
    j["width"] = Json::of(double(app.scene.cameras.empty() ? 0 : app.scene.cameras[0].width));
    j["height"] = Json::of(double(app.scene.cameras.empty() ? 0 : app.scene.cameras[0].height));
    j["radius"] = Json::of(app.scene.radius);
    Json cameras = Json::array();
    for (const CameraInfo& c : app.scene.cameras) {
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
    sendEvent(j.dump(0));
  });
}

EMSCRIPTEN_KEEPALIVE int appTrain(const char* options) {
  return guarded([&] {
    app.opt = optionsOf(options);
    app.model = Model{};
    app.scene = readColmapScene("/scene", app.opt.images, app.opt.eval, true);
    PyRandom rng(app.opt.seed);
    rng.shuffle(app.scene.train);
    rng.shuffle(app.scene.test);
    progress("photos", 0, double(app.scene.train.size()));
    std::vector<TrainView> views = loadTrainViews(app.scene, app.scene.train, app.opt.resolution);
    app.ctx->peak_allocated = app.ctx->allocated;
    const TrainResult r = trainModel(*app.ctx, app.model, app.opt, app.scene.points, app.scene.radius, std::move(views),
                                     rng, [&](const TrainStep& s) {
      app.sh_degree = s.sh_degree;
      app.view->draw(app.model, s.sh_degree, app.opt, app.scene.radius);
      if (s.iteration % 10 == 0) progress("training", s.iteration, app.opt.iterations, app.model.count);
      return !EM_ASM_INT({ return Module.app.stopping() ? 1 : 0; });
    });
    Json j = Json::object();
    j["type"] = Json::of(std::string("trained"));
    j["seconds"] = Json::of(r.train_seconds);
    j["gaussians"] = Json::of(double(app.model.count));
    j["peakBytes"] = Json::of(double(r.peak_bytes));
    j["stopped"] = Json::of(r.stopped);
    sendEvent(j.dump(0));
  });
}

// Draws the trained model if the page wants a picture. 0: drawn, 2: nothing to do.
EMSCRIPTEN_KEEPALIVE int appRender() {
  bool drawn = false;
  const int result = guarded([&] {
    if (app.model.count) drawn = app.view->draw(app.model, app.sh_degree, app.opt, app.scene.radius);
  });
  return result ? result : drawn ? 0 : 2;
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
