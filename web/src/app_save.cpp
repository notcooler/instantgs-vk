// What leaves the app: the model as a PLY file, and scores on the photos that --eval holds out.
#include <emscripten.h>
#include <algorithm>
#include "app.h"
#include "cli/score.h"

// Waits until the piece is stored, so that only one is in memory. False if that failed; the worker keeps the reason.
EM_ASYNC_JS(int, hostWrite, (const void* data, size_t bytes), { return await Module.app.write(data, bytes) ? 1 : 0; });

namespace igs {
namespace {
struct Scoring {
  std::vector<int> cameras;
  std::unique_ptr<ViewScorer> scorer;
  std::unique_ptr<PhotoReader> photos;
  double psnr = 0, ssim = 0;  // sums
};
std::unique_ptr<Scoring> scoring;
struct NotWritten {};  // the worker reports the reason
}  // namespace

void stopScoring() { scoring.reset(); }
}  // namespace igs

using namespace igs;
extern "C" {

// Passes the PLY file to the page piece by piece: the standard layout for other tools, or InstantGS's own.
EMSCRIPTEN_KEEPALIVE int appSave(int standard) {
  try {
    return guarded([&] {
      if (!app.model.count) throw std::runtime_error("there is no trained model yet");
      streamPly(app.model.count, standard != 0,
                [](size_t begin, size_t n) { return downloadModel(*app.ctx, app.model, begin, n); },
                [](const void* data, size_t bytes) {
        if (!hostWrite(data, bytes)) throw NotWritten{};
      });
    });
  } catch (const NotWritten&) { return 1; }
}

// Scores one held-out photo as `instantgs train --eval --metrics_only --skip_lpips` does, in its order; 0 starts over.
// One per call, so that the page can draw, save or train again in between. 0: more to do, 1: error, 2: finished.
EMSCRIPTEN_KEEPALIVE int appScore(int index) {
  bool more = false;
  const SceneInfo& scene = app.scene.info;
  const int result = guarded([&] {
    if (index == 0) {
      stopScoring();
      if (!app.model.count || !app.opt.eval || scene.test.empty()) return;
      scoring = std::make_unique<Scoring>();
      scoring->cameras = scene.test;
      std::sort(scoring->cameras.begin(), scoring->cameras.end(),
                [&](int a, int b) { return scene.cameras[a].name < scene.cameras[b].name; });
      scoring->scorer = std::make_unique<ViewScorer>(*app.ctx, app.model, app.opt, scene.radius, true, true);
      scoring->photos = std::make_unique<PhotoReader>(app.scene, scoring->cameras, app.opt.resolution);
    }
    if (!scoring) return;
    Scoring& s = *scoring;
    std::vector<Image> photo;
    try { photo.push_back(s.photos->next()); } catch (const LoadingStopped&) { return; }  // the user pressed stop
    const auto mean = s.scorer->run(scene, {s.cameras.at(index)}, "", true, &photo).means();
    s.psnr += mean.at("PSNR");
    s.ssim += mean.at("SSIM");
    const int done = index + 1, total = int(s.cameras.size());
    Json j = Json::object();
    j["type"] = Json::of(std::string("scores"));
    j["done"] = Json::of(double(done));
    j["total"] = Json::of(double(total));
    j["psnr"] = Json::of(s.psnr / done);
    j["ssim"] = Json::of(s.ssim / done);
    sendEvent(j.dump(0));
    more = done < total;
  });
  if (!more) stopScoring();
  return result ? result : more ? 0 : 2;
}
}
