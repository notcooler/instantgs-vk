// What leaves the app: the model as a PLY file, and scores on the photos held back.
#include <emscripten.h>
#include "app.h"
#include "cli/score.h"

// Waits until the piece is stored, so that only one is in memory. False if that failed; the worker keeps the reason.
EM_ASYNC_JS(int, hostWrite, (const void* data, size_t bytes), { return await Module.app.write(data, bytes) ? 1 : 0; });

namespace igs {
namespace {
struct NotWritten {};  // the worker reports the reason
}  // namespace

// As `instantgs train --eval --metrics_only --skip_lpips`: the same code, order and means.
void scoreHeldBack() {
  const SceneInfo& scene = app.scene.info;
  if (scene.test.empty()) return;
  ViewScorer scorer(*app.ctx, app.model, app.opt, scene.radius, true, true);
  PhotoReader reader(app.scene, scene.test, app.opt.resolution);
  double psnr = 0, ssim = 0;
  const double total = double(scene.test.size());
  for (size_t i = 0; i < scene.test.size(); ++i) {
    Json p = Json::object();
    p["type"] = Json::of(std::string("progress"));
    p["phase"] = Json::of(std::string("scoring"));
    p["done"] = Json::of(double(i));
    p["total"] = Json::of(total);
    p["gaussians"] = Json::of(double(app.model.count));
    sendEvent(p.dump(0));
    std::vector<Image> photo;
    try { photo.push_back(reader.next()); } catch (const LoadingStopped&) { return; }
    const auto scores = scorer.run(scene, {scene.test[i]}, "", true, &photo).means();
    psnr += scores.at("PSNR");
    ssim += scores.at("SSIM");
    app.view->draw(app.model, app.sh_degree, app.opt, scene.radius);
  }
  Json j = Json::object();
  j["type"] = Json::of(std::string("scores"));
  j["photos"] = Json::of(total);
  j["psnr"] = Json::of(psnr / total);
  j["ssim"] = Json::of(ssim / total);
  sendEvent(j.dump(0));
}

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
}
