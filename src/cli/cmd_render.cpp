// Port of render.py.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include "cli/commands.h"
#include "cli/score.h"

namespace igs {
namespace {
void reportFps(const std::string& model_path, const std::string& method, const std::string& name,
               const std::vector<double>& seconds) {
  constexpr size_t kSkip = 5;
  const std::string key = name + "_fps";
  if (seconds.size() <= kSkip) {
    updateResults(model_path, method, {}, false, {key});
    printf("[%s] Rendered %zu frames. No FPS: it needs more than %zu views\n", name.c_str(), seconds.size(), kSkip);
    return;
  }
  const double fps = double(seconds.size() - kSkip) / std::accumulate(seconds.begin() + kSkip, seconds.end(), 0.0);
  updateResults(model_path, method, {{key, fps}}, false, {key});
  printf("[%s] Rendered %zu frames. Average FPS: %.2f\n", name.c_str(), seconds.size(), fps);
}

void renderScene(Context& ctx, const RenderOptions& job) {
  const TrainOptions& opt = job.model;
  const int iteration = job.iteration < 0 ? findMaxIteration(opt.model_path) : job.iteration;
  printf("Rendering %s\nLoading trained model at iteration %d\n", opt.model_path.c_str(), iteration);
  const SceneInfo scene = readColmapScene(opt.source_path, opt.images, opt.eval, false);
  Model model;
  uploadModel(ctx, loadPly(pointCloudPath(opt.model_path, iteration)), model);
  const std::string method = "ours_" + std::to_string(iteration);
  ViewScorer scorer(ctx, model, opt, scene.radius, false, job.quiet);
  const std::filesystem::path root = opt.model_path;
  if (job.render_train)
    reportFps(opt.model_path, method, "train",
              scorer.run(scene, scene.train, (root / "train" / method).string(), false).render_seconds);
  if (job.skip_test) return;
  const bool score = !job.skip_metrics && !scene.test.empty();
  const ScoredViews s = scorer.run(scene, scene.test, (root / "test" / method).string(), score);
  reportFps(opt.model_path, method, "test", s.render_seconds);
  const auto means = s.means();
  if (score) {
    printf("Method: %s\n", method.c_str());
    for (const char* k : {"SSIM", "PSNR", "LPIPS"})
      if (means.count(k)) printf("  %-5s: %12.7f\n", k, means.at(k));
  }
  updateResults(opt.model_path, method, means, false, {"SSIM", "PSNR", "LPIPS"});
  updatePerView(opt.model_path, method, s.names, s.scores);
}
}

int cmdRender(const Args& a) {
  if (std::find_if(a.begin(), a.end(), [](auto& s) { return s == "-h" || s == "--help"; }) != a.end()) {
    fputs(renderHelp().c_str(), stdout);
    return 0;
  }
  const auto jobs = parseRenderArgs(a);
  Context ctx;
  for (const auto& job : jobs) renderScene(ctx, job);
  return 0;
}
}
