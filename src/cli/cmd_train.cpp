// Port of train.py.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <future>
#include <random>
#include "cli/commands.h"
#include "cli/progress.h"
#include "cli/score.h"
#include "data/dataset.h"
#include "train/trainer.h"

namespace igs {
namespace {

std::string randomFolder() {
  std::random_device rd;
  char name[16];
  snprintf(name, sizeof name, "%08x-%x", rd(), rd() & 15);
  return (std::filesystem::path("output") / name).string();
}

void trainScene(Context& ctx, TrainOptions opt) {
  opt.source_path = std::filesystem::absolute(opt.source_path).lexically_normal().string();
  if (opt.model_path.empty()) opt.model_path = randomFolder();
  if (!opt.quiet) printf("Output folder: %s\n", opt.model_path.c_str());
  std::filesystem::create_directories(opt.model_path);
  writeConfig(opt);

  SceneInfo scene = readColmapScene(opt.source_path, opt.images, opt.eval, true);
  if (!opt.metrics_only) { writeInputPly(opt.model_path, scene); writeCamerasJson(opt.model_path, scene); }
  PyRandom rng(opt.seed);
  rng.shuffle(scene.train);
  rng.shuffle(scene.test);
  if (!opt.quiet) printf("Number of points at initialisation: %zu\nLoading %zu training cameras\n", scene.points.size(),
                         scene.train.size());
  std::vector<std::string> paths;
  for (int i : scene.train) paths.push_back(scene.cameras[i].image_path);
  std::vector<Image> images = loadImages(paths, opt.resolution);
  std::vector<TrainView> views;
  for (size_t i = 0; i < scene.train.size(); ++i) views.push_back({scene.cameras[scene.train[i]], std::move(images[i])});

  Model model;
  ctx.peak_allocated = ctx.allocated;
  ctx.zone_ms.clear();
  ProgressBar bar(opt.iterations - 1, "Training progress", opt.quiet);
  const TrainResult r = trainModel(ctx, model, opt, scene.points, scene.radius, std::move(views), rng,
                                   [&](int i) { bar.set(i); });
  bar.close();
  const std::string method = "ours_" + std::to_string(opt.iterations);
  if (!opt.quiet) {
    printf("Structure tensor time: %.4fs\nGaussian number: %u\nTraining time: %.4f\n", r.structure_tensor_seconds,
           model.count, r.train_seconds);
    if (r.replays) printf("Pair capacity grew %d times\n", r.replays);
  }
  updateResults(opt.model_path, method, {{"train_time_sec", r.train_seconds}, {"gaussian_number", double(model.count)},
      {"peak_memory_bytes", double(r.peak_bytes)}, {"structure_tensor_time_sec", r.structure_tensor_seconds}}, true);
  if (ctx.profile)
    for (auto& [name, ms] : ctx.zone_ms) printf("  %-12s %10.2f ms\n", name.c_str(), ms);
  if (!opt.metrics_only) {
    if (!opt.quiet) printf("\n[ITER %d] Saving Gaussians\n", opt.iterations);
    savePly(pointCloudPath(opt.model_path, opt.iterations), downloadModel(ctx, model));
    return;
  }
  if (!opt.eval || scene.test.empty()) { if (!opt.quiet) puts("[test] No views to evaluate"); return; }
  ViewScorer scorer(ctx, model, opt, scene.radius, opt.skip_lpips, opt.quiet);
  std::sort(scene.test.begin(), scene.test.end(),
            [&](int a, int b) { return scene.cameras[a].name < scene.cameras[b].name; });
  const ScoredViews s = scorer.run(scene, scene.test, "", true);
  const auto mean = s.means();
  updateResults(opt.model_path, method, mean, false, {"SSIM", "PSNR", "LPIPS"});
  if (!opt.quiet) {
    printf("[ITER %d] Evaluating test: SSIM %.7f  PSNR %.7f  LPIPS ", opt.iterations, mean.at("SSIM"), mean.at("PSNR"));
    if (mean.count("LPIPS")) printf("%.7f\n", mean.at("LPIPS")); else puts("skipped");
  }
}
}

int cmdTrain(const Args& a) {
  if (std::find_if(a.begin(), a.end(), [](auto& s) { return s == "-h" || s == "--help"; }) != a.end()) {
    fputs(trainHelp().c_str(), stdout);
    return 0;
  }
  const auto jobs = parseTrainArgs(a);
  checkTrainOptions(jobs);
  Context ctx;
  for (const auto& job : jobs) {
    trainScene(ctx, job);
    if (!job.quiet) puts("\nTraining complete.");
  }
  return 0;
}
}
