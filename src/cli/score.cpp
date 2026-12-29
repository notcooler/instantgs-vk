#include "cli/score.h"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <future>
#include <thread>
#include "cli/progress.h"

namespace igs {
namespace fs = std::filesystem;

std::map<std::string, double> ScoredViews::means() const {
  std::map<std::string, double> m;
  for (auto& [k, v] : scores) {
    double sum = 0;
    for (double x : v) sum += x;
    if (!v.empty()) m[k] = sum / double(v.size());
  }
  return m;
}

ViewScorer::ViewScorer(Context& ctx, const Model& model, const TrainOptions& opt, double extent, bool skip_lpips, bool quiet)
    : ctx(ctx), model(model), opt(opt), extent(extent), skip_lpips(skip_lpips), quiet(quiet), raster(ctx) {}

ScoredViews ViewScorer::run(const SceneInfo& scene, const std::vector<int>& cameras, const std::string& folder, bool score,
                            const std::vector<Image>* given) {
  if (score && !metrics) {
    const std::string weights = skip_lpips ? "" : findLpipsWeights();
    if (!skip_lpips && weights.empty())
      fprintf(stderr, "LPIPS skipped: no weights found, see `instantgs lpips --help`\n");
    metrics = std::make_unique<ImageMetrics>(ctx, weights);
  }
  const fs::path dir = folder;
  if (!folder.empty())
    for (const char* sub : {"renders", "gt"}) {
      fs::create_directories(dir / sub);
      for (auto& e : fs::directory_iterator(dir / sub)) {  // frames of an earlier run
        const std::string stem = e.path().stem().string();
        if (e.path().extension() == ".png" && std::all_of(stem.begin(), stem.end(), [](unsigned char c) { return isdigit(c); }))
          fs::remove(e.path());
      }
    }
  ScoredViews out;
  std::deque<std::future<void>> writes;
  const size_t max_writes = std::max(2u, std::thread::hardware_concurrency()) * 2;
  const auto write = [&](const fs::path& path, std::shared_ptr<Image> image) {
    if (writes.size() >= max_writes) { writes.front().get(); writes.pop_front(); }
    writes.push_back(std::async(std::launch::async, [path, image] {
      writePng(path.string(), image->width, image->height, image->rgb.data());
    }));
  };
  constexpr size_t kChunk = 8;
  const int chunks = int((cameras.size() + kChunk - 1) / kChunk);
  ProgressBar bar(chunks, "Rendering progress", quiet);
  for (size_t begin = 0; begin < cameras.size(); begin += kChunk) {
    const size_t end = std::min(cameras.size(), begin + kChunk);
    std::vector<std::string> paths;
    for (size_t i = begin; i < end; ++i) paths.push_back(scene.cameras[cameras[i]].image_path);
    auto targets = given ? std::vector<Image>(given->begin() + begin, given->begin() + end)
                         : loadImages(paths, opt.resolution);
    for (size_t i = begin; i < end; ++i) {
      auto gt = std::make_shared<Image>(std::move(targets[i - begin]));
      auto image = std::make_shared<Image>();
      image->width = gt->width; image->height = gt->height;
      RasterInput in;
      in.model = &model;
      in.cameras = {gpuCamera(scene.cameras[cameras[i]], gt->width, gt->height)};
      in.sh_degree = 3;
      in.compact_box_mult = float(opt.compact_box_mult);
      in.extent = float(extent);
      if (opt.white_background) in.background[0] = in.background[1] = in.background[2] = 1;
      const auto start = std::chrono::steady_clock::now();
      image->rgb = raster.renderRgb8(in);
      out.render_seconds.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
      char name[32];
      snprintf(name, sizeof name, "%05zu.png", i);
      out.names.push_back(name);
      if (!folder.empty()) { write(dir / "renders" / name, image); write(dir / "gt" / name, gt); }
      if (score) {
        const ImageScores s = metrics->score(image->rgb.data(), gt->rgb.data(), gt->width, gt->height);
        out.scores["SSIM"].push_back(s.ssim);
        out.scores["PSNR"].push_back(s.psnr);
        if (s.lpips >= 0) out.scores["LPIPS"].push_back(s.lpips);
      }
    }
    bar.set(int(begin / kChunk) + 1);
  }
  for (auto& w : writes) w.get();
  bar.close();
  return out;
}
}
