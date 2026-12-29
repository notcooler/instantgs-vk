#pragma once
#include <map>
#include <string>
#include <vector>
#include "data/dataset.h"
#include "eval/metrics.h"
#include "raster/raster.h"
namespace igs {
struct ScoredViews {
  std::vector<std::string> names;                      // 00000.png ...
  std::map<std::string, std::vector<double>> scores;   // SSIM, PSNR and, with weights, LPIPS
  std::vector<double> render_seconds;
  std::map<std::string, double> means() const;
};
// Renders cameras of a scene, optionally writes <folder>/{renders,gt}/NNNNN.png and scores them.
class ViewScorer {
public:
  ViewScorer(Context& ctx, const Model& model, const TrainOptions& opt, double extent, bool skip_lpips, bool quiet);
  // targets: decoded images of `cameras`; null reads them from disk.
  ScoredViews run(const SceneInfo& scene, const std::vector<int>& cameras, const std::string& folder, bool score,
                  const std::vector<Image>* targets = nullptr);
private:
  Context& ctx;
  const Model& model;
  TrainOptions opt;
  double extent;
  bool skip_lpips, quiet;
  Rasterizer raster;
  std::unique_ptr<ImageMetrics> metrics;
};
}
