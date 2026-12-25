// Port of full_eval.py: trains, renders and tabulates the 13 benchmark scenes in this process.
#include <cstdio>
#include <filesystem>
#include <set>
#include <stdexcept>
#include "cli/commands.h"
#include "data/dataset.h"

namespace igs {
namespace {
struct Group { std::string dataset; Args scenes, flags; const char* lambda_l2; };

const Args kQuality{"--batch_sizes", "8", "2", "--batch_size_until_iter", "900", "--res_downscales", "8", "4", "2",
    "--res_downscale_until_iter", "400", "500", "750", "--sh_degree_iterations", "50", "150", "300",
    "--structure_densification_interval", "100", "--densify_until_iter", "900", "--prune_iterations", "400", "450",
    "500", "550", "600", "650", "700", "750", "800", "850", "900", "950", "1000", "--prune_min_opacity", "0.01",
    "--optimizer_prune_fraction", "0.1", "--lambda_opacity_entropy", "0.001",
    "--densify_grad_consistency_threshold_mult", "1.15", "--structure_child_scale_power", "0.5",
    "--densify_child_shrink", "0.2", "--densify_child_opacity_scale", "0.5", "--position_lr_final", "0.000001",
    "--scaling_lr_init", "0.02", "--scaling_lr_final", "0.005"};

const char* kHelp =
    "usage: instantgs eval [options]\n"
    "  --preset {default,quality}   training settings (quality: longer schedule, larger batches)\n"
    "  --output_path DIR            default ./eval, or ./eval_quality for the quality preset\n"
    "  --mipnerf360, -m360 DIR      default data/mipnerf360\n"
    "  --tanksandtemples, -tat DIR  default data/tandt\n"
    "  --deepblending, -db DIR      default data/db\n"
    "  --scenes NAME...             only these scenes\n"
    "  --skip_training  --skip_evaluation  --skip_metrics\n"
    "  --metrics_only               score during training; save no models or images\n";
}

int cmdEval(const Args& a) {
  bool skip_training = false, skip_evaluation = false, skip_metrics = false, metrics_only = false, quality = false;
  std::string out, m360 = "data/mipnerf360", tat = "data/tandt", db = "data/db";
  std::set<std::string> only;
  for (size_t i = 0; i < a.size(); ++i) {
    const auto value = [&]() -> const std::string& {
      if (i + 1 >= a.size()) throw std::runtime_error("argument " + a[i] + ": expected one argument");
      return a[++i];
    };
    if (a[i] == "-h" || a[i] == "--help") { fputs(kHelp, stdout); return 0; }
    else if (a[i] == "--skip_training") skip_training = true;
    else if (a[i] == "--skip_evaluation") skip_evaluation = true;
    else if (a[i] == "--skip_metrics") skip_metrics = true;
    else if (a[i] == "--metrics_only") metrics_only = true;
    else if (a[i] == "--output_path") out = value();
    else if (a[i] == "--mipnerf360" || a[i] == "-m360") m360 = value();
    else if (a[i] == "--tanksandtemples" || a[i] == "-tat") tat = value();
    else if (a[i] == "--deepblending" || a[i] == "-db") db = value();
    else if (a[i] == "--scenes") while (i + 1 < a.size() && a[i + 1][0] != '-') only.insert(a[++i]);
    else if (a[i] == "--preset") {
      const std::string p = value();
      if (p != "default" && p != "quality") throw std::runtime_error("argument --preset: invalid choice: '" + p + "'");
      quality = p == "quality";
    } else throw std::runtime_error("unrecognized arguments: " + a[i]);
  }
  if (out.empty()) out = quality ? "./eval_quality" : "./eval";
  const std::string iterations = quality ? "1600" : "1000";
  const std::vector<Group> groups{
      {m360, {"bicycle", "flowers", "garden", "stump", "treehill"},
       {"-i", "images_4", "--compact_box_mult", "0.25", "--lambda_dssim", "0.65"}, "50"},
      {m360, {"room", "counter", "kitchen", "bonsai"},
       {"-i", "images_2", "--compact_box_mult", "0.25", "--lambda_dssim", "0.65"}, "50"},
      {tat, {"truck", "train"}, {"-i", "images", "--compact_box_mult", "0.7", "--lambda_dssim", "1"}, "15"},
      {db, {"drjohnson", "playroom"}, {"-i", "images", "--compact_box_mult", "0.25", "--lambda_dssim", "0.65"}, "15"}};
  const bool filter = !only.empty();
  Args train, render, scenes;
  for (const auto& g : groups)
    for (const auto& name : g.scenes) {
      if (filter && !only.erase(name)) continue;
      scenes.push_back(name);
      const std::string model = (std::filesystem::path(out) / name).string();
      train.insert(train.end(), {"--scene", "-s", (std::filesystem::path(g.dataset) / name).string(), "-m", model,
                                 "--eval", "--iterations", iterations});
      if (quality) train.insert(train.end(), kQuality.begin(), kQuality.end());
      train.insert(train.end(), g.flags.begin(), g.flags.end());
      if (quality) train.insert(train.end(), {"--lambda_l2", g.lambda_l2});
      if (metrics_only) train.push_back("--metrics_only");
      render.insert(render.end(), {"--scene", "-m", model, "--iteration", iterations});
      if (skip_metrics) render.push_back("--skip_metrics");
    }
  if (!only.empty()) throw std::runtime_error("argument --scenes: unknown scene '" + *only.begin() + "'");
  if (!skip_training) if (int r = cmdTrain(train)) return r;
  if (!metrics_only && !skip_evaluation) if (int r = cmdRender(render)) return r;
  if (skip_metrics || skip_evaluation) return 0;
  printf("%-12s%9s%9s%9s\n", "scene", "PSNR", "SSIM", "LPIPS");
  for (const auto& name : scenes) {
    const auto m = readResults((std::filesystem::path(out) / name).string(), "ours_" + iterations);
    const auto lpips = m.find("LPIPS");
    printf("%-12s%9.3f%9.4f", name.c_str(), m.at("PSNR"), m.at("SSIM"));
    if (lpips != m.end()) printf("%9.4f\n", lpips->second); else printf("%9s\n", "-");
  }
  return 0;
}
}
