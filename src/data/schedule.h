// Options and the compiled per-iteration schedule: a port of arguments/__init__.py and arguments/schedule.py.
#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
namespace igs {

struct TrainOptions {
  std::string source_path, model_path, images = "images";
  int resolution = -1;
  bool white_background = false, eval = false, metrics_only = false, skip_lpips = false, quiet = false;
  double pcd_init_opacity = 0.2;
  int initial_capacity = 2000000;
  int iterations = 1000;
  std::vector<int> sh_degree_iterations{150, 350, 550};
  std::vector<double> res_downscales{4.0, 2.0};
  std::vector<int> res_downscale_until_iter{400, 600};
  std::vector<int> batch_sizes{4, 2};
  std::vector<int> batch_size_until_iter{800};
  double position_lr_init = 0.00016, position_lr_final = 5e-06, feature_lr = 0.0025, feature_rest_lr = 0.00065,
         opacity_lr = 0.05, scaling_lr_init = 0.04, scaling_lr_final = 0.01, rotation_lr_init = 0.004,
         rotation_lr_final = 0.002;
  double adam_beta1 = 0.6, adam_beta2 = 0.9985, adam_eps = 1e-8;
  int sparse_adam_from_iter = 0;
  double ema_decay = 0.98;
  double lambda_dssim = 0.2, lambda_l2 = 6.0, lambda_opacity_entropy = 0.03;
  int opacity_entropy_window = 100, opacity_entropy_stride = 2;
  double lambda_scale_reg = 1e-07;
  int densification_interval = 40, densify_from_iter = 60, densify_until_iter = 700;
  double densify_grad_abs_threshold = 0.0005, densify_grad_consistency_threshold_mult = 1.5,
         densify_prune_min_opacity = 0.005, densify_child_shrink = 0.45, densify_child_offset = 1.0,
         densify_child_opacity_scale = 0.8;
  int structure_densification_interval = 200, opacity_reset_after_structure_densify = 50;
  double opacity_reset_decay = 0.9, structure_grad_threshold = 0.0002, structure_grad_abs_threshold = 0.0002,
         percent_dense = 0.001, importance_score_threshold = 0.5, split_ratio_threshold = 0.8,
         split_ratio_grad_threshold = 1e-05, structure_child_scale_power = 1.0, structure_child_opacity_scale = 1.0;
  double prune_ratio_threshold = 0.8, prune_min_opacity = 0.05, prune_max_scale = 0.0;
  std::vector<int> prune_iterations{500, 750};
  double optimizer_prune_fraction = 0.25;
  double probe_radius = 1.0, probe_split_ratio_threshold = 0.6, probe_loss_ratio_threshold = 0.7;
  int freq_stats_interval = 20;
  double freq_opacity_threshold = 0.4, freq_transmittance_threshold = 0.9, eta_high_threshold = 0.75,
         eta_low_threshold = 0.1;
  bool no_sample_bbox_faces = false;
  double compact_box_mult = 1.0;
  std::string precision = "packed";  // training state: "packed" (about 210 bytes per Gaussian) or "full" (580)
  uint64_t seed = 0;   // see utils/general_utils.py safe_state for what upstream seeds
};

enum class DensityKind { None, Structure, StructureWithOptimizerPrune, LongAxis, LongAxisWithOpacityGate };
enum class OpacityDecay { None, DuringLongAxisRebind, AfterStructureCap, Standalone };
enum class EmaOrder { None, AfterAdamWithoutDensity, AfterDensity };

struct DensityStep {
  DensityKind kind = DensityKind::None;
  OpacityDecay decay = OpacityDecay::None;
  bool opacity_prune = false, scheduled = false, moves_gaussians = false, invalidates_tile_order = false,
       downscaled_target = false, reuse_morton_order_if_unchanged = false;
  EmaOrder ema_order = EmaOrder::None;
  double optimizer_prune_fraction = 0;
};

struct IterationSettings {
  int batch_size = 1;
  int resolution_index = 0;        // 0: full size; i: resolution_schedule[i-1]
  bool collect_frequency_stats = false, collect_densification_stats = false;
  double entropy_weight = 0;
  bool use_sparse_adam = true;
  int sh_degree = 0;
  float scale_reg = 0;
};

struct CompiledSchedule {
  std::vector<std::pair<double, int>> resolution_schedule;  // (scale, until)
  std::vector<IterationSettings> settings;                  // indexed by iteration, 0..iterations
  std::vector<DensityStep> steps;                           // same indexing
  int last_optimizer_prune = -1, downscaled_release_iteration = 0, window_steps = 0, ema_start = -1;
  int structure_stats_until = -1, densification_stats_until = -1;
  double extent = 0;               // cameras_extent
};

CompiledSchedule compileSchedule(const TrainOptions& opt, double extent);
// --flag parsing as upstream argparse (multi-value options, repeated --scene groups). Throws std::runtime_error with
// upstream's messages. Returns one TrainOptions per --scene group.
std::vector<TrainOptions> parseTrainArgs(const std::vector<std::string>& args);
void checkTrainOptions(const std::vector<TrainOptions>& jobs);
std::string trainHelp();

struct RenderOptions {
  TrainOptions model;              // config.json of the model folder with command-line overrides
  int iteration = -1;              // -1: the latest
  bool render_train = false, skip_test = false, skip_metrics = false, fp16_image = false, quiet = false;
};
std::vector<RenderOptions> parseRenderArgs(const std::vector<std::string>& args);
std::string renderHelp();
}
