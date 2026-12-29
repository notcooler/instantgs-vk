#include "data/schedule.h"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>
#include "data/dataset.h"
#include "data/json.h"
#include "data/options.h"

namespace igs {

const std::vector<OptionSpec>& optionSpecs() {
  using O = TrainOptions;
  static const std::vector<OptionSpec> specs = {
      {"source_path", "-s", &O::source_path}, {"model_path", "-m", &O::model_path}, {"images", "-i", &O::images},
      {"resolution", "-r", &O::resolution}, {"white_background", "-w", &O::white_background},
      {"eval", "", &O::eval}, {"pcd_init_opacity", "", &O::pcd_init_opacity},
      {"initial_capacity", "", &O::initial_capacity}, {"metrics_only", "", &O::metrics_only},
      {"skip_lpips", "", &O::skip_lpips},
      {"iterations", "", &O::iterations}, {"sh_degree_iterations", "", &O::sh_degree_iterations},
      {"res_downscales", "", &O::res_downscales}, {"res_downscale_until_iter", "", &O::res_downscale_until_iter},
      {"batch_sizes", "", &O::batch_sizes}, {"batch_size_until_iter", "", &O::batch_size_until_iter},
      {"position_lr_init", "", &O::position_lr_init}, {"position_lr_final", "", &O::position_lr_final},
      {"feature_lr", "", &O::feature_lr}, {"feature_rest_lr", "", &O::feature_rest_lr},
      {"opacity_lr", "", &O::opacity_lr}, {"scaling_lr_init", "", &O::scaling_lr_init},
      {"scaling_lr_final", "", &O::scaling_lr_final}, {"rotation_lr_init", "", &O::rotation_lr_init},
      {"rotation_lr_final", "", &O::rotation_lr_final},
      {"adam_beta1", "", &O::adam_beta1}, {"adam_beta2", "", &O::adam_beta2}, {"adam_eps", "", &O::adam_eps},
      {"sparse_adam_from_iter", "", &O::sparse_adam_from_iter}, {"ema_decay", "", &O::ema_decay},
      {"lambda_dssim", "", &O::lambda_dssim}, {"lambda_l2", "", &O::lambda_l2},
      {"lambda_opacity_entropy", "", &O::lambda_opacity_entropy},
      {"opacity_entropy_window", "", &O::opacity_entropy_window},
      {"opacity_entropy_stride", "", &O::opacity_entropy_stride}, {"lambda_scale_reg", "", &O::lambda_scale_reg},
      {"densification_interval", "", &O::densification_interval}, {"densify_from_iter", "", &O::densify_from_iter},
      {"densify_until_iter", "", &O::densify_until_iter},
      {"densify_grad_abs_threshold", "", &O::densify_grad_abs_threshold},
      {"densify_grad_consistency_threshold_mult", "", &O::densify_grad_consistency_threshold_mult},
      {"densify_prune_min_opacity", "", &O::densify_prune_min_opacity},
      {"densify_child_shrink", "", &O::densify_child_shrink}, {"densify_child_offset", "", &O::densify_child_offset},
      {"densify_child_opacity_scale", "", &O::densify_child_opacity_scale},
      {"structure_densification_interval", "", &O::structure_densification_interval},
      {"opacity_reset_after_structure_densify", "", &O::opacity_reset_after_structure_densify},
      {"opacity_reset_decay", "", &O::opacity_reset_decay},
      {"structure_grad_threshold", "", &O::structure_grad_threshold},
      {"structure_grad_abs_threshold", "", &O::structure_grad_abs_threshold},
      {"percent_dense", "", &O::percent_dense}, {"importance_score_threshold", "", &O::importance_score_threshold},
      {"split_ratio_threshold", "", &O::split_ratio_threshold},
      {"split_ratio_grad_threshold", "", &O::split_ratio_grad_threshold},
      {"structure_child_scale_power", "", &O::structure_child_scale_power},
      {"structure_child_opacity_scale", "", &O::structure_child_opacity_scale},
      {"prune_ratio_threshold", "", &O::prune_ratio_threshold}, {"prune_min_opacity", "", &O::prune_min_opacity},
      {"prune_max_scale", "", &O::prune_max_scale}, {"prune_iterations", "", &O::prune_iterations},
      {"optimizer_prune_fraction", "", &O::optimizer_prune_fraction},
      {"probe_radius", "", &O::probe_radius}, {"probe_split_ratio_threshold", "", &O::probe_split_ratio_threshold},
      {"probe_loss_ratio_threshold", "", &O::probe_loss_ratio_threshold},
      {"freq_stats_interval", "", &O::freq_stats_interval},
      {"freq_opacity_threshold", "", &O::freq_opacity_threshold},
      {"freq_transmittance_threshold", "", &O::freq_transmittance_threshold},
      {"eta_high_threshold", "", &O::eta_high_threshold}, {"eta_low_threshold", "", &O::eta_low_threshold},
      {"no_sample_bbox_faces", "", &O::no_sample_bbox_faces}, {"compact_box_mult", "", &O::compact_box_mult},
      {"precision", "", &O::precision}, {"quiet", "", &O::quiet}};
  return specs;
}

namespace {

std::string pyText(double v) { return pyFloat(v); }
std::string pyText(int v) { return std::to_string(v); }
std::string pyText(const std::string& v) { return "'" + v + "'"; }
template <class T> std::string pyText(const std::vector<T>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) s += (i ? ", " : "") + pyText(v[i]);
  return s + "]";
}

std::string optionName(const OptionSpec& o) {
  return "--" + std::string(o.name) + (*o.flag ? "/" + std::string(o.flag) : "");
}

[[noreturn]] void invalidValue(const std::string& name, const char* type, const std::string& v) {
  throw std::runtime_error("argument " + name + ": invalid " + type + " value: '" + v + "'");
}
void convert(const std::string& name, const std::string& v, int& out) {
  char* end = nullptr;
  errno = 0;
  const long n = strtol(v.c_str(), &end, 10);
  if (v.empty() || *end || errno || n < INT_MIN || n > INT_MAX) invalidValue(name, "int", v);
  out = int(n);
}
void convert(const std::string& name, const std::string& v, double& out) {
  char* end = nullptr;
  out = strtod(v.c_str(), &end);
  if (v.empty() || *end || v.find_first_of("xX") != std::string::npos) invalidValue(name, "float", v);
}
void convert(const std::string&, const std::string& v, std::string& out) { out = v; }

const OptionSpec* findOption(const std::string& token, size_t known, std::string& attached, bool& has_attached) {
  has_attached = false;
  for (size_t i = 0; i < known; ++i) {
    const OptionSpec& o = optionSpecs()[i];
    const std::string name = "--" + std::string(o.name);
    if (token == name || (*o.flag && token == o.flag)) return &o;
    if (token.starts_with(name + "=")) {
      attached = token.substr(name.size() + 1);
      has_attached = true;
      return &o;
    }
    if (*o.flag && token.size() > 2 && token.starts_with(o.flag)) {
      attached = token.substr(token[2] == '=' ? 3 : 2);
      has_attached = true;
      return &o;
    }
  }
  return nullptr;
}

bool allDigits(std::string_view s) {
  return std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
}

bool isValue(const std::string& t) {  // argparse: not an option string; negative numbers are values
  if (t.size() < 2 || t[0] != '-' || t.find(' ') != std::string::npos) return true;
  const std::string_view body = std::string_view(t).substr(1);
  const size_t dot = body.find('.');
  if (dot == std::string_view::npos) return allDigits(body);
  return dot + 1 < body.size() && allDigits(body.substr(0, dot)) && allDigits(body.substr(dot + 1));
}

std::vector<std::vector<std::string>> sceneGroups(const std::vector<std::string>& args) {
  std::vector<std::vector<std::string>> out(1);
  for (size_t i = !args.empty() && args[0] == "--scene"; i < args.size(); ++i) {
    if (args[i] == "--scene") out.emplace_back();
    else out.back().push_back(args[i]);
  }
  return out;
}

void refuseUnknown(const std::vector<std::string>& unknown) {
  if (unknown.empty()) return;
  std::string message = "unrecognized arguments:";
  for (auto& u : unknown) message += " " + u;
  throw std::runtime_error(message);
}

bool strictlyIncreasing(const auto& v) {
  for (size_t i = 1; i < v.size(); ++i) if (!(v[i - 1] < v[i])) return false;
  return true;
}

void check(bool valid, const std::string& name, const std::string& expected, const std::string& value) {
  if (!valid) throw std::runtime_error("argument " + name + ": must be " + expected + ", got " + value);
}

struct Range {
  long first, stop, step;
  std::vector<int> values() const {
    std::vector<int> v;
    for (long i = first; i < stop; i += step) v.push_back(int(i));
    return v;
  }
};

Range densificationRange(const TrainOptions& o, int interval) {
  long q = o.densify_from_iter / interval;
  if (o.densify_from_iter % interval < 0) --q;  // floor division
  return {std::max(1L, q + 1) * interval, std::min(o.densify_until_iter, o.iterations), interval};
}

struct Event { bool structure = false, axis = false, reset = false, prune = false; };

std::string optionHelp(size_t count) {
  std::string s;
  const TrainOptions defaults;
  for (size_t i = 0; i < count; ++i) {
    const OptionSpec& o = optionSpecs()[i];
    std::string line = "  --" + std::string(o.name) + (*o.flag ? ", " + std::string(o.flag) : "");
    std::visit([&](auto member) {
      const auto& v = defaults.*member;
      if constexpr (!std::is_same_v<std::decay_t<decltype(v)>, bool>) {
        line.resize(std::max<size_t>(line.size() + 1, 46), ' ');
        line += "default: " + pyText(v);
      }
    }, o.member);
    s += line + "\n";
  }
  return s;
}
}  // namespace

std::vector<std::string> applyOptions(TrainOptions& out, const std::vector<std::string>& args, size_t known) {
  std::vector<std::string> unknown;
  for (size_t i = 0; i < args.size(); ++i) {
    std::string attached;
    bool has_attached = false;
    const OptionSpec* o = isValue(args[i]) ? nullptr : findOption(args[i], known, attached, has_attached);
    if (!o) { unknown.push_back(args[i]); continue; }
    const std::string name = optionName(*o);
    std::visit([&](auto member) {
      auto& target = out.*member;
      using T = std::decay_t<decltype(target)>;
      if constexpr (std::is_same_v<T, bool>) {
        if (has_attached)
          throw std::runtime_error("argument " + name + ": ignored explicit argument '" + attached + "'");
        target = true;
      } else if constexpr (std::is_same_v<T, std::vector<int>> || std::is_same_v<T, std::vector<double>>) {
        target.clear();
        if (has_attached) convert(name, attached, target.emplace_back());
        else while (i + 1 < args.size() && isValue(args[i + 1])) convert(name, args[++i], target.emplace_back());
      } else {
        if (!has_attached) {
          if (i + 1 >= args.size() || !isValue(args[i + 1]))
            throw std::runtime_error("argument " + name + ": expected one argument");
          attached = args[++i];
        }
        convert(name, attached, target);
      }
    }, o->member);
  }
  return unknown;
}

std::vector<TrainOptions> parseTrainArgs(const std::vector<std::string>& args) {
  std::vector<TrainOptions> jobs;
  for (auto& group : sceneGroups(args)) {
    TrainOptions o;
    refuseUnknown(applyOptions(o, group, optionSpecs().size()));
    jobs.push_back(std::move(o));
  }
  checkTrainOptions(jobs);
  return jobs;
}

std::vector<RenderOptions> parseRenderArgs(const std::vector<std::string>& args) {
  std::vector<RenderOptions> jobs;
  for (auto& group : sceneGroups(args)) {
    RenderOptions r;
    TrainOptions first;
    const auto rest = applyOptions(first, group, kSceneOptions);
    std::vector<std::string> unknown;
    for (size_t i = 0; i < rest.size(); ++i) {
      if (rest[i] == "--render_train") r.render_train = true;
      else if (rest[i] == "--skip_test") r.skip_test = true;
      else if (rest[i] == "--skip_metrics") r.skip_metrics = true;
      else if (rest[i] == "--fp16_image") r.fp16_image = true;
      else if (rest[i] == "--quiet") r.quiet = true;
      else if (rest[i].starts_with("--iteration=")) convert("--iteration", rest[i].substr(12), r.iteration);
      else if (rest[i] == "--iteration") {
        if (i + 1 >= rest.size() || !isValue(rest[i + 1]))
          throw std::runtime_error("argument --iteration: expected one argument");
        convert("--iteration", rest[++i], r.iteration);
      } else unknown.push_back(rest[i]);
    }
    refuseUnknown(unknown);
    r.model = readConfig(first.model_path);
    applyOptions(r.model, group, kSceneOptions);
    r.model.quiet = r.quiet;
    jobs.push_back(std::move(r));
  }
  for (auto& r : jobs) {
    check(r.model.resolution == -1 || r.model.resolution >= 1, "--resolution/-r", "-1 or at least 1",
          pyText(r.model.resolution));
    check(r.iteration >= -1, "--iteration", "at least -1", pyText(r.iteration));
    check(r.render_train || !r.skip_test, "--skip_test", "used with --render_train", "no --render_train");
  }
  return jobs;
}

void checkTrainOptions(const std::vector<TrainOptions>& jobs) {
  for (const auto& o : jobs)
    if (o.precision != "packed" && o.precision != "full")
      throw std::runtime_error("argument --precision: must be packed or full, got '" + o.precision + "'");
  namespace fs = std::filesystem;
  std::vector<std::string> outputs;
  for (auto& o : jobs)
    if (!o.model_path.empty()) {
      auto p = fs::weakly_canonical(fs::absolute(o.model_path)).string();
      while (p.size() > 1 && (p.back() == '/' || p.back() == fs::path::preferred_separator)) p.pop_back();
      outputs.push_back(p);
    }
  check(std::set<std::string>(outputs.begin(), outputs.end()).size() == outputs.size(), "--model_path/-m",
        "a different folder for every --scene", pyText(outputs));
  for (auto& o : jobs) {
    if (o.source_path.empty() || o.images.empty())
      throw std::runtime_error("the following arguments are required: --source_path/-s, --images/-i");
    check(o.model_path.empty() || !fs::exists(fs::symlink_status(fs::path(o.model_path) / "point_cloud")),
          "--model_path/-m", "a folder without point_cloud", pyText(o.model_path));
    check(o.resolution == -1 || o.resolution >= 1, "--resolution/-r", "-1 or at least 1", pyText(o.resolution));
    check(0 < o.pcd_init_opacity && o.pcd_init_opacity < 1, "--pcd_init_opacity", "in (0, 1)",
          pyText(o.pcd_init_opacity));
    check(0 <= o.prune_max_scale && o.prune_max_scale < INFINITY, "--prune_max_scale", "finite and at least 0",
          pyText(o.prune_max_scale));
    const std::pair<const char*, double> unit[] = {
        {"--lambda_dssim", o.lambda_dssim}, {"--probe_split_ratio_threshold", o.probe_split_ratio_threshold}};
    for (auto& [n, v] : unit) check(0 <= v && v <= 1, n, "in [0, 1]", pyText(v));
    const std::pair<const char*, double> decay[] = {{"--adam_beta1", o.adam_beta1}, {"--ema_decay", o.ema_decay}};
    for (auto& [n, v] : decay) check(0 <= float(v) && float(v) < 1, n, "in [0, 1) as float32", pyText(v));
    check(0 < float(o.adam_beta2) && float(o.adam_beta2) < 1, "--adam_beta2", "in (0, 1) as float32",
          pyText(o.adam_beta2));
    check(float(o.adam_eps) > 0, "--adam_eps", "above 0 as float32", pyText(o.adam_eps));
    const struct { std::string name; double start, end; } rates[] = {
        {"position", o.position_lr_init, o.position_lr_final}, {"scaling", o.scaling_lr_init, o.scaling_lr_final},
        {"rotation", o.rotation_lr_init, o.rotation_lr_final}};
    for (auto& r : rates)
      check((r.start == 0 && r.end == 0) || (0 < r.start && r.start < INFINITY && 0 < r.end && r.end < INFINITY),
            "--" + r.name + "_lr_init", "finite and above 0 like --" + r.name + "_lr_final, or both 0",
            pyText(r.start) + " and " + pyText(r.end));
    const std::pair<const char*, int> positive[] = {
        {"--iterations", o.iterations}, {"--freq_stats_interval", o.freq_stats_interval},
        {"--densification_interval", o.densification_interval},
        {"--structure_densification_interval", o.structure_densification_interval},
        {"--opacity_entropy_stride", o.opacity_entropy_stride}};
    for (auto& [n, v] : positive) check(v >= 1, n, "at least 1", pyText(v));
    check(o.sh_degree_iterations.size() == 3, "--sh_degree_iterations", "3 iterations",
          pyText(o.sh_degree_iterations));
    check(o.batch_sizes.size() == 1 + o.batch_size_until_iter.size(), "--batch_size_until_iter",
          "one iteration per --batch_sizes value but the last", pyText(o.batch_size_until_iter));
    check(std::all_of(o.batch_sizes.begin(), o.batch_sizes.end(), [](int s) { return 1 <= s && s <= kMaxBatchViews; }),
          "--batch_sizes", "in [1, " + std::to_string(kMaxBatchViews) + "]", pyText(o.batch_sizes));
    const auto& scales = o.res_downscales;
    const auto& ends = o.res_downscale_until_iter;
    check(scales.size() == ends.size(), "--res_downscale_until_iter", "one iteration per --res_downscales value",
          pyText(ends));
    check(std::all_of(scales.begin(), scales.end(), [](double s) { return 1 <= s && s < INFINITY; }),
          "--res_downscales", "finite and at least 1", pyText(scales));
    if (scales.size() > 1) {
      check(scales.back() > 1 && strictlyIncreasing(std::vector<double>(scales.rbegin(), scales.rend())),
            "--res_downscales", "strictly decreasing and above 1", pyText(scales));
      check(ends.back() <= o.iterations, "--res_downscale_until_iter",
            "at most --iterations " + std::to_string(o.iterations), pyText(ends));
    }
    check(std::all_of(o.prune_iterations.begin(), o.prune_iterations.end(), [&](int i) { return i < o.iterations; }),
          "--prune_iterations", "below --iterations " + std::to_string(o.iterations), pyText(o.prune_iterations));
    const std::pair<const char*, const std::vector<int>*> steps[] = {
        {"--sh_degree_iterations", &o.sh_degree_iterations}, {"--batch_size_until_iter", &o.batch_size_until_iter},
        {"--res_downscale_until_iter", &ends}, {"--prune_iterations", &o.prune_iterations}};
    for (auto& [n, v] : steps)
      check(v->empty() || ((*v)[0] >= 1 && strictlyIncreasing(*v)), n, "at least 1 and strictly increasing",
            pyText(*v));
    const auto structure = densificationRange(o, o.structure_densification_interval).values();
    check(!(o.optimizer_prune_fraction != 0 && !structure.empty() && structure.back() > 32767),
          "--optimizer_prune_fraction", "0 with structure densification after iteration 32767",
          pyText(o.optimizer_prune_fraction));
  }
}

std::string trainHelp() {
  return "Options (repeat --scene before each complete set of arguments to train several scenes):\n" +
         optionHelp(optionSpecs().size()) +
         "\n--resolution: 1, 2, 4 or 8 divides the size, another value is the width, -1 limits it to 1600\n";
}

std::string renderHelp() {
  return "Options (repeat --scene before each complete set of arguments to render several models).\n"
         "Scene options default to the model folder's config.json:\n"
         "  --source_path, -s\n  --model_path, -m\n  --images, -i\n  --resolution, -r\n  --white_background, -w\n"
         "  --eval\n"
         "  --iteration         iteration of the PLY to load; -1 = the latest (default)\n"
         "  --render_train      also render the training views\n"
         "  --skip_test         do not render the test views; needs --render_train\n"
         "  --skip_metrics      do not score the test views\n"
         "  --fp16_image        score FP16 images before PNG rounding\n"
         "  --quiet             suppress stdout and progress bars\n";
}

CompiledSchedule compileSchedule(const TrainOptions& o, double extent) {
  CompiledSchedule out;
  out.extent = extent;
  std::vector<int> cutoffs;
  for (size_t i = 0; i < std::min(o.res_downscales.size(), o.res_downscale_until_iter.size()); ++i)
    if (o.res_downscales[i] > 1 && o.res_downscale_until_iter[i] > 1 && o.iterations > 1) {
      out.resolution_schedule.push_back({o.res_downscales[i], o.res_downscale_until_iter[i]});
      cutoffs.push_back(o.res_downscale_until_iter[i]);
    }

  std::map<int, Event> events;
  const Range structure = densificationRange(o, o.structure_densification_interval);
  const auto structure_steps = structure.values();
  for (int i : densificationRange(o, o.densification_interval).values()) events[i].axis = true;
  for (int i : structure_steps) { events[i].structure = true; events[i].axis = false; }
  const int delay = o.opacity_reset_after_structure_densify;
  for (int i : structure_steps) if (delay && i + delay < structure.stop) events[i + delay].reset = true;
  for (int i : o.prune_iterations) events[i].prune = true;

  std::vector<std::pair<int, int>> plan;  // (batch size, resolution index)
  for (size_t b = 0; b < o.batch_sizes.size(); ++b) {
    const int start = b ? o.batch_size_until_iter[b - 1] : 0;
    const int end = b < o.batch_size_until_iter.size() ? o.batch_size_until_iter[b] : o.iterations + 1;
    for (int i = start; i < std::min(end, o.iterations + 1); ++i) {
      const int index = int(std::upper_bound(cutoffs.begin(), cutoffs.end(), i) - cutoffs.begin());
      plan.push_back({o.batch_sizes[b], 0 < i && i < o.iterations && index < int(cutoffs.size()) ? index + 1 : 0});
    }
  }

  const int last = int(plan.size()) - 1;
  int last_prune = -1;
  for (auto& [i, e] : events) {
    if (e.structure) out.structure_stats_until = i;
    if (e.structure || e.axis) out.densification_stats_until = i;
    if (e.prune) last_prune = i;
  }
  const int tail = std::max({1, o.densify_until_iter, last_prune});
  out.ema_start = o.ema_decay > 0 && tail < last ? tail : -1;
  out.window_steps = out.ema_start >= 0 ? last - 1 - out.ema_start : 0;
  const bool optimizer_prune = o.optimizer_prune_fraction != 0;
  out.last_optimizer_prune = optimizer_prune ? out.structure_stats_until : -1;
  std::vector<double> entropy(plan.size(), 0.0);
  if (o.lambda_opacity_entropy > 0)
    for (auto& [i, e] : events)
      if (e.structure)
        for (long j = i + 1; j < std::min<long>(last, long(i) + o.opacity_entropy_window + 1);
             j += o.opacity_entropy_stride)
          entropy[j] = o.lambda_opacity_entropy;

  bool saw_downscaled = false;
  int degree = 0;
  for (int i = 0; i <= last; ++i) {
    const auto found = events.find(i);
    const bool scheduled = found != events.end();
    const Event e = scheduled ? found->second : Event{};
    DensityStep d;
    if (e.structure) d.kind = optimizer_prune ? DensityKind::StructureWithOptimizerPrune : DensityKind::Structure;
    else if (e.axis) d.kind = e.prune ? DensityKind::LongAxisWithOpacityGate : DensityKind::LongAxis;
    if (e.reset)
      d.decay = e.structure ? OpacityDecay::AfterStructureCap
                : e.axis    ? OpacityDecay::DuringLongAxisRebind : OpacityDecay::Standalone;
    if (i == out.ema_start) d.ema_order = scheduled ? EmaOrder::AfterDensity : EmaOrder::AfterAdamWithoutDensity;
    d.downscaled_target = plan[i].second != 0;
    if (scheduled && !d.downscaled_target && saw_downscaled && !out.downscaled_release_iteration)
      out.downscaled_release_iteration = i;
    saw_downscaled |= d.downscaled_target;
    d.opacity_prune = e.prune;
    d.scheduled = scheduled;
    d.moves_gaussians = e.structure || e.axis || e.prune;
    d.invalidates_tile_order = e.structure || e.prune;
    d.reuse_morton_order_if_unchanged = e.structure || e.axis;
    d.optimizer_prune_fraction = e.structure ? o.optimizer_prune_fraction : 0.0;
    out.steps.push_back(d);
    for (int k = 0; k < int(o.sh_degree_iterations.size()); ++k) if (o.sh_degree_iterations[k] == i) degree = k + 1;
    IterationSettings s;
    s.batch_size = plan[i].first;
    s.resolution_index = plan[i].second;
    s.collect_frequency_stats = i <= out.structure_stats_until && i % o.freq_stats_interval == 0;
    s.collect_densification_stats = i <= out.densification_stats_until;
    s.entropy_weight = entropy[i];
    s.use_sparse_adam = i >= o.sparse_adam_from_iter;
    s.sh_degree = degree;
    s.scale_reg = i <= o.densify_until_iter ? float(o.lambda_scale_reg) : 0.0f;
    out.settings.push_back(s);
  }
  return out;
}

}  // namespace igs
