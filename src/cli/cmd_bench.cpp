// Self-check and speed measurement of the GPU at hand; see kHelp.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include "cli/commands.h"
#include "cli/score.h"
#include "cli/session.h"
#include "cli/synthetic.h"
#include "core/version.h"
#include "data/json.h"
#include "eval/cpu_reference.h"

namespace igs {
namespace {

const char* kHelp =
    "usage: instantgs bench [-s <scene>] [train options...] [bench options]\n"
    "Checks that this GPU computes correct results, then measures training. Without -s it trains on a built-in\n"
    "synthetic scene that needs no files. Every 8th view is held out for PSNR and SSIM. No model is saved.\n\n"
    "  --runs N               timed runs per precision after one warm-up run (default 3)\n"
    "  --precisions LIST      comma-separated: packed,full (default both)\n"
    "  -o, --output FILE      JSON report (default bench_report.json)\n"
    "  --check_only           only run the self-check\n"
    "  --size WxH             synthetic scene: image size (default 980x546)\n"
    "  --views N              synthetic scene: number of views (default 96)\n"
    "  --truth_gaussians N    synthetic scene: size of the model behind the images (default 300000)\n\n"
    "All options of `instantgs train` are accepted, for example:\n"
    "  instantgs bench -s data/tandt/truck --compact_box_mult 0.7 --lambda_dssim 1\n"
    "The report names the GPU, its driver and the scene folder, and holds no user name or full path.\n";

struct BenchOptions {
  int runs = 3, width = 980, height = 546, views = 96, gaussians = 300000;
  std::vector<std::string> precisions{"packed", "full"};
  std::string output = "bench_report.json";
  bool check_only = false, synthetic = true;
  TrainOptions train;
  Json train_args = Json::array();  // as given, without the scene and output paths
};

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
Json num(double v) { return Json::of(v); }
Json integer(uint64_t v) { return Json::of((long long)(v)); }

int parseInt(const std::string& flag, const std::string& text, int least) {
  char* end = nullptr;
  const long v = std::strtol(text.c_str(), &end, 10);
  if (text.empty() || *end || v < least || v > 1000000000)
    throw std::runtime_error("argument " + flag + ": must be an integer of at least " + std::to_string(least) +
                             ", got '" + text + "'");
  return int(v);
}

BenchOptions parse(const Args& a) {
  BenchOptions o;
  Args rest;
  for (size_t i = 0; i < a.size(); ++i) {
    const std::string flag = a[i];
    const auto value = [&]() -> const std::string& {
      if (i + 1 >= a.size()) throw std::runtime_error("argument " + flag + ": expected one argument");
      return a[++i];
    };
    if (flag == "--runs") o.runs = parseInt(flag, value(), 1);
    else if (flag == "--views") o.views = parseInt(flag, value(), 16);
    else if (flag == "--truth_gaussians") o.gaussians = parseInt(flag, value(), 1000);
    else if (flag == "--check_only") o.check_only = true;
    else if (flag == "-o" || flag == "--output") o.output = value();
    else if (flag == "--size") {
      const std::string v = value();
      const size_t x = v.find('x');
      if (x == std::string::npos) throw std::runtime_error("argument --size: expected WxH, got '" + v + "'");
      o.width = parseInt(flag, v.substr(0, x), 16);
      o.height = parseInt(flag, v.substr(x + 1), 16);
    } else if (flag == "--precisions") {
      o.precisions.clear();
      std::string v = value() + ",";
      for (size_t at = 0, comma; (comma = v.find(',', at)) != std::string::npos; at = comma + 1) {
        const std::string p = v.substr(at, comma - at);
        if (p != "packed" && p != "full")
          throw std::runtime_error("argument --precisions: must be packed, full or packed,full, got '" + p + "'");
        o.precisions.push_back(p);
      }
    } else if (flag == "--precision") {
      throw std::runtime_error("argument --precision: use --precisions with bench");
    } else if (flag == "-m" || flag == "--model_path") {
      value();
      throw std::runtime_error("argument --model_path/-m: bench saves no model");
    } else {
      if (flag == "-s" || flag == "--source_path") o.synthetic = false;
      rest.push_back(flag);
    }
  }
  if (o.synthetic) rest.insert(rest.begin(), {"-s", "synthetic"});
  const auto jobs = parseTrainArgs(rest);
  if (jobs.size() != 1) throw std::runtime_error("bench takes one scene");
  o.train = jobs[0];
  o.train.eval = o.train.quiet = o.train.skip_lpips = true;
  for (size_t i = 0; i < rest.size(); ++i) {
    if (rest[i] == "-s" || rest[i] == "--source_path") ++i;
    else o.train_args.items.push_back(Json::of(std::filesystem::path(rest[i]).filename().string()));
  }
  return o;
}

#ifdef __EMSCRIPTEN__
Json describeDevice(const Context& ctx) {
  Json d = Json::object();
  d["name"] = Json::of(ctx.device_name);
  d["api"] = Json::of(std::string("WebGPU"));
  printf("GPU             %s (WebGPU)\n\n", ctx.device_name.c_str());
  return d;
}
#else
Json describeDevice(const Context& ctx) {
  VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
  vkGetPhysicalDeviceProperties2(ctx.physical, &p);
  VkDeviceSize local = 0;
  for (uint32_t i = 0; i < ctx.mem_props.memoryHeapCount; ++i)
    if (ctx.mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
      local = std::max(local, ctx.mem_props.memoryHeaps[i].size);
  const char* types[] = {"other", "integrated", "discrete", "virtual", "cpu"};
  const uint32_t v = ctx.props.apiVersion;
  Json d = Json::object();
  d["name"] = Json::of(std::string(ctx.props.deviceName));
  d["type"] = Json::of(std::string(types[std::min(4u, uint32_t(ctx.props.deviceType))]));
  d["vendor_id"] = integer(ctx.props.vendorID);
  d["driver"] = Json::of(std::string(driver.driverName) + " " + driver.driverInfo);
  d["driver_version_raw"] = integer(ctx.props.driverVersion);
  d["vulkan"] = Json::of(std::to_string(VK_API_VERSION_MAJOR(v)) + "." + std::to_string(VK_API_VERSION_MINOR(v)) + "." +
                         std::to_string(VK_API_VERSION_PATCH(v)));
  d["subgroup_size"] = integer(ctx.subgroup_size);
  d["float_atomics"] = Json::of(ctx.float_atomics);
  d["memory_bytes"] = integer(local);
  printf("GPU             %s (%s)\nDriver          %s\nVulkan          %s, subgroup size %u, float atomics %s\n"
         "Device memory   %.1f GiB\n\n", ctx.props.deviceName, d["type"].text.c_str(), d["driver"].text.c_str(),
         d["vulkan"].text.c_str(), ctx.subgroup_size, ctx.float_atomics ? "yes" : "no (slower fallback)",
         double(local) / (1u << 30));
  return d;
}
#endif

double fromHalf(uint32_t h) {
  const int e = h >> 10 & 31, m = h & 1023;
  const double v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(1024 + m, e - 25) : std::ldexp(m, -24);
  return h & 0x8000 ? -v : v;
}

// ---- self-check ----

struct Checks {
  Json list = Json::array();
  bool ok = true;
  void add(const std::string& name, bool pass, const std::string& detail) {
    printf("  %-4s  %-34s %s\n", pass ? "ok" : "FAIL", name.c_str(), detail.c_str());
    Json c = Json::object();
    c["name"] = Json::of(name); c["ok"] = Json::of(pass); c["detail"] = Json::of(detail);
    list.items.push_back(c);
    ok &= pass;
  }
};

std::string text(const char* format, double a, double b) {
  char s[200];
  snprintf(s, sizeof s, format, a, b);
  return s;
}

void checkRenderer(Context& ctx, Checks& checks) {
  const int w = 200, h = 120;
  const HostModel host = randomModel(600, 5);
  Model model;
  uploadModel(ctx, host, model);
  double sum = 0, worst = 0;
  bool finite = true, repeat = true;
  for (int v = 0; v < 2; ++v) {
    Rasterizer raster(ctx);
    RasterInput in;
    in.model = &model;
    in.cameras = {gpuCamera(orbitCamera(0.4 + 2.1 * v, 1.0, 4.0, w, h), w, h)};
    in.sh_degree = 3;
    in.background[0] = 0.3f; in.background[2] = 0.7f;
    in.extent = 3;
    const auto first = raster.renderRgb8(in);
    const auto half = ctx.read<uint32_t>(raster.frame().color, size_t(w) * h * 2);
    repeat &= first == raster.renderRgb8(in);
    const auto want = renderReference(host, in.cameras[0], in.background);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
      const uint32_t rg = half[i * 2], b = half[i * 2 + 1];
      const double got[3] = {fromHalf(rg & 0xffff), fromHalf(rg >> 16), fromHalf(b & 0xffff)};
      for (int c = 0; c < 3; ++c) {
        finite &= std::isfinite(got[c]);
        const double e = std::fabs(got[c] - want[i * 3 + c]);
        sum += e; worst = std::max(worst, e);
      }
    }
  }
  const double mean = sum / (2.0 * w * h * 3);
  checks.add("two renders are identical", repeat, "");
  checks.add("render is finite", finite, "");
  checks.add("render matches the CPU renderer", mean < 1e-3 && worst < 3e-2,
             text("mean error %.1e, largest %.1e", mean, worst));
}

double psnr(Context& ctx, const Model& model, const TrainOptions& opt, const SceneInfo& scene,
            const std::vector<Image>& test, double* ssim = nullptr) {
  const auto m = ViewScorer(ctx, model, opt, scene.radius, true, true).run(scene, scene.test, "", true, &test).means();
  if (ssim) *ssim = m.at("SSIM");
  return m.at("PSNR");
}

void checkTraining(Context& ctx, const std::string& precision, Checks& checks) {
  const SyntheticScene s = makeSyntheticScene(ctx, 6000, 24, 192, 108);
  // The default schedule compressed to 200 iterations, so every kind of density event runs.
  TrainOptions o = parseTrainArgs({"-s", "synthetic", "--iterations", "200", "--sh_degree_iterations", "30", "70",
      "110", "--res_downscale_until_iter", "60", "100", "--batch_size_until_iter", "160", "--densify_from_iter", "12",
      "--densify_until_iter", "140", "--densification_interval", "8", "--structure_densification_interval", "40",
      "--opacity_reset_after_structure_densify", "10", "--opacity_entropy_window", "20", "--freq_stats_interval", "4",
      "--prune_iterations", "100", "150", "--initial_capacity", "20000"})[0];
  o.quiet = o.skip_lpips = true;
  o.precision = precision;
  double result[2] = {};
  uint32_t count = 0;
  for (int pass = 0; pass < 2; ++pass) {
    TrainOptions t = o;
    if (!pass) {  // 2 iterations stand for the untrained model
      t = parseTrainArgs({"-s", "synthetic", "--iterations", "2", "--prune_iterations", "--res_downscales",
                          "--res_downscale_until_iter", "--initial_capacity", "20000"})[0];
      t.precision = precision;
    }
    Model model;
    PyRandom rng(0);
    trainModel(ctx, model, t, s.scene.points, s.scene.radius, s.train,
               [&](size_t row) { return s.train_images[row]; }, rng, {});
    count = model.count;
    result[pass] = psnr(ctx, model, t, s.scene, s.test);
  }
  checks.add("training works (" + precision + ")", result[1] > 22 && result[1] > result[0] + 4 && count > 0,
             text("held-out PSNR %.2f -> %.2f dB", result[0], result[1]));
}

// ---- benchmark ----

struct Run { double train = 0, structure = 0; uint64_t peak = 0; int replays = 0; uint32_t gaussians = 0; };

Run trainOnce(Context& ctx, Model& model, const TrainOptions& opt, const SceneInfo& scene,
              const std::vector<TrainView>& views, const std::vector<Image>& images, PyRandom rng) {
  model = Model{};
  ctx.waitIdle();
  ctx.peak_allocated = ctx.allocated;
  const TrainResult r = trainModel(ctx, model, opt, scene.points, scene.radius, views,
                                   [&](size_t row) { return images[row]; }, rng, {});
  return {r.train_seconds, r.structure_tensor_seconds, r.peak_bytes, r.replays, model.count};
}

Json toJson(const Run& r) {
  Json j = Json::object();
  j["train_time_sec"] = num(r.train);
  j["structure_tensor_time_sec"] = num(r.structure);
  j["gaussian_number"] = integer(r.gaussians);
  j["peak_memory_bytes"] = integer(r.peak);
  j["replays"] = integer(uint64_t(r.replays));
  return j;
}

// Renders each view to device memory, one at a time and synchronously, as upstream's render.py times it.
double renderFps(Context& ctx, const Model& model, const TrainOptions& opt, const SceneInfo& scene,
                 const std::vector<Image>& test) {
  Rasterizer raster(ctx);
  double seconds = 0;
  int frames = 0;
  for (int pass = 0; pass < 2; ++pass)  // the first pass compiles pipelines and sizes the buffers
    for (size_t i = 0; i < scene.test.size(); ++i) {
      RasterInput in;
      in.model = &model;
      in.cameras = {gpuCamera(scene.cameras[scene.test[i]], test[i].width, test[i].height)};
      in.sh_degree = 3;
      in.compact_box_mult = float(opt.compact_box_mult);
      in.extent = float(scene.radius);
      if (!pass) { raster.renderRgb8(in); continue; }
      const auto start = Clock::now();
      ctx.run([&](Cmd& c) { raster.forward(c, in); });
      seconds += since(start);
      ++frames;
    }
  return seconds > 0 ? frames / seconds : 0;
}

struct Summary {
  std::string precision, error;
  double best = 0, median = 0, warmup = 0, psnr = 0, ssim = 0, fps = 0;
  Run last;
  std::vector<std::pair<std::string, double>> stages;
};

// Fills j and calls save after every run, so that a lost device still leaves the runs before it.
void benchPrecision(const BenchOptions& o, const std::string& precision, const SceneInfo& scene,
                    const std::vector<TrainView>& views, const std::vector<Image>& images,
                    const std::vector<Image>& test, const PyRandom& rng, Summary& s, Json& j,
                    const std::function<void()>& save) {
  TrainOptions opt = o.train;
  opt.precision = precision;
  // Pipelines are created at first use and live as long as the Context, so one identical run in the same Context
  // leaves nothing to compile for the timed ones.
  Context ctx;
  ctx.profile = false;
  Model model;
  printf("[%s] warm-up", precision.c_str()); fflush(stdout);
  const Run warm = trainOnce(ctx, model, opt, scene, views, images, rng);
  s.warmup = warm.train;
  j["warmup"] = toJson(warm);
  save();
  std::vector<double> times;
  j["runs"] = Json::array();
  for (int r = 0; r < o.runs; ++r) {
    printf(", run %d", r + 1); fflush(stdout);
    s.last = trainOnce(ctx, model, opt, scene, views, images, rng);
    times.push_back(s.last.train);
    j["runs"].items.push_back(toJson(s.last));
    save();
  }
  std::sort(times.begin(), times.end());
  s.best = times.front();
  s.median = 0.5 * (times[(times.size() - 1) / 2] + times[times.size() / 2]);
  j["train_time_best_sec"] = num(s.best);
  j["train_time_median_sec"] = num(s.median);
  printf(", scoring"); fflush(stdout);
  if (!test.empty()) {
    s.psnr = psnr(ctx, model, opt, scene, test, &s.ssim);
    s.fps = renderFps(ctx, model, opt, scene, test);
    j["PSNR"] = num(s.psnr); j["SSIM"] = num(s.ssim); j["render_fps"] = num(s.fps);
    save();
  }
  printf(", profile"); fflush(stdout);
  ctx.zone_ms.clear();
  ctx.profile = true;
  const Run profiled = trainOnce(ctx, model, opt, scene, views, images, rng);
  // Timestamps are collected when a command buffer is reused.
  for (int i = 0; i < Context::kFramesInFlight; ++i) ctx.run([](Cmd&) {});
  ctx.profile = false;
  j["profiled_train_time_sec"] = num(profiled.train);
  j["stages_gpu_ms"] = Json::object();
  for (auto& [name, ms] : ctx.zone_ms) { s.stages.push_back({name, ms}); j["stages_gpu_ms"][name] = num(ms); }
  std::sort(s.stages.begin(), s.stages.end(), [](auto& a, auto& b) { return a.second > b.second; });
  puts("");
  save();
}

void printSummary(const std::vector<Summary>& all) {
  const auto row = [&](const char* name, auto cell) {
    printf("%-24s", name);
    for (auto& s : all) printf("%14s", s.error.empty() ? cell(s).c_str() : "failed");
    puts("");
  };
  const auto f = [](const char* format, double v) {
    char b[40];
    snprintf(b, sizeof b, format, v);
    return std::string(b);
  };
  printf("\n%-24s", "");
  for (auto& s : all) printf("%14s", s.precision.c_str());
  puts("");
  row("Training, best (s)", [&](auto& s) { return f("%.3f", s.best); });
  row("Training, median (s)", [&](auto& s) { return f("%.3f", s.median); });
  row("Training, warm-up (s)", [&](auto& s) { return f("%.3f", s.warmup); });
  row("Structure tensor (s)", [&](auto& s) { return f("%.4f", s.last.structure); });
  row("Gaussians", [&](auto& s) { return std::to_string(s.last.gaussians); });
  row("Peak memory (MiB)", [&](auto& s) { return f("%.0f", double(s.last.peak) / (1 << 20)); });
  row("Overflow replays", [&](auto& s) { return std::to_string(s.last.replays); });
  row("PSNR (dB)", [&](auto& s) { return f("%.2f", s.psnr); });
  row("SSIM", [&](auto& s) { return f("%.4f", s.ssim); });
  row("Render FPS", [&](auto& s) { return f("%.1f", s.fps); });
  for (auto& s : all) {
    if (!s.error.empty()) { printf("\n%s failed: %s\n", s.precision.c_str(), s.error.c_str()); continue; }
    double total = 0;
    for (auto& [name, ms] : s.stages) total += ms;
    printf("\nGPU time per stage, %s (profiled run, slower than the timed ones)\n", s.precision.c_str());
    for (auto& [name, ms] : s.stages)
      printf("  %-14s %10.1f ms %5.1f%%\n", name.c_str(), ms, 100 * ms / std::max(total, 1e-9));
  }
}
}  // namespace

int cmdBench(const Args& a) {
  if (std::any_of(a.begin(), a.end(), [](auto& s) { return s == "-h" || s == "--help"; })) {
    fputs(kHelp, stdout);
    return 0;
  }
  const BenchOptions o = parse(a);
  Json report = Json::object();
  report["format"] = Json::of(std::string("instantgs-bench-1"));
  report["version"] = Json::of(std::string(kVersion));

  report["complete"] = Json::of(false);
  const auto save = [&] { replaceTextFile(o.output, report.dump(1) + "\n"); };

  Checks checks;
  {
    Context ctx;
    report["device"] = describeDevice(ctx);
  }
  save();
  puts("Self-check");
  // A failed recording or a lost device leaves a Context unusable, so each check has its own.
  const auto check = [&](const std::string& name, const auto& run) {
    try {
      Context ctx;
      ctx.profile = false;
      run(ctx);
    } catch (const std::exception& e) {
      checks.add(name, false, e.what());
    }
    report["self_check_ok"] = Json::of(checks.ok);
    report["self_check"] = checks.list;
    save();
  };
  check("renderer", [&](Context& ctx) { checkRenderer(ctx, checks); });
  for (auto& p : o.precisions)
    check("training works (" + p + ")", [&](Context& ctx) { checkTraining(ctx, p, checks); });

  SceneInfo scene;
  std::vector<TrainView> views;
  std::vector<Image> images, test;  // in memory: every run reads them again
  PyRandom rng(o.train.seed);
  if (!o.check_only) {
    puts("");
    if (o.synthetic) {
      Context ctx;
      ctx.profile = false;
      SyntheticScene s = makeSyntheticScene(ctx, o.gaussians, o.views, o.width, o.height);
      scene = std::move(s.scene); views = std::move(s.train);
      images = std::move(s.train_images); test = std::move(s.test);
    } else {
      scene = readColmapScene(std::filesystem::absolute(o.train.source_path).lexically_normal().string(),
                              o.train.images, true, true);
      rng.shuffle(scene.train);  // the same order and random state as `instantgs train`
      rng.shuffle(scene.test);
      views = trainViews(scene, scene.train, readImageSizes(scene, scene.train), o.train.resolution);
      images = loadImages(scene, scene.train, o.train.resolution);
      test = loadImages(scene, scene.test, o.train.resolution);
    }
  }
  std::vector<Summary> all;
  if (!o.check_only) {
    if (views.empty()) throw std::runtime_error("the scene has no training views");
    std::string name = "synthetic";
    if (!o.synthetic) {
      auto p = std::filesystem::absolute(o.train.source_path).lexically_normal();
      if (!p.has_filename()) p = p.parent_path();
      name = p.filename().string();
    }
    Json s = Json::object();
    s["name"] = Json::of(name);
    s["train_views"] = integer(views.size()); s["test_views"] = integer(test.size());
    s["points"] = integer(scene.points.size());
    s["width"] = integer(uint64_t(views[0].width)); s["height"] = integer(uint64_t(views[0].height));
    report["scene"] = s;
    report["iterations"] = integer(uint64_t(o.train.iterations));
    report["train_args"] = o.train_args;
    printf("Scene %s: %zu training views, %zu held out, %dx%d, %zu points, %d iterations\n", name.c_str(), views.size(),
           test.size(), views[0].width, views[0].height, scene.points.size(), o.train.iterations);
    report["results"] = Json::array();
    for (auto& p : o.precisions) {
      Summary summary;
      summary.precision = p;
      Json entry = Json::object();
      entry["precision"] = Json::of(p);
      report["results"].items.push_back(entry);
      Json& j = report["results"].items.back();
      try {
        benchPrecision(o, p, scene, views, images, test, rng, summary, j, save);
      } catch (const std::exception& e) {  // out of memory or a lost device: the other precision may still run
        puts("");
        summary.error = e.what();
        j["error"] = Json::of(summary.error);
        save();
      }
      all.push_back(summary);
    }
    printSummary(all);
  }
  report["complete"] = Json::of(true);
  save();
  printf("\nSelf-check %s. Report written to %s\n", checks.ok ? "passed" : "FAILED", o.output.c_str());
  return checks.ok && std::all_of(all.begin(), all.end(), [](auto& s) { return s.error.empty(); }) ? 0 : 1;
}
}  // namespace igs
