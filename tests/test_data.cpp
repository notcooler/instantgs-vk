// Without arguments: self-contained checks. With a mode: prints or writes values for tests/data_vs_reference.py.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include "data/dataset.h"
#include "data/json.h"
#include "data/schedule.h"
using namespace igs;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { printf("FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

static std::string refusal(const std::vector<std::string>& args) {
  try { parseTrainArgs(args); } catch (const std::exception& e) { return e.what(); }
  return "";
}

static int selfTest() {
  const auto jobs = parseTrainArgs({"--scene", "-s", "a", "--batch_sizes", "8", "2", "--batch_size_until_iter=900",
      "--eval", "--scene", "-sb", "-r", "-1", "--prune_iterations"});
  CHECK(jobs.size() == 2 && jobs[0].eval && jobs[0].batch_sizes == (std::vector<int>{8, 2}));
  CHECK(jobs[1].source_path == "b" && jobs[1].prune_iterations.empty() && !jobs[1].eval);
  CHECK(refusal({"-s", "a", "--iterations", "x"}) == "argument --iterations: invalid int value: 'x'");
  CHECK(refusal({"-s", "a", "--batch_sizes", "9"}).starts_with("argument --batch_size_until_iter: must be one"));
  CHECK(refusal({"-s", "a", "--lambda_dssim", "2"}) == "argument --lambda_dssim: must be in [0, 1], got 2.0");
  CHECK(refusal({"-s", "a", "--what", "1"}) == "unrecognized arguments: --what 1");
  CHECK(refusal({"-s"}) == "argument --source_path/-s: expected one argument");
  CHECK(refusal({}) == "the following arguments are required: --source_path/-s, --images/-i");

  const std::string dir = (std::filesystem::temp_directory_path() / "igs_test_data").string();
  std::filesystem::remove_all(dir);
  TrainOptions o = jobs[0];
  o.model_path = dir;
  o.position_lr_final = 1e-6;
  writeConfig(o);
  const TrainOptions back = readConfig(dir);
  CHECK(back.batch_sizes == o.batch_sizes && back.position_lr_final == 1e-6 && back.eval && back.source_path == "a");
  const auto render = parseRenderArgs({"-m", dir, "--iteration", "7", "-i", "images_4", "--render_train",
                                      "--skip_test"});
  CHECK(render[0].iteration == 7 && render[0].model.images == "images_4" && render[0].model.eval);
  CHECK(render[0].skip_test && render[0].render_train && !render[0].fp16_image);

  updateResults(dir, "ours_7", {{"PSNR", INFINITY}, {"SSIM", 0.5}, {"gaussian_number", 12}}, true);
  updateResults(dir, "ours_7", {{"LPIPS", 0.25}}, false, {"SSIM"});
  const auto r = readResults(dir, "ours_7");
  CHECK(r.size() == 3 && std::isinf(r.at("PSNR")) && r.at("LPIPS") == 0.25);
  updatePerView(dir, "ours_7", {"00000.png"}, {{"PSNR", {30.5}}});
  CHECK(Json::parse(readTextFile(dir + "/per_view.json")).find("ours_7"));
  updatePerView(dir, "ours_7", {}, {});
  CHECK(readTextFile(dir + "/per_view.json") == "{}");

  HostModel m;
  m.count = 70;
  const auto fill = [&](std::vector<float>& v, int w) {
    for (size_t i = 0; i < m.count * w; ++i) v.push_back(std::sin(float(i) * 1.7f + w) * std::exp(-float(i % 13)));
  };
  fill(m.xyz, 3); fill(m.opacity, 1); fill(m.scaling, 3); fill(m.rotation, 4); fill(m.dc, 3); fill(m.sh_rest, 45);
  savePly(pointCloudPath(dir, 7), m);
  CHECK(findMaxIteration(dir) == 7);
  const HostModel l = loadPly(pointCloudPath(dir, 7));
  CHECK(l.xyz == m.xyz && l.opacity == m.opacity && l.scaling == m.scaling && l.rotation == m.rotation && l.dc == m.dc);
  float worst = 0;
  for (size_t i = 0; i < l.sh_rest.size(); ++i) worst = std::max(worst, std::abs(l.sh_rest[i] - m.sh_rest[i]));
  CHECK(worst < 1.0f / 64);
  savePly(dir + "/again.ply", l);
  CHECK(readTextFile(dir + "/again.ply") == readTextFile(pointCloudPath(dir, 7)));

  saveStandardPly(dir + "/standard.ply", m);
  const HostModel s = loadPly(dir + "/standard.ply");
  CHECK(s.xyz == m.xyz && s.opacity == m.opacity && s.scaling == m.scaling && s.dc == m.dc && s.sh_rest == m.sh_rest);
  for (size_t i = 0; i < m.count; ++i) {
    double dot = 0, mm = 0, ss = 0;
    for (size_t k = i * 4; k < i * 4 + 4; ++k) {
      dot += double(s.rotation[k]) * m.rotation[k]; mm += double(m.rotation[k]) * m.rotation[k];
      ss += double(s.rotation[k]) * s.rotation[k];
    }
    CHECK(std::abs(ss - 1) < 1e-6 && std::abs(dot - std::sqrt(mm)) < 1e-6 * std::sqrt(mm));
  }

  std::vector<uint8_t> rgb(7 * 5 * 3);
  std::iota(rgb.begin(), rgb.end(), uint8_t(3));
  writePng(dir + "/a.png", 7, 5, rgb.data());
  const auto images = loadImages({dir + "/a.png", dir + "/a.png"}, 1);
  CHECK(images[1].width == 7 && images[1].height == 5 && images[1].rgb == rgb);

  if (!getenv("INSTANTGS_TEST_NO_GPU")) {  // set on build machines without a Vulkan driver
    Context ctx;
    Model model;
    uploadModel(ctx, m, model);
    const HostModel d = downloadModel(ctx, model);
    CHECK(d.count == m.count && d.sh_rest == m.sh_rest && d.rotation == m.rotation && d.opacity == m.opacity);
  }
  std::filesystem::remove_all(dir);
  printf("data: %s\n", failures ? "FAIL" : "ok");
  return failures != 0;
}

int main(int argc, char** argv) {
  const std::vector<std::string> a(argv + 1, argv + argc);
  if (a.empty()) return selfTest();
  if (a[0] == "schedule") {  // schedule <extent> <options...>
    const auto o = parseTrainArgs({a.begin() + 2, a.end()})[0];
    const auto s = compileSchedule(o, atof(a[1].c_str()));
    printf("%d %d %d %d %d\n", s.last_optimizer_prune, s.downscaled_release_iteration, s.window_steps,
           s.structure_stats_until, s.densification_stats_until);
    for (auto& [scale, end] : s.resolution_schedule) printf("r %s %d\n", pyFloat(scale).c_str(), end);
    for (size_t i = 0; i < s.steps.size(); ++i) {
      const auto& d = s.steps[i];
      const auto& t = s.settings[i];
      printf("%d %d %d %d %d %d %d %d %d %s %d %d %d %d %s %d %d %.9g\n", int(d.kind), int(d.decay), d.opacity_prune,
             d.scheduled, d.moves_gaussians, d.invalidates_tile_order, d.downscaled_target,
             d.reuse_morton_order_if_unchanged, int(d.ema_order), pyFloat(d.optimizer_prune_fraction).c_str(),
             t.batch_size, t.resolution_index, t.collect_frequency_stats, t.collect_densification_stats,
             pyFloat(t.entropy_weight).c_str(), t.use_sparse_adam, t.sh_degree, double(t.scale_reg));
    }
  } else if (a[0] == "scene") {  // scene <path> <images> <eval> <out folder>
    const auto s = readColmapScene(a[1], a[2], a[3] == "1", true);
    writeCamerasJson(a[4], s);
    writeInputPly(a[4], s);
    printf("%s %zu\n", pyFloat(s.radius).c_str(), s.points.size());
    for (int i : s.train) {
      const auto g = gpuCamera(s.cameras[i], 0, 0);
      printf("%s", s.cameras[i].name.c_str());
      for (float v : g.view) printf(" %.9g", v);
      for (float v : g.campos) printf(" %.9g", v);
      printf(" %.9g %.9g\n", g.tan_fovx, g.tan_fovy);
    }
  } else if (a[0] == "image") {  // image <path> <resolution> <raw out>
    const Image m = loadImage(a[1], atoi(a[2].c_str()));
    printf("%d %d\n", m.width, m.height);
    std::ofstream(a[3], std::ios::binary)
        .write(reinterpret_cast<const char*>(m.rgb.data()), std::streamsize(m.rgb.size()));
  } else if (a[0] == "ply") {  // ply <raw floats, 59 per Gaussian> <out.ply>
    const std::string raw = readTextFile(a[1]);
    const float* f = reinterpret_cast<const float*>(raw.data());
    HostModel m;
    m.count = raw.size() / (59 * 4);
    for (size_t i = 0; i < m.count; ++i) {
      const auto take = [&](std::vector<float>& v, int n) { v.insert(v.end(), f, f + n); f += n; };
      take(m.xyz, 3); take(m.dc, 3); take(m.sh_rest, 45); take(m.opacity, 1); take(m.scaling, 3); take(m.rotation, 4);
    }
    savePly(a[2], m);
  } else if (a[0] == "sample") {  // sample <train> <test> <shape period> <seed> <options...>
    PyRandom rng(strtoull(a[4].c_str(), nullptr, 10));
    std::vector<int> train(atoi(a[1].c_str())), test(atoi(a[2].c_str())), shapes;
    std::iota(train.begin(), train.end(), 0);
    std::iota(test.begin(), test.end(), 0);
    rng.shuffle(train);
    rng.shuffle(test);
    for (int row : train) shapes.push_back(row % atoi(a[3].c_str()) == 0);
    const auto o = parseTrainArgs({a.begin() + 5, a.end()})[0];
    for (int row : train) printf("%d ", row);
    for (auto& batch : sampleCameraBatches(shapes, compileSchedule(o, 1), o.iterations, rng)) {
      printf("\n");
      for (int row : batch) printf("%d ", row);
    }
    printf("\n");
  } else return 2;
  return 0;
}
