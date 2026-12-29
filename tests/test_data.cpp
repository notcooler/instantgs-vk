// Without arguments: self-contained checks. With a mode: prints or writes values for tests/data_vs_reference.py.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include "data/dataset.h"
#include "data/json.h"
#include "data/schedule.h"
#include "train/trainer.h"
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

  // In pieces: the same bytes, for models smaller than a piece, of several pieces and empty.
  const auto part = [](const HostModel& of, size_t begin, size_t n) {
    HostModel p;
    p.count = n;
    const auto take = [&](const std::vector<float>& from, std::vector<float>& to, size_t w) {
      to.assign(from.begin() + begin * w, from.begin() + (begin + n) * w);
    };
    take(of.xyz, p.xyz, 3); take(of.opacity, p.opacity, 1); take(of.scaling, p.scaling, 3);
    take(of.rotation, p.rotation, 4); take(of.dc, p.dc, 3); take(of.sh_rest, p.sh_rest, 45);
    return p;
  };
  HostModel large;
  large.count = 140001;
  const auto grow = [&](std::vector<float>& v, size_t w) {
    v.resize(large.count * w);
    for (size_t i = 0; i < v.size(); ++i) v[i] = float(int(i * 7919 % 20011) - 10000) * 1e-4f;
  };
  grow(large.xyz, 3); grow(large.opacity, 1); grow(large.scaling, 3); grow(large.rotation, 4); grow(large.dc, 3);
  grow(large.sh_rest, 45);
  const HostModel nothing;
  for (const HostModel* whole : {&std::as_const(m), &std::as_const(large), &nothing})
    for (bool standard : {false, true}) {
      std::string bytes;
      size_t longest = 0;
      streamPly(whole->count, standard, [&](size_t begin, size_t n) { return part(*whole, begin, n); },
                [&](const void* data, size_t n) {
        bytes.append(static_cast<const char*>(data), n);
        longest = std::max(longest, n);
      });
      if (standard) saveStandardPly(dir + "/whole.ply", *whole); else savePly(dir + "/whole.ply", *whole);
      CHECK(bytes == readTextFile(dir + "/whole.ply") && longest <= 17 << 20);
    }

  const auto scene = [&](const std::vector<std::string>& names) {  // cameras in a row, looking the same way
    std::filesystem::create_directories(dir + "/scene/sparse/0");
    std::string cameras, images;
    const auto put = [](std::string& s, auto v) { s.append(reinterpret_cast<const char*>(&v), sizeof v); };
    put(cameras, uint64_t(1)); put(cameras, 1); put(cameras, 1); put(cameras, uint64_t(8)); put(cameras, uint64_t(6));
    for (double v : {5.0, 5.0, 4.0, 3.0}) put(cameras, v);
    put(images, uint64_t(names.size()));
    for (size_t i = 0; i < names.size(); ++i) {
      put(images, int(i + 1));
      for (double v : {1.0, 0.0, 0.0, 0.0, double(i), 0.0, 0.0}) put(images, v);
      put(images, 1);
      images += names[i];
      images += '\0';
      put(images, uint64_t(0));
    }
    std::ofstream(dir + "/scene/sparse/0/cameras.bin", std::ios::binary) << cameras;
    std::ofstream(dir + "/scene/sparse/0/images.bin", std::ios::binary) << images;
    return readColmapScene(dir + "/scene", "images", false, false);
  };
  const SceneInfo nested = scene({"b/x.1/f.jpg", "a.b/f", "a/f.png"});
  CHECK(nested.cameras[0].name == "b/x.1/f" && nested.cameras[1].name == "a.b/f" && nested.cameras[2].name == "a/f");
  CHECK(nested.cameras[0].image_path.ends_with("/b/x.1/f.jpg"));
  for (const char* bad : {"../f.jpg", "a/../../f.jpg", "/f.jpg", "C:/f.jpg", "a//f.jpg", "a\\f.jpg", ""}) {
    bool refused = false;
    try { scene({bad, "g.jpg"}); } catch (const std::exception&) { refused = true; }
    CHECK(refused);
  }

  std::vector<uint8_t> rgb(7 * 5 * 3);
  std::iota(rgb.begin(), rgb.end(), uint8_t(3));
  writePng(dir + "/a.png", 7, 5, rgb.data());
  const auto images = loadImages({dir + "/a.png", dir + "/a.png"}, 1);
  CHECK(images[1].width == 7 && images[1].height == 5 && images[1].rgb == rgb);

  // Undistortion, against COLMAP's OPENCV formula, on an image that is linear in x and y.
  Lens lens;
  lens.active = true; lens.width = 200; lens.height = 120; lens.fx = 150; lens.fy = 140; lens.cx = 103; lens.cy = 58;
  lens.k1 = -0.1; lens.k2 = 0.02; lens.p1 = 0.002; lens.p2 = -0.001;
  std::vector<uint8_t> ramp;
  for (int y = 0; y < 120; ++y) for (int x = 0; x < 200; ++x) for (int v : {x, y * 2, 7}) ramp.push_back(uint8_t(v));
  writePng(dir + "/ramp.png", 200, 120, ramp.data());
  const Image flat = loadImage(dir + "/ramp.png", 1, lens);
  double lens_error = 0;
  for (int y = 0; y < 120; ++y) for (int x = 0; x < 200; ++x) {
    const double a = (x + 0.5 - 100) / 150, b = (y + 0.5 - 60) / 140, r = a * a + b * b, k = -0.1 * r + 0.02 * r * r;
    const double u = 150 * (a + a * k + 2 * 0.002 * a * b - 0.001 * (r + 2 * a * a)) + 103 - 0.5;
    const double v = 140 * (b + b * k - 2 * 0.001 * a * b + 0.002 * (r + 2 * b * b)) + 58 - 0.5;
    const uint8_t* c = &flat.rgb[(y * 200 + x) * 3];
    lens_error = std::max({lens_error, std::abs(c[0] - std::clamp(u, 0.0, 199.0)),
                           std::abs(c[1] - 2 * std::clamp(v, 0.0, 119.0)), std::abs(c[2] - 7.0)});
  }
  CHECK(lens_error < 0.51);

  // The sizes that training relies on before it has decoded anything, and images one at a time.
  CHECK(readImageSize(dir + "/ramp.png").width == 200 && readImageSize(dir + "/ramp.png").height == 120);
  for (int r : {1, 2, 4, 8, -1, 50}) {
    const ImageSize size = targetSize({200, 120}, r);
    const Image m = loadImage(dir + "/ramp.png", r);
    CHECK(m.width == size.width && m.height == size.height && m.rgb.size() == size_t(size.width) * size.height * 3);
  }
  CHECK(targetSize({3200, 1001}, -1).width == 1600 && targetSize({3200, 1001}, -1).height == 500);
  SceneInfo files;
  std::vector<int> order;
  for (int i = 0; i < 100; ++i) {
    CameraInfo c;
    c.image_path = dir + (i % 3 ? "/ramp.png" : "/a.png");
    if (i % 3 == 1) c.lens = lens;
    files.cameras.push_back(c);
    order.insert(order.begin(), i);
  }
  const auto expected = loadImages(files, order, 2);
  ImageStream stream(files, order, 2);
  for (auto& image : expected) CHECK(stream.next().rgb == image.rgb);
  uint32_t hash = 2166136261u;  // the browser must decode, undistort and resize to the same bytes
  for (uint8_t c : expected[2].rgb) hash = (hash ^ c) * 16777619u;
  CHECK(expected[2].width == 100 && hash == 3835015076u);
  std::ofstream(dir + "/broken.png", std::ios::binary) << readTextFile(dir + "/ramp.png").substr(0, 300);
  files.cameras[order[5]].image_path = dir + "/broken.png";
  ImageStream broken(files, order, 2);  // and dropped half-way
  std::string reason;
  for (int i = 0; i < 6; ++i)
    try { broken.next(); } catch (const std::exception& e) { reason = i == 5 ? e.what() : ""; }
  CHECK(reason.starts_with(dir + "/broken.png: cannot decode image"));

  if (!getenv("INSTANTGS_TEST_NO_GPU")) {  // set on build machines without a Vulkan driver
    Context ctx;
    Model model;
    uploadModel(ctx, m, model);
    const HostModel d = downloadModel(ctx, model);
    CHECK(d.count == m.count && d.sh_rest == m.sh_rest && d.rotation == m.rotation && d.opacity == m.opacity);
    const HostModel some = downloadModel(ctx, model, 32, 38), same = part(m, 32, 38);
    CHECK(some.xyz == same.xyz && some.dc == same.dc && some.scaling == same.scaling && some.opacity == same.opacity);
    CHECK(some.rotation == same.rotation && some.sh_rest == same.sh_rest);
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
  } else if (a[0] == "estimate") {  // estimate <points> <views> <width> <height> <options...>
    const auto n = [&](int i) { return atoi(a[i].c_str()); };
    const auto o = parseTrainArgs({a.begin() + 5, a.end()})[0];
    const std::vector<ImageSize> sizes(n(2), targetSize({n(3), n(4)}, o.resolution));
    printf("%llu\n", (unsigned long long)estimatePeakBytes(o, n(1), sizes));
  } else if (a[0] == "image") {  // image <path> <resolution> <raw out> [fx fy cx cy k1 k2 p1 p2 width height zoom]
    Lens l;
    l.active = a.size() > 4;
    double* fields[] = {&l.fx, &l.fy, &l.cx, &l.cy, &l.k1, &l.k2, &l.p1, &l.p2};
    if (l.active) {
      for (int i = 0; i < 8; ++i) *fields[i] = atof(a[4 + i].c_str());
      l.width = atoi(a[12].c_str()); l.height = atoi(a[13].c_str()); l.zoom = atof(a[14].c_str());
    }
    const Image m = loadImage(a[1], atoi(a[2].c_str()), l);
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
