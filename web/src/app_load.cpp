// Reading the scene and its photos. The files are those that the page has mounted under /scene.
#include <emscripten.h>
#include <algorithm>
#include <filesystem>
#include <numeric>
#include "app.h"
#include "data/json.h"

EM_JS_DEPS(igs_app_load, "$stringToUTF8,$UTF8ToString");
// Module.app.photos is the PhotoLoader of web/app/decode.ts.
EM_JS(void, photosStart, (const char* job), { Module.app.photos.start(UTF8ToString(job)); });
EM_ASYNC_JS(int, photosTake, (int* size), { return await Module.app.photos.take(size); });
EM_JS(void, photosCopy, (uint8_t* to), { Module.app.photos.copy(to); });
EM_JS(void, photosError, (char* to, int size), { stringToUTF8(Module.app.photos.error, to, size); });
EM_JS(void, photosClose, (), { Module.app.photos.close(); });

namespace igs {

void LoadedScene::read(const TrainOptions& opt, bool again) {
  if (!again && !info.cameras.empty() && images == opt.images && eval == opt.eval) return;
  *this = {};
  SceneInfo s = readColmapScene("/scene", opt.images, opt.eval, true);
  size_t missing = 0;
  std::string first;
  for (const CameraInfo& c : s.cameras)
    if (!std::filesystem::exists(c.image_path) && !missing++) first = c.image_path;
  if (missing)
    throw std::runtime_error(std::to_string(missing) + " of the " + std::to_string(s.cameras.size()) +
                             " photos of this scene are not in the chosen folder, for example " + first);
  std::vector<int> all(s.cameras.size());
  std::iota(all.begin(), all.end(), 0);
  files = readImageSizes(s, all);
  info = std::move(s);
  images = opt.images;
  eval = opt.eval;
}

std::vector<ImageSize> LoadedScene::filesOf(const std::vector<int>& cameras) const {
  std::vector<ImageSize> out;
  for (int c : cameras) out.push_back(files[c]);
  return out;
}

void LoadedScene::describeMemory(const TrainOptions& opt, Json& event) const {
  const std::vector<ImageSize> sizes = filesOf(info.train);
  const auto estimate = [&](int resolution, ImageSize& largest) {
    std::vector<ImageSize> targets;
    for (ImageSize s : sizes) {
      targets.push_back(targetSize(s, resolution));
      if (targets.back().width > largest.width) largest = targets.back();
    }
    return double(estimatePeakBytes(opt, info.points.size(), targets));
  };
  ImageSize size;
  event["estimateBytes"] = Json::of(estimate(opt.resolution, size));
  Json list = Json::array();
  for (int resolution : {1, 2, 4, 8}) {
    Json j = Json::object();
    size = {};
    const double bytes = estimate(resolution, size);
    j["resolution"] = Json::of(double(resolution));
    j["width"] = Json::of(double(size.width));
    j["height"] = Json::of(double(size.height));
    j["bytes"] = Json::of(bytes);
    list.items.push_back(j);
  }
  event["estimates"] = list;
}

PhotoReader::PhotoReader(const LoadedScene& scene, const std::vector<int>& cameras, int resolution)
    : left(cameras.size()) {
  Json job = Json::object(), photos = Json::array();
  double pixels = 0;
  for (int i : cameras) {
    const CameraInfo& c = scene.info.cameras[i];
    Json p = Json::object();
    p["path"] = Json::of(c.image_path);
    p["lens"] = Json{};
    if (const Lens& l = c.lens; l.active) {
      Json values = Json::array();
      for (double v : {l.fx, l.fy, l.cx, l.cy, l.k1, l.k2, l.p1, l.p2, double(l.width), double(l.height), l.zoom})
        values.items.push_back(Json::of(v));
      p["lens"] = values;
    }
    photos.items.push_back(p);
    pixels = std::max(pixels, double(scene.files[i].width) * scene.files[i].height);
  }
  job["resolution"] = Json::of(double(resolution));
  job["pixels"] = Json::of(pixels);
  job["photos"] = photos;
  photosStart(job.dump(0).c_str());
}

PhotoReader::~PhotoReader() { photosClose(); }

Image PhotoReader::next() {
  int size[2] = {};
  const int result = EM_ASM_INT({ return Module.app.stopping() ? 1 : 0; }) ? 1 : photosTake(size);
  if (result == 1) throw LoadingStopped();
  if (result) {
    char text[1024];
    photosError(text, sizeof text);
    throw std::runtime_error(text);
  }
  Image image{size[0], size[1], std::vector<uint8_t>(size_t(size[0]) * size[1] * 3)};
  photosCopy(image.rgb.data());
  if (--left == 0) photosClose();  // the workers' memory is not needed any more
  return image;
}

}  // namespace igs
