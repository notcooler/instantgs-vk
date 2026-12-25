#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "cli/commands.h"
#include "viewer/camera.h"
#include "viewer/window.h"

namespace igs {
namespace {
constexpr auto kUsage = "instantgs view -m MODEL [--iteration N] [--device N]";

struct OptionError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

int number(const std::string& option, const std::string& text) {
  int value = 0;
  const char* end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end || value < 0)
    throw OptionError("argument " + option + ": must be a nonnegative integer, got " + text);
  return value;
}
}  // namespace

int cmdView(const Args& args) {
  try {
    std::string path, size;
    int iteration = -1;
    viewer::WindowSpec window;
    for (size_t i = 0; i < args.size(); ++i) {
      const std::string& key = args[i];
      if (key == "--help" || key == "-h") {
        std::cout << kUsage << "\nOpen an InstantGS model. Defaults to the latest saved iteration on the best GPU.\n";
        return 0;
      }
      // Undocumented, for automated checks.
      if (key == "--cameras") { window.panel.cameras = true; continue; }
      if (key == "--no_ui") { window.panel.hidden = true; continue; }
      const auto known = {"-m", "--model_path", "--iteration", "--device", "--screenshot", "--frames", "--size",
                          "--mode", "--camera", "--scale"};
      if (std::find(known.begin(), known.end(), key) == known.end())
        throw OptionError("unrecognized arguments: " + key);
      if (++i >= args.size()) throw OptionError("argument " + key + ": expected one argument");
      const std::string& value = args[i];
      if (key == "-m" || key == "--model_path") path = value;
      else if (key == "--iteration") iteration = number(key, value);
      else if (key == "--device") window.device = number(key, value);
      else if (key == "--screenshot") window.screenshot = value;
      else if (key == "--frames") window.frames = std::max(1, number(key, value));
      else if (key == "--camera") window.camera = number(key, value);
      else if (key == "--scale") window.panel.scale = std::strtof(value.c_str(), nullptr);
      else if (key == "--size") size = value;
      else if (value == "splats") window.panel.mode = viewer::GraphicsMode::Splats;
      else if (value == "points") window.panel.mode = viewer::GraphicsMode::Points;
      else if (value == "ellipsoids") window.panel.mode = viewer::GraphicsMode::Ellipsoids;
      else throw OptionError("argument --mode: must be splats, points or ellipsoids, got " + value);
    }
    if (path.empty()) throw OptionError("the following arguments are required: -m/--model_path");
    if (!(window.panel.scale > 0)) throw OptionError("argument --scale: must be above 0");
    const auto model = viewer::load_model_folder(path, iteration);
    const auto host = loadPly(model.ply_path);
    viewer::camera_from_entry(model.train_cameras.front(), window.width, window.height);
    if (!size.empty() && (std::sscanf(size.c_str(), "%dx%d", &window.width, &window.height) != 2 ||
                          window.width < 1 || window.height < 1))
      throw OptionError("argument --size: must be WIDTHxHEIGHT, got " + size);
    viewer::run_window(model, host, window);
    return 0;
  } catch (const OptionError& e) {
    std::cerr << "instantgs view: error: " << e.what() << "\nusage: " << kUsage << '\n';
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "instantgs view: " << e.what() << '\n';
    return 1;
  }
}

}  // namespace igs
