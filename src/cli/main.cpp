#include <cstdio>
#include <exception>
#include <functional>
#include <map>
#include <stdexcept>
#include "cli/commands.h"
#include "core/platform.h"
#include "core/version.h"
#include "core/gpu.h"

namespace {
#ifndef __EMSCRIPTEN__
int devices(const igs::Args&) {
  igs::vkCheck(volkInitialize(), "Vulkan loader");
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  ici.pApplicationInfo = &app;
  VkInstance instance;
  igs::vkCheck(vkCreateInstance(&ici, nullptr, &instance), "vkCreateInstance");
  volkLoadInstance(instance);
  uint32_t n = 0;
  vkEnumeratePhysicalDevices(instance, &n, nullptr);
  std::vector<VkPhysicalDevice> d(n);
  vkEnumeratePhysicalDevices(instance, &n, d.data());
  for (uint32_t i = 0; i < n; ++i) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(d[i], &p);
    printf("%u: %s (Vulkan %u.%u)\n", i, p.deviceName, VK_API_VERSION_MAJOR(p.apiVersion), VK_API_VERSION_MINOR(p.apiVersion));
  }
  vkDestroyInstance(instance, nullptr);
  return 0;
}
#endif

const char* kUsage =
    "InstantGS: 3D Gaussian Splatting training, evaluation and viewing on Vulkan\n\n"
    "usage: instantgs <command> [options]\n\n"
    "  train    optimize a COLMAP scene            instantgs train -s data/tandt/truck -m output/truck --eval\n"
    "  render   render and score a trained model   instantgs render -m output/truck\n"
    "  eval     train and score the 13 benchmark scenes (--preset quality for InstantGS Quality)\n"
    "  view     interactive viewer                 instantgs view -m output/truck\n"
    "  export   write a standard 3DGS PLY          instantgs export -m output/truck -o truck.ply\n"
    "  lpips    convert the VGG and LPIPS weights that the LPIPS metric needs\n"
    "  bench    check this GPU and measure training speed (no data needed)\n"
    "  devices  list Vulkan devices\n"
    "  version  print the version (also --version)\n\n"
    "Every command accepts --help. Environment: INSTANTGS_DEVICE=<index>, INSTANTGS_VALIDATION=1, INSTANTGS_PROFILE=1,\n"
    "INSTANTGS_LPIPS=<weights file>.\n";
}

int main(int argc, char** argv) {
  const std::map<std::string, std::function<int(const igs::Args&)>> commands{
      {"train", igs::cmdTrain}, {"render", igs::cmdRender}, {"eval", igs::cmdEval},
      {"view", igs::cmdView},   {"lpips", igs::cmdLpips},   {"bench", igs::cmdBench},
#ifndef __EMSCRIPTEN__
      {"devices", devices},
#endif
      {"export", igs::cmdExport}};
  igs::initConsole();
  const std::string name = argc > 1 ? argv[1] : "";
  if (name == "version" || name == "--version" || name == "-V") { printf("instantgs %s\n", igs::kVersion); return 0; }
  if (name.empty() || name == "-h" || name == "--help" || name == "help") {
    printf("instantgs %s\n\n%s", igs::kVersion, kUsage);
    return name.empty() ? 2 : 0;
  }
  const auto it = commands.find(name);
  if (it == commands.end()) { fprintf(stderr, "instantgs: unknown command '%s'\n\n%s", name.c_str(), kUsage); return 2; }
  try {
    return it->second(igs::Args(argv + 2, argv + argc));
  } catch (const std::exception& e) {
    fflush(stdout);
    fprintf(stderr, "instantgs %s: error: %s\n", name.c_str(), e.what());
    return 1;
  }
}
