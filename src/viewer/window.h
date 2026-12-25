#pragma once
#include <string>

#include "data/dataset.h"
#include "viewer/model.h"
#include "viewer/ui.h"

namespace igs::viewer {

struct WindowSpec {
  int device = -1, width = 1280, height = 720;
  Panel panel;                     // initial state
  // Automated checks: save the last of `frames` presented frames, starting at training camera `camera`, then exit.
  std::string screenshot;
  int frames = 3, camera = -1;
};

void run_window(const ModelFolder& model, const HostModel& host, const WindowSpec& spec);

}  // namespace igs::viewer
