#include <emscripten.h>
#include "app.h"

// The page's camera as 21 floats: view[16] (column-major world to camera, +z forward, y down), centre[3], tan_x, tan_y,
// and two ints: width, height. 0: no picture wanted now.
EM_JS(int, hostView, (float* view), { return Module.app.view(view) ? 1 : 0; });
EM_JS(void, hostPresent, (uint32_t color, int width, int height), { Module.app.present(color, width, height); });

namespace igs {

bool LiveView::draw(const Model& model, int sh_degree, const TrainOptions& opt, double extent) {
  if (!model.count) return false;
  bool clear = false;
  if (frame) {
    if (!ctx.done(frame)) return false;
    frame = 0;
    const Gate& g = *gate.as<Gate>();
    if (g.overflow) { raster.growPairs(g.pairs); clear = true; }
  }
  struct { float view[16], centre[3], tan_x, tan_y; int width, height; } v;
  if (!hostView(v.view)) return false;

  RasterInput in;
  in.model = &model;
  GpuCamera c{};
  std::copy_n(v.view, 16, c.view);
  std::copy_n(v.centre, 3, c.campos);
  c.tan_fovx = v.tan_x; c.tan_fovy = v.tan_y; c.width = v.width; c.height = v.height;
  in.cameras = {c};
  in.sh_degree = sh_degree;
  in.compact_box_mult = float(opt.compact_box_mult);
  in.extent = float(extent);
  if (opt.white_background) in.background[0] = in.background[1] = in.background[2] = 1;
  raster.reserve(model.count, 1, v.width, v.height, false);
  Cmd& cmd = ctx.begin();
  if (clear) raster.clearGate(cmd);
  raster.forward(cmd, in);
  cmd.copy(raster.gate(), gate, sizeof(Gate));
  frame = ctx.submit(cmd);
  hostPresent(raster.frame().color.handle, v.width, v.height);
  return true;
}

}  // namespace igs
