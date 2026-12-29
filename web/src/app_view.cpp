#include <emscripten.h>
#include "app.h"
#include "data/json.h"

// The page's camera as 21 floats: view[16] (column-major world to camera, +z forward, y down), centre[3], tan_x, tan_y,
// and two ints: width, height. 0: no picture wanted now.
EM_JS(int, hostView, (float* view), { return Module.app.view(view) ? 1 : 0; });
EM_JS(void, hostPresent, (uint32_t color, int width, int height), { Module.app.present(color, width, height); });

// Every stride-th of count points, three floats each.
EM_JS(void, hostPoints, (const float* xyz, int count, int stride), { Module.app.points(xyz, count, stride); });

namespace igs {

int LiveView::draw(const Model& model, int sh_degree, const TrainOptions& opt, double extent) {
  if (!model.count) return kNothing;
  if (frame) {
    if (!ctx.done(frame)) return kBusy;
    frame = 0;
    const Gate& g = *gate.as<Gate>();
    if (g.overflow) { raster.growPairs(g.pairs); repeat = true; }
  }
  if (!hostView(last.view) && !repeat) return kNothing;
  const PageView& v = last;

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
  if (repeat) raster.clearGate(cmd);
  repeat = false;
  raster.forward(cmd, in);
  cmd.copy(raster.gate(), gate, sizeof(Gate));
  frame = ctx.submit(cmd);
  hostPresent(raster.frame().color.handle, v.width, v.height);
  return kDrawn;
}

void sendPoints(const PointCloud& points) {
  constexpr size_t kMost = 100000;
  hostPoints(points.xyz.data(), int(points.size()), int(points.size() / kMost + 1));
}

}  // namespace igs
