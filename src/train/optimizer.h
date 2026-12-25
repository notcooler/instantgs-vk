#pragma once
#include "data/schedule.h"
#include "raster/raster.h"
namespace igs {
// Chain rule from projected gradients to parameters plus the Adam update, as upstream BACKWARD::preprocessAndStep +
// adam.cuh, including sparse Adam, scale regularisation, opacity entropy, densification statistics and the EMA tail.
class Optimizer {
public:
  Optimizer(Context& ctx, const TrainOptions& opt, float extent /* spatial_lr_scale */, const CompiledSchedule& schedule);
  ~Optimizer();
  void reserve(uint32_t capacity);  // outside recording
  // One step; every mutation is gated (types.h Gate). Replay-safe: all state it keeps on the CPU depends only on the
  // iteration passed, so running iterations k.. again after an overflow gives the same result.
  void step(Cmd& cmd, int iteration, Model& model, const RasterFrame& frame, const RasterInput& in, const Buffer& gate);
  // EMA tail of opacity and scaling (upstream Optimizer::startEma / finishEma).
  void startEma(Cmd& cmd, int iteration, Model& model);
  void finishEma(Cmd& cmd, Model& model);
  struct Impl;
  std::unique_ptr<Impl> impl;
};
}
