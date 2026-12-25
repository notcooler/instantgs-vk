#pragma once
#include "data/schedule.h"
#include "raster/raster.h"
namespace igs {
// Frequency statistics and probes (upstream densification/statistics*) and the per-camera structure tensor maps
// (upstream densification/structure_tensor*).
class FreqStats {
public:
  FreqStats(Context& ctx, const TrainOptions& opt);
  ~FreqStats();
  // Precomputes the structure-tensor map of one RGBA8 target; returned buffer format is private to this module.
  Buffer structureTensor(const Buffer& target_rgba8, int width, int height);
  // Records the update for one draw after raster backward and BEFORE Optimizer::step (parameters of this iteration;
  // check against upstream's ordering). Gated. maps[i] is the structure tensor of view i. Seeds as upstream
  // freqSeedHash(seed ^ draw_index).
  void update(Cmd& cmd, Model& model, const RasterFrame& frame, const RasterInput& in, const std::vector<Addr>& maps,
              uint64_t seed, int iteration, const Buffer& gate);
  struct Impl;
  std::unique_ptr<Impl> impl;
};
}
