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
  // Records the update for one draw AFTER raster backward and AFTER Optimizer::step: upstream launches the Adam step
  // first, so opacity, scaling and rotation are the updated ones while the frame is that of this iteration's forward.
  // Gated. maps[i] is the structure tensor of view i. The per-view seed is freqSeedHash(seed ^ (iteration * 8 + i)).
  void update(Cmd& cmd, Model& model, const RasterFrame& frame, const RasterInput& in,
              const std::vector<const Buffer*>& maps, uint64_t seed, int iteration, const Buffer& gate);
  struct Impl;
  std::unique_ptr<Impl> impl;
};
}
