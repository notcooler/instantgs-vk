#pragma once
#include "data/schedule.h"
#include "train/types.h"
namespace igs {
// Density events (upstream training/densification/densification.cpp + storage gather). Synchronous: called with no
// recording in progress; submits its own work, reads counts back and updates model.count / capacity / buffers.
class Densifier {
public:
  Densifier(Context& ctx, const TrainOptions& opt, const CompiledSchedule& schedule);
  ~Densifier();
  // Upstream densifyAndPruneGaussians for the event scheduled at `iteration` (schedule.steps[iteration]).
  void run(int iteration, Model& model);
  // Upstream GatherInitialGaussians: Morton-orders the initial Gaussians.
  void orderInitial(Model& model);
  struct Impl;
  std::unique_ptr<Impl> impl;
};
// Bytes per Gaussian of capacity while training: everything allocateModel allocates, and the densifier's spare rows.
uint64_t trainingRowBytes(bool packed, bool probes);
// Allocates every buffer of `model` for `capacity` Gaussians, zeroing Adam and statistics as upstream.
void allocateModel(Context& ctx, Model& model, uint32_t capacity, bool training);
}
