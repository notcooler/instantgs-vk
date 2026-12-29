#include "common/scene.wgsl"
#include "raster/params.wgsl"
// Latches the overflow gate. An overflowing draw is emptied so nothing writes past the pair buffers.
@compute @workgroup_size(1) fn main() {
  let pairs = counters[C_PAIRS];
  let fits = pairs <= p.pair_cap;
  if (!fits && gate[GATE_OVERFLOW] == 0u) {
    gate[GATE_OVERFLOW] = 1u;
    gate[GATE_STEP] = p.step_index;
  }
  gate[GATE_PAIRS] = max(gate[GATE_PAIRS], pairs);
  counters[C_LIVE_SPLATS] = select(0u, counters[C_SPLATS], fits);
  counters[C_LIVE_PAIRS] = select(0u, pairs, fits);
  counters[C_LARGE] = 0u;
}
