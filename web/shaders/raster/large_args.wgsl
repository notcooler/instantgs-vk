#include "raster/params.wgsl"
// Indirect arguments of expand_large: one workgroup per large splat, in rows of 32768.
@compute @workgroup_size(1) fn main() {
  let n = counters[C_LARGE];
  counters[C_LARGE_ARGS] = min(n, 32768u);
  counters[C_LARGE_ARGS + 1u] = (n + 32767u) / 32768u;
  counters[C_LARGE_ARGS + 2u] = 1u;
}
