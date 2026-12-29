#include "raster/params.wgsl"
fn splatVisible(splat: u32) -> bool { return ((visible[splat >> 5u] >> (splat & 31u)) & 1u) != 0u; }
