#include "common/base.glsl"
// Implicit tree over points sorted along a Morton curve: 8 points per leaf, 8 children per node, level 0 = leaves.
const uint FAN = 8, MAX_LEVELS = 12;
struct Box { vec3 lo, hi; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer Boxes { Box v[]; };
layout(buffer_reference, scalar) readonly buffer Params {
  V3F points; U32 order; V4F sorted; Boxes boxes; F32 distances;
  uint n, level /* build */, top;
  uint count[MAX_LEVELS], offset[MAX_LEVELS];
};
layout(push_constant) uniform PC { Params p; };
