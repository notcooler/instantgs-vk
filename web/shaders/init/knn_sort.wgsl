#include "init/knn.wgsl"
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) { return; }
  let point = order[i];
  sorted[i] = vec4u(bitcast<vec3u>(points[point]), point);
}
