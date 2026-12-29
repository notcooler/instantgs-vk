#include "densify/common.wgsl"
#include "densify/probe_grid.wgsl"
params {
  xyz: [vec3f]  scaling: [vec3f]  dc: [vec3f]  rotation: [vec4f]  opacity: [f32]
  parents: [u32]  probe_slot: [u32]  probe_count: [u32]  probe_lossgrad: [u32]
  n: u32  count: u32  probes: u32  first_slot: u32
  log_long: f32  log_other: f32  opacity_scale: f32  offset: f32
}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let j = id.x;
  if (j >= p.count) { return; }
  let src = parents[j];
  let dst = p.n + j;
  let raw = scaling[src];
  var axis = 0u;
  if (raw.y > raw.x) { axis = 1u; }
  if (raw.z > raw[axis]) { axis = 2u; }
  var unit = vec3f(0.0);
  unit[axis] = 1.0;
  let q = rotation[src];
  let shift = rotate(q, unit) * (exp(raw[axis]) * p.offset);
  let center = xyz[src];
  let child_scaling = raw + mix(vec3f(p.log_other), vec3f(p.log_long), unit);
  let child_opacity = childOpacityLogit(opacity[src], p.opacity_scale);
  xyz[src] = center + shift;
  xyz[dst] = center - shift;
  scaling[src] = child_scaling;
  scaling[dst] = child_scaling;
  opacity[src] = child_opacity;
  opacity[dst] = child_opacity;
  rotation[dst] = q;
  dc[dst] = dc[src];
  if (p.probes != 0u) {
    let slot = probe_slot[src] * PROBE_CELLS;
    for (var c = 0u; c < PROBE_CELLS; c++) { probe_count[slot + c] = 0u; probe_lossgrad[slot + c] = 0u; }
    probe_slot[dst] = p.first_slot + j;
  }
}
