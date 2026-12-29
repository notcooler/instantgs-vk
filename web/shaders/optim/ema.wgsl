#include "common/scene.wgsl"
// MODE 0: residual *= weight. MODE 1: parameter += weight * residual (turns the parameters into their EMA).
@id(0) override MODE: u32 = 0u;
params {
  gate: [u32]                    // null in MODE 1
  param: [f32]  residual: [f32]  elements: u32  weight: f32
}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u,
        @builtin(local_invocation_index) lane: u32) {
#if !MODE
  if (gate[GATE_OVERFLOW] != 0u) { return; }
#endif
  let i = (group.y * groups.x + group.x) * 256u + lane;
  if (i >= p.elements) { return; }
#if MODE
  param[i] += p.weight * residual[i];
#else
  residual[i] *= p.weight;
#endif
}
