#include "common/packed.wgsl"
// Test only: encodes and decodes n values with several dithers and reports mean and largest deviation.
params {
  moments: [vec4f]  mean: [vec4f]  worst: [vec4f]  pair_mean: [vec2f]  pair_worst: [vec2f]
  n: u32  trials: u32  limit: f32  limit_sh: f32
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) { return; }
  let m = moments[i];
  var sum = vec4f(0.0); var largest = vec4f(0.0);
  var pair_sum = vec2f(0.0); var pair_largest = vec2f(0.0);
  for (var t = 0u; t < p.trials; t++) {
    let u = roundingUniform(pcgHashStep(t), 3u, i);
    let d = unpackShMoment(packShMoment(m, p.limit_sh, u), p.limit_sh) - m;
    let e = unpackMoment(packMoment(m.xw, p.limit, u), p.limit) - m.xw;
    sum += d; largest = max(largest, abs(d));
    pair_sum += e; pair_largest = max(pair_largest, abs(e));
  }
  mean[i] = sum / f32(p.trials); worst[i] = largest;
  pair_mean[i] = pair_sum / f32(p.trials); pair_worst[i] = pair_largest;
}
