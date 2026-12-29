#include "common/scene.wgsl"
#include "stats/freq_types.wgsl"
#include "stats/freq_common.wgsl"

fn pcgHash(v: u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}
fn hashUniform(h: u32) -> f32 { return f32(h >> 8u) * 5.9604644775390625e-8; }
fn hashNormal2(s0: u32, s1: u32, idx: u32) -> vec2f {
  let u1 = 1.0 - hashUniform(pcgHash(idx ^ s0));
  let a = 6.2831853071795864 * hashUniform(pcgHash(idx ^ s1));
  let r = sqrt(max(-2.0 * log(u1), 0.0));
  return vec2f(r * cos(a), r * sin(a));
}

@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let idx = id.x;
  if (idx >= p.n || gate[GATE_OVERFLOW] != 0u) { return; }
  var active_bits = 0u;
  var counts: vec3u;   // accumulated views, eta high, eta low
  var split_k: vec3i;
  var Rl: mat3x3f;
  var scale: vec3f;
  let alpha = 1.0 / (1.0 + exp(-opacity[idx]));
  if (!(alpha > p.opacity_threshold)) { return; }
  for (var c = 0u; c < p.views; c++) {
    let splat = c * p.n + idx;
    if (((visible[splat >> 5u] >> (splat & 31u)) & 1u) == 0u) { continue; }
    let at = splat * 5u;
    if (cov2d_depth[at + 4u] == 0.0) { continue; }
    let g = vec2f(grads[splat * 10u], grads[splat * 10u + 1u]);
    if (!(dot(g, g) > p.grad_threshold2)) { continue; }
    if (active_bits == 0u) {
      Rl = rotationMatrix(rotation[idx]);
      scale = scaleOf(idx);
      let w0 = unpack16(freq_stats[idx * FREQ_WORDS]);
      let w1 = unpack16(freq_stats[idx * FREQ_WORDS + 1u]);
      let w2 = unpack16(freq_stats[idx * FREQ_WORDS + 2u]);
      counts = vec3u(w0, w1.x);
      split_k = vec3i(vec3u(w1.y, w2));
    }
    active_bits |= 1u << c;

    let xx = cov2d_depth[at];
    let xy = cov2d_depth[at + 1u];
    let yy = cov2d_depth[at + 2u];
    let depth = cov2d_depth[at + 3u];
    let mean = means[splat].xy;
    let v = p.view[c];
    let eps = hashNormal2(v.seed0, v.seed1, idx);
    let l11 = sqrt(max(xx, 1e-6));
    let l21 = xy / l11;
    let l22 = sqrt(max(yy - l21 * l21, 1e-6));
    let inv_wavelength = sampleFrequency(c, v.width, v.height,
                                         vec2f(l11 * eps.x + mean.x, mean.y + (l21 * eps.x + l22 * eps.y)));
    let J = projectionJacobian(v, vec2f((mean.x - v.cx) * v.inv_fx, (mean.y - v.cy) * v.inv_fy), 1.0 / depth);
    let a2 = projectedAxisLengthsSq(localToView(v, Rl), scale, J);

    counts.x++;
    for (var j = 0; j < 3; j++) {
      let eta = sqrt(a2[j]) * inv_wavelength;
      let k = i32(min(ceil(sqrt(max(eta, 1.0))), f32(SPLIT_K_MAX)));
      split_k[j] = max(split_k[j], k);
    }
    let eta_max = sqrt(max(a2.x, max(a2.y, a2.z))) * inv_wavelength;
    if (eta_max > p.eta_high) { counts.y++; } else if (eta_max <= p.eta_low) { counts.z++; }
  }
  if (active_bits == 0u) { return; }
  let split = vec3u(split_k);
  freq_stats[idx * FREQ_WORDS] = pack16(counts.x, counts.y);
  freq_stats[idx * FREQ_WORDS + 1u] = pack16(counts.z, split.x);
  freq_stats[idx * FREQ_WORDS + 2u] = pack16(split.y, split.z);
  if (p.probes != 0u && probe_slot[idx] >= 0) {
    let at = atomicAdd(&list[0], 1u);
    atomicStore(&list[4u + 2u * at], idx);
    atomicStore(&list[5u + 2u * at], active_bits);
  }
}
