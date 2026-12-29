#include "stats/freq_types.wgsl"
#include "stats/freq_common.wgsl"

// Sum over channels of |dL/dcolor|, zero-padded bilinear.
fn imageGradMagnitude(view_base: u32, W: i32, H: i32, at: vec2f) -> f32 {
  let f0 = floor(at);
  let i0 = vec2i(f0);
  let w1 = at - f0;
  var sum = 0.0;
  for (var dy = 0; dy <= 1; dy++) {
    for (var dx = 0; dx <= 1; dx++) {
      let q = i0 + vec2i(dx, dy);
      if (q.x < 0 || q.y < 0 || q.x >= W || q.y >= H) { continue; }
      let w = select(1.0 - w1.y, w1.y, dy == 1) * select(1.0 - w1.x, w1.x, dx == 1);
      let halves = pixel_grad[view_base + u32(q.y * W + q.x)];
      let rg = abs(unpack2x16float(halves.x));
      sum += w * (rg.x + rg.y + abs(unpack2x16float(halves.y).x));
    }
  }
  return sum;
}

// One invocation per probe cell of four active Gaussians.
@compute @workgroup_size(27, 4)
fn main(@builtin(local_invocation_id) local_id: vec3u, @builtin(workgroup_id) group: vec3u) {
  let item = (group.y * 32768u + group.x) * 4u + local_id.y;
  if (item >= list[0]) { return; }
  let pid = i32(local_id.x);
  let idx = list[4u + 2u * item];
  let active_bits = list[5u + 2u * item];
  let cell = u32(probe_slot[idx]) * PROBE_CELLS + local_id.x;
  let Rl = rotationMatrix(rotation[idx]);
  let scale = scaleOf(idx);
  let offset = vec3f(vec3i(probeCellX(pid), probeCellY(pid), probeCellZ(pid)) - 1) * p.probe_radius * scale;
  var seen = 0u;
  var high = 0u;
  var lossgrad = 0.0;
  for (var c = 0u; c < p.views; c++) {
    if (((active_bits >> c) & 1u) == 0u) { continue; }
    let splat = c * p.n + idx;
    let v = p.view[c];
    let mean = means[splat].xy;
    let depth = cov2d_depth[splat * 5u + 3u];
    let Rt = localToView(v, Rl);
    let pc = vec3f((mean.x - v.cx) * (depth * v.inv_fx), (mean.y - v.cy) * (depth * v.inv_fy), depth) + Rt * offset;
    if (!(pc.z > NEAR_PLANE)) { continue; }
    let inv_z = 1.0 / pc.z;
    let ratio = pc.xy * inv_z;
    let s = vec2f(v.fx * ratio.x + v.cx, v.fy * ratio.y + v.cy);
    if (s.x < 0.0 || s.x >= f32(v.width) || s.y < 0.0 || s.y >= f32(v.height)) { continue; }
    let a2 = projectedAxisLengthsSq(Rt, scale, projectionJacobian(v, ratio, inv_z));
    let eta_max = sqrt(max(a2.x, max(a2.y, a2.z))) * sampleFrequency(c, v.width, v.height, s);
    seen++;
    if (eta_max > p.eta_high) { high++; }
    let base = c * u32(v.width) * u32(v.height);
    lossgrad += imageGradMagnitude(base, v.width, v.height, s) * v.grad_scale;
  }
  if (seen == 0u) { return; }
  let k = unpack16(probe_count[cell]);
  probe_count[cell] = pack16(k.x + seen, k.y + high);
  probe_lossgrad[cell] += lossgrad;
}
