#include "common/cameras.wgsl"
#include "common/sh_rest.wgsl"
#include "raster/visible.wgsl"
// Used by tests/test_raster.cpp only: ProjGrad -> position, log scale and quaternion gradients of each Gaussian, 10
// floats each, written to the buffer passed as cov2d.
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.count) { return; }
  let raw = rotation[i];
  let scale = activateScale(scaling[i]); let pos = xyz[i];
  var gx = vec3f(0.0);
  let R = quatToRotation(activateRotation(raw));
  var sr = mat3x3f();
  for (var v = 0u; v < p.views; v++) {
    let s = v * p.count + i;
    if (!splatVisible(s)) { continue; }
    let k = s * 10u;
    let g = ProjGrad(vec2f(grads[k], grads[k + 1u]), vec3f(grads[k + 2u], grads[k + 3u], grads[k + 4u]),
                     vec3f(grads[k + 5u], grads[k + 6u], grads[k + 7u]), grads[k + 8u]);
    let cam = camera(v);
    gx += projectionBackward(g, pos, scale, R, cam, &sr);
    let clamp_bits = (clamped[s >> 2u] >> (8u * (s & 3u))) & 255u;
    gx += shPositionGrad(i, p.degree, pos, cam.campos, maskClamped(g.color, clamp_bits));
  }
  let g = scaleRotationGrad(scale, raw, R, sr);
  let o = array(gx.x, gx.y, gx.z, g.log_scale.x, g.log_scale.y, g.log_scale.z,
                g.rotation.x, g.rotation.y, g.rotation.z, g.rotation.w);
  for (var k = 0u; k < 10u; k++) { cov2d[i * 10u + k] = o[k]; }
}
