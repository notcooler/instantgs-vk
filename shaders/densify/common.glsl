#include "common/base.glsl"
#include "common/scene.glsl"
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float logit(float y) { return log(y / (1.0 - y)); }
float childOpacityLogit(float parent, float scale) {
  return scale == 1.0 ? parent : logit(sigmoid(parent) * scale);
}
// Row-major rotation times v; q is scalar first and unnormalized.
vec3 rotate(vec4 raw, vec3 v) {
  vec4 q = raw * inversesqrt(max(dot(raw, raw), 1.0e-24));
  float r = q.x, x = q.y, y = q.z, z = q.w;
  return vec3(
      dot(vec3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - r * z), 2.0 * (x * z + r * y)), v),
      dot(vec3(2.0 * (x * y + r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - r * x)), v),
      dot(vec3(2.0 * (x * z - r * y), 2.0 * (y * z + r * x), 1.0 - 2.0 * (x * x + y * y)), v));
}
void meanGradients(DensificationStats s, out float grads, out float grads_abs) {
  uint views = s.meta & 0xffffu;
  float inv = views != 0 ? 1.0 / float(views) : 0.0;
  grads = s.grad_accum * inv;
  grads_abs = s.grad_accum_abs * inv;
}
// Maps floats to uints of the same order.
uint orderedBits(float f) {
  uint u = floatBitsToUint(f);
  return (u & 0x80000000u) != 0 ? ~u : u | 0x80000000u;
}
float orderedFloat(uint u) { return uintBitsToFloat((u & 0x80000000u) != 0 ? u ^ 0x80000000u : ~u); }
const uint PROBE_CELLS = 27;
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer V3U { uvec3 v[]; };
