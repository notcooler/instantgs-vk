#include "common/gaussian.wgsl"
fn childOpacityLogit(parent_logit: f32, scale: f32) -> f32 {
  if (scale == 1.0) { return parent_logit; }
  return logit(sigmoid(parent_logit) * scale);
}
// Rotation matrix times v; raw is scalar first and unnormalized.
fn rotate(raw: vec4f, v: vec3f) -> vec3f {
  let m = quatToRotation(activateRotation(raw));  // rows
  return vec3f(dot(m[0], v), dot(m[1], v), dot(m[2], v));
}
