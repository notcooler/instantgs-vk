#version 460
#extension GL_GOOGLE_include_directive : require
#include "common/base.glsl"
#include "viewer/frame.glsl"
layout(location = 0) flat out vec3 center;
layout(location = 1) flat out mat3 inverse_axes;
layout(location = 4) flat out vec3 color;
void main() {
  const int i = gl_InstanceIndex;
  center = (u.view * vec4(u.xyz.v[i], 1)).xyz;
  color = clamp(0.5 + 0.282094792 * u.dc.v[i], 0.0, 1.0);
  vec4 q = u.rotation.v[i];
  const float norm = length(q);
  q = norm > 0 ? q / norm : vec4(1, 0, 0, 0);
  const float w = q.x, x = q.y, y = q.z, z = q.w;
  const mat3 axes = mat3(u.view) * mat3(
      1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y),
      2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x),
      2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y));
  const vec3 r = max(exp(u.scaling.v[i]) * u.ellipsoid_scale, vec3(1e-10));
  inverse_axes = transpose(mat3(axes[0] / r.x, axes[1] / r.y, axes[2] / r.z));

  // Project the camera-space bounding box, clipping its front face to the near plane.
  const mat3 rows = transpose(axes);
  const vec3 extent = vec3(length(rows[0] * r), length(rows[1] * r), length(rows[2] * r));
  const float near_z = -u.projection.w / u.projection.z;
  const float front = max(center.z - extent.z, near_z);
  const float back = center.z + extent.z;
  if (back < front || (u.projection.z - 1.0) * front > -u.projection.w) {
    gl_Position = vec4(2, 2, 2, 1);
    return;
  }
  const vec2 lo = (center.xy - extent.xy) * u.projection.xy;
  const vec2 hi = (center.xy + extent.xy) * u.projection.xy;
  const vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
  const vec2 xy = mix(min(lo / front, lo / back), max(hi / front, hi / back), corner);
  gl_Position = vec4(clamp(xy, -1.0, 1.0), 0, 1);
}
