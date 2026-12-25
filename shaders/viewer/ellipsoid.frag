#version 460
#extension GL_GOOGLE_include_directive : require
#include "common/base.glsl"
#include "viewer/frame.glsl"
layout(location = 0) flat in vec3 center;
layout(location = 1) flat in mat3 inverse_axes;
layout(location = 4) flat in vec3 color;
layout(location = 0) out vec4 out_color;
void main() {
  // The ray parameter is camera-space z. Use the closest point in unit-sphere space to avoid subtracting nearly equal
  // squared distances for small splats.
  const vec3 ray = vec3((gl_FragCoord.xy * u.pixel - 1.0) / u.projection.xy, 1);
  const vec3 d = inverse_axes * ray;
  const float inv_len2 = 1.0 / dot(d, d);
  const float t = dot(d, inverse_axes * center) * inv_len2;
  const vec3 closest = inverse_axes * fma(ray, vec3(t), -center);
  const float h = 1.0 - dot(closest, closest);
  if (h < 0.0) discard;
  const float dt = sqrt(h * inv_len2);
  const float near_z = -u.projection.w / u.projection.z;
  float z = t - dt;
  if (z < near_z) z = t + dt;
  const float depth = u.projection.z + u.projection.w / z;
  if (!(z >= near_z && depth >= 0.0 && depth <= 1.0)) discard;
  gl_FragDepth = depth;
  const vec3 normal = normalize(transpose(inverse_axes) * (closest + d * (z - t)));
  const float light = 0.35 + 0.65 * abs(dot(normal, normalize(ray)));
  out_color = vec4(color * light, 1);
}
