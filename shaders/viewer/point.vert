#version 460
#extension GL_GOOGLE_include_directive : require
#include "common/base.glsl"
#include "viewer/frame.glsl"
layout(location = 0) out vec3 color;
void main() {
  const Vertex vertex = u.cloud.v[gl_InstanceIndex];
  const vec3 p = (u.view * vec4(vertex.position, 1)).xyz;
  const vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1) - 0.5;
  const vec2 xy = u.projection.xy * p.xy + corner * u.point_size * u.pixel * p.z;
  gl_Position = vec4(xy, u.projection.z * p.z + u.projection.w, p.z);
  color = vertex.rgb;
}
