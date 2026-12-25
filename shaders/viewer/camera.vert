#version 460
#extension GL_GOOGLE_include_directive : require
#include "common/base.glsl"
#include "viewer/frame.glsl"
layout(location = 0) out vec3 color;
void main() {
  const Vertex vertex = u.cameras.v[gl_VertexIndex];
  const vec3 p = (u.view * vec4(vertex.position + u.camera_scale * vertex.rgb, 1)).xyz;
  gl_Position = vec4(u.projection.xy * p.xy, u.projection.z * p.z + u.projection.w, p.z);
  color = vec3(1.0, 0.58, 0.08);
}
