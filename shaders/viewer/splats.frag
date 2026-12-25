#version 460
#extension GL_GOOGLE_include_directive : require
#include "common/base.glsl"
#include "viewer/frame.glsl"
layout(location = 0) out vec4 color;
void main() {
  const uvec2 at = uvec2(gl_FragCoord.xy);
  color = unpackUnorm4x8(u.splats.v[at.y * u.width + at.x]);
}
