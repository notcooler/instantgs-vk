#version 460
#extension GL_GOOGLE_include_directive : require
#include "common/base.glsl"
layout(location = 0) in vec3 color;
layout(location = 0) out vec4 out_color;
void main() { out_color = vec4(color, 1); }
