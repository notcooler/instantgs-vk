// Per-frame parameters of the graphics layers; mirrors FrameParams in src/viewer/graphics.cpp.
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RoF32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RoV3F { vec3 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RoV4F { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RoU32 { uint v[]; };
struct Vertex { vec3 position, rgb; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer Vertices { Vertex v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer Frame {
  Vertices cloud, cameras;                       // cameras: line list, rgb holds the offset from the camera centre
  RoV3F xyz, dc, scaling;
  RoV4F rotation;
  RoU32 splats;                                  // RGBA8, width pixels per row
  mat4 view;
  vec4 projection;                               // P[0][0], P[1][1], P[2][2], P[2][3]
  vec2 pixel;                                    // 2 / size
  float point_size, ellipsoid_scale, camera_scale;
  uint width;
};
layout(push_constant) uniform PC { Frame u; };
