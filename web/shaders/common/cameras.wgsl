#include "common/scene.wgsl"
// Needs the parameter  cams: [vec4f]  (7 per camera, the 112 bytes of GpuCamera).
fn camera(view: u32) -> GpuCamera {
  let i = view * 7u;
  let a = cams[i + 4u];
  let b = cams[i + 5u];
  return GpuCamera(mat4x4f(cams[i], cams[i + 1u], cams[i + 2u], cams[i + 3u]), a.xyz, a.w, b.x, bitcast<i32>(b.y),
                   bitcast<i32>(b.z));
}
