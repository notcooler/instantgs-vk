// Helpers of the structure-tensor passes (upstream structure_tensor_kernels.cu).
fn reflectIndex(at: i32, size: i32) -> i32 {
  if (size <= 1) { return 0; }
  var x = at;
  while (x < 0 || x >= size) {
    if (x < 0) { x = -x; }
    if (x >= size) { x = 2 * size - 2 - x; }
  }
  return x;
}
struct Taps { a: vec2i, b: vec2i, w: vec2f }
// Half-pixel-centred bilinear lookup of output pixel q in an image of `size`, scale = size / output size.
fn bilinearTaps(scale: vec2f, q: vec2i, size: vec2i) -> Taps {
  let s = max(scale * (vec2f(q) + 0.5) - 0.5, vec2f(0.0));
  var t: Taps;
  t.a = min(vec2i(floor(s)), size - 1);
  t.b = min(t.a + 1, size - 1);
  t.w = clamp(s - vec2f(t.a), vec2f(0.0), vec2f(1.0));
  return t;
}
// Values at (a.x, a.y), (b.x, a.y), (a.x, b.y) and (b.x, b.y).
fn bilinear(aa: f32, ba: f32, ab: f32, bb: f32, w: vec2f) -> f32 {
  return mix(mix(aa, ba, w.x), mix(ab, bb, w.x), w.y);
}
fn bilinear3(aa: vec3f, ba: vec3f, ab: vec3f, bb: vec3f, w: vec2f) -> vec3f {
  return mix(mix(aa, ba, w.x), mix(ab, bb, w.x), w.y);
}
fn unpackRgb(v: u32) -> vec3f { return vec3f(vec3u(v & 255u, (v >> 8u) & 255u, (v >> 16u) & 255u)) / 255.0; }
