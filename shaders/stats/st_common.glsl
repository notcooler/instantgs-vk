// Helpers of the structure-tensor passes (upstream structure_tensor_kernels.cu).
int reflectIndex(int x, int size) {
  if (size <= 1) return 0;
  while (x < 0 || x >= size) {
    if (x < 0) x = -x;
    if (x >= size) x = 2 * size - 2 - x;
  }
  return x;
}
struct Taps { ivec2 a, b; vec2 w; };
// Half-pixel-centred bilinear lookup of output pixel q in an image of `size`, scale = size / output size.
Taps bilinearTaps(vec2 scale, ivec2 q, ivec2 size) {
  vec2 s = max(scale * (vec2(q) + 0.5) - 0.5, vec2(0.0));
  Taps t;
  t.a = min(ivec2(floor(s)), size - 1);
  t.b = min(t.a + 1, size - 1);
  t.w = clamp(s - vec2(t.a), vec2(0.0), vec2(1.0));
  return t;
}
#define BILINEAR(FETCH, t) mix(mix(FETCH(t.a.x, t.a.y), FETCH(t.b.x, t.a.y), t.w.x), \
                               mix(FETCH(t.a.x, t.b.y), FETCH(t.b.x, t.b.y), t.w.x), t.w.y)
vec3 unpackRgb(uint v) { return vec3(v & 255u, (v >> 8) & 255u, (v >> 16) & 255u) / 255.0; }
