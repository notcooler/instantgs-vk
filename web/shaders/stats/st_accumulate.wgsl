#include "common/base.wgsl"
#include "stats/st_common.wgsl"
// Blends the levels, weighted by cubed band responses, into sqrt(lambda_max) per pixel (half). One invocation writes
// two pixels of a row-major map, i.e. one word.
params {
  image: [u32]  smoothed: [vec3f]  dst: [u32]
  tensor: [vec3f] x 4  band: [f32] x 3
  tensor_size: i32 x 8  band_size: i32 x 6
  inv_wavelength_sq: f32 x 4
  width: i32  height: i32
}
fn tensorAt(level: i32, q: vec2i) -> vec3f {
  let size = vec2i(p.tensor_size[2 * level], p.tensor_size[2 * level + 1]);
  let t = bilinearTaps(vec2f(size) / vec2f(vec2i(p.width, p.height)), q, size);
  let a = t.a.y * size.x;
  let b = t.b.y * size.x;
  return bilinear3(tensor[level][a + t.a.x], tensor[level][a + t.b.x], tensor[level][b + t.a.x],
                   tensor[level][b + t.b.x], t.w);
}
fn bandAt(k: i32, q: vec2i) -> f32 {
  let size = vec2i(p.band_size[2 * k], p.band_size[2 * k + 1]);
  let t = bilinearTaps(vec2f(size) / vec2f(vec2i(p.width, p.height)), q, size);
  let a = t.a.y * size.x;
  let b = t.b.y * size.x;
  return bilinear(band[k][a + t.a.x], band[k][a + t.b.x], band[k][b + t.a.x], band[k][b + t.b.x], t.w);
}

fn frequencyAt(i: i32) -> f32 {
  let q = vec2i(i % p.width, i / p.width);
  var sum = vec4f(0.0);
  for (var level = 0; level < 4; level++) {
    let s = tensorAt(level, q);
    var response: f32;
    if (level == 0) { response = length(unpackRgb(image[i]) - smoothed[i]); } else { response = bandAt(level - 1, q); }
    let weight = response * response * response;
    sum += vec4f(s * (weight * p.inv_wavelength_sq[level] / (s.x + s.z + 1e-6)), weight);
  }
  let s = sum.xyz / (sum.w + 1e-6);
  let half_trace = (s.x + s.z) * 0.5;
  let det = s.x * s.z - s.y * s.y;
  return sqrt(half_trace + sqrt(max(half_trace * half_trace - det, 0.0)));
}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = i32(id.x) * 2;
  let n = p.width * p.height;
  if (i >= n) { return; }
  let a = frequencyAt(i);
  var b = 0.0;
  if (i + 1 < n) { b = frequencyAt(i + 1); }
  dst[id.x] = packHalf(vec2f(a, b));
}
