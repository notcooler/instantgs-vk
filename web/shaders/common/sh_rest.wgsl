#include "common/packed.wgsl"
#include "common/gaussian.wgsl"
// Rest coefficient k (0..14) of a Gaussian. Needs this parameter:
//   #if PACKED
//     sh_rest: [u32]
//   #else
//     sh_rest: [f32]
//   #endif
#if PACKED
fn shRestAt(gaussian: u32, k: i32) -> vec3f {
  let base = gaussian * REST_WORDS;
  let i = u32(k) * 3u;
  let word = base + (i >> 2u);
  let shift = (i & 3u) * 8u;
  var w = sh_rest[word] >> shift;
  if (shift > 8u) { w |= sh_rest[word + 1u] << (32u - shift); }
  let codes = bitcast<i32>(w);
  let exponent = extractBits(bitcast<i32>(sh_rest[base + 11u]), u32(8 + 8 * restBand(i32(i))), 8u);
  return vec3f(f32(extractBits(codes, 0u, 8u)), f32(extractBits(codes, 8u, 8u)), f32(extractBits(codes, 16u, 8u))) *
         pow2i(exponent);
}
#else
fn shRestAt(gaussian: u32, k: i32) -> vec3f {
  let i = gaussian * 45u + u32(k) * 3u;
  return vec3f(sh_rest[i], sh_rest[i + 1u], sh_rest[i + 2u]);
}
#endif

struct ShColor { rgb: vec3f, clamp_bits: u32 }
// Colour of a Gaussian at pos seen from campos. clamp_bits: bit c set if channel c was negative and clamped to 0.
fn shColor(dc: vec3f, gaussian: u32, degree: i32, pos: vec3f, campos: vec3f) -> ShColor {
  var c = SH_C0 * dc;
  if (degree > 0) {
    var d = pos - campos;
    d *= inverseSqrt(dot(d, d));
    let n = shRestCount(degree);
    for (var k = 0; k < n; k++) { c += shRestBasis(k, d) * shRestAt(gaussian, k); }
  }
  c += 0.5;
  let negative = select(vec3u(0u), vec3u(1u, 2u, 4u), c < vec3f(0.0));
  return ShColor(max(c, vec3f(0.0)), negative.x | negative.y | negative.z);
}

// dL/dpos through the view direction of the SH colour. dL_drgb is already masked.
fn shPositionGrad(gaussian: u32, degree: i32, pos: vec3f, campos: vec3f, dL_drgb: vec3f) -> vec3f {
  var d = pos - campos;
  let inv = inverseSqrt(dot(d, d));
  d *= inv;
  var g = vec3f(0.0);
  let n = shRestCount(degree);
  for (var k = 0; k < n; k++) { g += shRestBasisGrad(k, d) * dot(shRestAt(gaussian, k), dL_drgb); }
  return inv * (g - dot(d, g) * d);
}
