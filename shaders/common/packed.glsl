// Packed training state (Model::packed). C++ mirror: src/train/packed.h. Include after base.glsl.
//
// Adam pairs: root = sqrt of the second moment, m = first moment. By Cauchy-Schwarz |m| <= L * root for a limit L that
// depends only on the betas (momentRatioLimit), so m is stored as the ratio m / (L * root).
//   one element        32 bits: root e6m10, ratio snorm16
//   SH coefficient     32 bits: shared root e6m5, three 7-bit ratios (sign, sqrt-companded 6-bit magnitude)
//   SH rest values     12 words: 45 int8 codes and one int8 power-of-two exponent for each of the three bands
// Roots and SH values move by less than one code per step, so they are rounded stochastically (unbiased).
layout(constant_id = 7) const uint PACKED = 0;
const uint REST_WORDS = 12u;
const int ROOT_MIN_EXPONENT = -44;  // smaller roots are far below adam_eps and become 0

float pow2i(int e) { return uintBitsToFloat(uint(e + 127) << 23); }

// As upstream's roundingUniform, with one more hash: [0, 1), decorrelated over step, stream and Gaussian.
uint pcgHashStep(uint v) {
  const uint state = v * 747796405u + 2891336453u;
  const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}
float roundingUniform(uint step_hash, uint stream, uint gaussian) {
  const uint state = (step_hash + gaussian * 2882110345u + stream * 2360945575u);
  return float(pcgHashStep(state) >> 8) * 5.9604644775390625e-8;
}

// Non-negative float with 6 exponent and `mantissa` bits; code 0 is zero.
uint packRoot(float x, int mantissa, float u) {
  if (!(x >= pow2i(ROOT_MIN_EXPONENT))) return 0u;
  const uint bits = floatBitsToUint(x) - (uint(ROOT_MIN_EXPONENT + 127) << 23);
  const uint drop = uint(23 - mantissa), code = (bits + uint(u * float(1u << drop))) >> drop;
  return min(code + 1u, (64u << mantissa) - 1u);
}
float unpackRoot(uint code, int mantissa) {
  if (code == 0u) return 0.0;
  return uintBitsToFloat(((code - 1u) << uint(23 - mantissa)) + (uint(ROOT_MIN_EXPONENT + 127) << 23));
}

uint packMoment(vec2 m, float limit, float u) {
  const uint root = packRoot(m.y, 10, u);
  if (root == 0u) return 0u;
  const float ratio = clamp(m.x / (limit * unpackRoot(root, 10)), -1.0, 1.0);
  return root | (uint(int(round(ratio * 32767.0))) << 16);
}
vec2 unpackMoment(uint w, float limit) {
  const float root = unpackRoot(w & 0xffffu, 10);
  return vec2(float(int(w) >> 16) * (limit / 32767.0) * root, root);
}

uint packShMoment(vec4 m, float limit, float u) {
  const uint root = packRoot(m.w, 5, u);
  if (root == 0u) return 0u;
  const vec3 ratio = clamp(m.xyz / (limit * unpackRoot(root, 5)), vec3(-1.0), vec3(1.0));
  const uvec3 code = uvec3(round(sqrt(abs(ratio)) * 63.0)) | (uvec3(lessThan(ratio, vec3(0.0))) << 6);
  return root | (code.x << 11) | (code.y << 18) | (code.z << 25);
}
vec4 unpackShMoment(uint w, float limit) {
  const float root = unpackRoot(w & 0x7ffu, 5);
  const uvec3 code = uvec3(w >> 11, w >> 18, w >> 25);
  const vec3 t = vec3(code & 63u) * (1.0 / 63.0);
  return vec4(t * t * mix(vec3(1.0), vec3(-1.0), notEqual(code & 64u, uvec3(0u))) * (limit * root), root);
}

int restBand(int value) { return value < 9 ? 0 : value < 24 ? 1 : 2; }
// Exponent that lets the largest magnitude of a band fit in 127 codes.
int restExponent(float largest) {
  const uint bits = floatBitsToUint(largest);
  return max(int(bits >> 23) - 127 - ((bits & 0x7fffffu) <= 0x7e0000u ? 6 : 5), -100);
}
vec3 unpackRest(U32 rest, uint gaussian, int k) {
  const uint base = gaussian * REST_WORDS, i = uint(k) * 3u, word = base + (i >> 2), shift = (i & 3u) * 8u;
  uint w = rest.v[word] >> shift;
  if (shift > 8u) w |= rest.v[word + 1u] << (32u - shift);
  const int exponent = bitfieldExtract(int(rest.v[base + 11u]), 8 + 8 * restBand(int(i)), 8);
  return vec3(bitfieldExtract(int(w), 0, 8), bitfieldExtract(int(w), 8, 8), bitfieldExtract(int(w), 16, 8)) *
         pow2i(exponent);
}
