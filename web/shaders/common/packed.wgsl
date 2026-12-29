// Port of shaders/common/packed.glsl, which explains the formats. The web version always trains packed.
const REST_WORDS = 12u;
const ROOT_MIN_EXPONENT = -44;  // smaller roots are far below adam_eps and become 0

fn pow2i(e: i32) -> f32 { return bitcast<f32>(u32(e + 127) << 23u); }

fn pcgHashStep(v: u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}
fn roundingUniform(step_hash: u32, stream: u32, gaussian: u32) -> f32 {
  let state = step_hash + gaussian * 2882110345u + stream * 2360945575u;
  return f32(pcgHashStep(state) >> 8u) * 5.9604644775390625e-8;
}

// Non-negative float with 6 exponent and `mantissa` bits; code 0 is zero.
fn packRoot(x: f32, mantissa: u32, u: f32) -> u32 {
  if (!(x >= pow2i(ROOT_MIN_EXPONENT))) { return 0u; }
  let bits = bitcast<u32>(x) - (u32(ROOT_MIN_EXPONENT + 127) << 23u);
  let drop = 23u - mantissa;
  let code = (bits + u32(u * f32(1u << drop))) >> drop;
  return min(code + 1u, (64u << mantissa) - 1u);
}
fn unpackRoot(code: u32, mantissa: u32) -> f32 {
  if (code == 0u) { return 0.0; }
  return bitcast<f32>(((code - 1u) << (23u - mantissa)) + (u32(ROOT_MIN_EXPONENT + 127) << 23u));
}

fn packMoment(m: vec2f, limit: f32, u: f32) -> u32 {
  let root = packRoot(m.y, 10u, u);
  if (root == 0u) { return 0u; }
  let ratio = clamp(m.x / (limit * unpackRoot(root, 10u)), -1.0, 1.0);
  return root | (u32(i32(round(ratio * 32767.0))) << 16u);
}
fn unpackMoment(w: u32, limit: f32) -> vec2f {
  let root = unpackRoot(w & 0xffffu, 10u);
  return vec2f(f32(bitcast<i32>(w) >> 16u) * (limit / 32767.0) * root, root);
}

fn packShMoment(m: vec4f, limit: f32, u: f32) -> u32 {
  let root = packRoot(m.w, 5u, u);
  if (root == 0u) { return 0u; }
  let ratio = clamp(m.xyz / (limit * unpackRoot(root, 5u)), vec3f(-1.0), vec3f(1.0));
  let code = vec3u(round(sqrt(abs(ratio)) * 63.0)) | select(vec3u(0u), vec3u(64u), ratio < vec3f(0.0));
  return root | (code.x << 11u) | (code.y << 18u) | (code.z << 25u);
}
fn unpackShMoment(w: u32, limit: f32) -> vec4f {
  let root = unpackRoot(w & 0x7ffu, 5u);
  let code = vec3u(w >> 11u, w >> 18u, w >> 25u);
  let t = vec3f(code & vec3u(63u)) * (1.0 / 63.0);
  let sign = select(vec3f(1.0), vec3f(-1.0), (code & vec3u(64u)) != vec3u(0u));
  return vec4f(t * t * sign * (limit * root), root);
}

fn restBand(value: i32) -> i32 { return select(select(2, 1, value < 24), 0, value < 9); }
// Exponent that lets the largest magnitude of a band fit in 127 codes.
fn restExponent(largest: f32) -> i32 {
  let bits = bitcast<u32>(largest);
  return max(i32(bits >> 23u) - 127 - select(5, 6, (bits & 0x7fffffu) <= 0x7e0000u), -100);
}
