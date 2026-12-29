// pack2x16float may round either way; this rounds to nearest even by handing it values that a half represents exactly.
fn roundToHalf(x: vec2f) -> vec2f {
  let b = bitcast<vec2u>(x);
  let normal = bitcast<vec2f>((b + 0xfffu + ((b >> vec2u(13u)) & vec2u(1u))) & vec2u(0xffffe000u));
  return select(normal, round(x * 16777216.0) * 5.9604644775390625e-8, abs(x) < vec2f(6.103515625e-5));
}
fn packHalf(x: vec2f) -> u32 { return pack2x16float(roundToHalf(x)); }

// Compilers may assume that infinities do not occur, so test the bits.
fn isInf(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) == 0x7f800000u; }
