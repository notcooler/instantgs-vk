// Maps floats to uints of the same order.
fn orderedBits(f: f32) -> u32 {
  let u = bitcast<u32>(f);
  return select(u | 0x80000000u, ~u, (u & 0x80000000u) != 0u);
}
fn orderedFloat(u: u32) -> f32 { return bitcast<f32>(select(~u, u ^ 0x80000000u, (u & 0x80000000u) != 0u)); }
