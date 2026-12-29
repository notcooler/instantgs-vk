// dst = {ceil(n / div), 1, 1} and, if mul != 0, a fourth word ceil(n / div) * mul.
params { count: [u32]  dst: [u32]  max_count: u32  div: u32  mul: u32 }
@compute @workgroup_size(1) fn main() {
  let n = min(count[0], p.max_count);
  let g = n / p.div + u32(n % p.div != 0u);
  dst[0] = g;
  dst[1] = 1u;
  dst[2] = 1u;
  if (p.mul != 0u) { dst[3] = g * p.mul; }
}
