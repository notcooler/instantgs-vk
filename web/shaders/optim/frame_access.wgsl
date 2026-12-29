// How the optimizer reads what the rasterizer leaves in RasterFrame. splat = view * count + gaussian.
// Needs the parameter  visible: [u32].
fn splatBit(splat: u32) -> bool { return ((visible[splat >> 5u] >> (splat & 31u)) & 1u) != 0u; }

// Visibility of Gaussians [32 * w, 32 * w + 32) of one view as one word.
fn visibleWord(view: u32, count: u32, w: u32) -> u32 {
  let first = view * count + w * 32u; let shift = first & 31u; let live = min(32u, count - w * 32u);
  var r = visible[first >> 5u] >> shift;
  if (shift != 0u && shift + live > 32u) { r |= visible[(first >> 5u) + 1u] << (32u - shift); }
  if (live < 32u) { r &= (1u << live) - 1u; }
  return r;
}
