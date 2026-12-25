// How the optimizer reads what the rasterizer leaves in RasterFrame. splat = view * count + gaussian.
bool splatBit(U32 bits, uint splat) { return ((bits.v[splat >> 5] >> (splat & 31u)) & 1u) != 0u; }

// Visibility of Gaussians [32 * w, 32 * w + 32) of one view as one word.
uint visibleWord(U32 bits, uint view, uint count, uint w) {
  const uint first = view * count + w * 32u, shift = first & 31u, live = min(32u, count - w * 32u);
  uint r = bits.v[first >> 5] >> shift;
  if (shift != 0u && shift + live > 32u) r |= bits.v[(first >> 5) + 1u] << (32u - shift);
  return live == 32u ? r : r & ((1u << live) - 1u);
}

// 3 bits per splat (r, g, b clamped at zero), one byte per splat.
uint clampBits(U32 clamped, uint splat) { return (clamped.v[splat >> 2] >> (8u * (splat & 3u))) & 7u; }
