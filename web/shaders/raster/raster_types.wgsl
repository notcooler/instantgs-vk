// Layout of the per-splat buffers in RasterFrame (splat = view * count + gaussian).

// means_conic_opacity, 16 bytes (upstream Mean2DConicOpacity). mean: pixel coordinates, pixel centres at integers.
// conic_ab = half2(k * xx, k * xy), conic_c_opacity = half2(k * yy, opacity) with k = -0.5 * log2(e) and opacity =
// sigmoid(raw) * sqrt(det unfiltered / det filtered). log2(alpha at pixel) = min-clamped log2(opacity) + d^T conic d.
struct SplatGeometry { mean: vec2f, conic_ab: u32, conic_c_opacity: u32 }

// rgb_opacity, vec2u: x = half2(r, g), y = half2(b, log2(min(opacity, 255/256))). Only written for splats that cover
// at least one tile.

// visible: bit (splat & 31) of word (splat >> 5).  clamped: one byte per splat, byte (splat & 3) of word (splat >> 2),
// bit c = channel c was clamped (shColor in common/sh_rest.wgsl; only valid where rgb_opacity is).
// cov2d_depth: 5 floats = filtered covariance xx, xy, yy, view depth, max-transmittance flag (0 or 1).
// ranges: begin and end of each tile as separate words, because writing one component of a vec2u may touch the other.

const CONIC_LOG2_SCALE = -0.7213475204444817;  // -0.5 * log2(e)

// Negated log2-scaled conic (positive definite) and opacity.
fn negatedConicOpacity(s: SplatGeometry) -> vec4f {
  return vec4f(-unpack2x16float(s.conic_ab), unpack2x16float(s.conic_c_opacity) * vec2f(-1.0, 1.0));
}
