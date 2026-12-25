// Layout of the per-splat buffers in RasterFrame (splat = view * count + gaussian).
#ifndef RASTER_TYPES_GLSL
#define RASTER_TYPES_GLSL

// means_conic_opacity, 16 bytes (upstream Mean2DConicOpacity). mean: pixel coordinates, pixel centres at integers.
// conic_ab = half2(k * xx, k * xy), conic_c_opacity = half2(k * yy, opacity) with k = -0.5 * log2(e) and opacity =
// sigmoid(raw) * sqrt(det unfiltered / det filtered). log2(alpha at pixel) = min-clamped log2(opacity) + d^T conic d.
struct SplatGeometry { vec2 mean; uint conic_ab, conic_c_opacity; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer SplatGeometryRef { SplatGeometry v[]; };

// rgb_opacity, uvec2: x = half2(r, g), y = half2(b, log2(min(opacity, 255/256))). Only written for splats that cover
// at least one tile.

// visible: bit (splat & 31) of uint (splat >> 5).  clamped: one uint8 per splat, bit c = channel c was clamped
// (shColor in common/gaussian.glsl; only valid where rgb_opacity is).
// cov2d_depth: float[5] = filtered covariance xx, xy, yy, view depth, max-transmittance flag (0 or 1).

const float CONIC_LOG2_SCALE = -0.7213475204444817;  // -0.5 * log2(e)

bool splatVisible(U32 visible, uint splat) { return ((visible.v[splat >> 5] >> (splat & 31u)) & 1u) != 0u; }

// Negated log2-scaled conic (positive definite) and opacity.
vec4 negatedConicOpacity(SplatGeometry s) {
  return vec4(-unpackHalf2x16(s.conic_ab), unpackHalf2x16(s.conic_c_opacity) * vec2(-1, 1));
}
#endif
