// Body of backward.comp (any GPU) and backward_subgroup.comp (SUBGROUP, needs clustered adds and full subgroups of 16
// or more). Gradients of the blended image with respect to every splat, one workgroup per tile. Replays the forward
// blend front to back; the colour behind splat i is (final colour - colour up to and including i) / transmittance after
// i, so no checkpoints are needed. Pixel terms of BATCH splats at a time go through shared memory and are summed over
// spans of BATCH pixels of a row, then over the tile. Shared memory limits how many tiles a GPU core keeps in flight
// while others wait at a barrier: keeping it small matters more than the number of barriers.
#include "common/atomic_float.glsl"
#include "common/gaussian.glsl"
#include "raster/params.glsl"
#define ROUND 32u
#ifdef SUBGROUP
#define FLAT_WORKGROUP
#endif
#include "raster/tile_blend.glsl"
layout(constant_id = 0) const uint ABS_GRAD = 0u;
layout(constant_id = 1) const uint STATS = 0u;

const uint BATCH = 8u, SPANS = 128u / BATCH, TERMS = 11u;
shared uint s_splat[ROUND];
// Pixel values are halves and keep the scale of pixel_grad, which suits that range; the sums are scaled at the end.
shared uvec2 s_dlp[128];         // dL/dcolour of each pixel, as in pixel_grad
// Per splat and pixel: half2(dL/dlog2(alpha) / ln 2, blending weight). Without SUBGROUP reused for the span sums.
#ifdef SUBGROUP
shared uint s_term[BATCH * 128u];
#else
shared uint s_term[TERMS * 128u];
#endif
shared uint s_hit[BATCH];
shared uint s_live[2];

void addGradient(AF32 grads, AF32 grads_abs, uint splat, uint t, float sum, float log2_opacity) {
  if (t < 2u || t > 8u) sum *= 2.0 * LN2;
  else if (t < 5u) sum *= -0.5;
  else if (t == 8u) sum *= exp2(-log2_opacity);
  sum *= p.inv_grad_scale;
  if (sum == 0.0) return;
  if (t < 9u) {
    ATOMIC_ADD_F(grads.v[splat * 10u + t], sum);
  } else {
    ATOMIC_ADD_F(grads_abs.v[splat * 2u + t - 9u], sum);
  }
}

void main() {
  uint id = gl_LocalInvocationIndex, view = gl_WorkGroupID.z;
  uvec2 local = uvec2(id & 15u, id >> 4), corner = gl_WorkGroupID.xy * uvec2(TILE_W, TILE_H), pix = corner + local;
  vec2 l = vec2(local), origin = vec2(corner);
#ifdef SUBGROUP
  uint lane = gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID;  // clusters are runs of consecutive lanes
#else
  uint lane = id;
#endif
  uvec2 range = p.ranges.v[(view * p.tiles_y + gl_WorkGroupID.y) * p.tiles_x + gl_WorkGroupID.x];
  uint n = range.y - range.x;
  if (n == 0u) return;
  AF32 grads = AF32(p.grads), grads_abs = AF32(p.grads_abs);
  bool live = pix.x < p.width && pix.y < p.height;
  vec3 dlp = vec3(0);
  uvec2 dlp_bits = uvec2(0);
  float rest = 0.0;  // dL/dcolour . colour not yet blended, background included
  if (live) {
    uint at = (view * p.height + pix.y) * p.width + pix.x;
    dlp_bits = p.pixel_grad.v[at];
    dlp = vec3(unpackHalf2x16(dlp_bits.x), unpackHalf2x16(dlp_bits.y).x);
    rest = dot(dlp, p.total.v[at]);
  }
  s_dlp[id] = dlp_bits;
  if (id < BATCH) s_hit[id] = 0u;
  if (id < 2u) s_live[id] = 0u;
  float T = 1.0;
  uint turn = 0u;
  for (uint first = 0u; first < n; first += ROUND) {
    if (id < ROUND && first + id < n) {
      uint splat = p.pair_splat.v[range.x + first + id];
      fetchSplat(id, splat, origin);
      s_splat[id] = splat;
    }
    barrier();
    uint m = min(ROUND, n - first);
    for (uint b = 0u; b < m; b += BATCH, turn ^= 1u) {
      uint size = min(BATCH, m - b);
      // Everything is loaded and evaluated before the sequential part: one wait for shared memory instead of BATCH.
      float powers[BATCH];
      float colors[BATCH];  // dL/dcolour . colour
      [[unroll]] for (uint k = 0u; k < BATCH; ++k) {
        powers[k] = splatPower(b + k, l);
        colors[k] = dot(dlp, s_rgb[b + k]);
      }
      [[unroll]] for (uint k = 0u; k < BATCH; ++k) {
        vec2 term = vec2(0);
        live = live && !stopsAt(b + k, T);
        if (live && k < size && powers[k] >= MIN_ALPHA_LOG2) {
          float weight = T * exp2(powers[k]);
          if (STATS != 0u && T > p.transmittance_gate) atomicOr(s_hit[k], 1u);
          rest -= weight * colors[k];
          T -= weight;
          term = vec2(weight * (colors[k] - rest / T), weight);
        }
        s_term[k * 128u + id] = packHalf2x16(term);
      }
      if (live) s_live[turn] = 1u;
      barrier();

      uint k = lane / SPANS, j = b + k, start = (lane % SPANS) * BATCH;
      float sums[TERMS];
      [[unroll]] for (uint t = 0u; t < TERMS; ++t) sums[t] = 0.0;
      if (k < size) {
        vec4 f = s_factor[j];
        vec3 q = -vec3(f.x * f.x, f.x * f.y, f.y * f.y + f.z * f.z);  // the conic that splatPower evaluates
        vec2 d = s_offset[j] - vec2(start & 15u, start >> 4);
        vec3 moments = vec3(0), color = vec3(0);  // sums of term, term * d.x, term * d.x^2; d.y is constant
        vec2 absolute = vec2(0);
        [[unroll]] for (uint x = 0u; x < BATCH; ++x) {
          vec2 term = unpackHalf2x16(s_term[k * 128u + start + x]);
          uvec2 g = s_dlp[start + x];
          float dx = d.x - float(x), tx = term.x * dx;
          moments += vec3(term.x, tx, tx * dx);
          color += term.y * vec3(unpackHalf2x16(g.x), unpackHalf2x16(g.y).x);
          if (ABS_GRAD != 0u) absolute += abs(term.x * (q.xy * dx + q.yz * d.y));
        }
        sums[0] = q.x * moments.y + q.y * d.y * moments.x;
        sums[1] = q.y * moments.y + q.z * d.y * moments.x;
        sums[2] = moments.z;
        sums[3] = moments.y * d.y;
        sums[4] = moments.x * d.y * d.y;
        sums[5] = color.x;
        sums[6] = color.y;
        sums[7] = color.z;
        sums[8] = moments.x;
        sums[9] = absolute.x;
        sums[10] = absolute.y;
      }
      const uint used = ABS_GRAD != 0u ? TERMS : 9u;
#ifdef SUBGROUP
      vec4 s0 = subgroupClusteredAdd(vec4(sums[0], sums[1], sums[2], sums[3]), SPANS);
      vec4 s1 = subgroupClusteredAdd(vec4(sums[4], sums[5], sums[6], sums[7]), SPANS);
      vec3 s2 = ABS_GRAD != 0u ? subgroupClusteredAdd(vec3(sums[8], sums[9], sums[10]), SPANS)
                               : vec3(subgroupClusteredAdd(sums[8], SPANS), 0, 0);
      uint t = lane % SPANS;
      if (k < size && t < used)
        addGradient(grads, grads_abs, s_splat[j], t, t < 4u ? s0[t] : t < 8u ? s1[t - 4u] : s2[t - 8u], s_factor[j].w);
#else
      barrier();
      [[unroll]] for (uint t = 0u; t < TERMS; ++t) s_term[id * TERMS + t] = floatBitsToUint(sums[t]);
      barrier();
      for (uint e = id; e < size * used; e += 128u) {
        uint slot = e / used, t = e % used;
        float sum = 0.0;
        [[unroll]] for (uint span = 0u; span < SPANS; ++span)
          sum += uintBitsToFloat(s_term[(slot * SPANS + span) * TERMS + t]);
        addGradient(grads, grads_abs, s_splat[b + slot], t, sum, s_factor[b + slot].w);
      }
#endif
      if (STATS != 0u && id < size && s_hit[id] != 0u) {
        p.cov2d.v[s_splat[b + id] * 5u + 4u] = 1.0;
        s_hit[id] = 0u;
      }
      bool any_live = s_live[turn] != 0u;
      if (id == 0u) s_live[turn ^ 1u] = 0u;
      barrier();
      if (!any_live) return;
    }
  }
}
