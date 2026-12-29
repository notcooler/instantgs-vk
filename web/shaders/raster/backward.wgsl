#include "common/atomic_float.wgsl"
#include "common/gaussian.wgsl"
#include "raster/tile_blend.wgsl"
// Port of the portable path of shaders/raster/backward.glsl. Gradients of the blended image with respect to every
// splat, one workgroup per tile. Replays the forward blend front to back; the colour behind splat i is (final colour -
// colour up to and including i) / transmittance after i, so no checkpoints are needed. Pixel terms of BATCH splats at a
// time go through shared memory and are summed over spans of BATCH pixels of a row, then over the tile. Shared memory
// limits how many tiles a GPU core keeps in flight while others wait at a barrier: keeping it small matters more than
// the number of barriers.
@id(0) override ABS_GRAD: u32 = 0u;
@id(1) override STATS: u32 = 0u;
const ROUND = 32u;
const BATCH = 8u;
const SPANS = 128u / BATCH;
const TERMS = 11u;
var<workgroup> s_splat: array<u32, ROUND>;
// Pixel values are halves and keep the scale of pixel_grad, which suits that range; the sums are scaled at the end.
var<workgroup> s_dlp: array<vec2u, 128>;  // dL/dcolour of each pixel, as in pixel_grad
// Per splat and pixel: half2(dL/dlog2(alpha) / ln 2, blending weight). Reused for the span sums.
var<workgroup> s_term: array<u32, TERMS * 128u>;
#if STATS
var<workgroup> s_hit: array<atomic<u32>, BATCH>;
#endif
var<workgroup> s_live: u32;

fn addGradient(splat: u32, t: u32, tile_sum: f32, log2_opacity: f32) {
  var sum = tile_sum;
  if (t < 2u || t > 8u) { sum *= 2.0 * LN2; }
  else if (t < 5u) { sum *= -0.5; }
  else if (t == 8u) { sum *= exp2(-log2_opacity); }
  sum *= p.inv_grad_scale;
#if ABS_GRAD
  if (t >= 9u) {
    atomicAddF(&grads_abs[splat * 2u + t - 9u], sum);
    return;
  }
#endif
  atomicAddF(&grads[splat * 10u + t], sum);
}

@compute @workgroup_size(16, 8)
fn main(@builtin(local_invocation_index) id: u32, @builtin(workgroup_id) group: vec3u) {
  let view = group.z;
  let local = vec2u(id & 15u, id >> 4u); let corner = group.xy * vec2u(u32(TILE_W), u32(TILE_H));
  let pix = corner + local;
  let l = vec2f(local); let origin = vec2f(corner);
  let tile = (view * p.tiles_y + group.y) * p.tiles_x + group.x;
  let begin = ranges[tile * 2u];
  let n = ranges[tile * 2u + 1u] - begin;
  if (n == 0u) { return; }
  var live = pix.x < p.width && pix.y < p.height;
  var dlp = vec3f(0.0);
  var dlp_bits = vec2u(0u);
  var rest = 0.0;  // dL/dcolour . colour not yet blended, background included
  if (live) {
    let at = (view * p.height + pix.y) * p.width + pix.x;
    dlp_bits = pixel_grad[at];
    dlp = vec3f(unpack2x16float(dlp_bits.x), unpack2x16float(dlp_bits.y).x);
    rest = dot(dlp, total[at]);
  }
  s_dlp[id] = dlp_bits;
  // The span of BATCH pixels that this invocation sums, of splat `mine` of each batch.
  let mine = id / SPANS; let start = (id % SPANS) * BATCH;
  let span_corner = vec2f(vec2u(start & 15u, start >> 4u));
  var T = 1.0;
  for (var first = 0u; first < n; first += ROUND) {
    if (id < ROUND && first + id < n) {
      let splat = pair_splat[begin + first + id];
      fetchSplat(id, splat, origin);
      s_splat[id] = splat;
    }
    workgroupBarrier();
    let m = min(ROUND, n - first);
    for (var b = 0u; b < m; b += BATCH) {
      let size = min(BATCH, m - b);
      // Everything is loaded and evaluated before the sequential part: one wait for shared memory instead of BATCH.
      var powers: array<f32, BATCH>;
      var colors: array<f32, BATCH>;  // dL/dcolour . colour
      for (var k = 0u; k < BATCH; k++) {
        powers[k] = splatPower(b + k, l);
        colors[k] = dot(dlp, s_rgb[b + k]);
      }
      for (var k = 0u; k < BATCH; k++) {
        var term = vec2f(0.0);
        live = live && !stopsAt(b + k, T);
        if (live && k < size && powers[k] >= MIN_ALPHA_LOG2) {
          let weight = T * exp2(powers[k]);
#if STATS
          if (T > p.transmittance_gate) { atomicOr(&s_hit[k], 1u); }
#endif
          rest -= weight * colors[k];
          T -= weight;
          term = vec2f(weight * (colors[k] - rest / T), weight);
        }
        s_term[k * 128u + id] = pack2x16float(term);
      }
      if (live) { s_live = 1u; }
      let any_live = workgroupUniformLoad(&s_live) != 0u;  // a barrier before and after the load
      if (id == 0u) { s_live = 0u; }

      let j = b + mine;
      var s0 = vec4f(0.0); var s1 = vec4f(0.0); var s2 = vec3f(0.0);  // the TERMS sums
      if (mine < size) {
        let f = s_factor[j];
        let q = -vec3f(f.x * f.x, f.x * f.y, f.y * f.y + f.z * f.z);  // the conic that splatPower evaluates
        let d = s_offset[j] - span_corner;
        var moments = vec3f(0.0); var rgb = vec3f(0.0);  // sums of term, term * d.x, term * d.x^2; d.y is constant
        var absolute = vec2f(0.0);
        for (var x = 0u; x < BATCH; x++) {
          let term = unpack2x16float(s_term[mine * 128u + start + x]);
          let g = s_dlp[start + x];
          let dx = d.x - f32(x); let tx = term.x * dx;
          moments += vec3f(term.x, tx, tx * dx);
          rgb += term.y * vec3f(unpack2x16float(g.x), unpack2x16float(g.y).x);
#if ABS_GRAD
          absolute += abs(term.x * (q.xy * dx + q.yz * d.y));
#endif
        }
        s0 = vec4f(q.x * moments.y + q.y * d.y * moments.x, q.y * moments.y + q.z * d.y * moments.x,
                   moments.z, moments.y * d.y);
        s1 = vec4f(moments.x * d.y * d.y, rgb);
        s2 = vec3f(moments.x, absolute);
      }
      workgroupBarrier();
      let o = id * TERMS;
      s_term[o] = bitcast<u32>(s0.x);
      s_term[o + 1u] = bitcast<u32>(s0.y);
      s_term[o + 2u] = bitcast<u32>(s0.z);
      s_term[o + 3u] = bitcast<u32>(s0.w);
      s_term[o + 4u] = bitcast<u32>(s1.x);
      s_term[o + 5u] = bitcast<u32>(s1.y);
      s_term[o + 6u] = bitcast<u32>(s1.z);
      s_term[o + 7u] = bitcast<u32>(s1.w);
      s_term[o + 8u] = bitcast<u32>(s2.x);
#if ABS_GRAD
      s_term[o + 9u] = bitcast<u32>(s2.y);
      s_term[o + 10u] = bitcast<u32>(s2.z);
      const used = TERMS;
#else
      const used = 9u;
#endif
      workgroupBarrier();
      for (var e = id; e < size * used; e += 128u) {
        let slot = e / used; let t = e % used;
        var sum = 0.0;
        for (var span = 0u; span < SPANS; span++) {
          sum += bitcast<f32>(s_term[(slot * SPANS + span) * TERMS + t]);
        }
        addGradient(s_splat[b + slot], t, sum, s_factor[b + slot].w);
      }
#if STATS
      if (id < size && atomicLoad(&s_hit[id]) != 0u) {
        cov2d[s_splat[b + id] * 5u + 4u] = 1.0;
        atomicStore(&s_hit[id], 0u);
      }
#endif
      if (!any_live) { return; }
      workgroupBarrier();
    }
  }
}
