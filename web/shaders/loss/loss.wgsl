#include "common/base.wgsl"
#include "common/atomic_float.wgsl"
// Gradient of  l1 * mean|x-y| + dssim * (1 - mean SSIM) + l2 * mean (x-y)^2  for one view, SSIM with a separable 3-tap
// window and zero padding. One workgroup writes a 16x16 block and reads a 2-pixel halo.
@id(0) override WRITE_LOSS: u32 = 0u;

params {
  color: [vec2u]  target: [u32]  grad: [vec2u]
  loss: [u32]                    // null without WRITE_LOSS
  width: i32  height: i32
  c1: f32  c2: f32  l1: f32  dssim: f32  l2: f32  grad_scale: f32
}

const EDGE = 0.307801329123;
const CENTER = 0.384397341753;
const RATIO = CENTER / EDGE;
const EDGE_SQ = EDGE * EDGE;
const B = 16;      // output extent
const D = B + 2;   // of the derivatives
const S = B + 4;   // of the samples

var<workgroup> s_image: array<vec3f, S * S>;
var<workgroup> s_target: array<vec3f, S * S>;
// Pullbacks of half the SSIM to the window sums (upstream's scaling: the factor 2 is in the weight).
var<workgroup> s_dmu: array<vec3f, D * D>;
var<workgroup> s_dvar: array<vec3f, D * D>;
var<workgroup> s_dcov: array<vec3f, D * D>;
#if WRITE_LOSS
var<workgroup> s_loss: array<f32, B * B>;
#endif

fn tapWeight(k: i32) -> f32 { return select(1.0, RATIO, k == 1); }
fn inside(q: vec2i, size: vec2i) -> bool { return all(q >= vec2i(0)) && all(q < size); }

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) local: vec3u,
        @builtin(local_invocation_index) index: u32) {
  let base = vec2i(group.xy) * B;
  let size = vec2i(p.width, p.height);
  let lane = i32(index);

  for (var i = lane; i < S * S; i += B * B) {
    let q = base + vec2i(i % S, i / S) - 2;
    var x = vec3f(0.0); var y = vec3f(0.0);
    if (inside(q, size)) {
      let at = u32(q.y) * u32(size.x) + u32(q.x);
      let c = color[at];
      x = vec3f(unpack2x16float(c.x), unpack2x16float(c.y).x);
      y = unpack4x8unorm(target[at]).rgb;
    }
    s_image[i] = x;
    s_target[i] = y;
  }
  workgroupBarrier();

  let c2 = p.c2 / EDGE_SQ;
  for (var i = lane; i < D * D; i += B * B) {
    let l = vec2i(i % D, i / D);
    let q = base + l - 1;
    var dmu = vec3f(0.0); var dvar = vec3f(0.0); var dcov = vec3f(0.0);
#if WRITE_LOSS
    var pixel_loss = 0.0;
#endif
    if (inside(q, size)) {
      var sx = vec3f(0.0); var sy = vec3f(0.0); var sxx = vec3f(0.0); var syy = vec3f(0.0); var sxy = vec3f(0.0);
      for (var v = 0; v < 3; v++) {
        for (var u = 0; u < 3; u++) {
          let at = (l.y + v) * S + l.x + u;
          let w = tapWeight(u) * tapWeight(v);
          let x = s_image[at]; let y = s_target[at]; let wx = w * x; let wy = w * y;
          sx += wx; sy += wy; sxx += wx * x; syy += wy * y; sxy += wx * y;
        }
      }
      let mu1 = EDGE_SQ * sx; let mu2 = EDGE_SQ * sy;
      let cn = 2.0 * mu1 * mu2 + p.c1;
      let dn = 2.0 * (sxy - mu1 * sy) + c2;
      let a = mu1 * mu1 + mu2 * mu2 + p.c1;
      let b = (sxx - mu1 * sx) + (syy - mu2 * sy) + c2;
      let inv_ab = 1.0 / (a * b);
      let ratio = cn * dn * inv_ab * inv_ab;
      dmu = mu2 * (EDGE_SQ * dn - cn) * inv_ab - mu1 * ratio * (EDGE_SQ * b - a);
      dvar = -ratio * a;
      dcov = cn * inv_ab;
#if WRITE_LOSS
      let at = (l.y + 1) * S + l.x + 1;
      let diff = s_image[at] - s_target[at];
      let value = p.dssim * (1.0 - cn * dn * inv_ab) + p.l1 * abs(diff) + p.l2 * diff * diff;
      pixel_loss = value.x + value.y + value.z;
#endif
    }
#if WRITE_LOSS
    if (inside(l - 1, vec2i(B))) { s_loss[(l.y - 1) * B + l.x - 1] = pixel_loss; }
#endif
    s_dmu[i] = dmu;
    s_dvar[i] = dvar;
    s_dcov[i] = dcov;
  }
  workgroupBarrier();

  let inv_count = 1.0 / (3.0 * f32(size.x) * f32(size.y));
  let l = vec2i(local.xy); let q = base + l;
  if (all(q < size)) {
    var fmu = vec3f(0.0); var fvar = vec3f(0.0); var fcov = vec3f(0.0);
    for (var v = 0; v < 3; v++) {
      for (var u = 0; u < 3; u++) {
        let at = (l.y + v) * D + l.x + u;
        let w = tapWeight(u) * tapWeight(v);
        fmu += w * s_dmu[at]; fvar += w * s_dvar[at]; fcov += w * s_dcov[at];
      }
    }
    let at = (l.y + 2) * S + l.x + 2;
    let x = s_image[at]; let y = s_target[at]; let diff = x - y;
    var g = -2.0 * p.dssim * (fmu + x * fvar + y * fcov) + 2.0 * p.l2 * diff;
    if (p.l1 != 0.0) { g += p.l1 * sign(diff); }
    g *= inv_count * p.grad_scale;
    grad[u32(q.y) * u32(size.x) + u32(q.x)] = vec2u(packHalf(g.rg), packHalf(vec2f(g.b, 0.0)));
  }
#if WRITE_LOSS
  if (lane == 0) {
    var sum = 0.0;
    for (var i = 0; i < B * B; i++) { sum += s_loss[i]; }
    atomicAddF(&loss[0], sum * inv_count);
  }
#endif
}
