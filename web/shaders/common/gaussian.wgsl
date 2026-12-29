#include "common/base.wgsl"
#include "common/scene.wgsl"
// Port of shaders/common/gaussian.glsl: activations, SH basis, projection and their backward counterparts. The part that
// reads the SH values is in common/sh_rest.wgsl.
const LOG2E = 1.4426950408889634;
const LN2 = 0.6931471805599453;
const SH_C0 = 0.28209479177387814;
const NEAR_PLANE = 0.2;
const FRUSTUM_GUARD = 1.3;
const FILTER_VARIANCE = 0.1;
const MIN_ALPHA_LOG2 = -8.0;       // a splat contributes to a pixel only if log2(alpha) >= this
const MAX_ALPHA = 255.0 / 256.0;
const ROTATION_NORM2_FLOOR = 1.0e-24;

fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn logit(y: f32) -> f32 { return log(y / (1.0 - y)); }
fn activateScale(raw: vec3f) -> vec3f { return exp(raw); }
fn rotationInverseNorm(raw: vec4f) -> f32 { return inverseSqrt(max(dot(raw, raw), ROTATION_NORM2_FLOOR)); }
fn activateRotation(raw: vec4f) -> vec4f { return raw * rotationInverseNorm(raw); }

// q = (r, x, y, z), normalized. m[i] is ROW i of the rotation matrix (upstream convention).
fn quatToRotation(q: vec4f) -> mat3x3f {
  let r = q.x; let x = q.y; let y = q.z; let z = q.w;
  return mat3x3f(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - r * z), 2.0 * (x * z + r * y),
                 2.0 * (x * y + r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - r * x),
                 2.0 * (x * z - r * y), 2.0 * (y * z + r * x), 1.0 - 2.0 * (x * x + y * y));
}

// g is upstream's grad_transposed: g[k][i] = dL/dm[i][k] for m of quatToRotation.
fn quatToRotationBackward(q: vec4f, g: mat3x3f) -> vec4f {
  let r2 = 2.0 * q.x;
  let a2 = 2.0 * q.yzw;
  let sxy = g[1][0] + g[0][1]; let sxz = g[2][0] + g[0][2]; let syz = g[1][2] + g[2][1];
  let kxy = g[0][1] - g[1][0]; let kxz = g[2][0] - g[0][2]; let kyz = g[1][2] - g[2][1];
  return vec4f(a2.z * kxy + a2.y * kxz + a2.x * kyz,
               a2.y * sxy + a2.z * sxz + r2 * kyz - 4.0 * q.y * (g[2][2] + g[1][1]),
               a2.x * sxy + r2 * kxz + a2.z * syz - 4.0 * q.z * (g[2][2] + g[0][0]),
               r2 * kxy + a2.x * sxz + a2.y * syz - 4.0 * q.w * (g[1][1] + g[0][0]));
}

fn shRestCount(degree: i32) -> i32 { return (degree + 1) * (degree + 1) - 1; }

// Basis value of rest coefficient k (0..14) for the unit direction d.
fn shRestBasis(k: i32, d: vec3f) -> f32 {
  let xx = d.x * d.x; let yy = d.y * d.y; let zz = d.z * d.z;
  switch (k) {
    case 0: { return 0.4886025119029199 * -d.y; }
    case 1: { return 0.4886025119029199 * d.z; }
    case 2: { return 0.4886025119029199 * -d.x; }
    case 3: { return 1.0925484305920792 * d.x * d.y; }
    case 4: { return -1.0925484305920792 * d.y * d.z; }
    case 5: { return 0.31539156525252005 * (2.0 * zz - xx - yy); }
    case 6: { return -1.0925484305920792 * d.x * d.z; }
    case 7: { return 0.5462742152960396 * (xx - yy); }
    case 8: { return -0.5900435899266435 * d.y * (3.0 * xx - yy); }
    case 9: { return 2.890611442640554 * d.x * d.y * d.z; }
    case 10: { return -0.4570457994644658 * d.y * (4.0 * zz - xx - yy); }
    case 11: { return 0.3731763325901154 * d.z * (2.0 * zz - 3.0 * xx - 3.0 * yy); }
    case 12: { return -0.4570457994644658 * d.x * (4.0 * zz - xx - yy); }
    case 13: { return 1.445305721320277 * d.z * (xx - yy); }
    default: { return -0.5900435899266435 * d.x * (xx - 3.0 * yy); }
  }
}

// d(shRestBasis)/dd
fn shRestBasisGrad(k: i32, d: vec3f) -> vec3f {
  let xx = d.x * d.x; let yy = d.y * d.y; let zz = d.z * d.z;
  let xy = d.x * d.y; let yz = d.y * d.z; let xz = d.x * d.z;
  switch (k) {
    case 0: { return vec3f(0.0, -0.4886025119029199, 0.0); }
    case 1: { return vec3f(0.0, 0.0, 0.4886025119029199); }
    case 2: { return vec3f(-0.4886025119029199, 0.0, 0.0); }
    case 3: { return 1.0925484305920792 * vec3f(d.y, d.x, 0.0); }
    case 4: { return -1.0925484305920792 * vec3f(0.0, d.z, d.y); }
    case 5: { return 0.31539156525252005 * vec3f(-2.0 * d.x, -2.0 * d.y, 4.0 * d.z); }
    case 6: { return -1.0925484305920792 * vec3f(d.z, 0.0, d.x); }
    case 7: { return 0.5462742152960396 * vec3f(2.0 * d.x, -2.0 * d.y, 0.0); }
    case 8: { return -0.5900435899266435 * vec3f(6.0 * xy, 3.0 * (xx - yy), 0.0); }
    case 9: { return 2.890611442640554 * vec3f(yz, xz, xy); }
    case 10: { return -0.4570457994644658 * vec3f(-2.0 * xy, 4.0 * zz - xx - 3.0 * yy, 8.0 * yz); }
    case 11: { return 0.3731763325901154 * vec3f(-6.0 * xz, -6.0 * yz, 3.0 * (2.0 * zz - xx - yy)); }
    case 12: { return -0.4570457994644658 * vec3f(4.0 * zz - 3.0 * xx - yy, -2.0 * xy, 8.0 * xz); }
    case 13: { return 1.445305721320277 * vec3f(2.0 * xz, -2.0 * yz, xx - yy); }
    default: { return -0.5900435899266435 * vec3f(3.0 * (xx - yy), -6.0 * xy, 0.0); }
  }
}

// Zeroes the channels that shColor clamped.
fn maskClamped(dL_drgb: vec3f, clamp_bits: u32) -> vec3f {
  return select(dL_drgb, vec3f(0.0), (vec3u(clamp_bits) & vec3u(1u, 2u, 4u)) != vec3u(0u));
}

struct Intrinsics { lim: vec2f, focal: vec2f }
fn intrinsicsOf(c: GpuCamera) -> Intrinsics {
  let t = vec2f(c.tan_fovx, c.tan_fovy);
  return Intrinsics(FRUSTUM_GUARD * t, vec2f(f32(c.width), f32(c.height)) / (2.0 * t));
}

struct ProjectedCov { T0: vec3f, T1: vec3f, u0: vec3f, u1: vec3f }  // covariance = (u0.u0, u0.u1, u1.u1), unfiltered

fn projectAxis(scale: vec3f, R: mat3x3f, axis: vec3f) -> vec3f {
  return scale * (R[0] * axis.x + R[1] * axis.y + R[2] * axis.z);
}

// t: camera-space mean with the ratios clamped (clampedMean).
fn projectCov(t: vec3f, inv_z: f32, k: Intrinsics, scale: vec3f, R: mat3x3f, view: mat4x4f) -> ProjectedCov {
  let J00 = k.focal.x * inv_z; let J02 = -(k.focal.x * t.x) * (inv_z * inv_z);
  let J11 = k.focal.y * inv_z; let J12 = -(k.focal.y * t.y) * (inv_z * inv_z);
  let r0 = vec3f(view[0][0], view[1][0], view[2][0]);
  let r1 = vec3f(view[0][1], view[1][1], view[2][1]);
  let r2 = vec3f(view[0][2], view[1][2], view[2][2]);
  let T0 = r0 * J00 + r2 * J02;
  let T1 = r1 * J11 + r2 * J12;
  return ProjectedCov(T0, T1, projectAxis(scale, R, T0), projectAxis(scale, R, T1));
}
fn covEntries(p: ProjectedCov) -> vec3f { return vec3f(dot(p.u0, p.u0), dot(p.u0, p.u1), dot(p.u1, p.u1)); }

fn clampedMean(p_view: vec3f, inv_z: f32, k: Intrinsics) -> vec3f {
  return vec3f(clamp(p_view.xy * inv_z, -k.lim, k.lim) * p_view.z, p_view.z);
}

// The densification statistics use lengths of mean gradients in NDC units; ProjGrad.mean and grads_abs are per pixel.
fn ndcMeanGrad(dL_dpixel: vec2f, c: GpuCamera) -> vec2f {
  return dL_dpixel * 0.5 * vec2f(f32(c.width), f32(c.height));
}

// Chain rule from one view's ProjGrad to the world-space mean (returned) and to grad_sr (ACCUMULATED).
fn projectionBackward(g: ProjGrad, mean: vec3f, scale: vec3f, R: mat3x3f, cam: GpuCamera,
                      grad_sr: ptr<function, mat3x3f>) -> vec3f {
  let k = intrinsicsOf(cam);
  let pv = (cam.view * vec4f(mean, 1.0)).xyz;
  let inv_z = 1.0 / pv.z;
  let ratios = pv.xy * inv_z;
  let t = clampedMean(pv, inv_z, k);
  let inside = select(vec2f(1.0), vec2f(0.0), abs(ratios) > k.lim);
  let pc = projectCov(t, inv_z, k, scale, R, cam.view);
  let cov = covEntries(pc);
  let a = cov.x + FILTER_VARIANCE; let b = cov.y; let c = cov.z + FILTER_VARIANCE;
  let den = a * c - b * b;
  let inv2 = 1.0 / (den * den + 1.0e-7);
  let res = den - a * c;
  let da = inv2 * (-c * c * g.conic.x + 2.0 * b * c * g.conic.y + res * g.conic.z);
  let dc = inv2 * (-a * a * g.conic.z + 2.0 * a * b * g.conic.y + res * g.conic.x);
  let db = 2.0 * inv2 * (b * c * g.conic.x - (den + 2.0 * b * b) * g.conic.y + a * b * g.conic.z);
  let du0 = 2.0 * da * pc.u0 + db * pc.u1;
  let du1 = 2.0 * dc * pc.u1 + db * pc.u0;
  *grad_sr += mat3x3f(du0 * pc.T0.x + du1 * pc.T1.x, du0 * pc.T0.y + du1 * pc.T1.y, du0 * pc.T0.z + du1 * pc.T1.z);
  let depth_axis = projectAxis(scale, R, vec3f(cam.view[0][2], cam.view[1][2], cam.view[2][2]));
  let dJ = vec2f(dot(depth_axis, du0), dot(depth_axis, du1));
  let dt = -inside * k.focal * (inv_z * inv_z) * dJ + g.mean * k.focal * inv_z;
  let radial = cov.x * da + cov.y * db + cov.z * dc;
  let dz = -2.0 * inv_z * radial - dot(ratios, dt);
  return transpose(mat3x3f(cam.view[0].xyz, cam.view[1].xyz, cam.view[2].xyz)) * vec3f(dt, dz);
}

struct ScaleRotationGrad { log_scale: vec3f, rotation: vec4f }
// grad_sr summed over views -> gradients of the RAW (log) scale and of the RAW (unnormalized) quaternion.
fn scaleRotationGrad(scale: vec3f, rotation_raw: vec4f, R: mat3x3f, grad_sr: mat3x3f) -> ScaleRotationGrad {
  let Rt = transpose(R);
  let Mt = transpose(grad_sr);
  let dRt = mat3x3f(Mt[0] * scale.x, Mt[1] * scale.y, Mt[2] * scale.z);
  let inv = rotationInverseNorm(rotation_raw);
  let q = rotation_raw * inv;
  let gq = quatToRotationBackward(q, dRt);
  let along = select(dot(gq, q), 0.0, dot(rotation_raw, rotation_raw) < ROTATION_NORM2_FLOOR);
  return ScaleRotationGrad(vec3f(dot(Rt[0], dRt[0]), dot(Rt[1], dRt[1]), dot(Rt[2], dRt[2])), (gq - q * along) * inv);
}
