// Gaussian activations, SH colour, projection and their backward counterparts (upstream common/gaussian.cuh,
// rasterizer/projection.cuh, backward_step.cu). Include after base.glsl and scene.glsl.
// Declare the parameter block that holds the F32 passed here WITHOUT `readonly` (its members inherit the qualifier and
// cannot be passed to functions; qualifying the function parameters breaks glslc -O).
#ifndef COMMON_GAUSSIAN_GLSL
#define COMMON_GAUSSIAN_GLSL

const float LOG2E = 1.4426950408889634;
const float LN2 = 0.6931471805599453;
const float SH_C0 = 0.28209479177387814;
const float NEAR_PLANE = 0.2;
const float FRUSTUM_GUARD = 1.3;
const float FILTER_VARIANCE = 0.1;
const float MIN_ALPHA_LOG2 = -8.0;       // a splat contributes to a pixel only if log2(alpha) >= this
const float MAX_ALPHA = 255.0 / 256.0;
const float ROTATION_NORM2_FLOOR = 1.0e-24;

float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float logit(float y) { return log(y / (1.0 - y)); }
vec3 activateScale(vec3 raw) { return exp(raw); }
float rotationInverseNorm(vec4 raw) { return inversesqrt(max(dot(raw, raw), ROTATION_NORM2_FLOOR)); }
vec4 activateRotation(vec4 raw) { return raw * rotationInverseNorm(raw); }

// q = (r, x, y, z), normalized. m[i] is ROW i of the rotation matrix (upstream convention): the local axis k in world
// space is vec3(m[0][k], m[1][k], m[2][k]).
mat3 quatToRotation(vec4 q) {
  float r = q.x, x = q.y, y = q.z, z = q.w;
  return mat3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - r * z), 2.0 * (x * z + r * y),
              2.0 * (x * y + r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - r * x),
              2.0 * (x * z - r * y), 2.0 * (y * z + r * x), 1.0 - 2.0 * (x * x + y * y));
}

// g is upstream's grad_transposed: g[k][i] = dL/dm[i][k] for m of quatToRotation.
vec4 quatToRotationBackward(vec4 q, mat3 g) {
  float r2 = 2.0 * q.x;
  vec3 a2 = 2.0 * q.yzw;
  float sxy = g[1][0] + g[0][1], sxz = g[2][0] + g[0][2], syz = g[1][2] + g[2][1];
  float kxy = g[0][1] - g[1][0], kxz = g[2][0] - g[0][2], kyz = g[1][2] - g[2][1];
  return vec4(a2.z * kxy + a2.y * kxz + a2.x * kyz,
              a2.y * sxy + a2.z * sxz + r2 * kyz - 4.0 * q.y * (g[2][2] + g[1][1]),
              a2.x * sxy + r2 * kxz + a2.z * syz - 4.0 * q.z * (g[2][2] + g[0][0]),
              r2 * kxy + a2.x * sxz + a2.y * syz - 4.0 * q.w * (g[1][1] + g[0][0]));
}

#include "common/packed.glsl"

int shRestCount(int degree) { return (degree + 1) * (degree + 1) - 1; }

// Basis value of rest coefficient k (0..14) for the unit direction d.
float shRestBasis(int k, vec3 d) {
  float xx = d.x * d.x, yy = d.y * d.y, zz = d.z * d.z;
  switch (k) {
    case 0: return 0.4886025119029199 * -d.y;
    case 1: return 0.4886025119029199 * d.z;
    case 2: return 0.4886025119029199 * -d.x;
    case 3: return 1.0925484305920792 * d.x * d.y;
    case 4: return -1.0925484305920792 * d.y * d.z;
    case 5: return 0.31539156525252005 * (2.0 * zz - xx - yy);
    case 6: return -1.0925484305920792 * d.x * d.z;
    case 7: return 0.5462742152960396 * (xx - yy);
    case 8: return -0.5900435899266435 * d.y * (3.0 * xx - yy);
    case 9: return 2.890611442640554 * d.x * d.y * d.z;
    case 10: return -0.4570457994644658 * d.y * (4.0 * zz - xx - yy);
    case 11: return 0.3731763325901154 * d.z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
    case 12: return -0.4570457994644658 * d.x * (4.0 * zz - xx - yy);
    case 13: return 1.445305721320277 * d.z * (xx - yy);
    default: return -0.5900435899266435 * d.x * (xx - 3.0 * yy);
  }
}

// d(shRestBasis)/dd
vec3 shRestBasisGrad(int k, vec3 d) {
  float xx = d.x * d.x, yy = d.y * d.y, zz = d.z * d.z, xy = d.x * d.y, yz = d.y * d.z, xz = d.x * d.z;
  switch (k) {
    case 0: return vec3(0, -0.4886025119029199, 0);
    case 1: return vec3(0, 0, 0.4886025119029199);
    case 2: return vec3(-0.4886025119029199, 0, 0);
    case 3: return 1.0925484305920792 * vec3(d.y, d.x, 0);
    case 4: return -1.0925484305920792 * vec3(0, d.z, d.y);
    case 5: return 0.31539156525252005 * vec3(-2.0 * d.x, -2.0 * d.y, 4.0 * d.z);
    case 6: return -1.0925484305920792 * vec3(d.z, 0, d.x);
    case 7: return 0.5462742152960396 * vec3(2.0 * d.x, -2.0 * d.y, 0);
    case 8: return -0.5900435899266435 * vec3(6.0 * xy, 3.0 * (xx - yy), 0);
    case 9: return 2.890611442640554 * vec3(yz, xz, xy);
    case 10: return -0.4570457994644658 * vec3(-2.0 * xy, 4.0 * zz - xx - 3.0 * yy, 8.0 * yz);
    case 11: return 0.3731763325901154 * vec3(-6.0 * xz, -6.0 * yz, 3.0 * (2.0 * zz - xx - yy));
    case 12: return -0.4570457994644658 * vec3(4.0 * zz - 3.0 * xx - yy, -2.0 * xy, 8.0 * xz);
    case 13: return 1.445305721320277 * vec3(2.0 * xz, -2.0 * yz, xx - yy);
    default: return -0.5900435899266435 * vec3(3.0 * (xx - yy), -6.0 * xy, 0);
  }
}

vec3 shRestAt(F32 rest, uint gaussian, int k) {
  if (PACKED != 0u) return unpackRest(U32(rest), gaussian, k);
  uint i = gaussian * 45u + uint(k) * 3u;
  return vec3(rest.v[i], rest.v[i + 1u], rest.v[i + 2u]);
}

// Colour of a Gaussian at pos seen from campos. clamp_bits: bit c set if channel c was negative and clamped to 0.
vec3 shColor(vec3 dc, F32 rest, uint gaussian, int degree, vec3 pos, vec3 campos, out uint clamp_bits) {
  vec3 c = SH_C0 * dc;
  if (degree > 0) {
    vec3 d = pos - campos;
    d *= inversesqrt(dot(d, d));
    int n = shRestCount(degree);
    for (int k = 0; k < n; ++k) c += shRestBasis(k, d) * shRestAt(rest, gaussian, k);
  }
  c += 0.5;
  clamp_bits = (c.x < 0.0 ? 1u : 0u) | (c.y < 0.0 ? 2u : 0u) | (c.z < 0.0 ? 4u : 0u);
  return max(c, 0.0);
}

// Zeroes the channels that shColor clamped.
vec3 maskClamped(vec3 dL_drgb, uint clamp_bits) {
  return vec3((clamp_bits & 1u) != 0u ? 0.0 : dL_drgb.x, (clamp_bits & 2u) != 0u ? 0.0 : dL_drgb.y,
              (clamp_bits & 4u) != 0u ? 0.0 : dL_drgb.z);
}

// dL/dpos through the view direction of the SH colour (upstream computeColorFromSHPositionGradient). dL_drgb is
// already masked. The gradient of rest coefficient k itself is shRestBasis(k, dir) * dL_drgb, of DC SH_C0 * dL_drgb.
vec3 shPositionGrad(F32 rest, uint gaussian, int degree, vec3 pos, vec3 campos, vec3 dL_drgb) {
  vec3 d = pos - campos;
  float inv = inversesqrt(dot(d, d));
  d *= inv;
  vec3 g = vec3(0);
  int n = shRestCount(degree);
  for (int k = 0; k < n; ++k) g += shRestBasisGrad(k, d) * dot(shRestAt(rest, gaussian, k), dL_drgb);
  return inv * (g - dot(d, g) * d);
}

struct Intrinsics { vec2 lim, focal; };
Intrinsics intrinsicsOf(GpuCamera c) {
  vec2 t = vec2(c.tan_fovx, c.tan_fovy);
  return Intrinsics(FRUSTUM_GUARD * t, vec2(c.width, c.height) / (2.0 * t));
}

struct ProjectedCov { vec3 T0, T1, u0, u1; };  // covariance = (u0.u0, u0.u1, u1.u1), unfiltered

vec3 projectAxis(vec3 scale, mat3 R, vec3 axis) { return scale * (R[0] * axis.x + R[1] * axis.y + R[2] * axis.z); }

// t: camera-space mean with the ratios clamped (clampedMean).
ProjectedCov projectCov(vec3 t, float inv_z, Intrinsics k, vec3 scale, mat3 R, mat4 view) {
  float J00 = k.focal.x * inv_z, J02 = -(k.focal.x * t.x) * (inv_z * inv_z);
  float J11 = k.focal.y * inv_z, J12 = -(k.focal.y * t.y) * (inv_z * inv_z);
  vec3 r0 = vec3(view[0][0], view[1][0], view[2][0]), r1 = vec3(view[0][1], view[1][1], view[2][1]),
       r2 = vec3(view[0][2], view[1][2], view[2][2]);
  ProjectedCov p;
  p.T0 = r0 * J00 + r2 * J02;
  p.T1 = r1 * J11 + r2 * J12;
  p.u0 = projectAxis(scale, R, p.T0);
  p.u1 = projectAxis(scale, R, p.T1);
  return p;
}
vec3 covEntries(ProjectedCov p) { return vec3(dot(p.u0, p.u0), dot(p.u0, p.u1), dot(p.u1, p.u1)); }

vec3 clampedMean(vec3 p_view, float inv_z, Intrinsics k) {
  return vec3(clamp(p_view.xy * inv_z, -k.lim, k.lim) * p_view.z, p_view.z);
}

// Upstream keeps the mean gradient in NDC units (dL/dpixel * size / 2); its densification statistics and thresholds
// (lengths of the mean and abs-mean gradients) are in THESE units. ProjGrad.mean and grads_abs are per pixel.
vec2 ndcMeanGrad(vec2 dL_dpixel, GpuCamera c) { return dL_dpixel * 0.5 * vec2(c.width, c.height); }

// Chain rule from one view's ProjGrad to the world-space mean (returned) and to grad_sr (ACCUMULATED: upstream
// grad_scaled_rotation; pass the per-Gaussian sum over views to scaleRotationGrad). Port of computeCov2DBackward.
// ProjGrad.conic.y follows upstream: half the derivative with respect to the off-diagonal entry.
// The colour's position gradient (shPositionGrad) is separate.
vec3 projectionBackward(ProjGrad g, vec3 mean, vec3 scale, mat3 R, GpuCamera cam, inout mat3 grad_sr) {
  Intrinsics k = intrinsicsOf(cam);
  vec3 pv = (cam.view * vec4(mean, 1.0)).xyz;
  float inv_z = 1.0 / pv.z;
  vec2 ratios = pv.xy * inv_z;
  vec3 t = clampedMean(pv, inv_z, k);
  vec2 inside = vec2(abs(ratios.x) > k.lim.x ? 0.0 : 1.0, abs(ratios.y) > k.lim.y ? 0.0 : 1.0);
  ProjectedCov pc = projectCov(t, inv_z, k, scale, R, cam.view);
  vec3 cov = covEntries(pc);
  float a = cov.x + FILTER_VARIANCE, b = cov.y, c = cov.z + FILTER_VARIANCE;
  float den = a * c - b * b;
  float inv2 = 1.0 / (den * den + 1.0e-7);
  float res = den - a * c;
  float da = inv2 * (-c * c * g.conic.x + 2.0 * b * c * g.conic.y + res * g.conic.z);
  float dc = inv2 * (-a * a * g.conic.z + 2.0 * a * b * g.conic.y + res * g.conic.x);
  float db = 2.0 * inv2 * (b * c * g.conic.x - (den + 2.0 * b * b) * g.conic.y + a * b * g.conic.z);
  vec3 du0 = 2.0 * da * pc.u0 + db * pc.u1;
  vec3 du1 = 2.0 * dc * pc.u1 + db * pc.u0;
  for (int i = 0; i < 3; ++i) grad_sr[i] += du0 * pc.T0[i] + du1 * pc.T1[i];
  vec3 depth_axis = projectAxis(scale, R, vec3(cam.view[0][2], cam.view[1][2], cam.view[2][2]));
  vec2 dJ = vec2(dot(depth_axis, du0), dot(depth_axis, du1));
  vec2 dt = -inside * k.focal * (inv_z * inv_z) * dJ + g.mean * k.focal * inv_z;
  float radial = cov.x * da + cov.y * db + cov.z * dc;
  float dz = -2.0 * inv_z * radial - dot(ratios, dt);
  return transpose(mat3(cam.view)) * vec3(dt, dz);
}

// grad_sr summed over views -> gradients of the RAW (log) scale and of the RAW (unnormalized) quaternion.
void scaleRotationGrad(vec3 scale, vec4 rotation_raw, mat3 R, mat3 grad_sr, out vec3 grad_log_scale,
                       out vec4 grad_rotation) {
  mat3 Rt = transpose(R), Mt = transpose(grad_sr);
  mat3 dRt = mat3(Mt[0] * scale.x, Mt[1] * scale.y, Mt[2] * scale.z);
  grad_log_scale = vec3(dot(Rt[0], dRt[0]), dot(Rt[1], dRt[1]), dot(Rt[2], dRt[2]));
  float inv = rotationInverseNorm(rotation_raw);
  vec4 q = rotation_raw * inv;
  vec4 gq = quatToRotationBackward(q, dRt);
  float along = dot(rotation_raw, rotation_raw) < ROTATION_NORM2_FLOOR ? 0.0 : dot(gq, q);
  grad_rotation = (gq - q * along) * inv;
}
#endif
