// Shared by freq_update.comp and freq_probe.comp (upstream statistics_kernels.cu).
struct FreqView {
  float cx, cy, limx, limy, fx, fy, inv_fx, inv_fy, grad_scale;
  uint seed0, seed1;
  float R[9];                   // row-major world -> view rotation
  int width, height;
  U16 st_map;                   // half per pixel: sqrt(lambda_max) of the structure tensor
};
layout(buffer_reference, scalar) readonly buffer Params {
  GateRef gate;
  FreqStatsRef freq_stats;
  ProbeCountRef probe_count;
  F32 probe_lossgrad;
  I32 probe_slot;
  U32 visible;                  // bit view * n + gaussian
  F32 cov2d_depth;              // 5 floats per splat
  V4F means;                    // Mean2DConicOpacity, xy first
  F32 opacity, scaling;
  V4F rotation;
  ProjGradRef grads;
  V2U pixel_grad;
  U32 list;                     // [0]: count, [1..3]: indirect groups, then (gaussian, active view bits)
  uint n, views, probes;
  float opacity_threshold, grad_threshold2, eta_high, eta_low, probe_radius;
  FreqView view[8];
};
layout(push_constant) uniform PC { Params p; };

const float NEAR_PLANE = 0.2;

// row-major R_view * R_local, columns of the result scaled by nothing
mat3 localToView(FreqView v, mat3 Rl) {  // Rl: mat3 whose [column][row] is the rotation
  mat3 Rv = mat3(v.R[0], v.R[3], v.R[6], v.R[1], v.R[4], v.R[7], v.R[2], v.R[5], v.R[8]);
  return Rv * Rl;
}

mat3 rotationMatrix(vec4 raw) {
  vec4 q = raw * inversesqrt(max(dot(raw, raw), 1.0e-24));
  float r = q.x, x = q.y, y = q.z, z = q.w;
  return mat3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + r * z), 2.0 * (x * z - r * y),
              2.0 * (x * y - r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + r * x),
              2.0 * (x * z + r * y), 2.0 * (y * z - r * x), 1.0 - 2.0 * (x * x + y * y));
}

// Zero-padded bilinear sample of the dominant-frequency map.
float sampleFrequency(FreqView v, vec2 at) {
  vec2 f0 = floor(at);
  ivec2 i0 = ivec2(f0);
  vec2 w1 = at - f0;
  float sum = 0.0;
  for (int dy = 0; dy <= 1; ++dy)
    for (int dx = 0; dx <= 1; ++dx) {
      ivec2 q = i0 + ivec2(dx, dy);
      if (q.x < 0 || q.y < 0 || q.x >= v.width || q.y >= v.height) continue;
      float w = (dy == 1 ? w1.y : 1.0 - w1.y) * (dx == 1 ? w1.x : 1.0 - w1.x);
      sum += w * unpackHalf2x16(uint(v.st_map.v[q.y * v.width + q.x])).x;
    }
  return sum + 1e-5;
}

struct Jacobian { float j00, j02, j11, j12; };
Jacobian projectionJacobian(FreqView v, vec2 ratio, float inv_z) {
  Jacobian j;
  j.j00 = v.fx * inv_z;
  j.j02 = -j.j00 * min(v.limx, max(-v.limx, ratio.x));
  j.j11 = v.fy * inv_z;
  j.j12 = -j.j11 * min(v.limy, max(-v.limy, ratio.y));
  return j;
}

// Squared pixel lengths of the three scaled axes.
vec3 projectedAxisLengthsSq(mat3 Rt, vec3 scale, Jacobian j) {
  vec3 r;
  for (int a = 0; a < 3; ++a) {
    vec3 axis = Rt[a] * scale[a];
    float u = j.j00 * axis.x + j.j02 * axis.z;
    float w = j.j11 * axis.y + j.j12 * axis.z;
    r[a] = u * u + w * w + 1e-8;
  }
  return r;
}
