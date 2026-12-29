// Shared by freq_update.wgsl and freq_probe.wgsl (upstream statistics_kernels.cu).
params {
  gate: [u32]
  freq_stats: [u32]
  probe_count: [u32]
  probe_lossgrad: [f32]
  probe_slot: [i32]
  visible: [u32]                // bit view * n + gaussian
  cov2d_depth: [f32]            // 5 floats per splat
  means: [vec4f]                // Mean2DConicOpacity, xy first
  opacity: [f32]
  scaling: [f32]
  rotation: [vec4f]
  grads: [f32]                  // 10 floats per splat, ProjGrad
  pixel_grad: [vec2u]
  list: [u32]                   // [0]: count, [1..3]: indirect groups, then (gaussian, active view bits)
  n: u32  views: u32  probes: u32
  opacity_threshold: f32  grad_threshold2: f32  eta_high: f32  eta_low: f32  probe_radius: f32
  view: FreqView x 8 {
    cx: f32  cy: f32  limx: f32  limy: f32  fx: f32  fy: f32  inv_fx: f32  inv_fy: f32  grad_scale: f32
    seed0: u32  seed1: u32
    R: f32 x 9                  // row-major world -> view rotation
    width: i32  height: i32
    st_map: [u32]               // two halves per word, one per pixel: sqrt(lambda_max) of the structure tensor
  }
}

const NEAR_PLANE = 0.2;

fn localToView(v: FreqView, Rl: mat3x3f) -> mat3x3f {
  let Rv = mat3x3f(v.R[0], v.R[3], v.R[6], v.R[1], v.R[4], v.R[7], v.R[2], v.R[5], v.R[8]);
  return Rv * Rl;
}

fn rotationMatrix(raw: vec4f) -> mat3x3f {
  let q = raw * inverseSqrt(max(dot(raw, raw), 1.0e-24));
  let r = q.x;
  let x = q.y;
  let y = q.z;
  let z = q.w;
  return mat3x3f(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + r * z), 2.0 * (x * z - r * y),
                 2.0 * (x * y - r * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + r * x),
                 2.0 * (x * z + r * y), 2.0 * (y * z - r * x), 1.0 - 2.0 * (x * x + y * y));
}

fn scaleOf(idx: u32) -> vec3f {
  return exp(vec3f(scaling[idx * 3u], scaling[idx * 3u + 1u], scaling[idx * 3u + 2u]));
}

// Zero-padded bilinear sample of the dominant-frequency map of view c.
fn sampleFrequency(c: u32, width: i32, height: i32, at: vec2f) -> f32 {
  let f0 = floor(at);
  let i0 = vec2i(f0);
  let w1 = at - f0;
  var sum = 0.0;
  for (var dy = 0; dy <= 1; dy++) {
    for (var dx = 0; dx <= 1; dx++) {
      let q = i0 + vec2i(dx, dy);
      if (q.x < 0 || q.y < 0 || q.x >= width || q.y >= height) { continue; }
      let w = select(1.0 - w1.y, w1.y, dy == 1) * select(1.0 - w1.x, w1.x, dx == 1);
      let i = u32(q.y * width + q.x);
      let halves = unpack2x16float(st_map[c][i >> 1u]);
      sum += w * select(halves.x, halves.y, (i & 1u) != 0u);
    }
  }
  return sum + 1e-5;
}

struct Jacobian { j00: f32, j02: f32, j11: f32, j12: f32 }
fn projectionJacobian(v: FreqView, ratio: vec2f, inv_z: f32) -> Jacobian {
  var j: Jacobian;
  j.j00 = v.fx * inv_z;
  j.j02 = -j.j00 * min(v.limx, max(-v.limx, ratio.x));
  j.j11 = v.fy * inv_z;
  j.j12 = -j.j11 * min(v.limy, max(-v.limy, ratio.y));
  return j;
}

// Squared pixel lengths of the three scaled axes.
fn projectedAxisLengthsSq(Rt: mat3x3f, scale: vec3f, j: Jacobian) -> vec3f {
  var r: vec3f;
  for (var a = 0; a < 3; a++) {
    let axis = Rt[a] * scale[a];
    let u = j.j00 * axis.x + j.j02 * axis.z;
    let w = j.j11 * axis.y + j.j12 * axis.z;
    r[a] = u * u + w * w + 1e-8;
  }
  return r;
}
