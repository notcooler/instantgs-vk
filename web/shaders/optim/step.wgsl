#include "common/sh_rest.wgsl"
#include "optim/frame_access.wgsl"
// Projected gradients (conventions: common/gaussian.wgsl) -> parameter gradients -> Adam, per Gaussian (upstream
// preprocessAndStepCUDA). The last three constants repeat collect_stats, ema and entropy_weight != 0, to leave out the
// buffers of what is off.
@id(0) override VIEWS: u32 = 1u;
@id(1) override DEGREE: u32 = 0u;
@id(2) override STATS: u32 = 0u;
@id(3) override EMA: u32 = 0u;
@id(4) override ENTROPY: u32 = 0u;

params {
  gate: [u32]
  xyz: [vec3f]  opacity: [f32]  scaling: [vec3f]  rotation: [vec4f]  dc: [vec3f]
#if PACKED
  sh_rest: [u32]  moments: [u32]  m_sh: [u32]
#else
  sh_rest: [f32]  moments: [vec2f]  m_sh: [vec4f]
#endif
  visible: [u32]  clamped: [u32]
  grads: [f32]                   // ProjGrad, 10 floats
  grads_abs: [vec2f]
  stats: [u32]                   // DensificationStats
  counts: [u32]
  ema_opacity: [f32]  ema_scaling: [f32]
  count: u32  sparse: u32  collect_stats: u32  ema: u32
  beta1: f32  beta2: f32  eps: f32  inv_bias2: f32
  step_xyz: f32  step_dc: f32  step_opacity: f32  step_scaling: f32  step_rotation: f32  step_sh: f32
  lr_opacity: f32  lr_scaling: f32  // raw rates of the penalties
  scale_reg: f32  entropy_weight: f32  ema_weight: f32
  iteration: u32
  limit: f32  limit_sh: f32      // packed.wgsl
  cameras: Camera x 8 {
    view: f32 x 16  campos: f32 x 3  tan_fovx: f32  tan_fovy: f32  width: i32  height: i32  pad: f32 x 5
  }
}

fn viewColumn(v: u32, k: u32) -> vec4f {
  return vec4f(p.cameras[v].view[k], p.cameras[v].view[k + 1u], p.cameras[v].view[k + 2u], p.cameras[v].view[k + 3u]);
}
fn cameraAt(v: u32) -> GpuCamera {
  return GpuCamera(mat4x4f(viewColumn(v, 0u), viewColumn(v, 4u), viewColumn(v, 8u), viewColumn(v, 12u)),
                   vec3f(p.cameras[v].campos[0], p.cameras[v].campos[1], p.cameras[v].campos[2]),
                   p.cameras[v].tan_fovx, p.cameras[v].tan_fovy, p.cameras[v].width, p.cameras[v].height);
}

// 3 bits per splat (r, g, b clamped at zero), one byte per splat.
fn clampBits(splat: u32) -> u32 { return (clamped[splat >> 2u] >> (8u * (splat & 3u))) & 7u; }

fn projGrad(splat: u32) -> ProjGrad {
  let at = splat * 10u;
  return ProjGrad(vec2f(grads[at], grads[at + 1u]), vec3f(grads[at + 2u], grads[at + 3u], grads[at + 4u]),
                  vec3f(grads[at + 5u], grads[at + 6u], grads[at + 7u]), grads[at + 8u]);
}

var<private> g_step_hash: u32;
fn dither(stream: u32, i: u32) -> f32 { return roundingUniform(g_step_hash, stream, i); }

const MOMENTS = 11u;
const M_XYZ = 0u;
const M_SCALING = 3u;
const M_ROTATION = 6u;
const M_OPACITY = 10u;
#if PACKED
fn loadMoment(i: u32, k: u32) -> vec2f { return unpackMoment(moments[i * MOMENTS + k], p.limit); }
fn storeMoment(i: u32, k: u32, m: vec2f, stream: u32) {
  moments[i * MOMENTS + k] = packMoment(m, p.limit, dither(stream, i));
}
fn loadShMoment(i: u32, row: u32) -> vec4f { return unpackShMoment(m_sh[i * 16u + row], p.limit_sh); }
fn storeShMoment(i: u32, row: u32, m: vec4f) { m_sh[i * 16u + row] = packShMoment(m, p.limit_sh, dither(row, i)); }
#else
fn loadMoment(i: u32, k: u32) -> vec2f { return moments[i * MOMENTS + k]; }
fn storeMoment(i: u32, k: u32, m: vec2f, stream: u32) { moments[i * MOMENTS + k] = m; }
fn loadShMoment(i: u32, row: u32) -> vec4f { return m_sh[i * 16u + row]; }
fn storeShMoment(i: u32, row: u32, m: vec4f) { m_sh[i * 16u + row] = m; }
#endif

const ENTROPY_CUTOFF = 1e-6;
const PENALTY_LIMIT = 10.0;

fn penalty(gradient: f32, inv_denominator: f32) -> f32 {
  return min(max(gradient * inv_denominator, -PENALTY_LIMIT), PENALTY_LIMIT);
}

// Advances one element's moments; returns 1 / (bias-corrected root + eps).
fn advance(m: ptr<function, vec2f>, g: f32) -> f32 {
  let first = (*m).x * p.beta1 + (1.0 - p.beta1) * g;
  let root = sqrt((*m).y * (*m).y * p.beta2 + (1.0 - p.beta2) * (g * g));
  *m = vec2f(first, root);
  return 1.0 / (root * p.inv_bias2 + p.eps);
}

// One SH coefficient: three first moments and one root over the mean square of the channels. Returns the step.
fn advanceSh(i: u32, row: u32, g: vec3f, step_size: f32) -> vec3f {
  let old = loadShMoment(i, row);
  let first = old.xyz * p.beta1 + (1.0 - p.beta1) * g;
  let root = sqrt(old.w * old.w * p.beta2 + (1.0 - p.beta2) * (1.0 / 3.0) * dot(g, g));
  storeShMoment(i, row, vec4f(first, root));
  return step_size * first * (1.0 / (root * p.inv_bias2 + p.eps));
}

#if PACKED
fn storeRest(i: u32, values: i32, next: ptr<function, array<f32, 45>>, largest: ptr<function, array<f32, 3>>) {
  var words: array<u32, REST_WORDS>;
  var exponent: array<i32, 3>;
  for (var b = 0u; b < 3u; b++) {
    exponent[b] = restExponent((*largest)[b]);
    words[11] |= (u32(exponent[b]) & 0xffu) << (8u + 8u * b);
  }
  for (var k = 0; k < values; k++) {
    let code = i32(floor((*next)[k] * pow2i(-exponent[restBand(k)]) + dither(128u + u32(k), i)));
    words[k >> 2u] |= (u32(clamp(code, -127, 127)) & 0xffu) << (8u * (u32(k) & 3u));
  }
  for (var w = 0u; w < REST_WORDS; w++) { sh_rest[i * REST_WORDS + w] = words[w]; }
}
#endif

fn stepOpacity(i: u32, raw: f32, g: f32, entropy: f32) {
  var m = loadMoment(i, M_OPACITY);
  let inv = advance(&m, g);
  var next = raw - p.step_opacity * m.x * inv;
  if (entropy != 0.0) { next -= p.lr_opacity * penalty(entropy, inv); }
  storeMoment(i, M_OPACITY, m, 80u);
  opacity[i] = next;
#if EMA
  ema_opacity[i] -= (next - raw) * p.ema_weight;
#endif
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(num_workgroups) groups: vec3u,
        @builtin(local_invocation_index) lane: u32) {
  if (gate[GATE_OVERFLOW] != 0u) { return; }
  let i = (group.y * groups.x + group.x) * 128u + lane;
  if (i >= p.count) { return; }
  g_step_hash = pcgHashStep(p.iteration);

  var views = 0u;
  for (var v = 0u; v < VIEWS; v++) { views |= u32(splatBit(v * p.count + i)) << v; }
  let seen = views != 0u;
  if (p.sparse != 0u && !seen) { return; }

  var splats: array<ProjGrad, VIEWS>;
  var grad_opacity = 0.0;
  var zero = true;
  for (var v = 0u; v < VIEWS; v++) {
    if (((views >> v) & 1u) == 0u) { continue; }
    let g = projGrad(v * p.count + i);
    zero = zero && all(g.mean == vec2f(0.0)) && all(g.conic == vec3f(0.0)) && all(g.color == vec3f(0.0));
    grad_opacity += g.opacity;
    splats[v] = g;
  }
  zero = zero && grad_opacity == 0.0;

#if STATS
  if (seen) {
    let at = i * DENS_WORDS;
    var accum = bitcast<f32>(stats[at + DENS_GRAD]);
    var accum_abs = bitcast<f32>(stats[at + DENS_GRAD_ABS]);
    var bits = stats[at + DENS_META];
    for (var v = 0u; v < VIEWS; v++) {
      if (((views >> v) & 1u) == 0u) { continue; }
      let cam = cameraAt(v);
      accum += length(ndcMeanGrad(splats[v].mean, cam));
      accum_abs += length(ndcMeanGrad(grads_abs[v * p.count + i], cam));
      bits = (bits & 0xffff0000u) | ((bits + 1u) & 0xffffu);
    }
    stats[at + DENS_GRAD] = bitcast<u32>(accum);
    stats[at + DENS_GRAD_ABS] = bitcast<u32>(accum_abs);
    stats[at + DENS_META] = bits | 0x10000u;
  }
#endif

  let raw_opacity = opacity[i];
  let alpha = sigmoid(raw_opacity);
  var entropy = 0.0;
  var entropy_applies = false;
#if ENTROPY
  if (seen) {
    var inverse_counts = 0.0;
    for (var v = 0u; v < VIEWS; v++) {
      if (((views >> v) & 1u) != 0u && counts[v] != 0u) { inverse_counts += 1.0 / f32(counts[v]); }
    }
    entropy_applies = inverse_counts > 0.0 && !(alpha <= ENTROPY_CUTOFF || alpha >= 1.0 - ENTROPY_CUTOFF);
    if (entropy_applies) {
      entropy = p.entropy_weight * inverse_counts * (alpha * (1.0 - alpha) * -raw_opacity);
    }
  }
#endif

  // A visible Gaussian that no pixel used only takes the entropy step.
  if (seen && p.sparse != 0u && zero) {
    if (entropy_applies) { stepOpacity(i, raw_opacity, 0.0, entropy); }
    return;
  }

  let pos = xyz[i]; let raw_scaling = scaling[i];
  let raw_rotation = rotation[i];
  let scale = activateScale(raw_scaling);
  var g_xyz = vec3f(0.0); var g_scaling = vec3f(0.0); var g_dc = vec3f(0.0);
  var g_rotation = vec4f(0.0);
  if (seen) {
    let R = quatToRotation(activateRotation(raw_rotation));
    var grad_m = mat3x3f();
    var g_color: array<vec3f, VIEWS>;
    var dir: array<vec3f, VIEWS>;
    var g_dir: array<vec3f, VIEWS>;
    var inv_length: array<f32, VIEWS>;
    for (var v = 0u; v < VIEWS; v++) {
      if (((views >> v) & 1u) == 0u) { continue; }
      let cam = cameraAt(v);
      g_xyz += projectionBackward(splats[v], pos, scale, R, cam, &grad_m);
      g_color[v] = maskClamped(splats[v].color, clampBits(v * p.count + i));
      let delta = pos - cam.campos;
      inv_length[v] = inverseSqrt(dot(delta, delta));
      dir[v] = delta * inv_length[v];
      g_dc += SH_C0 * g_color[v];
    }
    let g_shape = scaleRotationGrad(scale, raw_rotation, R, grad_m);
    g_scaling = g_shape.log_scale;
    g_rotation = g_shape.rotation;

#if DEGREE
    let coefficients = shRestCount(i32(DEGREE));
#if PACKED
    var next_rest: array<f32, 45>;
    var largest: array<f32, 3>;
#endif
    for (var k = 0; k < coefficients; k++) {
      let c = shRestAt(i, k);
      var g = vec3f(0.0);
      for (var v = 0u; v < VIEWS; v++) {
        if (((views >> v) & 1u) == 0u) { continue; }
        g += shRestBasis(k, dir[v]) * g_color[v];
        g_dir[v] += shRestBasisGrad(k, dir[v]) * dot(c, g_color[v]);
      }
      let next = c - advanceSh(i, u32(k) + 1u, g, p.step_sh);
#if PACKED
      let band = restBand(k * 3);
      next_rest[k * 3] = next.x; next_rest[k * 3 + 1] = next.y; next_rest[k * 3 + 2] = next.z;
      largest[band] = max(largest[band], max(abs(next.x), max(abs(next.y), abs(next.z))));
#else
      let at = i * 45u + u32(k) * 3u;
      sh_rest[at] = next.x; sh_rest[at + 1u] = next.y; sh_rest[at + 2u] = next.z;
#endif
    }
#if PACKED
    storeRest(i, coefficients * 3, &next_rest, &largest);
#endif
    for (var v = 0u; v < VIEWS; v++) {
      if (((views >> v) & 1u) != 0u) { g_xyz += inv_length[v] * (g_dir[v] - dot(dir[v], g_dir[v]) * dir[v]); }
    }
#endif
  }

  dc[i] -= advanceSh(i, 0u, g_dc, p.step_dc);

  var next_xyz = pos; var next_scaling = raw_scaling;
  for (var k = 0u; k < 3u; k++) {
    var m = loadMoment(i, M_XYZ + k);
    let inv = advance(&m, g_xyz[k]);
    next_xyz[k] -= p.step_xyz * m.x * inv;
    storeMoment(i, M_XYZ + k, m, 64u + k);
  }
  xyz[i] = next_xyz;
  for (var k = 0u; k < 3u; k++) {
    var m = loadMoment(i, M_SCALING + k);
    let inv = advance(&m, g_scaling[k]);
    next_scaling[k] -= p.step_scaling * m.x * inv;
    if (p.scale_reg != 0.0) { next_scaling[k] -= p.lr_scaling * penalty(p.scale_reg * scale[k], inv); }
    storeMoment(i, M_SCALING + k, m, 88u + k);
#if EMA
    ema_scaling[i * 3u + k] -= (next_scaling[k] - raw_scaling[k]) * p.ema_weight;
#endif
  }
  scaling[i] = next_scaling;
  var next_rotation = raw_rotation;
  for (var k = 0u; k < 4u; k++) {
    var m = loadMoment(i, M_ROTATION + k);
    let inv = advance(&m, g_rotation[k]);
    next_rotation[k] -= p.step_rotation * m.x * inv;
    storeMoment(i, M_ROTATION + k, m, 96u + k);
  }
  rotation[i] = next_rotation;
  stepOpacity(i, raw_opacity, select(0.0, grad_opacity * (1.0 - alpha) * alpha, seen), entropy);
}
