#include "common/scene.wgsl"
// Mean of the two accumulated gradients. Needs the parameter  dens: [u32].
fn meanGradients(i: u32) -> vec2f {
  let at = i * DENS_WORDS;
  let views = dens[at + DENS_META] & 0xffffu;
  var inv = 0.0;
  if (views != 0u) { inv = 1.0 / f32(views); }
  return vec2f(bitcast<f32>(dens[at + DENS_GRAD]), bitcast<f32>(dens[at + DENS_GRAD_ABS])) * inv;
}
