// Antialiased bilinear downscale (PyTorch _upsample_bilinear2d_aa, align_corners = false) of an RGBA8 image.
params { src: [u32]  dst: [u32]  in_size: i32 x 2  out_size: i32 x 2  scale: f32 x 2 }
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let at = vec2i(id.xy);
  let in_size = vec2i(p.in_size[0], p.in_size[1]);
  let out_size = vec2i(p.out_size[0], p.out_size[1]);
  let scale = vec2f(p.scale[0], p.scale[1]);
  if (any(at >= out_size)) { return; }
  let support = max(scale, vec2f(1.0));  // of the triangle filter, in input pixels
  let center = (vec2f(at) + 0.5) * scale;
  let lo = max(vec2i(center - support + 0.5), vec2i(0));
  let hi = min(vec2i(center + support + 0.5), in_size);
  var sum = vec3f(0.0);
  var weights = 0.0;
  for (var y = lo.y; y < hi.y; y++) {
    let wy = max(1.0 - abs((f32(y) + 0.5 - center.y) / support.y), 0.0);
    for (var x = lo.x; x < hi.x; x++) {
      let w = wy * max(1.0 - abs((f32(x) + 0.5 - center.x) / support.x), 0.0);
      sum += w * unpack4x8unorm(src[y * in_size.x + x]).rgb;
      weights += w;
    }
  }
  let c = vec3u(clamp(sum / weights, vec3f(0.0), vec3f(1.0)) * 255.0 + 0.5);
  dst[at.y * out_size.x + at.x] = c.r | (c.g << 8u) | (c.b << 16u) | 0xff000000u;
}
