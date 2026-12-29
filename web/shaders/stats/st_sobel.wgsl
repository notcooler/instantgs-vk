// Sobel products (xx, xy, yy) summed over channels; samples outside the image count as zero.
params { src: [vec3f]  dst: [vec3f]  width: i32  height: i32 }
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) id: vec3u) {
  let q = vec2i(id.xy);
  if (q.x >= p.width || q.y >= p.height) { return; }
  var ix = vec3f(0.0);
  var iy = vec3f(0.0);
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let r = q + vec2i(dx, dy);
      if (r.x < 0 || r.y < 0 || r.x >= p.width || r.y >= p.height) { continue; }
      let v = src[r.y * p.width + r.x];
      ix += f32(dx) * select(1.0, 2.0, dy == 0) * v;
      iy += f32(dy) * select(1.0, 2.0, dx == 0) * v;
    }
  }
  dst[q.y * p.width + q.x] = vec3f(dot(ix, ix), dot(ix, iy), dot(iy, iy));
}
