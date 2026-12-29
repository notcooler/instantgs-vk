// Half colour -> packed RGB8 (upstream quantizeU8). Four pixels (three words) per invocation.
params { color: [vec2u]  dst: [u32]  pixels: u32 }
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let g = id.x * 4u;
  if (g >= p.pixels) { return; }
  var b: array<u32, 12>;
  for (var k = 0u; k < 4u; k++) {
    var c = vec2u(0u);
    if (g + k < p.pixels) { c = color[g + k]; }
    let rgb = vec3f(unpack2x16float(c.x), unpack2x16float(c.y).x);
    let q = vec3u(clamp(rgb, vec3f(0.0), vec3f(1.0)) * 255.0 + 0.5);
    b[k * 3u] = q.x;
    b[k * 3u + 1u] = q.y;
    b[k * 3u + 2u] = q.z;
  }
  for (var w = 0u; w < 3u; w++) {
    dst[id.x * 3u + w] = b[w * 4u] | (b[w * 4u + 1u] << 8u) | (b[w * 4u + 2u] << 16u) | (b[w * 4u + 3u] << 24u);
  }
}
