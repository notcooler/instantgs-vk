// Mean SSIM (11x11 Gaussian, sigma 1.5, zero-padded) and squared error of two RGBA8 images. Each workgroup handles a
// 16x16 tile and writes one partial sum of each.
const TILE = 16;
const R = 5;
const SPAN = TILE + 2 * R;
params {
  a: [u32]  b: [u32]
  partials: [u32]                // per tile (float ssim sum over channels, uint squared byte error)
  width: i32  height: i32  w: f32 x 11
}
var<workgroup> rows: array<vec4f, SPAN * TILE>;   // horizontally blurred a, b, aa, bb
var<workgroup> rows_ab: array<f32, SPAN * TILE>;
var<workgroup> sums: array<f32, TILE>;
var<workgroup> squared: atomic<u32>;

fn channel(word: u32, ch: u32) -> u32 { return (word >> (8u * ch)) & 255u; }

@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) local: vec3u, @builtin(workgroup_id) group: vec3u,
        @builtin(local_invocation_index) index: u32, @builtin(num_workgroups) counts: vec3u) {
  let l = vec2i(local.xy);
  let origin = vec2i(group.xy) * TILE;
  let tid = i32(index);
  let q = origin + l;
  let inside = q.x < p.width && q.y < p.height;
  var ssim = 0.0;
  for (var ch = 0u; ch < 3u; ch++) {
    workgroupBarrier();
    for (var i = tid; i < SPAN * TILE; i += TILE * TILE) {
      let y = origin.y + i / TILE - R;
      let x = origin.x + i % TILE;
      var s = vec4f(0.0);
      var ab = 0.0;
      if (y >= 0 && y < p.height && x < p.width) {
        for (var k = -R; k <= R; k++) {
          let xx = x + k;
          if (xx < 0 || xx >= p.width) { continue; }
          let u = f32(channel(a[y * p.width + xx], ch)) / 255.0;
          let v = f32(channel(b[y * p.width + xx], ch)) / 255.0;
          s += p.w[k + R] * vec4f(u, v, u * u, v * v);
          ab += p.w[k + R] * u * v;
        }
      }
      rows[i] = s;
      rows_ab[i] = ab;
    }
    workgroupBarrier();
    if (inside) {
      var m = vec4f(0.0);
      var ab = 0.0;
      for (var k = 0; k <= 2 * R; k++) {
        m += p.w[k] * rows[(l.y + k) * TILE + l.x];
        ab += p.w[k] * rows_ab[(l.y + k) * TILE + l.x];
      }
      const C1 = 0.0001;
      const C2 = 0.0009;
      let m12 = m.x * m.y;
      let m11 = m.x * m.x;
      let m22 = m.y * m.y;
      ssim += (2.0 * m12 + C1) * (2.0 * (ab - m12) + C2) / ((m11 + m22 + C1) * ((m.z - m11) + (m.w - m22) + C2));
      let i = q.y * p.width + q.x;
      let d = i32(channel(a[i], ch)) - i32(channel(b[i], ch));
      atomicAdd(&squared, u32(d * d));
    }
  }
  // Sum the tile: 16 columns of 16 rows, one shared slot per row.
  workgroupBarrier();
  for (var row = 0; row < TILE; row++) {
    if (l.y == row) {
      if (row == 0) { sums[l.x] = ssim; } else { sums[l.x] += ssim; }
    }
    workgroupBarrier();
  }
  if (tid == 0) {
    var total = 0.0;
    for (var i = 0; i < TILE; i++) { total += sums[i]; }
    let at = group.y * counts.x + group.x;
    partials[2u * at] = bitcast<u32>(total);
    partials[2u * at + 1u] = atomicLoad(&squared);
  }
}
