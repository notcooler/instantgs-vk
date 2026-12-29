#include "common/base.wgsl"
#include "common/scene.wgsl"
// Tiles touched by a splat: port of upstream tile_walk.cuh. Tiles are walked in slices along the shorter axis of the
// bounding rectangle ("u"), each slice covering [lo, hi) tiles along the other ("v").
struct TileWalk {
  valid: bool, along_y: bool,
  disc: f32, t: f32, inv_a_v: f32,
  lo: vec2f, hi: vec2f,
  u_at_v_lo: f32, u_at_v_hi: f32,
  rect_lo: vec2i, rect_hi: vec2i, cut_lo: vec2i, cut_hi: vec2i,
}

fn toTile(x: f32, hi: i32) -> i32 { return i32(clamp(x, 0.0, f32(hi))); }

fn prepareTileWalk(m: vec2f, q: vec4f, grid: vec2i, box_mult: f32, last_pixel: vec2f) -> TileWalk {
  var g: TileWalk;
  let disc = q.y * q.y - q.x * q.z;
  let t_full = log2(q.w * 256.0);
  let t = box_mult * t_full;
  if (!(q.x > 0.0 && disc < 0.0 && t >= 0.0) || isInf(disc) || isInf(t)) { return g; }
  let inv = 1.0 / -disc;
  let radius = sqrt(t * inv * q.zx);
  let lo = m - radius; let hi = m + radius;
  const tile = vec2f(f32(TILE_W), f32(TILE_H));
  let rect_lo = vec2i(toTile(lo.x / tile.x, grid.x), toTile(lo.y / tile.y, grid.y));
  let rect_hi = vec2i(toTile(hi.x / tile.x + 1.0, grid.x), toTile(hi.y / tile.y + 1.0, grid.y));
  let n = rect_hi - rect_lo;
  if (n.x <= 0 || n.y <= 0) { return g; }

  let cut_t = t_full + 0.0625 + (8.0 * q.x * q.z * inv * t_full + 256.0 * q.x + 64.0 * q.z) / 262144.0;
  let half_size = sqrt(cut_t * inv * q.zx);
  let pix_min = max(ceil(m - half_size), vec2f(0.0)); let pix_max = min(floor(m + half_size), last_pixel);
  let empty = pix_min.x > pix_max.x || pix_min.y > pix_max.y;
  var cut_lo = rect_lo; var cut_hi = rect_lo;
  if (!empty) {  // both corners are inside the image here, so the conversions cannot overflow
    cut_lo = max(rect_lo, vec2i(pix_min) / vec2i(TILE_W, TILE_H));
    cut_hi = min(rect_hi, vec2i(pix_max) / vec2i(TILE_W, TILE_H) + 1);
  }
  let y = n.y < n.x;
  let shift = q.y * select(radius.y, radius.x, y) / select(q.x, q.z, y);
  g.along_y = y;
  g.disc = disc;
  g.t = t;
  g.inv_a_v = 1.0 / select(q.z, q.x, y);
  g.lo = select(lo, lo.yx, y);
  g.hi = select(hi, hi.yx, y);
  g.u_at_v_lo = select(m.x, m.y, y) + shift;
  g.u_at_v_hi = select(m.x, m.y, y) - shift;
  g.rect_lo = select(rect_lo, rect_lo.yx, y);
  g.rect_hi = select(rect_hi, rect_hi.yx, y);
  g.cut_lo = select(cut_lo, cut_lo.yx, y);
  g.cut_hi = select(cut_hi, cut_hi.yx, y);
  g.valid = true;
  return g;
}

// v range of the ellipse on the line u = const.
fn ellipseSpan(g: TileWalk, q: vec4f, m: vec2f, u: f32) -> vec2f {
  let h = u - select(m.x, m.y, g.along_y);
  let root = sqrt(max(0.0, g.disc * h * h + g.t * select(q.z, q.x, g.along_y)));
  return (-q.y * h + vec2f(-root, root)) * g.inv_a_v + select(m.y, m.x, g.along_y);
}

// Tiles [x, y) of slice u, clipped to [clip.x, clip.y) along v. Lines outside the ellipse contribute nothing.
fn sliceTiles(g: TileWalk, q: vec4f, m: vec2f, u: i32, clip: vec2i) -> vec2i {
  let tile_u = select(f32(TILE_W), f32(TILE_H), g.along_y);
  let inv_v = select(1.0 / f32(TILE_H), 1.0 / f32(TILE_W), g.along_y);
  let u0 = f32(u) * tile_u; let u1 = u0 + tile_u;
  var a = vec2f(g.hi.y, g.lo.y);
  var b = a;
  if (g.lo.x <= u0) { a = ellipseSpan(g, q, m, u0); }
  if (u1 <= g.hi.x) { b = ellipseSpan(g, q, m, u1); }
  let v_lo = select(min(a.x, b.x), g.lo.y, u0 <= g.u_at_v_lo && g.u_at_v_lo < u1);
  let v_hi = select(max(a.y, b.y), g.hi.y, u0 <= g.u_at_v_hi && g.u_at_v_hi < u1);
  return vec2i(max(clip.x, toTile(v_lo * inv_v, clip.y)), max(clip.x, toTile(v_hi * inv_v + 1.0, clip.y)));
}

fn tileIndex(g: TileWalk, u: i32, v: i32, tiles_x: i32) -> u32 {
  return u32(select(v * tiles_x + u, u * tiles_x + v, g.along_y));
}
