// Tiles touched by a splat: port of upstream tile_walk.cuh. Tiles are walked in slices along the shorter axis of the
// bounding rectangle ("u"), each slice covering [lo, hi) tiles along the other ("v").
struct TileWalk {
  bool valid, along_y;
  float disc, t, inv_a_v;
  vec2 lo, hi;
  float u_at_v_lo, u_at_v_hi;
  ivec2 rect_lo, rect_hi, cut_lo, cut_hi;
};

int toTile(float x, int hi) { return int(clamp(x, 0.0, float(hi))); }

TileWalk prepareTileWalk(vec2 m, vec4 q, ivec2 grid, float box_mult, vec2 last_pixel) {
  TileWalk g;
  g.valid = false;
  float disc = q.y * q.y - q.x * q.z;
  float t_full = log2(q.w * 256.0);
  float t = box_mult * t_full;
  if (!(q.x > 0.0 && disc < 0.0 && t >= 0.0) || isinf(disc) || isinf(t)) return g;
  float inv = 1.0 / -disc;
  vec2 radius = sqrt(t * inv * q.zx);
  vec2 lo = m - radius, hi = m + radius;
  const vec2 tile = vec2(TILE_W, TILE_H);
  ivec2 rect_lo = ivec2(toTile(lo.x / tile.x, grid.x), toTile(lo.y / tile.y, grid.y));
  ivec2 rect_hi = ivec2(toTile(hi.x / tile.x + 1.0, grid.x), toTile(hi.y / tile.y + 1.0, grid.y));
  ivec2 n = rect_hi - rect_lo;
  if (n.x <= 0 || n.y <= 0) return g;

  float cut_t = t_full + 0.0625 + (8.0 * q.x * q.z * inv * t_full + 256.0 * q.x + 64.0 * q.z) / 262144.0;
  vec2 half_size = sqrt(cut_t * inv * q.zx);
  vec2 pix_min = max(ceil(m - half_size), 0.0), pix_max = min(floor(m + half_size), last_pixel);
  bool empty = pix_min.x > pix_max.x || pix_min.y > pix_max.y;
  ivec2 cut_lo = rect_lo, cut_hi = rect_lo;
  if (!empty) {  // both corners are inside the image here, so the conversions cannot overflow
    cut_lo = max(rect_lo, ivec2(pix_min) / ivec2(TILE_W, TILE_H));
    cut_hi = min(rect_hi, ivec2(pix_max) / ivec2(TILE_W, TILE_H) + 1);
  }
  bool y = n.y < n.x;
  float shift = q.y * (y ? radius.x : radius.y) / (y ? q.z : q.x);
  g.along_y = y;
  g.disc = disc;
  g.t = t;
  g.inv_a_v = 1.0 / (y ? q.x : q.z);
  g.lo = y ? lo.yx : lo;
  g.hi = y ? hi.yx : hi;
  g.u_at_v_lo = (y ? m.y : m.x) + shift;
  g.u_at_v_hi = (y ? m.y : m.x) - shift;
  g.rect_lo = y ? rect_lo.yx : rect_lo;
  g.rect_hi = y ? rect_hi.yx : rect_hi;
  g.cut_lo = y ? cut_lo.yx : cut_lo;
  g.cut_hi = y ? cut_hi.yx : cut_hi;
  g.valid = true;
  return g;
}

// v range of the ellipse on the line u = const.
vec2 ellipseSpan(TileWalk g, vec4 q, vec2 m, float u) {
  float h = u - (g.along_y ? m.y : m.x);
  float root = sqrt(max(0.0, g.disc * h * h + g.t * (g.along_y ? q.x : q.z)));
  return (-q.y * h + vec2(-root, root)) * g.inv_a_v + (g.along_y ? m.x : m.y);
}

// Tiles [x, y) of slice u, clipped to [clip.x, clip.y) along v. Lines outside the ellipse contribute nothing.
ivec2 sliceTiles(TileWalk g, vec4 q, vec2 m, int u, ivec2 clip) {
  float tile_u = float(g.along_y ? TILE_H : TILE_W), inv_v = 1.0 / float(g.along_y ? TILE_W : TILE_H);
  float u0 = float(u) * tile_u, u1 = u0 + tile_u;
  vec2 none = vec2(g.hi.y, g.lo.y);
  vec2 a = g.lo.x <= u0 ? ellipseSpan(g, q, m, u0) : none;
  vec2 b = u1 <= g.hi.x ? ellipseSpan(g, q, m, u1) : none;
  float v_lo = u0 <= g.u_at_v_lo && g.u_at_v_lo < u1 ? g.lo.y : min(a.x, b.x);
  float v_hi = u0 <= g.u_at_v_hi && g.u_at_v_hi < u1 ? g.hi.y : max(a.y, b.y);
  return ivec2(max(clip.x, toTile(v_lo * inv_v, clip.y)), max(clip.x, toTile(v_hi * inv_v + 1.0, clip.y)));
}

uint tileIndex(TileWalk g, int u, int v, int tiles_x) {
  return uint(g.along_y ? u * tiles_x + v : v * tiles_x + u);
}
