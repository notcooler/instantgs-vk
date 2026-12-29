#include "raster/params.wgsl"
// keys[i] = source[order[i]] for the covered splats; MODE 0: depth keys, 1: tile counts.
@id(0) override MODE: u32 = 0u;
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= counters[C_SPLATS]) { return; }
  let splat = order[i];
#if MODE
  offsets[i] = tile_count[splat];
#else
  keys[i] = depth_key[splat];
#endif
}
