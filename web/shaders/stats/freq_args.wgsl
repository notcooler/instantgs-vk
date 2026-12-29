// list[0] active Gaussians -> list[1..3] workgroups of freq_probe (4 Gaussians each, 2D to respect the group limit)
params { list: [u32] }
@compute @workgroup_size(1) fn main() {
  let n = (list[0] + 3u) / 4u;
  list[1] = min(n, 32768u);
  list[2] = (n + 32767u) / 32768u;
  list[3] = 1u;
}
