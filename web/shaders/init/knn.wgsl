// Implicit tree over points sorted along a Morton curve: 8 points per leaf, 8 children per node, level 0 = leaves.
params {
  points: [vec3f]  order: [u32]
  sorted: [vec4u]  // bits of the position, and the point's index
  boxes: [f32]     // 6 per node: low corner, high corner
  distances: [f32]
  n: u32
  level: u32       // to build
  top: u32
  count: u32 x 12  offset: u32 x 12
}
const FAN = 8u;
const LARGEST = 3.402823466e38;
struct Box { lo: vec3f, hi: vec3f }
fn sortedPoint(i: u32) -> vec3f { return bitcast<vec3f>(sorted[i].xyz); }
fn boxAt(node: u32) -> Box {
  let b = node * 6u;
  return Box(vec3f(boxes[b], boxes[b + 1u], boxes[b + 2u]), vec3f(boxes[b + 3u], boxes[b + 4u], boxes[b + 5u]));
}
