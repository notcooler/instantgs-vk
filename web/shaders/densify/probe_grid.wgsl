// Split grids of kx * ky * kz children; the 27 probe cells select which outer, middle and inner children survive.
const PROBE_CELLS = 27u;
fn axisCells(children: u32) -> vec3u { return vec3u(children >> 1u, children & 1u, children >> 1u); }
fn keepBit(bits: u32, x: u32, y: u32, z: u32) -> bool { return ((bits >> (9u * x + 3u * y + z)) & 1u) != 0u; }
