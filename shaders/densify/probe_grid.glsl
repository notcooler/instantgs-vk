// Split grids of kx * ky * kz children; the 27 probe cells select which outer, middle and inner children survive.
uvec3 axisCells(uint children) { return uvec3(children >> 1, children & 1, children >> 1); }
bool keepBit(uint bits, uint x, uint y, uint z) { return ((bits >> (9 * x + 3 * y + z)) & 1u) != 0; }
