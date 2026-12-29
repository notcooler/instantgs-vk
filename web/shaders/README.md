# WGSL shaders

Same names, formulas and order as `/shaders`. Read `docs/CONTRACT.md` and the shader rules in `web/PLAN.md`.
`web/src/shader.ts` turns these files into WGSL and adds:

* `params { ... }`, the C++ parameter struct field by field, in order. `src: [u32]` is a buffer address, `n: u32` a
  scalar, `w: f32 x 16` an array, `view: FreqView x 8 { ... }` an array of structs. Scalars are read as `p.n`. The size
  is compared with the C++ struct. Scalars must be `f32`, `u32` or `i32`; write a C++ `float R[9]` as `R: f32 x 9`.
* `src[i]` reads or writes element `i`, from the address C++ passed. Element types: scalars, `vec2`, `vec4`, `vec3f` (12
  bytes, only as a whole: `xyz[i]`, `xyz[i] = v;`, `xyz[i] += v;`) and structs with their stride, `[Name/16]`. The
  address must be a multiple of the element size, so read odd-sized structs as scalars.
* `tensor: [f32] x 4` is a table of buffers, read as `tensor[level][i]`. The same goes for buffers in nested structs.
* A buffer whose elements are passed with `&` is atomic in that shader: read it with `atomicLoad(&hist[i])`.
* `@id(0) override MODE: u32 = 0u;` is specialization constant 0. It becomes a `const`.
* `#if MODE`, `#if !MODE`, `#else`, `#endif` on lines of their own keep or drop lines, also in `params`, by whether such a
  constant is zero. Use them to leave out buffers that a variant does not need, and for `PACKED` (id 7) element types.
* `#include "common/base.wgsl"`, once per shader and not inside `#if`.

Bindings are generated for the buffers that a shader mentions, includes counted. So a helper that reads a buffer belongs
in a file that only the shaders with that buffer include.

A barrier may not depend on data from a writable buffer or workgroup memory: use `workgroupUniformLoad`.
