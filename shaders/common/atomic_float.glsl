// ATOMIC_ADD_F(lvalue_uint, float): add to a float stored in a uint buffer element. Buffers accumulated this way are
// declared with U32 / AF32. The build compiles including shaders twice and Context picks the right one.
#ifdef NO_FLOAT_ATOMICS
#define AF32 U32
#define ATOMIC_ADD_F(cell, value) { float av_ = (value); if (av_ != 0.0) { uint old_ = cell; for (;;) { \
  uint seen_ = atomicCompSwap(cell, old_, floatBitsToUint(uintBitsToFloat(old_) + av_)); \
  if (seen_ == old_) break; old_ = seen_; } } }
#else
#extension GL_EXT_shader_atomic_float : require
#define AF32 F32
#define ATOMIC_ADD_F(cell, value) atomicAdd(cell, value)
#endif
