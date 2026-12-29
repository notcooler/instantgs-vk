// Include first in every shader:  #version 460 \n #extension GL_GOOGLE_include_directive : require
//                                 #include "common/base.glsl"
// Then declare the parameter block, mirrored by a C++ struct with the same scalar layout (Addr fields first avoids
// padding surprises; C++ aligns Addr to 8, scalar layout does too):
//   layout(buffer_reference, scalar) readonly buffer Params { F32 xyz; U32 out_ids; uint n; float k; };
//   layout(push_constant) uniform PC { Params p; };
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : enable

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer I32 { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer V2F { vec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer V3F { vec3 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer V4F { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer V2U { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer V4U { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer U8 { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U16 { uint16_t v[]; };

// packHalf2x16 may round either way (AMD truncates, which darkens every blended colour); this rounds to nearest even by
// handing it values that a half represents exactly.
vec2 roundToHalf(vec2 x) {
  uvec2 b = floatBitsToUint(x);
  vec2 normal = uintBitsToFloat((b + 0xfffu + ((b >> 13) & 1u)) & ~0x1fffu);
  return mix(normal, roundEven(x * 16777216.0) * 5.9604644775390625e-8, lessThan(abs(x), vec2(6.103515625e-5)));
}
uint packHalf(vec2 x) { return packHalf2x16(roundToHalf(x)); }
