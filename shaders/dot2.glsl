#extension GL_EXT_spirv_intrinsics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

spirv_instruction(extensions=["SPV_VALVE_mixed_float_dot_product"], capabilities=[6912], id=6916)
float dot2(f16vec2 a, f16vec2 b, float acc);
