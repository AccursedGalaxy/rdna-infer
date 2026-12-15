#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
layout(constant_id=0) const uint op = 0;
layout(constant_id=1) const uint mode = 0;
layout(binding=0, std430) readonly buffer Slab { uint w[]; };
layout(binding=1, std430) buffer State { float v[]; };
layout(push_constant) uniform Args {
    uint dst, x, y, z, a, b, c, d, e, f, g, h;
    uint slots[8];
} p;

uint byte_at(uint offset) {
    return bitfieldExtract(w[offset/4], int(offset%4)*8, 8);
}

int signed_byte(uint offset) {
    return bitfieldExtract(int(w[offset/4]), int(offset%4)*8, 8);
}

float fp16(uint offset) {
    return unpackHalf2x16(w[offset/4])[(offset/2)&1];
}

float bf16(uint offset) {
    return uintBitsToFloat((w[offset/4] >> (16*((offset/2)&1))) << 16);
}

float sigmoid(float a) { return 1.0 / (1.0 + exp(-a)); }
float silu(float a) { return a / (1.0 + exp(-a)); }
