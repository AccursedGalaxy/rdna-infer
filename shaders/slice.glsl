#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
layout(constant_id=0) const uint op = 0;
layout(constant_id=3) const uint batch = 1;
#ifdef PREFILL
const uint tokenStride = 256u<<10;
#define tokenIndex gl_WorkGroupID.z
#if defined(MATRIX) && !defined(POSITIONAL)
#define POSITIONAL
#endif
#else
const uint tokenStride = 16u<<20;
#define tokenIndex (batch==1 ? 0u : gl_WorkGroupID.z)
#endif
#ifdef MATRIX
layout(local_size_x_id=1) in;
layout(constant_id=2) const uint columns = 2048;
shared float partials[4*batch];
#else
layout(constant_id=1) const uint mode = 0;
#endif
layout(binding=0, std430) readonly buffer Slab { uint w[]; };
layout(binding=1, std430) buffer State { float v[]; };
struct Params {
    uint dst, x, y, z, a, b, c, d, e, f, g, h;
};
#ifdef POSITIONAL
layout(push_constant) uniform Args { Params baseArgs; };
Params p;
#else
layout(push_constant) uniform Args { Params p; };
#endif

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

// Transpose each 256-value block from [16][4][4] to [4][16][4].
uint expert_quad(uint i) {
    return (i&~255u) + 64*((i/4)%4) + 4*((i/16)%16) + i%4;
}

// Match the reference half stores even if packHalf2x16 lowers to RTZ.
uint half_rne(float x) {
    uint bits = floatBitsToUint(x);
    uint signbit = (bits >> 16) & 0x8000;
    uint mag = bits & 0x7fffffffu;
    if (mag >= 0x47800000u) return signbit | 0x7c00;
    if (mag < 0x38800000u)
        return signbit | uint(roundEven(abs(x)*16777216.0));
    return signbit | ((mag - 0x38000000u + 4095 + ((mag>>13)&1)) >> 13);
}

#ifdef MATRIX
#ifdef PREFILL
void matrix_tile() {
    p = baseArgs;
    uint off = gl_WorkGroupID.z*batch*tokenStride;
    p.x += off;
    p.dst += off;
}
#endif
void store_sum(uint row, float acc, uint token) {
#ifdef PREFILL
    if (gl_WorkGroupID.z*batch+token>=p.h) return;
#endif
    uint dst = p.dst+row+token*(op==113 ? 2048 : tokenStride);
    float sum = subgroupAdd(acc);
    if (gl_WorkGroupSize.x > 64) {
        if (gl_SubgroupInvocationID == 0) partials[4*token+gl_SubgroupID] = sum;
        barrier();
        if (gl_LocalInvocationID.x == 0) {
            precise float total = 0;
            for (uint j = 0; j < 4; ++j) total += partials[4*token+j];
            // The 8192-column mixer keeps four unactivated injection weights.
            if (columns==8192 && gl_NumWorkGroups.x<=260u) {
                total *= 0.25;
                if (row<256) total = silu(total);
            }
            v[dst] = total;
        }
    } else if (gl_LocalInvocationID.x == 0) v[dst] = sum;
}
#endif
