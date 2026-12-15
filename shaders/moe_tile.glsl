layout(local_size_x=256) in;

layout(binding=3, std430) readonly buffer Experts { uint words[]; } pool[8];
uint bank;

// Eight waves share the activations of 32 output rows. Keep scales
// separate so every 16-value dot reads an aligned vector.
shared ivec4 X[32*16];
shared float scales[32];
const uint gridSize = op==21 ? 512u : (gateUp && op==22 ? 2048u : 0u);
shared uint grid[gridSize==0 ? 1 : gridSize];
shared uint R[32];

uint parity(uint s) {
    s &= 127u;
    return s | ((bitCount(s) & 1u) << 7);
}

uint read8(uint offset) {
    return bitfieldExtract(pool[bank].words[offset / 4u], int(offset % 4u) * 8, 8);
}

uint read16(uint at) {
    // All expert blocks and 16-bit fields start on even byte offsets.
    return bitfieldExtract(pool[bank].words[at/4],int(at&2)*8,16);
}

uint read32(uint at) {
    uint a = pool[bank].words[at / 4u], b = pool[bank].words[at / 4u + 1u];
    return (at & 2u) == 0u ? a : (a >> 16) | (b << 16);
}

float scale16(uint offset) {
    return unpackHalf2x16(pool[bank].words[offset / 4u])[(offset / 2u) & 1u];
}

float block_scale(uint q) {
    if (op != 29u) return scale16(q);
    uint bits = 0u;
    [[unroll]] for (uint j = 0u; j < 4u; ++j)
        bits |= (read8(q + 49u + 2u * j) >> 4) << (4u * j);
    return unpackHalf2x16(bits).x;
}

uint signed_grid(uint mag, uint signs) {
    uint flip = ((signs & 15u) * 0x00204081u) & 0x01010101u;
    return (mag ^ (flip * 255u)) + flip;
}

uint fold_iq1m(uint mag, bool neg) {
    uint b = ((mag & 0x1f1f1f1fu) << 3) ^ 0x80808080u;
    return (neg ? (b - 0x01010101u) : (b + 0x01010101u)) ^ 0x80808080u;
}

ivec4 unpack16_folded(uint q, uint group, out uint level) {
    uint g = group >> 1, side = group & 1u;
    uint codes, signs = 0u, negative = 0u;
    if (op == 29u) {
        negative = read8(q + 32u + group);
        codes = read16(q + 2u * group);
        level = (read16(q + 48u + 2u * (group >> 2)) >> (3u * (group & 3u))) & 7u;
    } else if (op == 16u || op == 18u) {
        uint meta = read32(q + (op == 16u ? 6u + 8u * g : 66u + 4u * g));
        uint pair = meta >> (14u * side);
        signs = parity(pair) | (parity(pair >> 7) << 8);
        level = meta >> 28;
        codes = op == 16u ? read16(q + 2u + 8u * g + 2u * side) : read32(q + 2u + 4u * group);
    } else if (op == 21u) {
        codes = read32(q + 2u + 4u * group);
        signs = read16(q + 74u + 2u * group);
        level = (read8(q + 106u + (g >> 1)) >> (4u * (g & 1u))) & 15u;
    } else if (op == 17u) {
        codes = read32(q + 2u + 4u * group);
        signs = parity(codes >> 9) | (parity(codes >> 25) << 8);
        level = (read8(q + 66u + g) >> (4u * side)) & 15u;
    } else {
        codes = read16(q + 2u + 2u * group);
        signs = read16(q + 34u + 2u * group);
        level = (read8(q + 74u + g) >> (4u * side)) & 15u;
    }
    uint high = (op == 21u || op == 22u) ? (read8(q + 66u + g) >> (4u * side)) : 0u;
    ivec4 result;
    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
        uint index;
        if (op == 18u || op == 21u) {
            index = ((codes >> (8u * j)) & 255u) | (((high >> j) & 1u) << 8);
        } else {
            uint id = (codes >> (8u * (j >> 1))) & 255u;
            if (op == 17u) id = (codes >> (16u * (j >> 1))) & 511u;
            if (op == 22u) id |= ((high >> (2u * (j >> 1))) & 3u) << 8;
            if (op == 29u) id |= ((negative >> (4u * (j >> 1))) & 7u) << 8;
            index = 2u * id + (j & 1u);
        }
        uint mag = gridSize!=0 ? grid[index] : w[p.z / 4u + index];
        if (op == 29u) {
            bool neg = (negative & (8u << (4u * (j >> 1)))) != 0u;
            result[j] = int(fold_iq1m(mag, neg));
        } else {
            result[j] = int(signed_grid(mag, signs >> (4u * j)));
        }
    }
    return result;
}

float fmt_scale() {
    if (op == 21u) return 1.0;
    if (op == 18u) return 0.25;
    return 0.125;
}

// For two or four tokens per row group, distribute equal g across banks.
uint x_index(uint t, uint g) {
    return 16*t + (g ^ (4*(t&1) + (t&2)));
}

void main() {
    uint job = p.d + 3u * gl_WorkGroupID.y;
    uint slot = floatBitsToUint(v[job]);
    uint list = floatBitsToUint(v[job + 1u]);
    uint n = floatBitsToUint(v[job + 2u]);
    bank = slot & 7u;

    uint wave = gl_SubgroupID;
    uint lane = gl_SubgroupInvocationID;
    const uint blocks = gateUp ? 8u : 2u;
    const uint rows = gateUp ? 512u : 2048u;
    uint plane = gateUp ? wave/4 : 0;
    uint row = (gateUp ? 16u : 32u)*gl_WorkGroupID.x + 4*(gateUp ? wave%4 : wave) + lane/8;
    uint base = (slot >> 3) * p.e + p.y + (plane * 4096u + row * blocks) * p.c;
    uint dst_base = plane == 0u ? p.dst : p.a;
    for (uint i=gl_LocalInvocationID.x; i<gridSize; i+=256)
        grid[i] = w[p.z/4+i];
    uint s_lane = lane & 7u;
    uint row_base_lane = lane & ~7u;

    [[dont_unroll]] for (uint base_t = 0u; base_t < n; base_t += 32u) {
        uint cnt = min(32u, n - base_t);
        if (wave == 0u && lane < cnt) R[lane] = floatBitsToUint(v[list + base_t + lane]);
        barrier();

        uint P = cnt <= 8u ? 8u : cnt <= 16u ? 4u : 2u;
        uint T = 8u / P;
        uint s = s_lane & (P - 1u);
        uint tt = s_lane / P;

        float acc[8];
        [[unroll]] for (uint j = 0u; j < 8u; ++j) acc[j] = 0.0;

        [[dont_unroll]] for (uint b=0; b<blocks; ++b) {
            for (uint t=gl_LocalInvocationID.x/16; t<cnt; t+=16) {
                uint route = R[t];
                uint src = p.x + (route>>3)*tokenStride + (gateUp ? 0u : (route&7u)*130u) + 65*b;
                uint g = gl_LocalInvocationID.x%16, at = src+1+4*g;
                X[x_index(t,g)] = floatBitsToInt(vec4(v[at],v[at+1],v[at+2],v[at+3]));
                if (g==0) scales[t] = v[src];
            }
            barrier();

            uint qb = base + b * p.c;
            float d = block_scale(qb) * fmt_scale();
            [[dont_unroll]] for (uint half_b = 0u; half_b < 2u; ++half_b) {
                uint g_own = 8u * half_b + s_lane;
                uint level;
                ivec4 q_own = unpack16_folded(qb, g_own, level);
                float sc_own = d * float(2u * level + 1u);

                [[dont_unroll]] for (uint r = 0u; r < T; ++r) {
                    uint owner = row_base_lane + s + P * r;
                    uint g = 8u * half_b + s + P * r;
                    ivec4 weights = q_own;
                    float sc = sc_own;
                    if (T!=1) {
                        weights = subgroupShuffle(q_own,owner);
                        sc = subgroupShuffle(sc_own,owner);
                    }
                    // Clamp unused accumulators to a live row. Only the store
                    // needs a token mask, including the final partial group.
                    [[unroll]] for (uint j=0; j<8; ++j) {
                        uint tok = min(T*j+tt,cnt-1);
                        ivec4 x = X[x_index(tok,g)];
                        int dot = dotPacked4x8EXT(weights.x,x.x) + dotPacked4x8EXT(weights.y,x.y)
                                + dotPacked4x8EXT(weights.z,x.z) + dotPacked4x8EXT(weights.w,x.w);
                        acc[j] = fma(sc*scales[tok],float(dot),acc[j]);
                    }
                }
            }
            barrier();
        }

        [[unroll]] for (uint j = 0u; j < 8u; ++j) {
            uint tok = T * j + tt;
            float sum = acc[j];
            if (P >= 8u) sum += subgroupShuffleXor(sum, 4u);
            if (P >= 4u) sum += subgroupShuffleXor(sum, 2u);
            sum += subgroupShuffleXor(sum, 1u);
            if (s == 0u && tok < cnt) {
                uint route = R[tok];
                v[dst_base + (route >> 3) * tokenStride + (route & 7u) * rows + row] = sum;
            }
        }
        barrier();
    }
}
