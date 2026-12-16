layout(local_size_x=256) in;

layout(binding=3, std430) readonly buffer Experts { uint words[]; } pool[8];
uint bank;

// Eight waves share the activations of 32 output rows. Keep scales
// separate so every 16-value dot reads an aligned vector.
const uint xBlocks = gateUp ? 1u : 2u;
// Fixed eight-lane reductions need only eight routes in shared memory.
const bool fixedOrder = (mode & 2u) != 0u;
const uint routes = fixedOrder ? 8u : 32u;
shared ivec4 X[xBlocks * routes * 16u];
shared float scales[xBlocks * routes];
const uint gridSize = op==21 ? 512u : (gateUp && op==22 ? 2048u : 0u);
shared uint grid[gridSize==0 ? 1 : gridSize];
shared uint R[routes];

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
    const uint rowPairStride = gateUp ? 16u : 32u;
    const uint rowTiles = gateUp ? 1u : 2u;
    uint plane = gateUp ? wave / 4u : 0u;
    uint dst_base = plane == 0u ? p.dst : p.a;
    for (uint i = gl_LocalInvocationID.x; i < gridSize; i += 256u)
        grid[i] = w[p.z / 4u + i];
    uint s_lane = lane & 7u;
    uint row_base_lane = lane & ~7u;

    [[dont_unroll]] for (uint base_t = 0u; base_t < n; base_t += routes) {
        uint cnt = min(routes, n - base_t);
        if (wave == 0u && lane < cnt) R[lane] = floatBitsToUint(v[list + base_t + lane]);
        barrier();

        if (!gateUp) {
            [[unroll]] for (uint b = 0u; b < 2u; ++b) {
                for (uint t = gl_LocalInvocationID.x / 16u; t < cnt; t += 16u) {
                    uint route = R[t];
                    uint src = p.x + (route >> 3) * tokenStride + (route & 7u) * 130u + 65u * b;
                    uint g = gl_LocalInvocationID.x % 16u, at = src + 1u + 4u * g;
                    X[b * (routes * 16u) + x_index(t, g)] = floatBitsToInt(vec4(v[at], v[at + 1u], v[at + 2u], v[at + 3u]));
                    if (g == 0u) scales[b * routes + t] = v[src];
                }
            }
            barrier();
        }

        uint P = fixedOrder || cnt <= 8u ? 8u : cnt <= 16u ? 4u : 2u;
        uint T = 8u / P;
        uint s = s_lane & (P - 1u);
        uint tt = s_lane / P;

        [[dont_unroll]] for (uint rt = 0u; rt < rowTiles; ++rt) {
            uint row0 = (gateUp ? 32u : 128u) * gl_WorkGroupID.x + (gateUp ? 0u : 64u * rt)
                      + 4u * (gateUp ? wave % 4u : wave) + lane / 8u;
            uint row1 = row0 + rowPairStride;
            uint base0 = (slot >> 3) * p.e + p.y + (plane * 4096u + row0 * blocks) * p.c;
            uint base1 = base0 + rowPairStride * blocks * p.c;

            float acc0[8], acc1[8];
            [[unroll]] for (uint j = 0u; j < 8u; ++j) {
                acc0[j] = 0.0;
                acc1[j] = 0.0;
            }

            [[dont_unroll]] for (uint b = 0u; b < blocks; ++b) {
                if (gateUp) {
                    for (uint t = gl_LocalInvocationID.x / 16u; t < cnt; t += 16u) {
                        uint route = R[t];
                        uint src = p.x + (route >> 3) * tokenStride + 65u * b;
                        uint g = gl_LocalInvocationID.x % 16u, at = src + 1u + 4u * g;
                        X[x_index(t, g)] = floatBitsToInt(vec4(v[at], v[at + 1u], v[at + 2u], v[at + 3u]));
                        if (g == 0u) scales[t] = v[src];
                    }
                    barrier();
                }

                uint b_lds = gateUp ? 0u : b;
                float sx[8];
                [[unroll]] for (uint j = 0u; j < 8u; ++j)
                    if (T * j < cnt) sx[j] = scales[b_lds * routes + min(T * j + tt, cnt - 1u)];

                uint qb0 = base0 + b * p.c;
                uint qb1 = base1 + b * p.c;
                float d0 = block_scale(qb0) * fmt_scale();
                float d1 = block_scale(qb1) * fmt_scale();
                [[dont_unroll]] for (uint half_b = 0u; half_b < 2u; ++half_b) {
                    uint g_own = 8u * half_b + s_lane;
                    uint level0, level1;
                    ivec4 q_own0 = unpack16_folded(qb0, g_own, level0);
                    ivec4 q_own1 = unpack16_folded(qb1, g_own, level1);
                    float sc_own0 = d0 * float(2u * level0 + 1u);
                    float sc_own1 = d1 * float(2u * level1 + 1u);

                    [[dont_unroll]] for (uint r = 0u; r < T; ++r) {
                        uint owner = row_base_lane + s + P * r;
                        uint g = 8u * half_b + s + P * r;
                        ivec4 w0 = q_own0, w1 = q_own1;
                        float sc0 = sc_own0, sc1 = sc_own1;
                        if (T != 1u) {
                            w0 = subgroupShuffle(q_own0, owner);
                            w1 = subgroupShuffle(q_own1, owner);
                            sc0 = subgroupShuffle(sc_own0, owner);
                            sc1 = subgroupShuffle(sc_own1, owner);
                        }
                        [[unroll]] for (uint j = 0u; j < 8u; ++j) {
                            if (T * j < cnt) {
                                uint tok = min(T * j + tt, cnt - 1u);
                                ivec4 x = X[b_lds * (routes * 16u) + x_index(tok, g)];
                                int dot0 = dotPacked4x8EXT(w0.x, x.x) + dotPacked4x8EXT(w0.y, x.y)
                                         + dotPacked4x8EXT(w0.z, x.z) + dotPacked4x8EXT(w0.w, x.w);
                                int dot1 = dotPacked4x8EXT(w1.x, x.x) + dotPacked4x8EXT(w1.y, x.y)
                                         + dotPacked4x8EXT(w1.z, x.z) + dotPacked4x8EXT(w1.w, x.w);
                                acc0[j] = fma(sc0 * sx[j], float(dot0), acc0[j]);
                                acc1[j] = fma(sc1 * sx[j], float(dot1), acc1[j]);
                            }
                        }
                    }
                }
                if (gateUp) barrier();
            }

            [[unroll]] for (uint j = 0u; j < 8u; ++j) {
                if (T * j < cnt) {
                    uint tok = T * j + tt;
                    float sum0 = acc0[j];
                    float sum1 = acc1[j];
                    if (P >= 8u) { sum0 += subgroupShuffleXor(sum0, 4u); sum1 += subgroupShuffleXor(sum1, 4u); }
                    if (P >= 4u) { sum0 += subgroupShuffleXor(sum0, 2u); sum1 += subgroupShuffleXor(sum1, 2u); }
                    sum0 += subgroupShuffleXor(sum0, 1u);
                    sum1 += subgroupShuffleXor(sum1, 1u);
                    if (s == 0u && tok < cnt) {
                        uint route = R[tok];
                        uint out_at = dst_base + (route >> 3) * tokenStride + (route & 7u) * rows;
                        v[out_at + row0] = sum0;
                        v[out_at + row1] = sum1;
                    }
                }
            }
        }
        barrier();
    }
}
