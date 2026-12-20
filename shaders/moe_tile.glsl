#ifdef NANO_MX_TILE
// E2M1 magnitudes doubled to absorb the half step into the E8M0 scale.
float mx_value(uint code) {
    uint mag = code&7u;
    float x = float(mag<4 ? mag : (2u+(mag&1u))<<((mag>>1)-1u));
    return (code&8u)!=0 ? -x : x;
}

// Each lane owns four low/high nibble pairs. Share the 17-byte blocks
// across routes for this expert without changing the order of the dot product.
void mx_tile() {
    uint row = gl_WorkGroupID.x, job = gl_WorkGroupID.y, lane = gl_SubgroupInvocationID;
    uint base, list = 0, count = 1;
    if (p.c==0) {
        uint id = floatBitsToUint(v[p.d+job]);
        bank = 5+mode;
        base = id*p.b*(p.a/32)*17;
    } else {
        uint header = p.d+3*job;
        uint slot = floatBitsToUint(v[header]);
        list = floatBitsToUint(v[header+1]);
        count = floatBitsToUint(v[header+2]);
        bank = slot%8;
        base = (slot/8)*4096+p.y;
    }
    base += row*(p.a/32)*17;
    uint group = (lane%4)*4;
    uint src[batch], dst[batch];
    float acc[batch];
    for (uint t=0; t<batch; ++t) {
        uint route = p.c==0 ? job : floatBitsToUint(v[list+min(t,count-1)]);
        uint off = (route/10)*(256u<<10);
        src[t] = off+p.x+(mode==0 ? 0 : (route%10)*4096);
        dst[t] = off+p.dst+(route%10)*p.b+row;
        acc[t] = 0;
    }
    for (uint b=lane/4; b<p.a/32; b+=16) {
        uint q = base+17*b;
        float scale = exp2(float(read8(q))-128.0);
        uint at = q+1+group, shift = 8*(at%4);
        uint word = pool[bank].words[at/4] >> shift;
        if (shift!=0) word |= pool[bank].words[at/4+1] << (32-shift);
        for (uint t=0; t<batch; ++t) {
            uint x = src[t]+32*b+group;
            precise float sum = 0;
            for (int j=3; j>=0; --j) {
                uint pair = word>>(8*j);
                sum = fma(mx_value(pair>>4),v[x+16+j],sum);
                sum = fma(mx_value(pair),v[x+j],sum);
            }
            acc[t] = fma(scale,sum,acc[t]);
        }
    }
    for (uint t=0; t<batch; ++t) {
        float result = subgroupAdd(acc[t]);
        if (lane==0 && t<count) v[dst[t]] = result;
    }
}
#else
layout(local_size_x=256) in;

layout(binding=3, std430) readonly buffer Experts { uint words[]; } pool[8];
uint bank;

// Eight waves share the activations of 32 output rows. Keep scales
// separate so every 16-value dot reads an aligned vector.
const uint xBlocks = gateUp ? 1u : 2u;
// Fixed eight-lane reductions need only eight routes in shared memory.
const bool fixedOrder = (mode & 2u) != 0u;
const uint topK = (mode & 4u) != 0u ? 10u : 8u;
const bool sharedInput = gateUp || (mode & 8u) != 0u;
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
    if (op == 14u) return scale16(q + 208u);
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

#include "iq1.glsl"

const uint IQ4_LUT[16] = uint[16](
    0x81u, 0x98u, 0xadu, 0xbfu, 0xcfu, 0xddu, 0xeau, 0xf6u,
    0x01u, 0x0du, 0x19u, 0x26u, 0x35u, 0x45u, 0x59u, 0x71u
);

ivec4 unpack16_folded(uint q, uint group, out uint level, out uint mn) {
    uint g = group >> 1, side = group & 1u;
    uint codes, signs = 0u, negative = 0u;
    mn = 0u;
    if (op == 19u) return iq1_s(q, group, level);
    if (op == 14u) {
        uint side = group >> 3u;
        uint sub = group & 7u;
        uint qg = sub >> 1u;
        uint hq = sub & 1u;
        level = read8(q + 192u + group);
        uint ql_off = q + 64u * side + 32u * (qg & 1u) + 16u * hq;
        uint qh_off = q + 128u + 32u * side + 16u * hq;
        uint ql_sh = 4u * (qg >> 1u);
        uint qh_sh = 2u * qg;
        ivec4 result;
        [[unroll]] for (uint j = 0u; j < 4u; ++j) {
            uint lo = (read32(ql_off + 4u * j) >> ql_sh) & 0x0f0f0f0fu;
            uint hi = ((read32(qh_off + 4u * j) >> qh_sh) & 0x03030303u) << 4u;
            uint qs = lo | hi;
            result[j] = int(((qs | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
        return result;
    }
    if (op == 23u) {
        uint lo = (read8(q + 4u + (g >> 1u)) >> (4u * (g & 1u))) & 15u;
        uint hi = (read16(q + 2u) >> (2u * g)) & 3u;
        level = lo | (hi << 4u);
        ivec4 result;
        uint base_w = q / 4u + 2u + 4u * g;
        [[unroll]] for (uint j = 0u; j < 4u; ++j) {
            uint u = pool[bank].words[base_w + j] >> (4u * side);
            result[j] = int(
                IQ4_LUT[u & 15u] |
                (IQ4_LUT[(u >> 8u) & 15u] << 8u) |
                (IQ4_LUT[(u >> 16u) & 15u] << 16u) |
                (IQ4_LUT[(u >> 24u) & 15u] << 24u)
            );
        }
        return result;
    }
    if (op == 12u) {
        uint shift = 8u * (g & 3u);
        uint a = pool[bank].words[q / 4u + 1u] >> shift;
        uint b = pool[bank].words[q / 4u + 2u] >> shift;
        uint c = pool[bank].words[q / 4u + 3u] >> shift;
        level = g < 4u ? (a & 63u) : (((a >> 2u) & 48u) | (c & 15u));
        mn = g < 4u ? (b & 63u) : (((b >> 2u) & 48u) | ((c >> 4u) & 15u));
        ivec4 result;
        uint base_w = q / 4u + 4u + 8u * (g >> 1u) + 4u * side;
        uint nib = 4u * (g & 1u);
        [[unroll]] for (uint j = 0u; j < 4u; ++j)
            result[j] = int((pool[bank].words[base_w + j] >> nib) & 0x0f0f0f0fu);
        return result;
    }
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
            result[j] = int(fold_iq1(mag, neg));
        } else {
            result[j] = int(signed_grid(mag, signs >> (4u * j)));
        }
    }
    return result;
}

float fmt_scale() {
    if (op == 14u || op == 21u || op == 23u || op == 12u) return 1.0;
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
    uint blocks = gateUp ? (p.f != 0u ? p.f / 256u : 8u) : (p.a != 0u ? p.a / 256u : 2u);
    uint rows = p.b != 0u ? p.b : (gateUp ? 512u : 2048u);
    bool preload_x = !gateUp && blocks <= 2u;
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

        if (preload_x) {
            for (uint b = 0u; b < blocks; ++b) {
                for (uint t = gl_LocalInvocationID.x / 16u; t < cnt; t += 16u) {
                    uint route = R[t];
                    uint src = p.x + (route / topK) * tokenStride + (route % topK) * (blocks * 65u) + 65u * b;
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
            uint base0 = (slot >> 3) * p.e + p.y + (plane * rows * blocks + row0 * blocks) * p.c;
            uint base1 = base0 + rowPairStride * blocks * p.c;

            float acc0[8], acc1[8];
            [[unroll]] for (uint j = 0u; j < 8u; ++j) {
                acc0[j] = 0.0;
                acc1[j] = 0.0;
            }

            [[dont_unroll]] for (uint b = 0u; b < blocks; ++b) {
                if (!preload_x) {
                    for (uint t = gl_LocalInvocationID.x / 16u; t < cnt; t += 16u) {
                        uint route = R[t];
                        uint src = p.x + (route / topK) * tokenStride
                                 + (sharedInput ? 0u : (route % topK) * (blocks * 65u)) + 65u * b;
                        uint g = gl_LocalInvocationID.x % 16u, at = src + 1u + 4u * g;
                        X[x_index(t, g)] = floatBitsToInt(vec4(v[at], v[at + 1u], v[at + 2u], v[at + 3u]));
                        if (g == 0u) scales[t] = v[src];
                    }
                    barrier();
                }

                uint b_lds = preload_x ? b : 0u;
                float sx[8];
                [[unroll]] for (uint j = 0u; j < 8u; ++j)
                    if (T * j < cnt) sx[j] = scales[b_lds * routes + min(T * j + tt, cnt - 1u)];

                uint qb0 = base0 + b * p.c;
                uint qb1 = base1 + b * p.c;
                float d0 = block_scale(qb0) * fmt_scale();
                float d1 = block_scale(qb1) * fmt_scale();
                float dm0 = op == 12u ? unpackHalf2x16(pool[bank].words[qb0 / 4u]).y : 0.0;
                float dm1 = op == 12u ? unpackHalf2x16(pool[bank].words[qb1 / 4u]).y : 0.0;
                [[dont_unroll]] for (uint half_b = 0u; half_b < 2u; ++half_b) {
                    uint g_own = 8u * half_b + s_lane;
                    uint level0, level1, mn0, mn1;
                    ivec4 q_own0 = unpack16_folded(qb0, g_own, level0, mn0);
                    ivec4 q_own1 = unpack16_folded(qb1, g_own, level1, mn1);
                    float sc_own0 = d0 * (op == 14u ? float(bitfieldExtract(int(level0), 0, 8))
                                        : op == 23u ? float(int(level0) - 32)
                                        : op == 12u ? float(level0)
                                                    : float(2u * level0 + 1u));
                    float sc_own1 = d1 * (op == 14u ? float(bitfieldExtract(int(level1), 0, 8))
                                        : op == 23u ? float(int(level1) - 32)
                                        : op == 12u ? float(level1)
                                                    : float(2u * level1 + 1u));
                    float mb_own0 = op == 12u ? -dm0 * float(mn0) : 0.0;
                    float mb_own1 = op == 12u ? -dm1 * float(mn1) : 0.0;

                    [[dont_unroll]] for (uint r = 0u; r < T; ++r) {
                        uint owner = row_base_lane + s + P * r;
                        uint g = 8u * half_b + s + P * r;
                        ivec4 w0 = q_own0, w1 = q_own1;
                        float sc0 = sc_own0, sc1 = sc_own1;
                        float mb0 = mb_own0, mb1 = mb_own1;
                        if (T != 1u) {
                            w0 = subgroupShuffle(q_own0, owner);
                            w1 = subgroupShuffle(q_own1, owner);
                            sc0 = subgroupShuffle(sc_own0, owner);
                            sc1 = subgroupShuffle(sc_own1, owner);
                            if (op == 12u) {
                                mb0 = subgroupShuffle(mb_own0, owner);
                                mb1 = subgroupShuffle(mb_own1, owner);
                            }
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
                                if (op == 12u) {
                                    int sumx = dotPacked4x8EXT(0x01010101, x.x) + dotPacked4x8EXT(0x01010101, x.y)
                                             + dotPacked4x8EXT(0x01010101, x.z) + dotPacked4x8EXT(0x01010101, x.w);
                                    acc0[j] = fma(mb0 * sx[j], float(sumx), acc0[j]);
                                    acc1[j] = fma(mb1 * sx[j], float(sumx), acc1[j]);
                                }
                            }
                        }
                    }
                }
                if (!preload_x) barrier();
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
                        uint out_at = dst_base + (route / topK) * tokenStride + (route % topK) * rows;
                        v[out_at + row0] = sum0;
                        v[out_at + row1] = sum1;
                    }
                }
            }
        }
        barrier();
    }
}
#endif
