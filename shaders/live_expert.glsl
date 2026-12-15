vec4 signed_grid(uint word, uint signs) {
    uvec4 bytes = (uvec4(word) >> uvec4(0, 8, 16, 24)) & 255;
    vec4 m = vec4(bytes);
    return mix(m, -m, notEqual(uvec4(signs) & uvec4(1, 2, 4, 8), uvec4(0)));
}

float dot4_acc(uint x, vec4 g, float acc) {
    return fma(v[x], g.x, fma(v[x+1], g.y, fma(v[x+2], g.z, fma(v[x+3], g.w, acc))));
}

// IQ3_XXS uses 16 lanes per block and two reverse-order FMA chains per lane.
float iq3_dot(uint base, uint x, uint row, uint blocks) {
    uint lane = gl_SubgroupInvocationID;
    // Reduce each half of the reference Wave64 independently.
    precise vec2 acc = vec2(0.0);
    for (uint b = lane / 16; b < blocks; b += 2) {
        uint block = row * blocks + b;
        uint q = base + 2048 + 24 * block;
        uint meta = w[q + 16 + (lane % 16) / 2];
        float d = unpackHalf2x16(w[base + block / 2])[block & 1];
        d *= (0.5 + float(meta >> 28)) * 0.5;
        uint codes = w[q + lane % 16];
        for (uint i = 0; i < 2; ++i) {
            uint s = (meta >> (7 * (2 * (lane & 1) + i))) & 127;
            s |= (bitCount(s) & 1u) << 7;
            uint start = x + 256*b + 16*(lane % 16) + 8*i;
            vec4 low = signed_grid(w[1024 + octet(codes, 2*i)], s);
            vec4 high = signed_grid(w[1024 + octet(codes, 2*i+1)], s >> 4);
            precise float dot8 = dot4_acc(start, low, dot4_acc(start+4, high, 0.0));
            uint half_wave = (b / 2) & 1;
            // Round the first product before the second FMA. Both share d.
            if (down && i == 0) {
                precise float first = d * dot8;
                acc.x = first;
            } else if (down) {
                acc.x = float(fma(double(d), double(dot8), double(acc.x)));
            } else {
                acc[half_wave] = fma(d, dot8, acc[half_wave]);
            }
        }
    }
    if (down) {
        precise float sum = acc.x;
        for (uint delta = 1; delta < 32; delta <<= 1)
            sum += subgroupShuffleXor(sum, delta);
        return sum;
    }
    vec2 sums = subgroupAdd(acc);
    return sums.x + sums.y;
}

// One wave per activation block. Store the rounded quantizer before inversion.
void quantize(uint x, uint dst) {
    uint lane = gl_SubgroupInvocationID;
    float peak = 0.0;
    uint at = 0;
    for (uint j = 0; j < 8; ++j) {
        uint i = 8*lane + j;
        float a = abs(v[x+i]);
        if (a > peak) {
            peak = a;
            at = i;
        }
    }
    float maxval = subgroupMax(peak);
    uint first = subgroupMin(peak == maxval ? at : 256u);
    precise float factor = maxval == 0 ? 0 : float(-127.0lf / double(v[x+first]));
    if (lane == 0)
        v[dst] = factor;
    for (uint i = lane; i < 64; i += 32) {
        uint qa = 0;
        for (uint j = 0; j < 4; ++j) {
            precise float a = v[x + 4*i + j] * factor;
            qa |= (uint(min(127, int(roundEven(a)))) & 255) << (8*j);
        }
        v[dst+1+i] = uintBitsToFloat(qa);
    }
}

float q8_dot(uint base, uint x, uint row, uint blocks) {
    uint lane = gl_SubgroupInvocationID;
    precise float acc = 0.0;
    for (uint b = 0; b < blocks; ++b) {
        uint start = x + 65*b;
        float factor = v[start];
        precise float scale = factor == 0 ? 0 : float(1.0lf / double(factor));
        uint block = row * blocks + b;
        uint q = base + 2048 + block * (down ? 27 : 16);
        int partial = 0;
        for (uint i = lane; i < 64; i += 32) {
            uint group = i / 8;
            uint code, signs, mag, level;
            if (down) {
                uint high = octet(w[q + 16 + group/4], group);
                code = octet(w[q + i/4], i) | (((high >> (i%8)) & 1u) << 8);
                mag = w[1536 + code];
                signs = octet(w[q + 18 + group], i/2);
                level = (w[q + 26] >> (4*group)) & 15;
            } else {
                uint meta = w[q + 2*group + 1];
                code = octet(w[q + 2*group], i/2);
                mag = w[1024 + 2*code + (i & 1)];
                signs = (meta >> (7*((i/2)%4))) & 127;
                signs |= (bitCount(signs) & 1u) << 7;
                level = meta >> 28;
            }
            signs >>= 4*(i & 1);
            uint qa = floatBitsToUint(v[start+1+i]), qw = 0;
            for (uint j = 0; j < 4; ++j) {
                int m = int(octet(mag, j));
                int z = ((signs >> j) & 1) != 0 ? -m : m;
                qw |= (uint(z) & 255) << (8*j);
            }
            partial += dotPacked4x8EXT(int(qw), int(qa)) * int(2*level + 1);
        }
        partial += subgroupShuffleXor(partial, 16);
        partial += subgroupShuffleXor(partial, 8);
        float d = unpackHalf2x16(w[base + block/2])[block & 1];
        precise float product_scale = d * scale;
        acc = fma(product_scale, float(partial), acc);
    }
    for (uint delta = 4; delta > 0; delta >>= 1)
        acc += subgroupShuffleXor(acc, delta);
    return down ? acc : acc * 0.125;
}

float matvec(uint base, uint x, uint row) {
    const uint blocks = down ? 2 : 8;
    uint packed = pc.output_base + 47104 + (down ? 130*gl_WorkGroupID.y : 0);
    return format_id == 18 ? iq3_dot(base, x, row, blocks) : q8_dot(base, packed, row, blocks);
}

float swiglu(float gate, float up) {
    if (format_id == 18)
        return gate / (1.0 + exp(-gate)) * up;
    // Pinned AVX2 exp range reduction and polynomial, followed by rounded division.
    precise float x = -gate;
    precise float n = fma(x, uintBitsToFloat(0x3fb8aa3bu), 12582912.0) - 12582912.0;
    precise float b = fma(-n, uintBitsToFloat(0x35bfbe8eu), fma(-n, uintBitsToFloat(0x3f317200u), x));
    precise float u = b * b;
    precise float hi = fma(uintBitsToFloat(0x3c072010u), b, uintBitsToFloat(0x3d2b9f17u));
    precise float lo = fma(uintBitsToFloat(0x3e2aaf33u), b, uintBitsToFloat(0x3efffedbu));
    precise float j = fma(fma(hi, u, lo), u, uintBitsToFloat(0x3f7ffff6u) * b);
    precise float k = ldexp(1.0, int(n));
    precise float denom = 1.0 + fma(j, k, k);
    return float(double(gate) / double(denom)) * up;
}
