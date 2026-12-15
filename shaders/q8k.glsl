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
    if (lane == 0) {
#ifdef ROUTED
        v[dst] = factor == 0 ? 0 : float(1.0lf/double(factor));
#else
        v[dst] = factor;
#endif
    }
    for (uint i = lane; i < 64; i += 32) {
        uint qa = 0;
        for (uint j = 0; j < 4; ++j) {
            precise float a = v[x + 4*i + j] * factor;
            qa |= (uint(min(127, int(roundEven(a)))) & 255) << (8*j);
        }
        v[dst+1+i] = uintBitsToFloat(qa);
    }
}

float cpu_swiglu(float gate, float up) {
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
