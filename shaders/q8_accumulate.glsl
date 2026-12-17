float q8_accumulate(float acc, float scale, vec4 a, vec4 b, vec4 x, vec4 y) {
    // Match Wave64 decode. Two dot() calls can round differently across tiles.
    precise float sum = b[3]*y[3];
    for (int i=2; i>=0; --i) sum = fma(b[i],y[i],sum);
    for (int i=3; i>=0; --i) sum = fma(a[i],x[i],sum);
    precise float result = fma(scale,sum,acc);
    return result;
}
