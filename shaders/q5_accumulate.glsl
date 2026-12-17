float q5_accumulate(float acc, float d, float s, float scale, float off, int partial) {
    // Match decode's two FMAs even when the tile's precise fold forbids contraction.
    precise float result = fma(-off, 0.5f*s, fma(d*scale, float(partial), acc));
    return result;
}
