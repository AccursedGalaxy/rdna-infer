// Fold the ±1/8 offset into signed bytes before the integer dot.
uint fold_iq1(uint mag, bool neg) {
    uint b = ((mag & 0x1f1f1f1fu) << 3) ^ 0x80808080u;
    return (neg ? (b - 0x01010101u) : (b + 0x01010101u)) ^ 0x80808080u;
}

// Each 32-weight group has four 11-bit indices and one signed delta.
ivec4 iq1_s(uint q, uint group, out uint level) {
    uint meta = read16(q + 34u + 2u * (group >> 1u));
    uint lo = read16(q + 2u + 2u * group);
    uint hi = meta >> (6u * (group & 1u));
    level = (meta >> 12u) & 7u;
    ivec4 result;
    for (uint j = 0u; j < 2u; ++j) {
        uint id = ((lo >> (8u*j)) & 255u) | (((hi >> (3u*j)) & 7u) << 8u);
        uint base = p.z / 4u + 2u * id;
        result[2u*j] = int(fold_iq1(w[base], (meta & 32768u) != 0u));
        result[2u*j+1u] = int(fold_iq1(w[base+1u], (meta & 32768u) != 0u));
    }
    return result;
}
