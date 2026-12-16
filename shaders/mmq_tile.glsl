// Flat strides survive NIR array shrinking. Sixteen weight rows at an
// 18-word stride occupy disjoint bank pairs for a fixed 64-bit read.
const uint format = op;
const uint rowLanes = tileSize==32 ? 16 : 8;
const uint rowsPerLane = tileSize/rowLanes;
const uint colsPerLane = tileSize==8 ? 1 : 4;
shared uint W[tileSize==64 ? 64*18 : 32*34];
shared uvec4 X[tileSize==64 ? 64*5 : 32*9];
shared float D[2][tileSize], B[2][tileSize];
shared uint DS[2][tileSize];
shared uint pairs[256];
layout(binding=1,std430) readonly buffer PackedInput { uvec4 quads[]; };

uint word(uint at) {
    uint lo = w[at/4];
    return (at&2)==0 ? lo : (lo>>16) | (w[at/4+1]<<16);
}

void init_pairs() {
    if (format==23) {
        for (uint j=gl_LocalInvocationID.x; j<256; j+=gl_WorkGroupSize.x)
            pairs[j] = floatBitsToUint(v[p.z+j]);
        barrier();
    }
}

uint iq4(uint x) {
    uint lo = (x&15) | ((x>>4)&240);
    uint hi = ((x>>16)&15) | ((x>>20)&240);
    return pairs[lo] | (pairs[hi]<<16);
}

void load_quant(uint row0, uint tok0, uint k0) {
    uint tid = gl_LocalInvocationID.x;
    uint halfTile = k0/64%2;
    // The packed input still groups four scales after 128 values.
    [[unroll]] for (uint it=0; it<(tileSize==64 ? 2 : 1); ++it) {
        uint r = tid/4 + 32*it;
        uint at = p.x + min(tok0+r,p.h-1)*tokenStride + (k0/128)*36;
        X[5*r+tid%4] = quads[at/4+4*halfTile+tid%4];
    }
    if (tid<2*tileSize) {
        uint r = tid/2;
        uint at = p.x + min(tok0+r,p.h-1)*tokenStride + (k0/128)*36;
        DS[tid%2][r] = floatBitsToUint(v[at+32+2*halfTile+tid%2]);
    }

    uint first = k0/32%8;
    uint k = tid%8;
    // Eight lanes expand one 64-value row. Load metadata separately so
    // the payload loop has no masked scale loads.
    [[unroll]] for (uint it=0; it<(tileSize==64 ? 4 : 2); ++it) {
        uint r = tid/8 + (tileSize==8 ? 4 : 16)*it;
        uint row = min(row0+r,p.b-1);
        uint block = row*(columns/256)+k0/256;
        uint dst = 18*r;
        if (format==8) {
            uint at = p.y/4 + (row*(columns/64)+k0/64)*17;
            uint a = w[at+k], b = w[at+k+1];
            W[dst+k] = (a>>16) | (b<<16);
            W[dst+k+8] = w[at+9+k];
        } else if (format==23) {
            uint packed = w[p.y/4+block*34+2+4*first+k];
            uint col = dst+8*(k/4)+k%4;
            W[col] = iq4(packed);
            W[col+4] = iq4(packed>>4);
        } else if (format==14) {
            uint base = p.y + block*210;
            uint hi = word(base+128+32*(first/4)+4*k) >> (2*(first%4));
            [[unroll]] for (uint g=0; g<2; ++g) {
                uint lo = word(base+64*(first/4)+32*g+4*k) >> (4*(first/2%2));
                uint q = ((lo&0x0f0f0f0fu) | (((hi>>(2*g))&0x03030303u)<<4)) ^ 0x20202020u;
                W[dst+8*g+k] = q | ((q&0x20202020u)*6);
            }
        } else {
            uint at = p.y/4 + block*(format==12 ? 36u : 44u);
            uint packed = w[at+(format==12 ? 4u : 12u)+4*first+k];
            uint high = format==13 ? w[at+4+k] >> first : 0u;
            W[dst+k] = (packed&0x0f0f0f0fu) | ((high&0x01010101u)<<4);
            W[dst+k+8] = ((packed>>4)&0x0f0f0f0fu) | ((high&0x02020202u)<<3);
        }
    }
    if (tid<2*tileSize) {
        uint r = tid/2, g = tid%2, sb = first+g;
        uint row = min(row0+r,p.b-1);
        uint block = row*(columns/256)+k0/256;
        if (format==8) {
            uint at = p.y/4 + (row*(columns/64)+k0/64)*17;
            D[g][r] = unpackHalf2x16(w[at+8*g])[g];
        } else if (format==23) {
            uint at = p.y/4+block*34;
            uint meta = w[at];
            uint scale = bitfieldExtract(w[at+1],int(4*sb),4) |
                         (bitfieldExtract(meta,int(16+2*sb),2)<<4);
            D[g][r] = unpackHalf2x16(meta).x*float(int(scale)-32);
        } else if (format==14) {
            uint base = p.y+block*210;
            float d = fp16(base+208);
            D[g][r] = d*float(signed_byte(base+192+2*sb));
            B[g][r] = d*float(signed_byte(base+193+2*sb));
        } else {
            uint at = p.y/4 + block*(format==12 ? 36u : 44u);
            uint shift = 8*(sb%4);
            vec2 scale = unpackHalf2x16(w[at]);
            uint a = w[at+1]>>shift, b = w[at+2]>>shift, c = w[at+3]>>shift;
            D[g][r] = scale.x*float(sb<4 ? a&63 : ((a>>2)&48)|(c&15));
            B[g][r] = scale.y*float(sb<4 ? b&63 : ((b>>2)&48)|((c>>4)&15));
        }
    }
}

void quantized(uint row0, uint tok0, uint k_start, uint k_end, inout float acc[rowsPerLane][colsPerLane]) {
    uint tx = gl_LocalInvocationID.x%rowLanes, ty = gl_LocalInvocationID.x/rowLanes;
    init_pairs();
    [[dont_unroll]] for (uint k0=k_start; k0<k_end; k0+=64) {
        load_quant(row0,tok0,k0);
        barrier();
        // Keep only four packed words per operand in flight. Q6 scales each half separately.
        [[dont_unroll]] for (uint part=0; part<(format==14 ? 4u : 2u); ++part) {
            uint bg = format==14 ? part/2 : part;
            int dot[rowsPerLane][colsPerLane];
            [[unroll]] for (uint i=0; i<rowsPerLane; ++i)
                [[unroll]] for (uint j=0; j<colsPerLane; ++j) dot[i][j] = 0;
            [[dont_unroll]] for (uint t=0; t<(format==14 ? 1u : 2u); ++t) {
                uint quad = format==14 ? part : 2*bg+t;
                [[unroll]] for (uint s=0; s<4; ++s) {
                    [[unroll]] for (uint i=0; i<rowsPerLane; ++i) {
                        int weight = int(W[18*(tx+rowLanes*i)+4*quad+s]);
                        [[unroll]] for (uint j=0; j<colsPerLane; ++j)
                            dot[i][j] += dotPacked4x8EXT(weight,int(X[5*(ty+(tileSize/4)*j)+quad][s]));
                    }
                }
            }
            [[unroll]] for (uint i=0; i<rowsPerLane; ++i) {
                uint r = tx+rowLanes*i;
                float scale = format==14 && (part&1)!=0 ? B[bg][r] : D[bg][r];
                [[unroll]] for (uint j=0; j<colsPerLane; ++j) {
                    vec2 ds = unpackHalf2x16(DS[bg][ty+(tileSize/4)*j]);
                    acc[i][j] = fma(scale*ds.x,float(dot[i][j]),acc[i][j]);
                    if (format==12 || format==13)
                        acc[i][j] = fma(-B[bg][r],ds.y,acc[i][j]);
                }
            }
        }
        barrier();
    }
}
