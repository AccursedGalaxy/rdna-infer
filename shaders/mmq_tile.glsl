// Each Wave32 stages eight rows per K tile. A pair of words per bank pair
// keeps the 16 distinct weight rows disjoint on a 64-bit LDS read.
const uint format = op;
shared uint W[tileSize][34];
shared uvec4 X[tileSize][9];
shared float D[4][tileSize+1];
shared float B[4][tileSize+1];
shared uint DS[4][tileSize+1];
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
    uint lane = gl_SubgroupInvocationID, wave = gl_SubgroupID;
    uint tid = gl_LocalInvocationID.x;
    [[unroll]] for (uint it=0; it<2; ++it) {
        uint r = tid/8 + it*(tileSize/2);
        uint at = p.x + min(tok0+r,p.h-1)*tokenStride + (k0/128)*36;
        X[r][lane%8] = quads[at/4+lane%8];
        if (lane%8<4) DS[lane%8][r] = floatBitsToUint(v[at+32+lane%8]);
    }

    uint group0 = (k0/128%2)*4;
    uint k = lane%8;
    if (format==14) {
        [[dont_unroll]] for (uint it=0; it<8; ++it) {
            uint r = wave + it*(tileSize/8);
            uint row = min(row0+r,p.b-1);
            uint base = p.y + (row*(columns/256)+k0/256)*210;
            uint g = lane/8, sb = group0+g;
            uint lo = word(base+64*(sb/4)+32*(g%2)+4*k) >> (4*(g/2));
            uint hi = word(base+128+32*(sb/4)+4*k) >> (2*g);
            uint q = ((lo&0x0f0f0f0fu) | ((hi&0x03030303u)<<4)) ^ 0x20202020u;
            W[r][lane] = q | ((q&0x20202020u)*6);
            if (k==0) {
                float d = fp16(base+208);
                D[g][r] = d*float(signed_byte(base+192+2*sb));
                B[g][r] = d*float(signed_byte(base+193+2*sb));
            }
        }
        return;
    }

    // Two rows per wave. The second row starts 16 banks after the first.
    [[dont_unroll]] for (uint it=0; it<4; ++it) {
        uint r = wave + 8*(lane/16) + (tileSize==64 ? 16*it : 4*(it%2)+16*(it/2));
        uint row = min(row0+r,p.b-1);
        uint g = (lane/8%2)*2;
        uint col = 8*g+k;
        if (format==8) {
            // Two consecutive 34-byte Q8_0 blocks start on a word boundary.
            uint at = p.y/4 + (row*(columns/64)+k0/64+g/2)*17;
            uint a = w[at+k], b = w[at+k+1];
            W[r][col] = (a>>16) | (b<<16);
            W[r][col+8] = w[at+9+k];
            if (k==0) D[g][r] = unpackHalf2x16(a).x;
            if (k==7) D[g+1][r] = unpackHalf2x16(b).y;
        } else if (format==23) {
            uint base = p.y + (row*(columns/256)+k0/256)*136;
            uint block = lane/4%4, sb = group0+block;
            uint packed = w[base/4+2+4*sb+lane%4];
            W[r][8*block+lane%4] = iq4(packed);
            W[r][8*block+lane%4+4] = iq4(packed>>4);
            if (lane%4==0) {
                uint lo = (byte_at(base+4+sb/2) >> (4*(sb%2)))&15;
                uint hi = (byte_at(base+2+sb/4) >> (2*block))&3;
                D[block][r] = fp16(base)*float(int(lo+16*hi)-32);
            }
        } else {
            uint base = p.y + (row*(columns/256)+k0/256)*(format==12 ? 144u : 176u);
            uint sb = group0+g;
            uint at = base/4 + (format==12 ? 4u : 12u) + 4*sb+k;
            uint packed = w[at];
            uint high = format==13 ? w[base/4+4+k] >> sb : 0u;
            W[r][col] = (packed&0x0f0f0f0fu) | ((high&0x01010101u)<<4);
            W[r][col+8] = ((packed>>4)&0x0f0f0f0fu) | ((high&0x02020202u)<<3);
            if (k<2) {
                uint j = g+k;
                uint a = byte_at(base+4+j), b = byte_at(base+8+j), c = byte_at(base+12+j);
                vec2 scale = unpackHalf2x16(w[base/4]);
                D[j][r] = scale.x*float(group0==0 ? a&63 : ((a>>6)<<4)|(c&15));
                B[j][r] = scale.y*float(group0==0 ? b&63 : ((b>>6)<<4)|(c>>4));
            }
        }
    }
}

const uint rowsPerLane = tileSize/16;
void quantized(uint row0, uint tok0, uint k_start, uint k_end, inout float acc[rowsPerLane][4]) {
    uint tx = gl_LocalInvocationID.x%16, ty = gl_LocalInvocationID.x/16;
    init_pairs();
    [[dont_unroll]] for (uint k0=k_start; k0<k_end; k0+=128) {
        load_quant(row0,tok0,k0);
        barrier();
        // Keep only four packed words per operand in flight. Q6 scales each half separately.
        [[dont_unroll]] for (uint part=0; part<(format==14 ? 8u : 4u); ++part) {
            uint bg = format==14 ? part/2 : part;
            int dot[rowsPerLane][4];
            [[unroll]] for (uint i=0; i<rowsPerLane; ++i)
                [[unroll]] for (uint j=0; j<4; ++j) dot[i][j] = 0;
            [[dont_unroll]] for (uint t=0; t<(format==14 ? 1u : 2u); ++t) {
                uint quad = format==14 ? part : 2*bg+t;
                [[unroll]] for (uint s=0; s<4; ++s) {
                    [[unroll]] for (uint i=0; i<rowsPerLane; ++i) {
                        int weight = int(W[tx+16*i][4*quad+s]);
                        [[unroll]] for (uint j=0; j<4; ++j)
                            dot[i][j] += dotPacked4x8EXT(weight,int(X[ty+(tileSize/4)*j][quad][s]));
                    }
                }
            }
            [[unroll]] for (uint i=0; i<rowsPerLane; ++i) {
                uint r = tx+16*i;
                float scale = format==14 && (part&1)!=0 ? B[bg][r] : D[bg][r];
                [[unroll]] for (uint j=0; j<4; ++j) {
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
