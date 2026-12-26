#ifndef BCI_COMMON_QUANT
#define BCI_COMMON_QUANT
#include "common_math.glsl"
layout(binding=0,std430) readonly buffer PackedWeights { uint w[]; };
#if defined(BCI_FP16_INPUT) || defined(BCI_FP16_OUTPUT)
layout(constant_id=5) const bool NATIVE_HALF_MUL=false;
#endif

// Each shard has its own complete codes, parameter plane and optional
// Whisper bias plane. The 6-bit groups are little-endian bit streams. Load
// a second word only for the codes that actually straddle a word boundary.
uint codeAt(uint i) {
    uint shift=(i*BITS)&31u, j=(i*BITS)>>5;
    uint v=w[j]>>shift;
    if (BITS==6u && shift>26u) v|=w[j+1]<<(32u-shift);
    return v & ((1u<<(BITS&31u))-1u);
}
uint padded(uint cols) { return (cols+31u)&~31u; }
float unpackWeight(uint row, uint col, uint cols, uint rows, bool qwen) {
    uint stride=padded(cols), i=row*stride+col;
    if (BITS==32u) return uintBitsToFloat(w[row*cols+col]);
    if (BITS==16u) return halfAt(w[i/2u],i);
    uint data=codeAt(i);
    uint params=rows*(stride/32u)*BITS;
    if (BITS==8u) {
        // Qwen schema 2 uses one half per 32. SIRLOIN uses a half2 per row.
        float scale=qwen ? halfAt(w[params+i/64u],i/32u) : unpackHalf(w[params+row]).x;
        return fp16(float(bitfieldExtract(int(data),0,8))*scale);
    }
    vec2 pair=unpackHalf(w[params+i/32u]);
    return fp16(fma(float(data),pair.x,pair.y));
}
float weightBias(uint row,uint cols,uint rows) {
    if (BITS==32u) return 0.0;
    uint groups=padded(cols)/32u;
    uint bias=rows*(groups*BITS+(BITS==16u ? 0u : (BITS==8u ? 1u : groups)));
    return halfAt(w[bias+row/2u],row);
}
vec4 signedBytes(uint v,float scale) {
    ivec4 code=bitfieldExtract(ivec4(uvec4(v)>>uvec4(0,8,16,24)),0,8);
#if defined(BCI_FP16_INPUT) || defined(BCI_FP16_OUTPUT)
    // Both operands are exactly representable as half. Preserve the
    // quantizer's single RTE rounding and widen before the FP32 dot.
    if(OP==5u || NATIVE_HALF_MUL) {
        precise f16vec4 value=f16vec4(code)*float16_t(scale);
        return vec4(value);
    }
#endif
    return fp16(vec4(code)*scale);
}
vec4 weight4Full(uint row,uint k,uint cols,uint rows,bool qwen) {
    // Four adjacent coefficients never span two parameter groups. K is
    // aligned to four, so even W6 needs at most two 32-bit reads.
    uint stride=padded(cols), i=row*stride+k;
    if(BITS==16u) return vec4(unpackHalf(w[i/2]),unpackHalf(w[i/2+1]));
    uint params=rows*(stride/32u)*BITS;
    if(BITS==8u) {
        float scale=qwen ? halfAt(w[params+i/64u],i/32u) : unpackHalf(w[params+row]).x;
        return signedBytes(w[i/4],scale);
    }
    uint shift=(i*BITS)&31u, j=(i*BITS)>>5;
    uint v=w[j]>>shift;
    if(BITS==6u && shift>8u) v|=w[j+1]<<(32u-shift);
    uvec4 codes=(uvec4(v)>>(uvec4(0,1,2,3)*BITS))&((1u<<BITS)-1u);
    vec2 pair=unpackHalf(w[params+i/32u]);
    return fp16(fma(vec4(codes),vec4(pair.x),vec4(pair.y)));
}
vec4 weight4(uint row,uint k,uint cols,uint rows,bool qwen) {
    if (k+4u>cols || BITS==32u) {
        vec4 tail=vec4(0);
        for(uint j=0;j<4 && k+j<cols;++j) tail[j]=unpackWeight(row,k+j,cols,rows,qwen);
        return tail;
    }
    return weight4Full(row,k,cols,rows,qwen);
}
#endif
