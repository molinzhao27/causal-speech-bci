#ifndef BCI_COMMON_MATH
#define BCI_COMMON_MATH
#include "common_warp32.glsl"
// PackHalf2x16 has implementation-defined rounding even on drivers that
// support RoundingModeRTE for OpFConvert. Specialize away this integer
// fallback on devices that pass the startup conversion test.
layout(constant_id=4) const bool SOFTWARE_HALF=false;
uint halfBitsRTE(float value) {
    uint u=floatBitsToUint(value),sign=(u>>16)&0x8000u;
    u&=0x7fffffffu;
    if(u>=0x477ff000u) return sign|(u>0x7f800000u ? 0x7e00u : 0x7c00u);
    if(u<0x33000000u) return sign;
    if(u<0x38800000u) {
        uint shift=126u-(u>>23);
        u=(u&0x7fffffu)|0x800000u;
        return sign|((u+(1u<<(shift-1u))-1u+((u>>shift)&1u))>>shift);
    }
    return sign|((u-0x38000000u+0xfffu+((u>>13)&1u))>>13);
}
float halfToFloat(uint u) {
    uint sign=(u&0x8000u)<<16, exponent=(u>>10)&31u, fraction=u&1023u;
    if(exponent==0u) return uintBitsToFloat(sign|floatBitsToUint(float(fraction)*5.9604644775390625e-8));
    return uintBitsToFloat(sign|((exponent==31u ? 255u : exponent+112u)<<23)|(fraction<<13));
}
uint packHalf(vec2 x) {
    if(SOFTWARE_HALF) return halfBitsRTE(x.x)|(halfBitsRTE(x.y)<<16);
    return packHalf2x16(x);
}
vec2 unpackHalf(uint u) {
    if(SOFTWARE_HALF) return vec2(halfToFloat(u),halfToFloat(u>>16));
    return unpackHalf2x16(u);
}
float fp16(float x) { return unpackHalf(packHalf(vec2(x,0))&65535u).x; }
vec2 fp16(vec2 x) { return unpackHalf(packHalf(x)); }
vec4 fp16(vec4 x) { return vec4(fp16(x.xy),fp16(x.zw)); }
float halfAt(uint data, uint i) { return unpackHalf(data)[i&1u]; }
// Abramowitz & Stegun 7.1.26, evaluated in the same order as the Metal ABI.
float gelu(float x) {
    float a=abs(x)*0.7071067811865475;
    float t=1.0/(1.0+0.3275911*a);
    float poly=((((1.061405429*t-1.453152027)*t+1.421413741)*t
                 -0.284496736)*t+0.254829592)*t;
    float e=poly*exp(-a*a);
    return x*(x<0.0 ? 0.5*e : 1.0-0.5*e);
}
float silu(float x) { return x/(1.0+exp(-x)); }
vec4 sigmoid(vec4 x) { return 1.0/(1.0+exp(-x)); }
vec4 silu(vec4 x) { return x*sigmoid(x); }
bool finiteValue(float x) { return (floatBitsToUint(x)&0x7f800000u)!=0x7f800000u; }
#endif
