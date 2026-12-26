#version 460
#extension GL_GOOGLE_include_directive : require
// This probe is elementwise. NDK r27 glslc otherwise gives an unused
// shared uint[32] the ArrayStride decoration of the push-constant array.
#define BCI_NO_WARP_OPERATIONS
#include "common_math.glsl"
layout(binding=0,std430) readonly buffer Inputs { vec2 x[]; };
layout(binding=1,std430) writeonly buffer Results { uvec4 result[]; };
void main() {
    if(!owner || element>=p[0]) return;
    vec2 a=x[element];
    uint packed=packHalf(a);
    result[element]=uvec4(packed,floatBitsToUint(fp16(a)),uint(finiteValue(a.x)) | (uint(finiteValue(a.y))<<1));
}
