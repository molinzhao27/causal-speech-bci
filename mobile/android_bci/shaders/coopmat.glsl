#version 460
#extension GL_GOOGLE_include_directive : require
#ifndef BCI_COOPMAT_REFERENCE
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#endif
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#define BCI_NO_WARP_OPERATIONS
#include "common_quant.glsl"

// Exactly one physical subgroup. OP 0 follows q35Gemm's eight push words
// (including the full split-K plane stride). OP 1 uses the speech Linear
// layout with p[8] = 0 for FP32, 1 for compact input or 2 for compact output.
layout(binding=1,std430) readonly buffer Input { uint x[]; };
layout(binding=2,std430) buffer Output { uint y[]; };
shared float16_t lhs[256];
shared float16_t rhs[256];
shared float tile[256];

vec4 input4(uint token,uint k) {
    if(token>=p[2]) return vec4(0);
    uint at=token*p[0]+k+(OP==0u ? p[5]*p[0] : p[3]);
    if(OP==0u || p[8]==1u)
        return vec4(unpackHalf(x[at/2]),unpackHalf(x[at/2+1]));
    return uintBitsToFloat(uvec4(x[at],x[at+1],x[at+2],x[at+3]));
}
float speechValue(uint i,uint row,uint at) {
    precise float v=tile[i]+weightBias(row,p[0],p[1]);
    if(FUSION==1u) v+=uintBitsToFloat(y[at]);
    if(FUSION==2u) v=gelu(v);
    return v;
}
void main() {
    uint col=groupX*16, first=groupY*16+(OP==0u ? p[7] : 0u);
    uint row=col+(OP==0u ? 0u : p[6]), splits=OP==0u ? p[6] : 1u;
    uint id=gl_LocalInvocationIndex, lanes=gl_WorkGroupSize.x;
#ifdef BCI_COOPMAT_REFERENCE
    // Host tests on non-KHR devices exercise the same production packing,
    // split planes, tail masks and epilogues with a scalar tile product.
    for(uint i=id;i<256;i+=lanes) tile[i]=0.0;
#else
    coopmat<float,gl_ScopeSubgroup,16,16,gl_MatrixUseAccumulator> sum=
        coopmat<float,gl_ScopeSubgroup,16,16,gl_MatrixUseAccumulator>(0.0);
#endif
    // Qwen z owns both halves of each assigned 32-coefficient stripe.
    // Every invocation participates even on the last partial token tile.
    for(uint base=32*groupZ;base<p[0];base+=32*splits) {
        for(uint k=base;k<min(base+32,p[0]);k+=16) {
            for(uint i=4*id;i<256;i+=4*lanes) {
                uint j=k+(i&15u);
                f16vec4 v=f16vec4(input4(first+i/16,j));
                f16vec4 w4=f16vec4(weight4Full(row+i/16,j,p[0],p[1],OP==0u));
                lhs[i]=v.x; lhs[i+1]=v.y; lhs[i+2]=v.z; lhs[i+3]=v.w;
                rhs[i]=w4.x; rhs[i+1]=w4.y; rhs[i+2]=w4.z; rhs[i+3]=w4.w;
            }
            barrier();
#ifdef BCI_COOPMAT_REFERENCE
            for(uint i=id;i<256;i+=lanes)
                for(uint j=0;j<16;++j)
                    tile[i]=fma(float(lhs[16*(i/16)+j]),float(rhs[16*(i%16)+j]),tile[i]);
#else
            coopmat<float16_t,gl_ScopeSubgroup,16,16,gl_MatrixUseA> a;
            coopmat<float16_t,gl_ScopeSubgroup,16,16,gl_MatrixUseB> b;
            coopMatLoad(a,lhs,0,16,gl_CooperativeMatrixLayoutRowMajor);
            coopMatLoad(b,rhs,0,16,gl_CooperativeMatrixLayoutColumnMajor);
            sum=coopMatMulAdd(a,b,sum);
#endif
            barrier();
        }
    }
#ifndef BCI_COOPMAT_REFERENCE
    coopMatStore(sum,tile,0,16,gl_CooperativeMatrixLayoutRowMajor);
    barrier();
#endif
    // Only complete compact pairs are written, with one owner per word.
    uint step=OP==1u && p[8]==2u ? 2u : 1u;
    for(uint i=id*step;i<256;i+=lanes*step) {
        uint t=first+i/16, c=i&15u;
        if(t>=p[2]) continue;
        if(OP==0u) {
            y[(groupZ*p[2]+t)*p[4]+p[3]+col+c]=floatBitsToUint(tile[i]);
        } else {
            uint at=p[4]+t*p[5]+col+c;
            float v=speechValue(i,row+c,at);
            if(step==2u) y[at/2]=packHalf(vec2(v,speechValue(i+1,row+c+1,at+1)));
            else y[at]=floatBitsToUint(v);
        }
    }
}
