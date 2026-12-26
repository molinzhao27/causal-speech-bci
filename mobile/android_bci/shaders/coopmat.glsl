#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#include "common_quant.glsl"
// Qualify the exact half-input tile and all three packed formats at
// startup. Trie projections keep a common register-tiled reduction order.
layout(binding=1,std430) readonly buffer Input { uint x[]; };
layout(binding=2,std430) writeonly buffer Output { float y[]; };
shared float16_t lhs[256];
shared float16_t rhs[256];
void main() {
    uint c=groupX*16, t=groupY*16;
    coopmat<float,gl_ScopeSubgroup,16,16,gl_MatrixUseAccumulator> sum=
        coopmat<float,gl_ScopeSubgroup,16,16,gl_MatrixUseAccumulator>(0.0);
    for (uint k=0;k<p[0];k+=16) {
        for(uint i=localIndex;i<256;i+=gl_WorkGroupSize.x) {
            uint at=(t+i/16)*p[0]+k+i%16;
            lhs[i]=float16_t(halfAt(x[at/2],at));
            rhs[i]=float16_t(unpackWeight(c+i/16,k+i%16,p[0],p[1],true));
        }
        barrier();
        coopmat<float16_t,gl_ScopeSubgroup,16,16,gl_MatrixUseA> a;
        coopmat<float16_t,gl_ScopeSubgroup,16,16,gl_MatrixUseB> b;
        coopMatLoad(a,lhs,0,16,gl_CooperativeMatrixLayoutRowMajor);
        coopMatLoad(b,rhs,0,16,gl_CooperativeMatrixLayoutColumnMajor);
        sum=coopMatMulAdd(a,b,sum);
        barrier();
    }
    coopMatStore(sum,y,t*p[1]+c,p[1],gl_CooperativeMatrixLayoutRowMajor);
}
