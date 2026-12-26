#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_warp32.glsl"
layout(binding=0,std430) readonly buffer Src { float x[]; };
layout(binding=1,std430) writeonly buffer Dst { float y[]; };
void main() {
    float a=x[element];
    float v[9];
    v[0]=warp32_sum(a);
    v[1]=warp32_min(a);
    v[2]=warp32_max(a);
    v[3]=warp32_xor(a,16u);
    v[4]=warp32_broadcast(a,19u);
    v[5]=float(warp32_ballot_first(lane>=17u));
    v[6]=float(warp32_ballot_first(false)==NONE);
    v[7]=float(FORCE_VIRTUAL_SUBGROUP_16);
#ifdef PORTABLE_SHARED
    v[8]=-1.0;
#else
    v[8]=float(gl_SubgroupID);
#endif
    if (owner) for(uint i=0;i<9;++i) y[element*9+i]=v[i];
}
