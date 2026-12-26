#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_frontend.glsl"

// LayerNorm never shares moments across frames. The same primitive serves
// frame_ln_stationary, frame_ln, transformer residuals and either CTC tap.
void frameNorm() {
    uint C=p[0],t=groupX,base=p[2]+t*C;
    // Match the four contiguous components assigned to each Metal lane.
    // Ragged frame widths retain the scalar reference's lane mapping.
    bool aligned=(C&3u)==0u;
    float mean=0.0;
    if(aligned) {
        vec4 partial=vec4(0);
        for(uint j=4*lane;j<C;j+=128) {
            uint i=base+j;
            partial+=vec4(x[i],x[i+1],x[i+2],x[i+3]);
        }
        mean=dot(partial,vec4(1));
    } else for(uint j=lane;j<C;j+=32) mean+=x[base+j];
    mean=warp32_sum(mean)/float(C);
    float sq=0.0;
    if(aligned) {
        for(uint j=4*lane;j<C;j+=128) {
            uint i=base+j;
            vec4 z=vec4(x[i],x[i+1],x[i+2],x[i+3])-mean;
            sq+=dot(z,z);
        }
    } else for(uint j=lane;j<C;j+=32) {
        float z=x[base+j]-mean;
        sq+=z*z;
    }
    float inv=inversesqrt(warp32_sum(sq)/float(C)+1e-5);
    if(owner) for(uint j=lane;j<C;j+=32) {
        float z=(x[base+j]-mean)*inv*parameter(j)+parameter(C+j);
        y[p[3]+t*C+j]=p[1]!=0 ? gelu(z) : z;
    }
}
void positioned() {
    uint i=linearElement;
    if(!owner || i>=p[0]) return;
    float value=entryGelu(x[i],p[1]!=0);
    if(p[2]!=0) halo[p[3]+i]=value; // post-GELU, before position and mode
    y[i]=value+fp16(other[p[4]+i]);
}
void blankProb() {
    uint t=groupX,C=p[0],base=t*C;
    float hi=NEG_INF;
    for(uint j=lane;j<C;j+=32) hi=max(hi,x[base+j]);
    hi=warp32_max(hi);
    float sum=0.0;
    uint winner=NONE;
    for(uint j=lane;j<C;j+=32) {
        sum+=exp(x[base+j]-hi);
        if(x[base+j]==hi) winner=min(winner,j);
    }
    sum=warp32_sum(sum);
    winner=warp32_min(winner);
    if(leader) {
        float prob=exp(x[base+p[1]]-hi)/sum;
        y[p[2]+t]=1.0-prob;
        // Store binary16 as a low halfword, leaving the high half for the
        // blank-winner flag. Requires neither 16-bit SSBO access nor atomics.
        status[p[3]+t]=packHalf(vec2(prob,0)) | (uint(winner==p[1])<<16);
    }
}
void main() {
    if(OP==0u) smoothCausal(false);
    else if(OP==1u) dayAffine();
    else if(OP==2u) windows(false);
    else if(OP==3u) frameNorm();
    else if(OP==4u) positioned();
    else blankProb();
}
