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
// OP 6 retains each quartet in its owning lane. No other invocation
// reads the updated residual or the cached values during this dispatch.
// Keep the ordinary FP32 add of two loads. A module-wide NoContraction
// change on MoltenVK also changes OP 4's saved GELU vs the revision path.
void residualAddLayerNorm() {
    uint C=p[0],t=groupX,base=p[2]+t*C;
    vec4 frame[16];
    vec4 partial=vec4(0);
    if(owner) for(uint j=4*lane;j<C;j+=128) {
        uint i=base+j, r=p[4]+i;
        vec4 v=vec4(x[i],x[i+1],x[i+2],x[i+3])+
               vec4(halo[r],halo[r+1],halo[r+2],halo[r+3]);
        frame[j/128]=v;
        partial+=v;
        halo[r]=v.x; halo[r+1]=v.y; halo[r+2]=v.z; halo[r+3]=v.w;
    }
    float mean=warp32_sum(dot(partial,vec4(1)))/float(C);
    float sq=0.0;
    if(owner) for(uint j=4*lane;j<C;j+=128) {
        vec4 z=frame[j/128]-mean;
        sq+=dot(z,z);
    }
    float inv=inversesqrt(warp32_sum(sq)/float(C)+1e-5);
    if(owner) for(uint j=4*lane;j<C;j+=128) {
        vec4 v=frame[j/128];
        for(uint c=0;c<4;++c) {
            float z=(v[c]-mean)*inv*parameter(j+c)+parameter(C+j+c);
            y[p[3]+t*C+j+c]=z;
        }
    }
}
void positioned() {
    uint i=linearElement;
    if(!owner || i>=p[0]) return;
    float value=entryGelu(x[i],p[1]!=0);
    if(i<p[2]) halo[p[3]+i]=value; // post-GELU, before position and mode
    y[p[5]+i]=value+fp16(other[p[4]+i]);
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
    else if(OP==6u) residualAddLayerNorm();
    else if(OP==4u) positioned();
    else blankProb();
}
