#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_math.glsl"
// Row-major FP32 residuals and QKV. Every projection consumes two halves
// per word. One virtual warp owns a row, a full Q/K projection or a head.
layout(binding=0,std430) buffer Data { vec4 data[]; };
layout(binding=1,std430) readonly buffer Branch { vec4 branch[]; };
layout(binding=2,std430) readonly buffer Gain { vec4 gain[]; };
layout(binding=3,std430) writeonly buffer Output { uvec2 packedOut[]; };
layout(binding=4,std430) readonly buffer Nodes { uvec4 nodes[]; };
layout(binding=5,std430) readonly buffer Rope { vec4 rope[]; };
layout(binding=6,std430) buffer Cache { vec4 kv[]; };

void storeHalf(uint i, vec4 v) {
    packedOut[i]=uvec2(packHalf(v.xy),packHalf(v.zw));
}

void residual() {
    uint base=groupX*512;
    float inv=1.0;
    if(OP==1u) {
        float sum=0.0;
        for(uint j=lane;j<512;j+=32) {
            vec4 v=branch[base+j];
            sum+=dot(v,v);
        }
        inv=inversesqrt(warp32_sum(sum)/2048.0+1e-6);
    }
    if(owner) for(uint j=lane;j<512;j+=32) {
        vec4 v=data[base+j];
        if(OP==1u) {
            v+=branch[base+j]*inv*gain[j];
            data[base+j]=v;
        }
        storeHalf(base+j,v);
    }
}

shared vec4 projection[512];
void rotary() {
    uint base=groupY*1536+groupX*512;
    float sum=0.0;
    for(uint j=lane;j<512;j+=32) {
        vec4 v=data[base+j];
        if(owner) projection[j]=v;
        sum+=dot(v,v);
    }
    float inv=inversesqrt(warp32_sum(sum)/2048.0+1e-6);
    // Stage both halves before rotating the projection in place.
    barrier();
    uint offset=nodes[groupY].z*32+(lane&15u);
    vec4 c=rope[offset],s=rope[offset+16];
    if(owner) for(uint j=lane;j<256;j+=32) {
        uint lo=(j/16)*32+(j&15u),hi=lo+16;
        vec4 a=projection[lo]*inv*gain[groupX*512+lo];
        vec4 b=projection[hi]*inv*gain[groupX*512+hi];
        data[base+lo]=a*c-b*s;
        data[base+hi]=b*c+a*s;
    }
}

// p = layer, prefix length. Use one reduction order on both sides of
// the seam. All lanes visit identical parents, including on a split warp.
void attention() {
    uint j=groupX*32+lane,row=groupY,prior=p[1];
    vec4 q=data[row*1536+j],y=vec4(0);
    float peak=NEG_INF,total=0.0;
    while(row!=NONE || prior!=0u) {
        vec4 k,v;
        if(row!=NONE) {
            uint at=row*1536+512+j;
            k=data[at]; v=data[at+512];
            row=nodes[row].y;
        } else {
            uint at=((--prior)*16+p[0])*1024+j;
            k=kv[at]; v=kv[at+512];
        }
        float score=warp32_sum(dot(q,k))*0.08838834764831845;
        float high=max(peak,score);
        float a=exp(peak-high),b=exp(score-high);
        y=y*a+v*b;
        total=total*a+b;
        peak=high;
    }
    if(owner) storeHalf(groupY*512+j,y/total);
}
void main() {
    if(OP<=1u) residual();
    else if(OP==2u) rotary();
    else if(OP==3u) attention();
    else if(owner) {
        uint j=groupX*32+lane;
        kv[((p[1]+groupY)*16+p[0])*1024+j]=data[groupY*1536+512+j];
    }
}
