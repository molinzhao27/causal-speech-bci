#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_math.glsl"

layout(binding=0,std430) buffer Projection { vec4 mixed[]; };
layout(binding=1,std430) readonly buffer Trie { uvec4 nodes[]; };
layout(binding=2,std430) buffer Coefficients { vec4 conv[]; }; // or Q/K norm, Delta state or GQA KV
layout(binding=3,std430) buffer Activations { uvec2 activation[]; };
layout(binding=4,std430) readonly buffer AuxWeights { vec4 aux[]; }; // Delta A/B, RoPE or cached rank-one factors
layout(binding=5,std430) readonly buffer Gates { float gate[]; };
layout(binding=6,std430) buffer Factors { vec4 qkv[]; };
layout(binding=7,std430) buffer Parameters { vec2 params[]; };
vec4 load4(uint i) {
    uvec2 pair=activation[i];
    return vec4(unpackHalf(pair.x),unpackHalf(pair.y));
}
void store4(uint i,vec4 v) {
    activation[i]=uvec2(packHalf(v.xy),packHalf(v.zw));
}
// FUSION 0 keeps the original constant strides for tiny, 0.8B and 2B.
// FUSION 1 reads the validated manifest shape. All row strides are vec4s.
#define D_HEADS (FUSION==0u ? 16u : p[4])
#define D_KEYS (FUSION==0u ? 16u : p[5])
#define D_CONV (FUSION==0u ? 1536u : p[6])
#define D_MIXED (FUSION==0u ? 2048u : p[7])
#define D_OUT (FUSION==0u ? 512u : p[8])
// The first 4096*D_HEADS pairs of binding 7 hold the current trie parameters.
// The remaining pairs hold session-owned convolution history, oldest first.
// Sharing the binding keeps the 8-storage-buffer Vulkan layout unchanged.
uint historyOffset(uint i) { return (FUSION==0u ? 4096u*16u : p[9])+i*2u; }
vec4 history(uint i) {
    uint j=historyOffset(i);
    return vec4(params[j],params[j+1]);
}
void q35DeltaPrep(bool cached) {
    uint h=groupX,t=groupY,row=t;
    // 4B/9B repeat each filtered Q and K for two consecutive V heads.
    // The convolution history stores the original, unexpanded projection.
    uint key=FUSION==0u ? h : h/2;
    uint j=key*32+lane;
    // Both offsets are relative to the current Q lane. The correction
    // from key to value head specializes away for the narrow models.
    uint kj=D_KEYS*32,vj=2*kj;
    if(FUSION!=0u) vj+=(h-key)*32;
    vec4 q=vec4(0),k=q,v=q;
    uint used=0;
    for(;used<4 && row!=NONE;++used) {
        uint src=row*D_MIXED+j,weight=(3-used)*D_CONV+j;
        q=fma(mixed[src],conv[weight],q);
        k=fma(mixed[src+kj],conv[weight+kj],k);
        v=fma(mixed[src+vj],conv[weight+vj],v);
        row=nodes[row].y;
    }
    if(cached) for(uint back=0;back<min(4u-used,p[2]);++back) {
        uint src=(p[1]*3+2-back)*D_CONV+j,weight=(3-used-back)*D_CONV+j;
        q=fma(history(src),conv[weight],q);
        k=fma(history(src+kj),conv[weight+kj],k);
        v=fma(history(src+vj),conv[weight+vj],v);
    }
    q=silu(q); k=silu(k); v=silu(v);
    q*=inversesqrt(warp32_sum(dot(q,q))+1.e-6)*0.08838834764831845;
    k*=inversesqrt(warp32_sum(dot(k,k))+1.e-6);
    uint i=(t*D_HEADS+h)*96+lane;
    if(owner) { qkv[i]=q; qkv[i+32]=k; qkv[i+64]=v; }
    vec2 dots=vec2(0);
    uint width=p[0]/4;
    for(uint c=lane;c<width;c+=32) {
        vec4 a=load4(t*width+c);
        dots+=vec2(dot(a,aux[h*width+c]),dot(a,aux[(h+D_HEADS)*width+c]));
    }
    dots.x=warp32_sum(dots.x);
    dots.y=warp32_sum(dots.y);
    if(leader) {
        float u=dots.x+gate[D_HEADS+h],z=exp(-abs(u));
        float dt=max(u,0.0)+(z<1e-4 ? z : log(1.0+z));
        params[t*D_HEADS+h]=vec2(exp(-exp(gate[h])*dt),1.0/(1.0+exp(-dots.y)));
    }
}
// Reverse the rank-one update along parent links. No 128x128 state needs
// copying, and a sibling can never enter a different branch's recurrence.
// A 128x128 head occupies 4096 vec4s. It can instead hold 63 complete
// rank-one updates (32 K, 32 V, one decay/beta pair) without any growth.
const uint FACTOR_LIMIT=4096u/65u;
// With a positive layer count, store chronological factors so a single
// transfer can grow the cache. Zero selects the bounded-memory layout.
uint factorOffset(uint pos,uint h,uint layers) {
    return layers!=0u ? ((pos*layers+p[0])*D_HEADS+h)*65 :
                        (p[0]*D_HEADS+h)*4096+pos*65;
}
shared vec4 rootQuery[32];
void q35Delta(bool cached) {
    uint h=groupX,t=groupY;
    vec4 q=qkv[(t*D_HEADS+h)*96+lane],y=vec4(0);
    for(uint row=t;row!=NONE;row=nodes[row].y) {
        uint at=(row*D_HEADS+h)*96+lane;
        vec4 k=qkv[at+32],v=qkv[at+64];
        vec2 abp=params[row*D_HEADS+h];
        float c=abp.y*warp32_sum(dot(q,k));
        y=fma(vec4(c),v,y);
        q=abp.x*fma(vec4(-c),k,q);
    }
    if(cached && (p[2]!=0u || p[1]<=FACTOR_LIMIT)) {
        // Applying factors newest first preserves the stateless FMA
        // order at FP16 rounding boundaries across repeated advances.
        for(uint pos=p[1];pos>0;--pos) {
            uint at=factorOffset(pos-1,h,p[2]);
            vec4 k=conv[at+lane],v=conv[at+32+lane];
            vec2 abp=conv[at+64].xy;
            float c=abp.y*warp32_sum(dot(q,k));
            y=fma(vec4(c),v,y);
            q=abp.x*fma(vec4(-c),k,q);
        }
    } else if(cached) {
        // q now multiplies the state immediately before all tail nodes.
        // One workgroup barrier publishes the 32 quartets even on Mali.
        if(owner) rootQuery[lane]=q;
        barrier();
        for(uint i=0;i<32;++i) {
            vec4 r=rootQuery[i];
            uint base=(p[0]*D_HEADS+h)*4096+i*128+lane;
            y=fma(vec4(r.x),conv[base],y);
            y=fma(vec4(r.y),conv[base+32],y);
            y=fma(vec4(r.z),conv[base+64],y);
            y=fma(vec4(r.w),conv[base+96],y);
        }
    }
    float inv=inversesqrt(warp32_sum(dot(y,y))/128.0+1.e-6);
    uint j=2*D_HEADS+lane*4;
    vec4 g=vec4(gate[j],gate[j+1],gate[j+2],gate[j+3]);
    vec4 z=mixed[t*D_MIXED+D_CONV+h*32+lane];
    if(owner) store4(t*D_OUT+h*32+lane,y*inv*g*silu(z));
}
// Eight logical teams of 16 lanes cover half a head's value columns.
// Each lane retains all 16 key rows for its quartet of value coordinates.
// A second group owns the other half. No subgroup width is assumed.
shared vec4 partialKS[128];
void q35DeltaAdvance() {
    uint id=gl_LocalInvocationIndex,team=id/16,col=groupY*16+(id&15u),h=groupX;
    uint head=(p[0]*D_HEADS+h)*4096;
    if(p[3]!=0u || p[1]+p[2]<=FACTOR_LIMIT) {
        for(uint u=groupY;u<p[2];u+=2) {
            uint dst=factorOffset(p[1]+u,h,p[3]);
            if(id<64) conv[dst+id]=qkv[(u*D_HEADS+h)*96+32+id];
            if(id==64) conv[dst+64]=vec4(params[u*D_HEADS+h],0,0);
        }
        return;
    }
    // At the crossing the host copies just this layer to binding 4.
    // The two workgroups can then overwrite independent halves of S
    // without racing a read of an old factor by the other workgroup.
    uint old=p[1]<=FACTOR_LIMIT?p[1]:0;
    uint base=head+team*512+col;
    vec4 state[16];
    for(uint r=0;r<16;++r) state[r]=p[1]<=FACTOR_LIMIT ? vec4(0) : conv[base+r*32];
    for(uint u=0;u<old+p[2];++u) {
        uint node=(max(u,old)-old)*D_HEADS+h;
        uint at=node*96,src=h*4096+u*65;
        vec2 ab=u<old ? aux[src+64].xy : params[node];
        vec4 v=u<old ? aux[src+32+col] : qkv[at+64+col];
        vec4 partial=vec4(0);
        for(uint r=0;r<16;++r) state[r]*=ab.x;
        for(uint g=0;g<4;++g) {
            vec4 k=u<old ? aux[src+team*4+g] : qkv[at+32+team*4+g];
            partial=fma(vec4(k.x),state[g*4],partial);
            partial=fma(vec4(k.y),state[g*4+1],partial);
            partial=fma(vec4(k.z),state[g*4+2],partial);
            partial=fma(vec4(k.w),state[g*4+3],partial);
        }
        partialKS[id]=partial;
        barrier();
        // Keep this reduction local. Propagating GLSL precise into the
        // update loop also changes MoltenVK lowering of stateless OPs.
        vec4 ks=partialKS[id&15u];
        for(uint i=1;i<8;++i) ks+=partialKS[(id&15u)+16*i];
        vec4 dv=ab.y*(v-ks);
        for(uint g=0;g<4;++g) {
            vec4 k=u<old ? aux[src+team*4+g] : qkv[at+32+team*4+g];
            state[g*4]=fma(vec4(k.x),dv,state[g*4]);
            state[g*4+1]=fma(vec4(k.y),dv,state[g*4+1]);
            state[g*4+2]=fma(vec4(k.z),dv,state[g*4+2]);
            state[g*4+3]=fma(vec4(k.w),dv,state[g*4+3]);
        }
        barrier(); // all readers have consumed partialKS before reuse
    }
    for(uint r=0;r<16;++r) conv[base+r*32]=state[r];
}
void q35ConvAdvance() {
    if(!owner) return;
    for(uint slot=0;slot<3;++slot) {
        uint back=2-slot,j=(p[0]*3+slot)*D_CONV+element;
        // Increasing slot order reads only later, untouched history.
        vec4 v=back<p[2] ? mixed[(p[2]-1-back)*D_MIXED+element] :
               (back-p[2]<p[1] ? history(j+p[2]*D_CONV) : vec4(0));
        uint dst=historyOffset(j);
        params[dst]=v.xy; params[dst+1]=v.zw;
    }
}
#define G_QUERIES (FUSION==0u ? 8u : p[3])
#define G_KEYS (FUSION==0u ? 2u : p[4])
#define G_DIM (FUSION==0u ? 64u : p[5])
#define G_MIXED (FUSION==0u ? 1280u : p[6])
#define G_OUT (FUSION==0u ? 512u : p[7])
#define G_KV (G_KEYS*G_DIM)
#define G_KEY_START (2*G_QUERIES*G_DIM)
void q35Rotary() {
    uint h=groupX,t=groupY;
    uint j=t*G_MIXED+(h<G_QUERIES ? h*2*G_DIM : G_KEY_START+(h-G_QUERIES)*G_DIM)+lane;
    uint k=(h<G_QUERIES ? 0u : G_DIM)+lane;
    vec4 a=mixed[j],b=mixed[j+32];
    float inv=inversesqrt(warp32_sum(dot(a,a)+dot(b,b))/256.0+1.e-6);
    a*=inv*conv[k];
    b*=inv*conv[k+32];
    vec4 mate;
    for(uint i=0;i<4;++i) mate[i]=warp32_xor(a[i],8);
    if(lane<16) {
        uint at=nodes[t].z*16+(lane%8);
        a=a*aux[at]+(lane<8 ? -mate : mate)*aux[at+8];
    }
    barrier();
    if(owner) { mixed[j]=a; mixed[j+32]=b; }
}
void q35GQA(bool cached) {
    uint h=groupX,t=groupY,at=t*G_MIXED+h*2*G_DIM+lane;
    vec4 a=mixed[at],b=mixed[at+32],u=vec4(0),v=u;
    float sum=0.0,peak=NEG_INF;
    for(uint row=t;row!=NONE;row=nodes[row].y) {
        uint k=row*G_MIXED+G_KEY_START+(h/4)*G_DIM+lane;
        float z=warp32_sum(dot(a,mixed[k])+dot(b,mixed[k+32]))*0.0625;
        float m=max(peak,z),prev=exp(peak-m),prob=exp(z-m);
        u=u*prev+mixed[k+G_KV]*prob;
        v=v*prev+mixed[k+G_KV+32]*prob;
        sum=sum*prev+prob; peak=m;
    }
    // Continue the reverse-order softmax across the committed boundary.
    if(cached) for(uint pos=p[1];pos>0;--pos) {
        uint k=((pos-1)*p[2]+p[0])*2*G_KV+(h/4)*G_DIM+lane;
        float z=warp32_sum(dot(a,conv[k])+dot(b,conv[k+32]))*0.0625;
        float m=max(peak,z),prev=exp(peak-m),prob=exp(z-m);
        u=u*prev+conv[k+G_KV]*prob;
        v=v*prev+conv[k+G_KV+32]*prob;
        sum=sum*prev+prob; peak=m;
    }
    if(owner) {
        store4(t*G_OUT+h*G_DIM+lane,u/sum*sigmoid(mixed[at+G_DIM]));
        store4(t*G_OUT+h*G_DIM+lane+32,v/sum*sigmoid(mixed[at+G_DIM+32]));
    }
}
void q35GQAAdvance() {
    uint base=((p[1]+groupY)*p[2]+p[0])*2*G_KV;
    if(owner) conv[base+element]=mixed[groupY*G_MIXED+G_KEY_START+element];
}
void main() {
    if(OP==0u) q35DeltaPrep(false);
    else if(OP==1u) q35Delta(false);
    else if(OP==2u) q35Rotary();
    else if(OP==3u) q35GQA(false);
    else if(OP==4u) q35DeltaPrep(true);
    else if(OP==5u) q35Delta(true);
    else if(OP==6u) q35DeltaAdvance();
    else if(OP==7u) q35ConvAdvance();
    else if(OP==8u) q35GQA(true);
    else q35GQAAdvance();
}
