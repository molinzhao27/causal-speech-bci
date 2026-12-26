#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_quant.glsl"
// All activations and packed weights are row-major. Adjacent pairs of half
// activations share one uint, so even the fallback only needs core SSBOs.
layout(binding=1,std430) buffer Inputs { uint x[]; };
layout(binding=2,std430) writeonly buffer Outputs { uint y[]; };
layout(binding=3,std430) readonly buffer Indices { uint offsets[]; }; // gather or edge starts
layout(binding=4,std430) readonly buffer Edges { uint edges[]; };    // partials or edge IDs
layout(binding=5,std430) buffer Targets { float target[]; };

void q35Embed() {
    uint tok=x[groupX*4]-p[3];
    if(!owner || tok>=p[1]) return;
    for(uint j=lane;j<p[0];j+=32)
        y[groupX*p[0]+j]=floatBitsToUint(unpackWeight(tok,j,p[0],p[1],true));
}
// p = hidden, gather, split count, total projected rows.
// The final gather list is injective. Fold each partial in increasing z
// order before computing the FP32 second moment.
vec4 tileWeight(uint r,uint k) { return weight4Full(r,k,p[0],p[1],true); }
vec4 tileInput(uint t,uint k) {
    uint j=((p[5]+t)*p[0]+k)/2;
    return vec4(unpackHalf(x[j]),unpackHalf(x[j+1]));
}
#include "common_tile.glsl"
float residual(uint row,uint i) {
    uint at=row*p[0]+i;
    float a=uintBitsToFloat(x[at]);
    if(row<p[3]) for(uint z=0;z<p[2];++z) a+=uintBitsToFloat(edges[z*p[3]*p[0]+at]);
    return a;
}
void emitNorm(uint row,uint t,uint d,uint j,float inv,vec2 a) {
    if(p[2]!=0) {
        x[row*d+j]=floatBitsToUint(a.x);
        x[row*d+j+1]=floatBitsToUint(a.y);
    }
    vec2 scale=uintBitsToFloat(uvec2(w[j],w[j+1]));
    y[(t*d+j)/2]=packHalf(a*inv*scale);
}
void q35Norm() {
    uint d=p[0],t=groupX,row=p[1]!=0 ? offsets[t] : t;
    uint lid=localIndex,stripe=lid&31u;
    uint stop=FUSION==0u ? d : 2048u;
    float sum=0.0;
    for(uint i=stripe;i<stop;i+=32) {
        float a=residual(row,i);
        sum+=a*a;
        if(lid<32u) tileW[i]=a;
    }
    // Keep the same lane-stripe sum and reuse the GEMM tile. Both
    // overflow loops specialize away through D=2048.
    if(FUSION!=0u) for(uint i=2048+stripe;i<d;i+=32) {
        float a=residual(row,i);
        sum+=a*a;
    }
    float inv=inversesqrt(warp32_sum(sum)/float(d)+1.e-6);
    barrier();
    if(lid<32u) {
        for(uint j=lid*2;j<stop;j+=64)
            emitNorm(row,t,d,j,inv,vec2(tileW[j],tileW[j+1]));
        // Only the writer of each pair rereads it after the barrier.
        if(FUSION!=0u) for(uint j=2048+lid*2;j<d;j+=64)
            emitNorm(row,t,d,j,inv,vec2(residual(row,j),residual(row,j+1)));
    }
}
// p = cols, shard rows, token count, shard start, full width, input
// row offset, split count, first projected token of this dispatch.
shared vec4 lseScratch[128];
vec4 quartetXor(vec4 x0,uint bit) {
#ifndef PORTABLE_SHARED
    if(gl_SubgroupSize>=4) return subgroupShuffleXor(x0,bit);
#endif
    lseScratch[tileID]=x0;
    barrier();
    vec4 v=lseScratch[tileID^bit];
    barrier();
    return v;
}
void q35Vocab(uint r,uint t,vec4 a,vec4 b,vec4 c,vec4 d) {
    // Four lanes each own four adjacent logits. This is the same 1,2,4,8
    // binary reduction over 16 tokens as the single-row projection.
    uint id=p[3]+r;
    vec4 peak=max(max(a,b),max(c,d));
    peak=max(peak,quartetXor(peak,1));
    peak=max(peak,quartetXor(peak,2));
    precise vec4 total=(exp(a-peak)+exp(b-peak))+(exp(c-peak)+exp(d-peak));
    total+=quartetXor(total,1);
    total+=quartetXor(total,2);
    if(r>=p[1]) return;
    for(uint j=0;j<4 && t+j<p[2];++j) {
        if((id&15u)==0u) {
            uint at=((t+j)*(p[4]/16)+id/16)*2;
            y[at]=floatBitsToUint(peak[j]); y[at+1]=floatBitsToUint(total[j]);
        }
        uint row=p[5]+t+j;
        for(uint e=offsets[row];e<offsets[row+1];++e) {
            uint i=edges[e]-id;
            if(i<4) target[e]=vec4(a[j],b[j],c[j],d[j])[i];
        }
    }
}
void q35Gemm() {
    uint base=groupX*64,first=p[7]+groupY*32;
    vec4 a,b,c,d;
    tileProduct(base,first,p[1],p[2],p[0],p[6],a,b,c,d);
    uint r=base+4*(tileID&15u),t=first+4*(tileID>>4u);
    if(OP==3u) {
        q35Vocab(r,t,a,b,c,d);
        return;
    }
    if(r>=p[1] || t>=p[2]) return;
    if(OP==2u) {
        // Adjacent gate/up pairs. A single invocation stores both halves.
        a=silu(a)*b; c=silu(c)*d;
        for(uint j=0;j<4 && t+j<p[2];++j)
            y[((t+j)*p[4]+p[3]+r)/4]=packHalf(vec2(a[j],c[j]));
    } else {
        for(uint j=0;j<4 && t+j<p[2];++j) {
            uint i=(groupZ*p[2]+t+j)*p[4]+p[3]+r;
            y[i]=floatBitsToUint(a[j]); y[i+1]=floatBitsToUint(b[j]);
            y[i+2]=floatBitsToUint(c[j]); y[i+3]=floatBitsToUint(d[j]);
        }
    }
}
// Narrow tails lack enough independent rows to fill a 32-token tile.
// Retain the same split-K FMA sequence with four register accumulators.
vec4 product(uint r,uint t) {
    uint d=p[0];
    vec4 sums=vec4(0);
    for(uint base=32*groupZ;base<d;base+=32*p[6]) {
        for(uint k=base;k<base+32;k+=4) {
            vec4 wt=weight4Full(r,k,d,p[1],true);
            for(uint b=0;b<4 && t+b<p[2];++b) {
                vec4 v=tileInput(t+b,k);
                sums[b]=fma(v.x,wt.x,sums[b]);
                sums[b]=fma(v.y,wt.y,sums[b]);
                sums[b]=fma(v.z,wt.z,sums[b]);
                sums[b]=fma(v.w,wt.w,sums[b]);
            }
        }
    }
    return sums;
}
void skinnyGemm() {
    uint t=p[7]+groupY*4;
    if(OP==2u) {
        // Adjacent gate/up pairs. A single lane stores two fused halves.
        uint r=element*4;
        if(!owner || r>=p[1]) return;
        vec4 a=silu(product(r,t))*product(r+1,t);
        vec4 b=silu(product(r+2,t))*product(r+3,t);
        for(uint j=0;j<4 && t+j<p[2];++j)
            y[((t+j)*p[4]+p[3]+r)/4]=packHalf(vec2(a[j],b[j]));
        return;
    }
    uint r=element;
    if(r>=p[1] || !owner) return;
    vec4 sums=product(r,t);
    for(uint b=0;b<4 && t+b<p[2];++b)
        y[((groupZ*p[2]+t+b)*p[4])+p[3]+r]=floatBitsToUint(sums[b]);
}
void skinnyVocab() {
    uint t=groupY*4,id=p[3]+element,tiles=p[4]/16;
    vec4 sums=element<p[1] ? product(element,t) : vec4(NEG_INF);
    // Two independent 16-token LSEs per virtual warp. Keep only the
    // requested target scores and partial moments, never [rows,vocab].
    for(uint j=0;j<4 && t+j<p[2];++j) {
        float z=sums[j],peak=z;
        for(uint d=1;d<16;d*=2) peak=max(peak,warp32_xor(peak,d));
        float total=exp(z-peak);
        for(uint d=1;d<16;d*=2) total+=warp32_xor(total,d);
        if(owner && (lane&15)==0 && id<p[4]) {
            uint at=((t+j)*tiles+id/16)*2;
            y[at]=floatBitsToUint(peak); y[at+1]=floatBitsToUint(total);
        }
        uint row=p[5]+t+j;
        if(owner) for(uint e=offsets[row];e<offsets[row+1];++e)
            if(edges[e]==id) target[e]=z;
    }
}
void q35Finish() {
    uint t=groupX,tiles=p[0],row=p[1]+t;
    float peak=NEG_INF,total=0;
    for(uint i=lane;i<tiles;i+=32) {
        uint at=2*(t*tiles+i);
        float v=uintBitsToFloat(x[at]),sum=uintBitsToFloat(x[at+1]);
        float m=max(v,peak);
        total=total*exp(peak-m)+sum*exp(v-m);
        peak=m;
    }
    float best=warp32_max(peak);
    float logZ=best+log(warp32_sum(total*exp(peak-best)));
    if(owner) for(uint j=offsets[row]+lane;j<offsets[row+1];j+=32) target[j]-=logZ;
}
// p = hidden, row, splits, tail node count. Copy the old boundary
// before the new committed row can overwrite it. Neither kernel normalizes.
void q35CopyResidual() {
    if(owner && element<p[0]) y[p[1]*p[0]+element]=x[element];
}
void q35FoldResidual() {
    if(!owner || element>=p[0]) return;
    uint at=p[1]*p[0]+element;
    precise float a=uintBitsToFloat(x[at]);
    for(uint z=0;z<p[2];++z) a+=uintBitsToFloat(edges[z*p[3]*p[0]+at]);
    y[element]=floatBitsToUint(a);
}
void main() {
    if(OP==0u) q35Embed();
    else if(OP<=3u && FUSION==0u) q35Gemm();
    else if(OP==3u) skinnyVocab();
    else if(OP<=2u) skinnyGemm();
    else if(OP==4u) q35Finish();
    else if(OP==5u) q35Norm();
    else if(OP==6u) q35CopyResidual();
    else q35FoldResidual();
}
