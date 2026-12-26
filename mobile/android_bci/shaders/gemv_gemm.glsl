#version 460
#extension GL_GOOGLE_include_directive : require
#if defined(BCI_FP16_INPUT) || defined(BCI_FP16_OUTPUT)
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#endif
#include "common_quant.glsl"
#ifdef BCI_FP16_INPUT
layout(binding=1,std430) readonly buffer Input { float16_t x[]; };
layout(binding=6,std430) readonly buffer InputVectors { f16vec4 vectors[]; };
#else
layout(binding=1,std430) readonly buffer Input { float x[]; };
layout(binding=6,std430) readonly buffer InputVectors { vec4 vectors[]; };
#endif
#ifdef BCI_FP16_OUTPUT
#define OUTPUT_TYPE float16_t
#else
#define OUTPUT_TYPE float
#endif
layout(binding=2,std430) buffer Output { OUTPUT_TYPE y[]; };
layout(binding=3,std430) readonly buffer Tokens { uint tokens[]; };
layout(binding=4,std430) readonly buffer Positions { float pos[]; };
layout(binding=5,std430) readonly buffer Control { uint control[]; };

float activation(uint j) { return x[j]; }
#include "common_project.glsl"

// cols, shard rows, batch, input element, output element, output stride,
// first row within shard, selected rows, then embedding base/position/step.
void finish(uint t,uint r,float acc,float bias) {
    uint at=p[4]+t*p[5]+r;
    // Keep the bias and residual additions in this order on every tile.
    precise float v=acc+bias;
    if(FUSION==1u) v+=y[at];
    if(FUSION==2u) v=gelu(v);
    if(FUSION==3u) v=fp16(v);
    y[at]=OUTPUT_TYPE(v);
}
void embed() {
    uint j=element, t=groupY;
    if (!owner || j>=p[0]) return;
    uint id=(p[10]!=0 ? control[8+t] : tokens[p[3]+t])-p[8];
    if (id>=p[1]) return;
    uint loc=p[10]!=0 ? control[26]+control[2]-1u : p[9]+t;
    y[p[4]+t*p[0]+j]=OUTPUT_TYPE(unpackWeight(id,j,p[0],p[1],false)+pos[loc*p[0]+j]);
}
vec4 load4(uint s,uint k,uint cols) {
    if (k+4u<=cols) {
        if((s&3u)==0) return vectors[s/4];
        return vec4(x[s],x[s+1],x[s+2],x[s+3]);
    }
    vec4 a=vec4(0);
    for(uint j=0;j<4 && k+j<cols;++j) a[j]=x[s+j];
    return a;
}
vec4 tileWeight(uint row,uint k) { return weight4(row,k,p[0],p[1],false); }
vec4 tileInput(uint t,uint k) { return load4(p[3]+t*p[0]+k,k,p[0]); }
// 64 output rows x 64 tokens x 16 K. Each invocation owns 4x8 accumulators.
shared float tileW[32*33];
shared float tileX[32*33];
void tileProduct(uint rowBase,uint firstToken,uint rows,uint count,uint cols,
                 out vec4 a,out vec4 b,out vec4 c,out vec4 d,
                 out vec4 e,out vec4 f,out vec4 g,out vec4 h) {
    uint id=gl_LocalInvocationIndex;
    uint rw=(id&15u)*4u,tx=(id>>4u)*8u,col=(id&3u)*4u;
    a=vec4(0); b=a; c=a; d=a; e=a; f=a; g=a; h=a;
    for(uint base=0;base<cols;base+=16u) {
        uint k=base+col;
        for(uint j=id>>2u;j<64u;j+=32u) {
            vec4 wt=vec4(0),v=vec4(0);
            if(rowBase+j<rows && k<cols) wt=tileWeight(rowBase+j,k);
            if(firstToken+j<count && k<cols) v=tileInput(firstToken+j,k);
            uint i=col*65u+j;
            tileW[i]=wt.x; tileW[i+65]=wt.y; tileW[i+130]=wt.z; tileW[i+195]=wt.w;
            tileX[i]=v.x;  tileX[i+65]=v.y;  tileX[i+130]=v.z;  tileX[i+195]=v.w;
        }
        barrier();
        for(uint j=0;j<16u;++j) {
            uint r=j*65u+rw,t=j*65u+tx;
            vec4 low=vec4(tileX[t],tileX[t+1],tileX[t+2],tileX[t+3]);
            vec4 high=vec4(tileX[t+4],tileX[t+5],tileX[t+6],tileX[t+7]);
            a=fma(vec4(tileW[r]),low,a); e=fma(vec4(tileW[r]),high,e);
            b=fma(vec4(tileW[r+1]),low,b); f=fma(vec4(tileW[r+1]),high,f);
            c=fma(vec4(tileW[r+2]),low,c); g=fma(vec4(tileW[r+2]),high,g);
            d=fma(vec4(tileW[r+3]),low,d); h=fma(vec4(tileW[r+3]),high,h);
        }
        barrier();
    }
}

shared vec4 partial[32];
vec4 reduceRows(vec4 value) {
    precise vec4 sum=value;
    for(uint bit=1;bit<32;bit*=2) {
#ifndef PORTABLE_SHARED
        if(bit<gl_SubgroupSize && (FORCE_VIRTUAL_SUBGROUP_16==0 || bit<16u)) {
            sum+=subgroupShuffleXor(sum,bit);
            continue;
        }
#endif
        if(owner) partial[lane]=sum;
        barrier();
        sum+=partial[lane^bit];
        barrier();
    }
    return sum;
}
vec4 fourDots(vec4 w0,vec4 w1,vec4 w2,vec4 w3,vec4 v) {
    return vec4(dot(w0,v),dot(w1,v),dot(w2,v),dot(w3,v));
}
void writeVector(uint r,uint t,uint m,vec4 value) {
    vec4 val=reduceRows(value);
    if(leader) for(uint i=0;i<m;++i)
        finish(t,r+i,val[i],weightBias(p[6]+r+i,p[0],p[1]));
}
void gemv() {
    uint r=(groupX+groupZ*gl_NumWorkGroups.x)*4;
    if(r>=p[7]) return;
    uint cols=p[0], t=groupY*4u, n=min(4u,p[2]-t), m=min(4u,p[7]-r);
    vec4 a=vec4(0),b=a,c=a,d=a;
    // Preserve each lane's stripe and each dot product exactly. Four
    // channels share the activation load and each cross-subgroup exchange.
    // One W8 scale per row. In full tiles reuse its decoded value for
    // all stripes and issue aligned vector reads without a tail check.
    if(BITS==8u && m==4u && (cols&127u)==0 && (p[3]&3u)==0u) {
        uint stride=cols/4u,j=(p[6]+r)*stride,scale=p[1]*stride+(p[6]+r);
        vec4 scales=vec4(unpackHalf(w[scale]).x,unpackHalf(w[scale+1]).x,
                         unpackHalf(w[scale+2]).x,unpackHalf(w[scale+3]).x);
        for(uint k=lane;k<stride;k+=32) {
            vec4 w0=signedBytes(w[j+k],scales.x);
            vec4 w1=signedBytes(w[j+stride+k],scales.y);
            vec4 w2=signedBytes(w[j+2*stride+k],scales.z);
            vec4 w3=signedBytes(w[j+3*stride+k],scales.w);
            uint at=p[3]/4+t*stride+k;
            a+=fourDots(w0,w1,w2,w3,vectors[at]);
            if(n>1) b+=fourDots(w0,w1,w2,w3,vectors[at+stride]);
            if(n>2) c+=fourDots(w0,w1,w2,w3,vectors[at+2*stride]);
            if(n>3) d+=fourDots(w0,w1,w2,w3,vectors[at+3*stride]);
        }
    } else {
        uint stripe=BITS<8u?8u:4u;
        for(uint begin=lane*stripe;begin<cols;begin+=32*stripe) {
            for(uint k=begin;k<min(begin+stripe,cols);k+=4) {
                vec4 w0=tileWeight(p[6]+r,k);
                vec4 w1=m>1?tileWeight(p[6]+r+1,k):vec4(0);
                vec4 w2=m>2?tileWeight(p[6]+r+2,k):vec4(0);
                vec4 w3=m>3?tileWeight(p[6]+r+3,k):vec4(0);
                a+=fourDots(w0,w1,w2,w3,tileInput(t,k));
                if(n>1) b+=fourDots(w0,w1,w2,w3,tileInput(t+1,k));
                if(n>2) c+=fourDots(w0,w1,w2,w3,tileInput(t+2,k));
                if(n>3) d+=fourDots(w0,w1,w2,w3,tileInput(t+3,k));
            }
        }
    }
    writeVector(r,t,m,a);
    if(n>1) writeVector(r,t+1,m,b);
    if(n>2) writeVector(r,t+2,m,c);
    if(n>3) writeVector(r,t+3,m,d);
}
void finishRow(uint t,uint r,vec4 a,vec4 b) {
    if(r>=p[7]) return;
    float bias=weightBias(r+p[6],p[0],p[1]);
    for(uint k=0;k<4 && t+k<p[2];++k) finish(t+k,r,a[k],bias);
    for(uint k=0;k<4 && t+4+k<p[2];++k) finish(t+4+k,r,b[k],bias);
}
void gemm() {
    uint base=groupX*64,first=groupY*64;
    vec4 a,b,c,d,e,f,g,h;
    tileProduct(p[6]+base,first,p[6]+p[7],p[2],p[0],a,b,c,d,e,f,g,h);
    uint r=base+4*(gl_LocalInvocationIndex&15u),t=first+8*(gl_LocalInvocationIndex>>4u);
    if(t>=p[2]) return;
    finishRow(t,r,a,e);
    finishRow(t,r+1,b,f);
    finishRow(t,r+2,c,g);
    finishRow(t,r+3,d,h);
}
// A 16-token causal quantum needs no padding to the 64-token offline tile.
// A distinct local shape also keeps 768-channel projections occupied.
void smallGemm() {
    uint id=gl_LocalInvocationIndex,base=32*groupX,first=16*groupY;
    uint rw=(id&15u)*2,tx=(id>>4u)*2,col=(id&7u)*4,slot=id>>3u;
    vec2 a=vec2(0),b=a;
    for(uint k0=0;k0<p[0];k0+=32u) {
        uint k=k0+col;
        for(uint j=slot;j<32;j+=16) {
            vec4 wt=vec4(0);
            if(base+j<p[7] && k<p[0]) wt=tileWeight(p[6]+base+j,k);
            uint off=col*33+j;
            tileW[off]=wt.x; tileW[off+33]=wt.y; tileW[off+66]=wt.z; tileW[off+99]=wt.w;
        }
        vec4 v=vec4(0);
        if(first+slot<p[2] && k<p[0]) v=tileInput(first+slot,k);
        uint off=col*17+slot;
        tileX[off]=v.x; tileX[off+17]=v.y; tileX[off+34]=v.z; tileX[off+51]=v.w;
        barrier();
        for(uint j=0;j<32u;++j) {
            uint r=j*33u+rw,t=j*17u+tx;
            vec2 act=vec2(tileX[t],tileX[t+1]);
            a=fma(vec2(tileW[r]),act,a);
            b=fma(vec2(tileW[r+1]),act,b);
        }
        barrier();
    }
    uint r=base+rw,t=first+tx;
    if(t>=p[2] || r>=p[7]) return;
    float bias=weightBias(r+p[6],p[0],p[1]);
    finish(t,r,a.x,bias);
    if(t+1<p[2]) finish(t+1,r,a.y,bias);
    if(r+1<p[7]) {
        bias=weightBias(r+p[6]+1,p[0],p[1]);
        finish(t,r+1,b.x,bias);
        if(t+1<p[2]) finish(t+1,r+1,b.y,bias);
    }
}
void main() {
#if defined(BCI_FP16_INPUT) || defined(BCI_FP16_OUTPUT)
    // Two startup dispatches exercise actual typed SSBO stores and vector
    // loads. Test the same native half W8 dequantization used by the FFN.
    if(OP==5u) {
        uint i=4*element;
        if(!owner || i>=p[0]) return;
        vec4 a=vec4(vectors[element]);
        for(uint j=0;j<4;++j) {
            y[i+j]=OUTPUT_TYPE(a[j]);
#ifdef BCI_FP16_INPUT
            y[p[0]+i+j]=signedBytes(p[1],a[j])[j];
#endif
        }
        return;
    }
#endif
    if (OP==0u) gemv();
    else if (OP==1u) gemm();
    else if (OP==2u) embed();
    else if (OP==4u) smallGemm();
    else if (owner && element<p[7]) {
        uint first=groupY*4,count=min(4u,p[2]-first);
        vec4 z=projectTokens(p[6]+element,p[0],p[1],p[3]+first*p[0],count);
        for(uint j=0;j<count;++j) y[p[4]+(first+j)*p[5]+element]=OUTPUT_TYPE(z[j]);
    }
}
