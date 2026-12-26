#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_frontend.glsl"
void revisionSmooth() { smoothCausal(true); }
void revisionAffine() { dayAffine(); }
void revisionEntry(bool saved) {
    uint i=linearElement;
    if(!owner || i>=p[3]) return;
    if(i>=p[0]) { y[i]=0.0; return; }
    float term=0.0;
    if(i>=p[1]) term=saved ? x[p[4]+i-p[1]] : entryGelu(x[i-p[1]],p[2]!=0);
    y[i]=term+other[i]; // FP32 prefix + position + mode throughout Pass 2
}
void revisionSaved() { revisionEntry(true); }
// Online bidirectional softmax. Neither a padded row nor an unarrived
// waveform enters this scan. The Q,K,V and partials are all FP32.
void genericFlash() {
    uint d=p[0],n=p[1],hd=p[2],head=groupX*hd,t=groupY;
    float q[8],acc[8];
    for(uint i=lane;i<hd;i+=32) {
        q[i/32]=x[t*3*d+head+i]*inversesqrt(float(hd));
        acc[i/32]=0.0;
    }
    float peak=NEG_INF,total=0.0;
    for(uint k=0;k<n;++k) {
        uint off=(k*3+1)*d+head;
        float raw=0.0;
        for(uint i=lane;i<hd;i+=32) raw+=q[i/32]*x[off+i];
        float score=warp32_sum(raw),mx=max(peak,score);
        float a=exp(peak-mx),b=exp(score-mx);
        total=total*a+b;
        for(uint i=lane;i<hd;i+=32) acc[i/32]=acc[i/32]*a+b*x[off+d+i];
        peak=mx;
    }
    if(owner) for(uint i=lane;i<hd;i+=32) y[t*d+head+i]=acc[i/32]/total;
}
vec4 loadRevision4(uint j) { return vec4(x[j],x[j+1],x[j+2],x[j+3]); }
void flashLoad(uint t,uint c,out vec4 key,out vec4 value) {
    uint off=(t*3+1)*p[0]+groupX*64+c;
    key=loadRevision4(off);
    value=loadRevision4(off+p[0]);
}
#include "common_flash.glsl"
void revisionFlash() {
    uint t=groupY*16+flashID/8, head=groupX*64+(flashID&7u)*4;
    uint off=min(t,p[1]-1u)*3*p[0]+head;
    vec4 lo,hi;
    float peak,total;
    flashTile(t<p[1],0,p[1],p[1],loadRevision4(off)*0.125,loadRevision4(off+32)*0.125,
              lo,hi,peak,total);
    if(t>=p[1]) return;
    for(uint i=0;i<4;++i) {
        y[t*p[0]+head+i]=lo[i]/total;
        y[t*p[0]+head+32+i]=hi[i]/total;
    }
}
void main() {
    if(OP==0u) revisionSmooth();
    else if(OP==1u) revisionAffine();
    else if(OP==2u) windows(true);
    else if(OP==3u) revisionEntry(false);
    else if(OP==4u) revisionSaved();
    else if(OP==5u) revisionFlash();
    else genericFlash();
}
