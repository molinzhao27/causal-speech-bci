#ifndef BCI_FRONTEND
#define BCI_FRONTEND
#include "common_math.glsl"
layout(binding=0,std430) readonly buffer Input { float x[]; };
layout(binding=1,std430) readonly buffer Parameters { uint aux[]; };
layout(binding=2,std430) readonly buffer Secondary { float other[]; };
layout(binding=3,std430) buffer Output { float y[]; };
layout(binding=4,std430) buffer History { float halo[]; };
layout(binding=5,std430) readonly buffer Permutation { uint order[]; };
layout(binding=6,std430) readonly buffer Validity { uint valid[]; };
layout(binding=7,std430) buffer Status { uint status[]; };

float parameter(uint j) { return BITS==32u ? uintBitsToFloat(aux[j]) : halfAt(aux[j/2],j); }
// Scan one channel in time. A masked observation is zero *before* and
// *after* smoothing. The prior still decays at that tick.
void smoothCausal(bool revision) {
    uint c=element,C=p[0],n=p[1];
    if (!owner || c>=C) return;
    float signal[7];
    for(uint j=0;j<6;++j) signal[j]=revision ? 0.0 : halo[j*C+c];
    float prior=revision ? 0.0 : halo[6*C+c],alpha=uintBitsToFloat(p[2]);
    for(uint t=0;t<n;++t) {
        signal[6]=valid[t]!=0 ? fp16(x[t*C+c]) : 0.0;
        float value=0.0;
        for(uint j=0;j<7;++j) value+=parameter(j)*signal[j];
        if (valid[t]==0) value=0.0;
        y[t*C+c]=value-prior;
        prior=fma(value-prior,alpha,prior);
        for(uint j=0;j<6;++j) signal[j]=signal[j+1];
    }
    if(!revision) {
        for(uint j=0;j<6;++j) halo[j*C+c]=signal[j];
        halo[6*C+c]=prior;
    }
}
void dayAffine() {
    uint row=groupX,base=(row/128)*128,native=order[row],C=p[0];
    vec4 sums=vec4(0);
    for(uint j=lane;j<128;j+=32) {
        float w=parameter(row*128+j);
        uint src=order[base+j];
        for(uint b=0;b<4 && groupY*4+b<p[1];++b) sums[b]+=w*x[(groupY*4+b)*C+src];
    }
    for(uint b=0;b<4 && groupY*4+b<p[1];++b) {
        uint t=groupY*4+b;
        float result=warp32_sum(sums[b])+other[native];
        if(leader) y[t*C+native]=valid[t]!=0 ? result : 0.0;
    }
}
// tap-major columns match the packed Conv1d row layout. The older frame_ln
// frontend takes even samples on descent and repeats on ascent.
float windowSample(uint t,uint j,uint C,uint mode) {
    if(mode>=2) {
        if(j<C/2) return other[t*(C/2)+j];
        return x[(mode==3 ? t/2 : t)*(C/2)+j-C/2];
    }
    return x[(mode==1 ? 2*t : t)*C+j];
}
void windows(bool revision) {
    uint j=element,C=p[0],n=p[1],d=p[2],left=2*d;
    if(!owner || j>=C) return;
    if(revision) {
        uint t=groupY;
        for(uint k=0;k<3;++k) {
            uint lag=(2-k)*d;
            y[(t*3+k)*C+j]=t<lag ? 0.0 : windowSample(t-lag,j,C,p[3]);
        }
        return;
    }
    // A fresh preroll spans up to nine quanta. Stream its windows
    // directly and update each channel's halo only after its last read.
    // An ascending copy also handles a stationary halo longer than n.
    if(n>16u) {
        for(uint t=0;t<n;++t) for(uint k=0;k<3;++k) {
            uint src=t+k*d;
            y[(t*3+k)*C+j]=src<left ? halo[src*C+j] : windowSample(src-left,j,C,p[3]);
        }
        for(uint i=0;i<left;++i) {
            uint src=n+i;
            halo[i*C+j]=src<left ? halo[src*C+j] : windowSample(src-left,j,C,p[3]);
        }
        return;
    }
    float signal[48];
    for(uint i=0;i<left;++i) signal[i]=halo[i*C+j];
    for(uint t=0;t<n;++t) {
        signal[left+t]=windowSample(t,j,C,p[3]);
        for(uint k=0;k<3;++k) y[(t*3+k)*C+j]=signal[t+k*d];
    }
    for(uint i=0;i<left;++i) halo[i*C+j]=signal[n+i];
}
float entryGelu(float a,bool singleGelu) {
    float z=gelu(a);
    return singleGelu ? z : gelu(z);
}
#endif
