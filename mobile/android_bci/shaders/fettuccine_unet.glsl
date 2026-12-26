#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_math.glsl"
layout(binding=0,std430) readonly buffer Input { float x[]; };
layout(binding=1,std430) readonly buffer Weight { uint w[]; };
layout(binding=2,std430) readonly buffer Secondary { float b[]; };
layout(binding=3,std430) writeonly buffer Output { float y[]; };
layout(binding=4,std430) readonly buffer Gain { float gain[]; };
layout(binding=5,std430) readonly buffer Permutation { uint order[]; };
layout(binding=6,std430) readonly buffer Valid { uint valid[]; };

void preAdapter() {
    uint C=p[0],row=groupX,t=groupY;
    bool block=p[1]!=0;
    uint native=block ? order[row] : row,dim=block ? 128 : C,base=row/128*128;
    float z=0.0;
    for(uint i=lane;i<dim;i+=32) {
        uint src=block ? order[base+i] : i;
        float a=x[t*C+src];
        if(p[2]!=0) a=gain[src]*a+(p[3]!=0 ? b[src] : 0.0);
        z+=uintBitsToFloat(w[row*dim+i])*a;
    }
    z=warp32_sum(z);
    if(p[2]==0 && p[3]!=0) z+=b[native];
    if(leader) y[t*C+native]=p[4]==0 && valid[t]==0 ? 0.0 : z;
}
void gaussian13() {
    uint C=p[0],n=p[1],c=element,t=groupY;
    if(!owner || c>=C) return;
    float z=0.0;
    // w is the exported normalized exp(-k*k/(2*1.25*1.25)), k=-6..6.
    if(valid[t]!=0) for(uint tap=0;tap<13;++tap) {
        if(t+tap<6) continue;
        uint j=t+tap-6;
        if(j<n && valid[j]!=0) z+=x[j*C+c]*uintBitsToFloat(w[tap]);
    }
    y[t*C+c]=z;
}
void adaptivePool() {
    uint C=p[0],n=p[1],cap=p[2],c=element,t=groupY;
    if(!owner || c>=C) return;
    if(n<=cap) { y[t*C+c]=t<n ? x[t*C+c] : 0.0; return; }
    uint first=t*n/cap,last=((t+1)*n+cap-1)/cap;
    float z=0.0;
    for(uint j=first;j<last;++j) z+=x[j*C+c];
    y[t*C+c]=z/float(last-first);
}
// Convert to tap-major rows for the universal linear kernel. Skip channels
// precede the upsampling result. ConvTranspose stores [time,phase,channel].
void conv1dWindows() {
    uint C=p[0],n=p[1],c=element,t=groupY;
    if(!owner || c>=C) return;
    for(uint k=0;k<3;++k) {
        uint j=t+k-1;
        float z=0.0;
        if(j<n) {
            if(p[2]==0) z=x[j*C+c];
            else if(c<C/2) z=b[j*(C/2)+c];
            else if(j<p[3]) z=x[j*(C/2)+c-C/2]; // mandatory 186->187, 374->375 right zero pad
        }
        y[(t*3+k)*C+c]=z;
    }
}
shared float moments[128];
float groupSum(float x0) {
    uint id=gl_LocalInvocationIndex;
    moments[id]=x0;
    barrier();
    for(uint stride=64;stride>0;stride/=2) {
        if(id<stride) moments[id]+=moments[id+stride];
        barrier();
    }
    float sum=moments[0];
    barrier();
    return sum;
}
vec4 loadGroup(uint i) { return vec4(x[i],x[i+1],x[i+2],x[i+3]); }
void groupNorm() {
    // All 128 invocations contribute to the same two-pass FP32 moments.
    // Assign a fixed contiguous channel vector to each thread. Frame
    // stepping is an addition even for non-power-of-two channel widths.
    uint C=p[0],T=p[1],width=C/p[2],start=groupX*width,n=T*width;
    bool aligned=(width&3u)==0;
    uint packSize=aligned?4u:1u;
    uint columns=width/packSize;
    uint id=gl_LocalInvocationIndex;
    uint first=id/columns, step=max(1u,128u/columns);
    uint c=start+(id-first*columns)*packSize;
    if(first>=step) first=T;
    vec4 sum=vec4(0);
    for(uint j=c;j<start+width;j+=128*packSize) for(uint t=first;t<T;t+=step) {
        uint at=t*C+j;
        if(aligned) sum+=loadGroup(at);
        else sum.x+=x[at];
    }
    float mean=groupSum((sum.x+sum.y)+(sum.z+sum.w))/float(n);
    float ss=0.0;
    for(uint j=c;j<start+width;j+=128*packSize) for(uint t=first;t<T;t+=step) {
        uint at=t*C+j;
        if(aligned) {
            vec4 delta=loadGroup(at)-mean;
            ss+=dot(delta,delta);
        } else {
            float delta=x[at]-mean;
            ss+=delta*delta;
        }
    }
    float inv=inversesqrt(groupSum(ss)/float(n)+uintBitsToFloat(p[3]));
    for(uint j=c;j<start+width;j+=128*packSize) {
        if(aligned) {
            vec4 scale=vec4(unpackHalf(w[j/2]),unpackHalf(w[j/2+1]));
            vec4 bias=vec4(unpackHalf(w[(C+j)/2]),unpackHalf(w[(C+j)/2+1]));
            for(uint t=first;t<T;t+=step) {
                uint at=t*C+j;
                vec4 z=(loadGroup(at)-mean)*inv*scale+bias;
                for(uint i=0;i<4;++i) y[at+i]=p[4]!=0 ? gelu(z[i]) : z[i];
            }
        } else {
            float scale=halfAt(w[j/2],j),bias=halfAt(w[(C+j)/2],C+j);
            for(uint t=first;t<T;t+=step) {
                uint at=t*C+j;
                float z=(x[at]-mean)*inv*scale+bias;
                y[at]=p[4]!=0 ? gelu(z) : z;
            }
        }
    }
}
void maxPool1d() {
    uint C=p[0],c=element,t=groupY;
    if(owner && c<C) y[t*C+c]=max(x[2*t*C+c],x[(2*t+1)*C+c]);
}
void main() {
    if(OP==0u) preAdapter(); // also dense latent recalibration and day input
    else if(OP==1u) gaussian13();
    else if(OP==2u) adaptivePool();
    else if(OP==3u) conv1dWindows();
    else if(OP==4u) groupNorm();
    else maxPool1d();
}
