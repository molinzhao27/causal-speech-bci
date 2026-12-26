#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_math.glsl"
layout(binding=0,std430) readonly buffer Inputs { float inputData[]; };
layout(binding=1,std430) buffer RingSlab { uint cache[]; };
layout(binding=2,std430) readonly buffer Ancestry { uint ancestor[]; };
layout(binding=3,std430) writeonly buffer Output { float y[]; };
layout(binding=4,std430) readonly buffer Control { uint control[]; };
layout(binding=5,std430) buffer Partials { float partials[]; };

// Shape: d, heads, capacity, physical slots, sinks, absolute start,
// visible end, reserved end, kind, input offset, pitch, output offset,
// bank width, cache length, layer word offset. Kind 0=prompt, 1=beam,
// 2=causal encoder, 3=cross. BITS is 16,8,11,32 or 9 for Q8 split scale.
uint hd() { return p[0]/p[1]; }
uint ring(uint t) { return t<p[2] ? t : p[4]+(t-p[4])%(p[2]-p[4]); }
uint headWords() {
    if(BITS==32u) return hd();
    if(BITS==16u) return (hd()+1)/2;
    return BITS==11u ? 23u : (hd()+3)/4+1;
}
uint headBase(uint t,uint slot,uint h) {
    return p[14]+((ring(t)*p[3]+slot)*2*p[1]+h)*headWords();
}
shared uint codes[256];
shared uint splitScales[2];

void write11(uint base,uint src) {
    vec2 v=vec2(inputData[src+lane*2],inputData[src+lane*2+1]);
    float scale=fp16(warp32_max(max(abs(v.x),abs(v.y)))/1023.0);
    vec2 z=scale>0.0 ? v/scale : vec2(0);
    uvec2 code=uvec2(clamp(roundEven(z),-1023.0,1023.0)+1024.0);
    if(owner) { codes[lane*2]=code.x; codes[lane*2+1]=code.y; }
    barrier();
    if(leader) cache[base+22]=packHalf(vec2(scale,0));
    if(owner && lane<16) {
        uint lo=0;
        for(uint i=0;i<4;++i) lo|=(codes[4*lane+i]&255u)<<(8*i);
        cache[base+lane]=lo;
    }
    // The upper plane is 64 consecutive 3-bit fields. Each lane owns an
    // entire word, including fields straddling the next word, without races.
    if(owner && lane<6) {
        uint high=0;
        for(uint j=0;j<32;++j) {
            uint bit=lane*32+j;
            high|=((codes[bit/3]>>(8+bit%3))&1u)<<j;
        }
        cache[base+16+lane]=high;
    }
}
void saveHead(uint base,uint src) {
    uint width=hd();
    if(BITS==32u) {
        if(owner) for(uint j=lane;j<width;j+=32) cache[base+j]=floatBitsToUint(inputData[src+j]);
        return;
    }
    if(BITS==16u) {
        if(owner) for(uint j=2*lane;j<width;j+=64) {
            vec2 v=vec2(inputData[src+j],j+1<width ? inputData[src+j+1] : 0.0);
            cache[base+j/2]=packHalf(v);
        }
        return;
    }
    if(BITS==11u) { write11(base,src); return; }
    float peak=0.0;
    for(uint j=lane*2;j<width;j+=64) {
        peak=max(peak,abs(inputData[src+j]));
        if(j+1<width) peak=max(peak,abs(inputData[src+j+1]));
    }
    if(BITS==9u) {
        for(uint bit=1;bit<16;bit*=2) peak=max(peak,warp32_xor(peak,bit));
    } else peak=warp32_max(peak);
    float scale=fp16(peak/127.0);
    if(leader || (BITS==9u && localIndex==16u))
        splitScales[lane/16]=packHalf(vec2(scale,0));
    for(uint j=lane*2;j<width;j+=64) for(uint k=0;k<2 && j+k<width;++k) {
        float a=scale>0 ? inputData[src+j+k]/scale : 0.0;
        if(owner) codes[j+k]=uint(int(clamp(roundEven(a),-127.0,127.0)))&255u;
    }
    barrier();
    if(leader) cache[base+headWords()-1]=splitScales[0] | (BITS==9u ? splitScales[1]<<16 : 0u);
    if(owner) for(uint j=lane*4;j<width;j+=128) {
        uint packed=0;
        for(uint i=0;i<4 && j+i<width;++i) packed|=codes[j+i]<<(i*8);
        cache[base+j/4]=packed;
    }
}
float readKV(uint base,uint j) {
    if(BITS==32u) return uintBitsToFloat(cache[base+j]);
    if(BITS==16u) return halfAt(cache[base+j/2],j);
    float scale=halfAt(cache[base+headWords()-1],BITS==9u ? j/32 : 0);
    uint lo=(cache[base+j/4]>>(8*(j%4)))&255u;
    if(BITS==11u) {
        uint bit=j*3,at=base+16+bit/32,shift=bit%32;
        uint high=cache[at]>>shift;
        if(shift>29) high|=cache[at+1]<<(32-shift);
        return fp16(float(int(lo|((high&7u)<<8))-1024)*scale);
    }
    return fp16(float(bitfieldExtract(int(lo),0,8))*scale);
}
// j is a multiple of four. Load each packed word and scale only once.
vec4 readKV4(uint base,uint j) {
    if(BITS==32u) {
        uint at=base+j;
        return uintBitsToFloat(uvec4(cache[at],cache[at+1],cache[at+2],cache[at+3]));
    }
    if(BITS==16u) return vec4(unpackHalf(cache[base+j/2]),unpackHalf(cache[base+j/2+1]));
    uint packed=cache[base+j/4];
    uvec4 bytes=(uvec4(packed)>>uvec4(0,8,16,24))&255u;
    float scale=halfAt(cache[base+headWords()-1],BITS==9u?j/32:0);
    if(BITS==11u) {
        uint bit=j*3,at=base+16+bit/32,shift=bit&31u;
        uint planes=cache[at]>>shift;
        if(shift>20) planes|=cache[at+1]<<(32-shift);
        uvec4 high=(uvec4(planes)>>uvec4(0,3,6,9))&7u;
        return fp16(vec4(ivec4(bytes|(high<<8))-1024)*scale);
    }
    return fp16(vec4(bitfieldExtract(ivec4(bytes),0,8))*scale);
}
void writePackedKV() {
    bool step=p[8]==1;
    uint t=step ? control[26]+control[2]-1 : p[5]+groupY;
    uint slot=step ? groupY : 0;
    uint src=p[9]+groupY*p[10]+groupX*hd();
    saveHead(headBase(t,slot,groupX),src);
}
void genericFlash() {
    uint b=groupY,h=groupX,width=hd(),d=p[0];
    bool step=p[8]==1,cross=p[8]==3;
    uint n=step ? control[26]+control[2] : (cross ? p[6] : min(p[6],p[5]+b+1));
    // Reserve the full quantum in the FIFO but never visit a padded key.
    uint skip=p[7]>p[2] ? p[7]-p[2] : 0;
    uint q=p[9]+b*(cross ? d : 3*d)+h*width;
    float query[8],acc[8];
    for(uint j=lane;j<width;j+=32) {
        query[j/32]=inputData[q+j]*inversesqrt(float(width));
        acc[j/32]=0.0;
    }
    float peak=NEG_INF,total=0.0;
    for(uint i=0;i<n-skip;++i) {
        uint t=i<p[4] ? i : i+skip;
        uint slot=step ? ancestor[((control[2]&1u)*p[12]+b)*p[13]+t] : 0;
        uint k=headBase(t,slot,h),v=k+p[1]*headWords();
        float z=0.0;
        for(uint j=lane;j<width;j+=32) z+=query[j/32]*readKV(k,j);
        float score=warp32_sum(z),m=max(peak,score);
        float old=exp(peak-m),prob=exp(score-m);
        total=total*old+prob;
        for(uint j=lane;j<width;j+=32) acc[j/32]=acc[j/32]*old+prob*readKV(v,j);
        peak=m;
    }
    if(owner) for(uint j=lane;j<width;j+=32) y[p[11]+b*d+h*width+j]=acc[j/32]/total;
}
vec4 query4(uint j) {
    return vec4(inputData[j],inputData[j+1],inputData[j+2],inputData[j+3])*0.125;
}
void flashLoad(uint i,uint c,out vec4 key,out vec4 value) {
    uint t=i<p[4] ? i : i+p[16];
    uint start=headBase(t,0,groupX);
    key=readKV4(start,c);
    value=readKV4(start+p[1]*headWords(),c);
}
#include "common_flash.glsl"
// 68 words per (split, head, query), with FP32 peak, mass and 64 sums.
uint partialBase(uint part,uint row) {
    return ((part*p[1]+groupX)*16+row)*68;
}
void flash() {
    uint row=flashID/8, b=p[17]+row, col=4*(flashID&7u);
    uint head=64*groupX+col;
    bool cross=p[8]==3u;
    uint q=p[9]+min(b,p[15]-1u)*(cross?1:3)*p[0]+head;
    uint visible=(cross?p[6]:min(p[6],p[5]+b+1))-p[16];
    uint start=groupZ*p[18],end=min(p[6]-p[16],start+p[18]);
    vec4 lo,hi;
    float peak,total;
    flashTile(b<p[15],start,end,visible,query4(q),query4(q+32),lo,hi,peak,total);
    if(b>=p[15]) return;
    if(p[19]==1u) {
        uint dst=p[11]+b*p[0]+head;
        for(uint i=0;i<4;++i) {
            y[dst+i]=lo[i]/total;
            y[dst+i+32]=hi[i]/total;
        }
    } else {
        uint at=partialBase(groupZ,row);
        if(col==0) { partials[at]=peak; partials[at+1]=total; }
        for(uint i=0;i<4;++i) {
            partials[at+4+col+i]=lo[i];
            partials[at+36+col+i]=hi[i];
        }
    }
}
void mergeFlash() {
    if(!owner) return;
    uint at=partialBase(0,groupY);
    float peak=partials[at],total=partials[at+1];
    vec2 acc=vec2(partials[at+4+lane],partials[at+36+lane]);
    for(uint part=1;part<p[19];++part) {
        at=partialBase(part,groupY);
        float v=partials[at],mx=max(peak,v);
        float a=exp(peak-mx),b=exp(v-mx);
        total=total*a+partials[at+1]*b;
        acc=acc*a+vec2(partials[at+4+lane],partials[at+36+lane])*b;
        peak=mx;
    }
    uint dst=p[11]+(p[17]+groupY)*p[0]+groupX*64+lane;
    y[dst]=acc.x/total;
    y[dst+32]=acc.y/total;
}
void main() {
    if(OP==0u) writePackedKV();
    else if(OP==1u) genericFlash();
    else if(OP==3u) flash();
    else if(OP==4u) mergeFlash();
    else if(owner) {
        uint off=headBase(p[5]+groupY,groupZ,groupX);
        uint dst=p[11]+groupY*2*p[0]+groupX*hd();
        for(uint j=4*lane;j<hd();j+=128) {
            if(j+4<=hd()) {
                vec4 v=readKV4(off,j);
                for(uint i=0;i<4;++i) y[dst+j+i]=v[i];
            } else for(uint i=j;i<hd();++i) y[dst+i]=readKV(off,i);
        }
    }
}
