#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_search.glsl"
// Bindings are reused by non-overlapping phases. Every SSBO is bound at 0.
// p[0..7] are vocabulary, EOS, width, tile count, prefix, cache, budget,
// first indirect grid. For teacher calls p[8..13] are d, tree.base,
// tree.firstEdge, local head width, first vocabulary row and shard rows.
// p[14..15] are tree length and starting row of this projection slice.
layout(binding=1,std430) buffer IndexBuffer { uint idx[]; }; // masks, slots or (token,position)
layout(binding=2,std430) buffer Scratch { uint data[]; };   // tiles, links or ancestors
struct TurnRow { float eos; float rawEOS; float lp[16]; float rawLP[16]; uint ids[16]; };
layout(binding=3,std430) buffer Results { TurnRow rows[]; };
layout(binding=4,std430) buffer Scores { float scores[]; };
layout(binding=5,std430) buffer Values { float values[]; }; // selected scores or output activations
layout(binding=6,std430) readonly buffer Other { uint extra[]; }; // targets or edge parents

float logit(uint row,uint id) { return uintBitsToFloat(w[row*p[0]+id]); }
bool allowed(uint id,bool first) {
    return id==p[1] || (id<p[1] && (idx[id]&(first ? 2u : 1u))!=0);
}
void turnStats() {
    uint row=groupY,base=groupX*128+lane;
    float peak=NEG_INF,emittable=NEG_INF,best=NEG_INF;
    uint id=NONE;
    float raw[4]; bool valid[4];
    for(uint j=0;j<4;++j) {
        uint token=base+j*32;
        raw[j]=token<p[0] ? logit(row,token) : NEG_INF;
        valid[j]=allowed(token,control[2]==0);
        peak=max(peak,raw[j]);
        if(valid[j]) {
            emittable=max(emittable,raw[j]);
            if(token<p[1] && raw[j]>best) { best=raw[j]; id=token; }
        }
    }
    peak=warp32_max(peak);
    emittable=warp32_max(emittable);
    float total=0.0,permitted=0.0;
    for(uint j=0;j<4;++j) {
        total+=exp(raw[j]-peak);
        if(valid[j]) permitted+=exp(raw[j]-emittable);
    }
    total=warp32_sum(total);
    permitted=warp32_sum(permitted);
    float hi=warp32_max(best);
    id=warp32_min(best==hi ? id : NONE);
    if(leader) {
        uint base=6*(row*p[3]+groupX);
        data[base]=floatBitsToUint(peak); data[base+1]=floatBitsToUint(total);
        data[base+2]=floatBitsToUint(emittable); data[base+3]=floatBitsToUint(permitted);
        data[base+4]=floatBitsToUint(hi); data[base+5]=id;
    }
}
vec2 normalizer(uint row,uint stride,uint off) {
    float peak=NEG_INF,sum=0.0;
    uint base=row*p[3]*stride+off;
    for(uint i=lane;i<p[3];i+=32) peak=max(peak,uintBitsToFloat(data[base+i*stride]));
    peak=warp32_max(peak);
    for(uint i=lane;i<p[3];i+=32) {
        uint j=base+i*stride;
        sum+=uintBitsToFloat(data[j+1])*exp(uintBitsToFloat(data[j])-peak);
    }
    return vec2(peak,log(warp32_sum(sum)));
}
shared float peaks[512];
shared uint tokens[512];
void turnTop() {
    uint row=groupX;
    vec2 full=normalizer(row,6,0),valid=normalizer(row,6,2);
    if(leader) {
        float v=logit(row,p[1]);
        rows[row].eos=(v-full.x)-full.y;
        rows[row].rawEOS=(v-valid.x)-valid.y;
    }
    if(owner) for(uint j=lane;j<p[3];j+=32) {
        uint base=(row*p[3]+j)*6;
        peaks[j]=uintBitsToFloat(data[base+4]);
        tokens[j]=data[base+5];
    }
    for(uint k=0;k<p[2];++k) {
        barrier();
        float local=NEG_INF;
        uint at=NONE;
        for(uint i=lane;i<p[3];i+=32) if(peaks[i]>local) { local=peaks[i]; at=i; }
        float best=warp32_max(local);
        at=warp32_min(local==best ? at : NONE);
        uint id=at==NONE ? 0 : tokens[at];
        if(leader) {
            rows[row].lp[k]=(best-full.x)-full.y;
            rows[row].rawLP[k]=(best-valid.x)-valid.y;
            rows[row].ids[k]=id;
        }
        if(k+1==p[2] || at==NONE) continue;
        uint token=NONE;
        local=NEG_INF;
        for(uint j=0;j<4;++j) {
            uint i=at*128+lane+32*j;
            if(i<p[1] && allowed(i,control[2]==0)) {
                float v=logit(row,i);
                if((v<best || (v==best && i>id)) && v>local) { local=v; token=i; }
            }
        }
        float next=warp32_max(local);
        token=warp32_min(local==next ? token : NONE);
        barrier();
        if(leader) { peaks[at]=next; tokens[at]=token; }
    }
}
void turnAdvance() {
    uint step=control[2],live=control[1],width=p[2];
    uint position=p[4]+step,cache=p[5];
    float penalty=uintBitsToFloat(control[32+step]),bound=uintBitsToFloat(control[32+p[6]-1]);
    float acc=lane<live ? scores[lane] : NEG_INF;
    float terminal=lane<live ? (acc+rows[lane].eos)/penalty : NEG_INF;
    if(warp32_ballot_first(lane<live && !finiteValue(terminal))!=NONE) {
        if(leader) haltSearch(2,p[7]);
        return;
    }
    // Keep the best 16 prior terminal ranks and insert up to 16 new ones.
    float current=warp32_broadcast(terminal,lane&15u);
    float cut=lane<16 ? scores[16+lane] : current;
    for(uint size=2;size<=32;size*=2) for(uint d=size/2;d>0;d/=2) {
        float other=warp32_xor(cut,d);
        cut=((lane&size)==0)==((lane&d)==0) ? max(cut,other) : min(cut,other);
    }
    float kth=warp32_broadcast(cut,width-1);
    // One sorted list per parent. Equal scores favor the earlier parent.
    uint cursor=0,parent=0,token=0,nextCount=0;
    float next=NEG_INF,raw=0.0;
    for(uint k=0;k<width;++k) {
        float total=lane<live ? acc+rows[lane].lp[cursor] : NEG_INF;
        float best=warp32_max(total);
        if(best==NEG_INF) break;
        ++nextCount;
        uint chosen=warp32_ballot_first(total==best);
        uint index=warp32_broadcast(cursor,chosen);
        if(lane==k) {
            next=best; parent=chosen;
            token=rows[chosen].ids[index]; raw=rows[chosen].rawLP[index];
        }
        if(lane==chosen) ++cursor;
    }
    float first=warp32_broadcast(next,0);
    if(owner && lane<width) {
        uint link=5*(step*width+lane);
        data[link]=floatBitsToUint(terminal);
        data[link+1]=lane<live ? floatBitsToUint(rows[lane].rawEOS) : 0;
        data[link+2]=floatBitsToUint(raw);
        data[link+3]=token; data[link+4]=parent;
        scores[lane]=next; scores[16+lane]=cut; control[8+lane]=token;
        uint from=((step&1)*width+parent)*cache,to=(((step+1)&1)*width+lane)*cache;
        for(uint j=0;j<position;++j) idx[to+j]=idx[from+j];
        idx[to+position]=lane;
    }
    if(leader) {
        control[1]=nextCount; control[2]=step+1;
        if(nextCount==0 || step+1==p[6] || first/bound<=kth) haltSearch(1,p[7]);
    }
}
void turnEmbed() {
    uint j=element,d=p[8],node=(p[9]+groupY)*2;
    uint tok=idx[node]-p[12],pos=idx[node+1];
    if(owner && j<d && tok<p[13])
        values[groupY*d+j]=unpackWeight(tok,j,d,p[13],false)+scores[pos*d+j];
}
void turnTreeAttention() {
    uint row=groupY,node=p[9]+row,d=p[8],hd=p[11],head=groupX*hd;
    uint depth=idx[node*2+1];
    float q[8],acc[8];
    for(uint j=lane;j<hd;j+=32) {
        q[j/32]=uintBitsToFloat(w[row*3*d+head+j])*inversesqrt(float(hd));
        acc[j/32]=0.0;
    }
    float peak=NEG_INF,sum=0.0;
    for(uint t=0;t<=depth;++t) {
        uint key=data[node*p[5]+t],base=(3*key+1)*d+head;
        float dot=0.0;
        for(uint j=lane;j<hd;j+=32) dot+=q[j/32]*uintBitsToFloat(w[base+j]);
        float z=warp32_sum(dot),m=max(peak,z),old=exp(peak-m),prob=exp(z-m);
        for(uint j=lane;j<hd;j+=32) acc[j/32]=old*acc[j/32]+prob*uintBitsToFloat(w[base+d+j]);
        sum=sum*old+prob; peak=m;
    }
    if(owner) for(uint j=lane;j<hd;j+=32) values[row*d+head+j]=acc[j/32]/sum;
}
float activation(uint j) { return scores[j]; }
#include "common_project.glsl"
void teacherRow(uint row,uint id,uint tile,float z) {
    uint target=extra[(p[9]+row)*16+(lane&15)];
    float chosen=warp32_broadcast(z,target&31u);
    if(owner && lane<16 && (target>>16)!=0 && (target&65535u)/32==tile)
        values[p[10]+(target>>16)-1]=chosen;
    bool valid=allowed(id,row+1==p[4]);
    float peak=warp32_max(valid ? z : NEG_INF);
    float sum=warp32_sum(valid ? exp(z-peak) : 0.0);
    if(leader) {
        uint at=2*(row*p[3]+tile);
        data[at]=floatBitsToUint(peak); data[at+1]=floatBitsToUint(sum);
    }
}
void turnTeacherProject() {
    uint row=p[15]+groupY*4,id=p[12]+element,d=p[8],tile=p[12]/32+groupX;
    uint count=min(4u,p[14]-row);
    vec4 z=id<p[0] ? projectTokens(element,d,p[13],row*d,count) : vec4(NEG_INF);
    for(uint j=0;j<count;++j) teacherRow(row+j,id,tile,z[j]);
}
void turnGather() {
    uint edge=p[10]+groupX;
    vec2 norm=normalizer(extra[edge],2,0);
    if(leader) values[edge]=(values[edge]-norm.x)-norm.y;
}
void main() {
    if(OP==0u) turnStats();
    else if(OP==1u) turnTop();
    else if(OP==2u) turnAdvance();
    else if(OP==3u) turnEmbed();
    else if(OP==4u) turnTreeAttention();
    else if(OP==5u) turnTeacherProject();
    else turnGather();
}
