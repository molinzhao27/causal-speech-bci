#version 460
#extension GL_GOOGLE_include_directive : require
#include "common_search.glsl"
layout(binding=1,std430) readonly buffer Sources { float x[]; };
layout(binding=2,std430) readonly buffer Eligibility { uint flags[]; };
struct Candidates { float peak; float sum; uint ids[16]; float scores[16]; };
layout(binding=3,std430) buffer TileBuffer { Candidates tiles[]; };
layout(binding=4,std430) buffer SavedScores { uint raw[]; };
layout(binding=5,std430) buffer CandidatesBuffer { Candidates rows[]; };
layout(binding=6,std430) buffer Slots { uint slot[]; };
// p = vocab, eos, wait, beam, tile count, final, first, budget, cache,
// forced, cols, x row, shard start, shard rows, target base, verified rows,
// grid offset, projection count. At selection time, binding 4 is reused for the token/LP paths,
// binding 6 is ancestry, and binding 0 is the proposed prompt.
// EOS is always emittable in live SIRLOIN. Offline Whisper has no WAIT and
// honors the EOS mask at the beginning of the transcript.
uint allowBit(uint b) { return p[6]!=0 && b==0 ? 2u : 1u; }
bool lexical(uint tok,uint b) { return tok<p[1] && (flags[tok]&allowBit(b))!=0; }
float activation(uint j) { return x[j]; }
#include "common_project.glsl"
void selectTop(bool fused,uint b,uint tile,uint first,vec4 values) {
    uint at=b*p[4]+tile;
    uint target=p[9]!=0 ? slot[p[14]+b] : NONE;
    float peak=NEG_INF;
    for(uint j=0;j<4;++j) {
        uint id=first+j*32;
        float score=values[j];
        if(owner && id<p[0]) {
            if(id==p[1]) raw[3*b]=floatBitsToUint(score);
            if(id==p[2]) raw[3*b+1]=floatBitsToUint(score);
            if(id==target) raw[3*b+2]=floatBitsToUint(score);
        }
        peak=max(peak,score);
    }
    // The three-way heap occasionally needs the original rounded scores.
    // Other beams and forced scoring keep just EOS, WAIT and the target.
    if(owner && fused && p[2]!=NONE && p[3]==3 && p[9]==0) {
        uint saved=9+at*64+2*lane;
        raw[saved]=packHalf(vec2(values[0],values[1]));
        raw[saved+1]=packHalf(vec2(values[2],values[3]));
    }
    peak=warp32_max(peak);
    float total=0.0;
    for(uint j=0;j<4;++j) {
        total+=exp(values[j]-peak); // suppressed IDs still contribute
        if(!lexical(first+32*j,b)) values[j]=NEG_INF;
    }
    total=warp32_sum(total);
    if(leader) { tiles[at].peak=peak; tiles[at].sum=total; }
    if(p[9]!=0 || tile*128>=p[1]) return;
    for(uint k=0;k<(p[3]==3 ? 4u : p[3]);++k) {
        float best=NEG_INF;
        uint ix=0;
        for(uint j=0;j<4;++j) if(values[j]>best) { best=values[j]; ix=j; }
        float winner=warp32_max(best);
        uint tok=warp32_min(best==winner && finiteValue(best) ? first+32*ix : NONE);
        if(leader) { tiles[at].scores[k]=winner; tiles[at].ids[k]=tok; }
        if(tok==first+32*ix) values[ix]=NEG_INF;
    }
}
void localTop(bool fused) {
    uint tile=p[12]/128+groupX,first=tile*128+lane;
    uint start=fused ? groupY*4 : groupY;
    uint count=fused ? min(4u,p[17]-start) : 1u;
    vec4 projected[4];
    for(uint j=0;j<4;++j) {
        uint id=first+j*32;
        projected[j]=vec4(NEG_INF);
        if(id<p[0]) {
            if(fused) projected[j]=projectTokens(id-p[12],p[10],p[13],(p[11]+start)*p[10],count);
            else projected[j].x=x[(p[11]+start)*p[0]+id];
        }
    }
    // Every invocation visits the same number of rows, including a ragged
    // final tile. No barrier is reached from a lane-dependent branch.
    for(uint r=0;r<count;++r)
        selectTop(fused,start+r,tile,first,vec4(projected[0][r],projected[1][r],projected[2][r],projected[3][r]));
}
float tiedScore(uint b,uint token) {
    if(p[10]==0) return x[(p[11]+b)*p[0]+token];
    uint at=b*p[4]+token/128;
    return halfAt(raw[9+at*64+2*(token&31)+((token>>6)&1)],token>>5);
}
void sift3(inout uvec3 ids,inout vec3 v) {
    uint child=v[1]>v[2]?2u:1u;
    if(v[child]<=v[0]) {
        uint tmp=ids[child]; ids[child]=ids[0]; ids[0]=tmp;
        float value=v[child]; v[child]=v[0]; v[0]=value;
    }
}
// Duplicate libc++ partial_sort's three-element heap for logit ties. Traverse
// the IDs left to right using virtual ballots, including across lanes 15/16.
void breakTie(uint b,inout uint ids[16],inout float values[16]) {
    uvec3 heap=uvec3(0,1,2);
    vec3 v;
    for(uint j=0;j<3;++j) v[j]=lexical(j,b) ? tiedScore(b,j) : NEG_INF;
    sift3(heap,v);
    for(uint tile=0;tile<(p[1]+127)/128;++tile) {
        if(tiles[b*p[4]+tile].scores[0]<=v[0]) continue;
        for(uint j=0;j<128;j+=32) {
            uint base=tile*128+j,tok=base+lane;
            float score=tok>=3 && lexical(tok,b) ? tiedScore(b,tok) : NEG_INF;
            uint start=0;
            for(;;) {
                uint k=warp32_ballot_first(lane>=start && score>v[0]);
                if(k==NONE) break;
                float next=warp32_broadcast(score,k);
                heap[0]=base+k; v[0]=next;
                sift3(heap,v);
                start=k+1;
            }
        }
    }
    uint first=v[1]>v[2] ? 1u : 2u;
    for(uint j=0;j<3;++j) {
        uint i=j==0 ? first : j==1 ? 3-first : 0;
        ids[j]=heap[i]; values[j]=v[i];
    }
}
void reduceTop() {
    uint b=groupX,base=b*p[4];
    float peak=NEG_INF,total=0.0;
    for(uint j=lane;j<p[4];j+=32) peak=max(peak,tiles[base+j].peak);
    peak=warp32_max(peak);
    for(uint j=lane;j<p[4];j+=32) total+=tiles[base+j].sum*exp(tiles[base+j].peak-peak);
    float lsum=log(warp32_sum(total));
    if(p[9]!=0) {
        if(leader) rows[p[14]+b].peak=(uintBitsToFloat(raw[3*b+2])-peak)-lsum;
        return;
    }
    uint ids[16]; float values[16];
    // Merge the sorted tile lists. Each lane owns disjoint 128-token
    // tiles, so only the winning lane advances its cursor at each step.
    uint lexicalTiles=(p[1]+127)/128;
    uint next[16];
    for(uint j=lane;j<min(512u,lexicalTiles);j+=32) next[j/32]=0;
    for(uint k=0;k<(p[3]==3 ? 4u : p[3]);++k) {
        float best=NEG_INF;
        uint id=NONE;
        for(uint j=lane;j<lexicalTiles;j+=32) {
            uint m=0;
            if(j<512) m=next[j/32];
            else for(uint i=0;i<k;++i) m+=uint(ids[i]/128==j);
            float score=tiles[base+j].scores[m];
            uint tok=tiles[base+j].ids[m];
            if(score>best || (score==best && tok<id)) { best=score; id=tok; }
        }
        values[k]=warp32_max(best);
        ids[k]=warp32_min(best==values[k] ? id : NONE);
        uint selected=ids[k]/128;
        if(selected<512 && (selected&31u)==lane) ++next[selected/32];
    }
    if(p[2]!=NONE && p[3]==3 && (values[0]==values[1] || values[1]==values[2] || values[2]==values[3]))
        breakTie(b,ids,values);
    if(leader) {
        uint stop=p[1];
        float stopScore=uintBitsToFloat(raw[3*b]);
        if(p[5]==0 && p[2]!=NONE && uintBitsToFloat(raw[3*b+1])>stopScore) {
            stop=p[2];
            stopScore=uintBitsToFloat(raw[3*b+1]);
        }
        bool permit=p[2]!=NONE || (flags[stop]&allowBit(b))!=0;
        rows[b].peak=permit ? (stopScore-peak)-lsum : NEG_INF;
        rows[b].sum=float(stop);
        for(uint j=0;j<p[3];++j) {
            rows[b].ids[j]=ids[j];
            rows[b].scores[j]=(values[j]-peak)-lsum;
        }
    }
}
void setPath(uint at,uint id,float lp) {
    raw[2*at]=id;
    raw[2*at+1]=floatBitsToUint(lp);
}
void copyPath(uint dst,uint src,uint count) {
    for(uint j=0;j<2*count;++j) raw[dst*2+j]=raw[src*2+j];
}
void finishPath(uint index,uint length) {
    control[3]=length;
    control[4]=index;
    haltSearch(1,p[16]);
}
// Never overlap the next-token IDs, including during an indirect slice.
// control[24] counts lengths and ranks stored before the live scores.
// Keep ties in step/parent order and copy the stop along with the tail.
void insertTerminal(uint source,uint step,float rank,uint stop,float lp) {
    uint count=control[24],stride=p[8],width=p[3],first=2*width;
    uint lengths=p[16]-32,ranks=lengths+8;
    for(uint i=0;i<width;++i) {
        if(i<count && rank<=uintBitsToFloat(control[ranks+i])) continue;
        for(uint j=min(count,width-1);j>i;--j) {
            control[ranks+j]=control[ranks+j-1];
            control[lengths+j]=control[lengths+j-1];
            copyPath((first+j)*stride,(first+j-1)*stride,control[lengths+j]+1);
        }
        control[ranks+i]=floatBitsToUint(rank);
        control[lengths+i]=step;
        copyPath((first+i)*stride,source*stride,step);
        setPath((first+i)*stride+step,stop,lp);
        control[24]=min(count+1,width);
        control[6]=control[ranks]; control[5]=control[lengths];
        break;
    }
}
void expandBeam(uint row) {
    uint step=control[2],width=p[3],cache=p[8],position=control[26]+step;
    uint from=(step&1u)*width,to=width-from,terminalSlot=2*width;
    bool capture=p[17]!=0 && width>1 && width<=8;
    float penalty=uintBitsToFloat(control[32+step]);
    float bound=uintBitsToFloat(control[32+p[7]-1]);
    uint ids[16],parents[16]; float scores[16],lp[16];
    for(uint j=0;j<width;++j) { ids[j]=0; parents[j]=0; scores[j]=NEG_INF; lp[j]=0; }
    control[2]=step+1;
    for(uint i=0;i<control[1];++i) {
        float prev=uintBitsToFloat(control[p[16]-16+i]),stop=rows[row+i].peak;
        if(!finiteValue(stop) && !(p[2]==NONE && stop==NEG_INF)) { haltSearch(2,p[16]); return; }
        float terminal=(prev+stop)/penalty;
        if(capture) insertTerminal(from+i,step,terminal,uint(rows[row+i].sum),stop);
        else if(width>1 && terminal>uintBitsToFloat(control[6])) {
            control[6]=floatBitsToUint(terminal); control[5]=step;
            copyPath(terminalSlot*cache,(from+i)*cache,step);
            setPath(terminalSlot*cache+step,uint(rows[row+i].sum),stop);
        }
        for(uint k=0;k<width;++k) {
            float edge=rows[row+i].scores[k],score=prev+edge;
            for(uint at=0;at<width;++at) if(score>scores[at]) {
                for(uint j=width-1;j>at;--j) {
                    scores[j]=scores[j-1]; ids[j]=ids[j-1]; parents[j]=parents[j-1]; lp[j]=lp[j-1];
                }
                scores[at]=score; ids[at]=rows[row+i].ids[k]; parents[at]=i; lp[at]=edge;
                break;
            }
        }
    }
    if(width==1 && rows[row].scores[0]<rows[row].peak) {
        setPath(from*cache+step,uint(rows[row].sum),rows[row].peak);
        finishPath(from,step);
        return;
    }
    // A capped live winner is distinct from the K stopped hypotheses.
    // At the budget the ordinary top-one bound still decides the result.
    if(capture && control[24]==width && scores[0]/bound<=uintBitsToFloat(control[p[16]-24+width-1])) {
        finishPath(terminalSlot,control[5]);
        return;
    }
    if(width>1 && (!capture || step+1==p[7] || scores[0]==NEG_INF) &&
       scores[0]/bound<=uintBitsToFloat(control[6])) {
        finishPath(terminalSlot,control[5]);
        return;
    }
    control[1]=0;
    for(uint b=0;b<width;++b) {
        if(finiteValue(scores[b])) control[1]++;
        uint src=from+parents[b],dst=to+b;
        control[p[16]-16+b]=floatBitsToUint(scores[b]); control[8+b]=ids[b];
        for(uint j=0;j<position;++j) slot[dst*cache+j]=slot[src*cache+j];
        slot[dst*cache+position]=b;
        copyPath(dst*cache,src*cache,step);
        setPath(dst*cache+step,ids[b],lp[b]);
    }
    if(control[1]==0) { haltSearch(2,p[16]); return; }
    if(step+1==p[7]) finishPath(to,p[7]);
}
void followGreedy() {
    // Prefill generated all verified rows in slot zero. Commit only the
    // matched prefix and its first new prediction, in the resulting bank.
    uint used=0;
    bool terminal=false;
    float score=0.0;
    for(uint j=0;j<p[15];++j) {
        float lp=rows[j].scores[0];
        if(!finiteValue(rows[j].peak) || (!finiteValue(lp) && lp!=NEG_INF)) {
            haltSearch(2,p[16]); return;
        }
        used=j+1;
        terminal=lp<rows[j].peak;
        if(terminal) break;
        score+=lp;
        if(used==p[15] || rows[j].ids[0]!=w[control[26]+j]) break;
    }
    uint bank=used&1u,length=terminal ? used-1 : used;
    for(uint i=0;i<length;++i) setPath(bank*p[8]+i,rows[i].ids[0],rows[i].scores[0]);
    control[7]=used-1; control[2]=used;
    control[p[16]-16]=floatBitsToUint(score);
    if(terminal) {
        setPath(bank*p[8]+length,uint(rows[length].sum),rows[length].peak);
        finishPath(bank,length);
    } else if(used==p[7]) finishPath(bank,length);
    else {
        control[8]=rows[length-1].ids[0];
        for(uint j=0;j<control[26]+used;++j) slot[bank*p[8]+j]=0;
    }
}
void main() {
    if(OP==0u || OP==1u) localTop(OP==0u);
    else if(OP==2u) reduceTop();
    else if(leader && control[0]==0u) {
        if(OP==3u) expandBeam(0);
        else followGreedy();
    }
}
