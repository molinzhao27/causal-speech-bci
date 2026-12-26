// 16 queries by 16 keys, 64 features. Eight adjacent lanes own a query.
// No shuffle spans a 16-lane subgroup. The portable route uses shared
// memory, with both barriers outside all query-dependent control flow.
#ifdef PORTABLE_SHARED
#define flashID gl_LocalInvocationIndex
#else
#define flashID (gl_SubgroupID*gl_SubgroupSize+gl_SubgroupInvocationID)
#endif
shared vec4 Ks[256];
shared vec4 Vs[256];
shared vec4 flashPartial[128];
vec4 teamSum(vec4 v) {
    for(uint bit=1;bit<8;bit*=2) {
#ifndef PORTABLE_SHARED
        if(gl_SubgroupSize>=8) {
            v+=subgroupShuffleXor(v,bit);
            continue;
        }
#endif
        flashPartial[flashID]=v;
        barrier();
        v+=flashPartial[flashID^bit];
        barrier();
    }
    return v;
}
float maximum4(vec4 a) { return max(max(a.x,a.y),max(a.z,a.w)); }
float sum4(vec4 a) { return (a.x+a.y)+(a.z+a.w); }
vec4 scores4(uint k,vec4 q0,vec4 q1) {
    vec4 s;
    for(uint i=0;i<4;++i) {
        uint j=k+16*i;
        // Match the 32-lane sum's original pairing across the two halves.
        s[i]=sum4(q0*Ks[j]+q1*Ks[j+8]);
    }
    return teamSum(s);
}
void accumulate4(uint k,vec4 prob,inout vec4 low,inout vec4 high) {
    for(uint i=0;i<4;++i) {
        uint j=k+16*i;
        low=fma(vec4(prob[i]),Vs[j],low);
        high=fma(vec4(prob[i]),Vs[j+8],high);
    }
}
vec4 validScores(vec4 score,uint base,uint end) {
    return mix(vec4(NEG_INF),score,lessThan(base+uvec4(0,1,2,3),uvec4(end)));
}
// Source-specific callbacks load one key/value quartet (including unpack
// and ring translation for streaming), and never see a padded source row.
void flashTile(bool validRow,uint begin,uint end,uint visible,vec4 q0,vec4 q1,
               out vec4 low,out vec4 high,out float peak,out float total) {
    uint col=flashID&7u;
    low=vec4(0); high=vec4(0); peak=NEG_INF; total=0.0;
    for(uint base=begin;base<end;base+=16u) {
        for(uint j=flashID;j<256u;j+=128u) {
            uint at=base+(j>>4);
            vec4 k=vec4(0),v=vec4(0);
            if(at<end) flashLoad(at,(j&15u)*4,k,v);
            Ks[j]=k; Vs[j]=v;
        }
        barrier();
        // Only native, complete eight-lane teams may bypass arithmetic.
        // Portable and smaller subgroups still owe teamSum barriers.
#ifndef PORTABLE_SHARED
        if(validRow || gl_SubgroupSize<8u)
#endif
        {
            vec4 s0=validScores(scores4(col,q0,q1),base,visible);
            vec4 s1=validScores(scores4(col+64,q0,q1),base+4,visible);
            vec4 s2=validScores(scores4(col+128,q0,q1),base+8,visible);
            vec4 s3=validScores(scores4(col+192,q0,q1),base+12,visible);
            float mx=max(peak,maximum4(max(max(s0,s1),max(s2,s3))));
            // A causal query may see no keys in the final split. Its empty
            // partial must not evaluate exp(-inf - -inf) or pollute the merge.
            float shift=mx==NEG_INF ? 0.0 : mx;
            float scale=exp(peak-shift);
            vec4 p0=exp(s0-shift),p1=exp(s1-shift),p2=exp(s2-shift),p3=exp(s3-shift);
            total=total*scale+sum4((p0+p1)+(p2+p3));
            low*=scale; high*=scale;
            accumulate4(col,p0,low,high);
            accumulate4(col+64,p1,low,high);
            accumulate4(col+128,p2,low,high);
            accumulate4(col+192,p3,low,high);
            peak=mx;
        }
        barrier();
    }
}
