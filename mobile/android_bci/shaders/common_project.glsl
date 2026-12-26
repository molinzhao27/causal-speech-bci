// Live search, forced logits, TurnSearch and ILME use the same four-way
// FMA order per token. Decode each weight once for up to four beam rows.
vec4 activation4(uint i) {
    return vec4(activation(i),activation(i+1),activation(i+2),activation(i+3));
}
float reduceDot(vec4 v) { return (v.x+v.y)+(v.z+v.w); }
vec4 projectTokens(uint tok,uint cols,uint count,uint base,uint rows) {
    vec4 a=vec4(0),b=vec4(0),c=vec4(0),d=vec4(0);
    uint i=0;
    for(;i+4<=cols;i+=4) {
        vec4 wt=weight4Full(tok,i,cols,count,false);
        uint j=base+i;
        a=fma(wt,activation4(j),a);
        if(rows>1) b=fma(wt,activation4(j+cols),b);
        if(rows>2) c=fma(wt,activation4(j+2*cols),c);
        if(rows>3) d=fma(wt,activation4(j+3*cols),d);
    }
    vec4 z=vec4(reduceDot(a),reduceDot(b),reduceDot(c),reduceDot(d));
    for(;i<cols;++i) {
        float wt=unpackWeight(tok,i,cols,count,false);
        for(uint r=0;r<rows;++r) z[r]=fma(wt,activation(base+r*cols+i),z[r]);
    }
    z+=weightBias(tok,cols,count);
    return FUSION==3u ? fp16(z) : z;
}
