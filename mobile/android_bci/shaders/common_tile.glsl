// One 128-thread workgroup computes 64 output channels by 32 tokens.
// During cooperative loads, consecutive lanes read four adjacent K values.
// Transpose once into the tile. One extra float per K avoids power-of-two
// bank conflicts on the scatter. Each invocation then owns a 4x4 product.
// All Qwen projections share this K-major loop, including split-K planes.
#ifdef PORTABLE_SHARED
#define tileID gl_LocalInvocationIndex
#else
// Qwen LSE quartets must be physically contiguous for subgroupShuffleXor.
#define tileID (gl_SubgroupID*gl_SubgroupSize+gl_SubgroupInvocationID)
#endif
shared float tileW[32*65];
shared float tileX[32*33];
void tileProduct(uint rowBase, uint firstToken, uint rows, uint count, uint cols,
                 uint splits, out vec4 a, out vec4 b, out vec4 c, out vec4 d) {
    uint id=tileID;
    uint rw=(id&15u)*4u, tx=(id>>4u)*4u;
    uint col=(id&7u)*4u, slot=id>>3u;
    a=vec4(0); b=vec4(0); c=vec4(0); d=vec4(0);
    for(uint base=32u*groupZ;base<cols;base+=32u*splits) {
        uint k=base+col;
        for(uint j=slot;j<64u;j+=16u) {
            vec4 wt=vec4(0);
            if(rowBase+j<rows && k<cols)
                wt=tileWeight(rowBase+j,k);
            uint i=col*65u+j;
            tileW[i]=wt.x; tileW[i+65u]=wt.y;
            tileW[i+130u]=wt.z; tileW[i+195u]=wt.w;
        }
        for(uint j=slot;j<32u;j+=16u) {
            vec4 v=vec4(0);
            if(firstToken+j<count && k<cols)
                v=tileInput(firstToken+j,k);
            uint i=col*33u+j;
            tileX[i]=v.x; tileX[i+33u]=v.y;
            tileX[i+66u]=v.z; tileX[i+99u]=v.w;
        }
        barrier();
        for(uint j=0;j<32u;++j) {
            uint r=j*65u+rw, t=j*33u+tx;
            vec4 act=vec4(tileX[t],tileX[t+1],tileX[t+2],tileX[t+3]);
            a=fma(vec4(tileW[r]),act,a);
            b=fma(vec4(tileW[r+1]),act,b);
            c=fma(vec4(tileW[r+2]),act,c);
            d=fma(vec4(tileW[r+3]),act,d);
        }
        barrier();
    }
}
