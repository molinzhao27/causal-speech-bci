// Metal 3.0. All strides are in elements. Linear weights are read in situ
// from the page-aligned pack. Matrix dimensions need not be tile multiples.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant ushort bits [[function_constant(0)]];
constant ushort batch [[function_constant(1)]];

// Abramowitz & Stegun 7.1.26, applied to the exact Whisper GELU definition.
inline float gelu(float x) {
    float a = abs(x) * 0.7071067811865475f;
    float t = 1.f / (1.f + 0.3275911f*a);
    float poly = ((((1.061405429f*t - 1.453152027f)*t + 1.421413741f)*t
                   - 0.284496736f)*t + 0.254829592f)*t;
    float e = poly * fast::exp(-a*a);
    return x * (x < 0 ? 0.5f*e : 1.f - 0.5f*e);
}

struct Linear {
    uint cols, rows, stride, group, count, fusion, start;
};

inline device const half2 *params(device const uchar *w, constant Linear &a) {
    return (device const half2 *)(w + a.rows * a.stride / 8 * bits);
}

inline float4 unpack4(device const uchar *w, constant Linear &a, uint row, uint col) {
    uint idx = row * a.stride + col;
    if (bits == 16) return float4(*(device const half4 *)(w + idx*2));
    half2 p = params(w, a)[idx/a.group];
    if (bits == 8) {
        return float4(half4(*(device const char4 *)(w + idx)) * p.x);
    }
    uint4 q;
    if (bits == 4) {
        uint v = *(device const ushort *)(w + idx/2);
        q = (uint4(v) >> uint4(0,4,8,12)) & 15u;
    } else {
        uint j = idx/4 * 3;
        uint v = uint(w[j]) | (uint(w[j+1]) << 8) | (uint(w[j+2]) << 16);
        q = (uint4(v) >> uint4(0,6,12,18)) & 63u;
    }
    return float4(half4(fma(float4(q), float4(p.x), float4(p.y))));
}

inline float readBias(device const uchar *w, constant Linear &a, uint row) {
    uint groups = bits == 16 ? 0 : (bits == 8 ? a.rows : a.rows * (a.stride / 32));
    return float(((device const half *)(params(w,a) + groups))[row]);
}

inline void finish(device float *y, float sum, uint i, uint fusion) {
    if (fusion == 1) sum += y[i];
    if (fusion == 2) sum = gelu(sum);
    if (fusion == 3) sum = float(half(sum)); // Core ML logits ABI
    y[i] = sum;
}

// Each SIMD group streams one output row. One weight read serves all beams.
kernel void gemv(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                 device float *y [[buffer(2)]], constant Linear &a [[buffer(3)]],
                 device const uint *control [[buffer(7)]],
                 uint lane [[thread_index_in_simdgroup]], uint tid [[thread_position_in_grid]]) {
    uint row = tid >> 5;
    if (row >= a.rows || control[0]) return;
    float sums[8] = {};
    for (uint k = lane * 4; k < a.cols; k += 128) {
        float4 v = unpack4(w, a, row, k);
        for (ushort b=0; b<batch; ++b) {
            device const float *src = x + (b + a.start)*a.cols + k;
            if (!(a.cols & 3)) sums[b] += dot(v, *(device const float4 *)src);
            else for (uint j=0; j<4 && k+j<a.cols; ++j) sums[b] += src[j]*v[j];
        }
    }
    for (ushort b=0; b<batch; ++b) {
        float s = simd_sum(sums[b]);
        if (!lane) finish(y, s + readBias(w, a, row), b*a.rows + row, a.fusion);
    }
}

// One SIMD group computes 16x16, with FP32 accumulators. Use the public
// matrix load/store ABI rather than assuming an undocumented lane layout.
kernel void gemm(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                 device float *y [[buffer(2)]], constant Linear &a [[buffer(3)]],
                 device const uint *control [[buffer(7)]],
                 uint lane [[thread_index_in_simdgroup]], uint2 gid [[threadgroup_position_in_grid]]) {
    if (control[0]) return;
    uint row = gid.x*16, b = gid.y*16;
    threadgroup float wt[128], tile[256];
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float,8,8>(0);
    simdgroup_float8x8 c01=c00, c10=c00, c11=c00;
    for (uint k=0; k<a.cols; k+=8) {
        uint i = lane/2, j = (lane&1)*4;
        float4 v = row+i < a.rows ? unpack4(w, a, row+i, k+j) : float4(0);
        *(threadgroup float4 *)(wt + lane*4) = v;
        simdgroup_float8x8 x0,x1,w0,w1;
        if (b+16 <= a.count && !(a.cols&7)) {
            simdgroup_load(x0, x+(b+a.start)*a.cols+k, a.cols);
            simdgroup_load(x1, x+(b+a.start+8)*a.cols+k, a.cols);
        } else {
            for (uint h=0; h<4; ++h)
                tile[lane*4+h] = (b+i<a.count && k+j+h<a.cols) ?
                    x[(b+a.start+i)*a.cols+k+j+h] : 0.f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_load(x0,tile,8);
            simdgroup_load(x1,tile+64,8);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(w0,wt,8,ulong2(0),true);
        simdgroup_load(w1,wt+64,8,ulong2(0),true);
        simdgroup_multiply_accumulate(c00,x0,w0,c00);
        simdgroup_multiply_accumulate(c01,x0,w1,c01);
        simdgroup_multiply_accumulate(c10,x1,w0,c10);
        simdgroup_multiply_accumulate(c11,x1,w1,c11);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c00,tile,16);
    simdgroup_store(c01,tile+8,16);
    simdgroup_store(c10,tile+128,16);
    simdgroup_store(c11,tile+136,16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint col = row + (lane & 15);
    if (col < a.rows) {
        float add = readBias(w,a,col);
        for (uint i=lane/16; i<16 && b+i<a.count; i+=2)
            finish(y,tile[i*16+(lane&15)]+add,(b+i)*a.rows+col,a.fusion);
    }
}

// Common Whisper widths are multiples of 32. Work on aligned row pointers
// so that no inner-loop quotient or tail branch is needed. The W8 scale is
// invariant over the entire row. The 4/6-bit scale is local to each block.
inline half4 unpackAligned(device const uchar *row, uint k, half2 p) {
    if (bits==16) return *(device const half4 *)(row+k*2);
    if (bits==8) return half4(*(device const char4 *)(row+k))*p.x;
    uint4 q;
    if (bits==4) {
        uint v=*(device const ushort *)(row+k/2);
        q=(uint4(v)>>uint4(0,4,8,12))&15u;
    } else {
        uint j=k/4*3;
        uint v=uint(row[j])|(uint(row[j+1])<<8)|(uint(row[j+2])<<16);
        q=(uint4(v)>>uint4(0,6,12,18))&63u;
    }
    return fma(half4(q),half4(p.x),half4(p.y));
}

// Eight contiguous values in each work item, aligned to a quantization
// group. Use public SIMD-group matrix load/store operations.
inline void unpackPair(device const uchar *row, uint k, half2 p, thread half4 &first, thread half4 &second) {
    if (bits>=8) {
        first=unpackAligned(row,k,p);
        second=unpackAligned(row,k+4,p);
    } else {
        uint lo,hi;
        if (bits==4) {
            uint value=*(device const uint *)(row+k/2);
            lo=value&65535; hi=value>>16;
        } else {
            device const ushort *v=(device const ushort *)(row+k/8*6);
            lo=uint(v[0])|((uint(v[1])&255)<<16);
            hi=(uint(v[1])>>8)|(uint(v[2])<<8);
        }
        uint4 shift=uint4(0,1,2,3)*uint(bits);
        uint mask=(1u<<bits)-1;
        first=fma(half4((uint4(lo)>>shift)&mask),half4(p.x),half4(p.y));
        second=fma(half4((uint4(hi)>>shift)&mask),half4(p.x),half4(p.y));
    }
}

inline void unpack8(device const uchar *row, uint k, half2 p, threadgroup half *dest) {
    half4 first,second;
    unpackPair(row,k,p,first,second);
    *(threadgroup half4 *)dest=first;
    *(threadgroup half4 *)(dest+4)=second;
}

// Four SIMD groups each compute 16 of the 64 arrived frames.
// The 32x32 dequantized weight panel is shared by all four groups.
// Each group loads its own activations directly. The live and revision
// scratch allocations round up to 16 rows. Padded rows never reach y.
kernel void gemmLong(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                     device float *y [[buffer(2)]], constant Linear &a [[buffer(3)]],
                     device const uint *control [[buffer(7)]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint2 g [[threadgroup_position_in_grid]]) {
    if (control[0]) return;
    uint b=g.y*64, base=g.x*32, r=base+tid/4;
    threadgroup half weight[32*32];
    threadgroup float output[64*32];
    uint row=b+sg*16;
    simdgroup_float8x8 c[8];
    for (ushort i=0;i<8;++i) c[i]=make_filled_simdgroup_matrix<float,8,8>(0);
    device const half2 *scales=params(w,a);
    half2 p=bits==8 ? scales[r] : half2(0);
    device const uchar *codes=w+r*(a.cols/8*bits);
    for (uint k=0;k<a.cols;k+=32) {
        if (bits<8) p=scales[(r*a.cols+k)/32];
        unpack8(codes,k+tid%4*8,p,weight+tid*8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (row<a.count) {
            #pragma clang loop unroll(full)
            for (ushort j=0;j<32;j+=8) {
                simdgroup_float8x8 x0,x1;
                simdgroup_load(x0,x+(row+a.start)*a.cols+k+j,a.cols);
                simdgroup_load(x1,x+(row+8+a.start)*a.cols+k+j,a.cols);
                for (ushort i=0;i<4;++i) {
                    simdgroup_half8x8 v;
                    simdgroup_load(v,weight+i*256+j,32,ulong2(0),true);
                    simdgroup_multiply_accumulate(c[i],x0,v,c[i]);
                    simdgroup_multiply_accumulate(c[4+i],x1,v,c[4+i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (ushort i=0;i<8;++i)
        simdgroup_store(c[i],output+sg*512+(i/4)*256+(i%4)*8,32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint col=base+tid%32;
    float bias=readBias(w,a,col);
    for (uint i=tid/32; i<64 && i+b<a.count;i+=4)
        finish(y,output[i*32+tid%32]+bias,(b+i)*a.rows+col,a.fusion);
}

// The two output rows use the same activation load. Keep the reduction
// order of the scalar-row kernel for every beam, including exact ties.
inline void pairDots(device const uchar *w, device const float *x, constant Linear &a,
                     uint row, uint other, uint lane, thread float2 *sums, ushort count) {
    uint pitch=a.cols/8*bits;
    device const uchar *first=w+row*pitch, *second=w+other*pitch;
    device const half2 *scales=params(w,a);
    half2 p=bits==8 ? scales[row] : half2(0), t=bits==8 ? scales[other] : half2(0);
    // A 4-byte W4 or 6-byte W6 load supplies two four-way dots.
    // The two rows share the same activation vectors across all beams.
    if (bits<8) {
        for (uint k=lane*8;k<a.cols;k+=256) {
            half4 a0,a1,b0,b1;
            unpackPair(first,k,scales[(row*a.cols+k)/32],a0,a1);
            unpackPair(second,k,scales[(other*a.cols+k)/32],b0,b1);
            for (ushort b=0;b<count;++b) {
                device const float4 *v=(device const float4 *)(x+(b+a.start)*a.cols+k);
                sums[b]+=float2(dot(float4(a0),v[0]),dot(float4(b0),v[0]));
                sums[b]+=float2(dot(float4(a1),v[1]),dot(float4(b1),v[1]));
            }
        }
        return;
    }
    for (uint k=lane*4;k<a.cols;k+=128) {
        if (bits<8) {
            p=scales[(row*a.cols+k)/32];
            t=scales[(other*a.cols+k)/32];
        }
        float4 lo=float4(unpackAligned(first,k,p));
        float4 hi=float4(unpackAligned(second,k,t));
        for (ushort b=0;b<count;++b) {
            float4 v=*(device const float4 *)(x+(b+a.start)*a.cols+k);
            sums[b]+=float2(dot(lo,v),dot(hi,v));
        }
    }
}

kernel void gemvAligned(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant Linear &a [[buffer(3)]],
                        device const uint *control [[buffer(7)]],
                        uint lane [[thread_index_in_simdgroup]], uint tid [[thread_position_in_grid]]) {
    uint row=(tid>>5)*2;
    if (row>=a.rows || control[0]) return;
    float2 sums[16]={};
    pairDots(w,x,a,row,min(row+1,a.rows-1),lane,sums,batch);
    for (ushort b=0;b<batch;++b) {
        float2 v=simd_sum(sums[b]);
        if (!lane) {
            finish(y,v.x+readBias(w,a,row),b*a.rows+row,a.fusion);
            if (row+1<a.rows) finish(y,v.y+readBias(w,a,row+1),b*a.rows+row+1,a.fusion);
        }
    }
}

// The 16-frame path fetches the full 32-code quantization group at once.
// Four matrix products share one dequantization tile and two barriers.
constant bool beamDraft [[function_constant(8)]];
constant bool narrow [[function_constant(3)]];
constant bool shortBatch [[function_constant(4)]];
kernel void gemmAligned(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant Linear &a [[buffer(3)]],
                        device const uint *control [[buffer(7)]], device const half *pos [[buffer(8)]],
                        uint lane [[thread_index_in_simdgroup]], uint3 gid [[threadgroup_position_in_grid]],
                        uint3 grid [[threadgroups_per_grid]]) {
    if (control[0]) return;
    uint width=narrow ? 8 : 16;
    uint groups=(a.rows+width-1)/width;
    // Keep the prompt's matrix products and the candidates' vector dot
    // order within one dispatch. Each extra SIMD group serves all siblings.
    // The offer in control[7] stays constant until the first beam selection.
    uint extra=beamDraft && grid.x>groups ? control[7] : 0;
    uint count=a.count-extra;
    if (beamDraft && gid.x>=groups) {
        uint row=((gid.x-groups)*grid.z+gid.z)*2;
        float2 sums[6]={};
        if (extra==6) pairDots(w,x+count*a.cols,a,row,row+1,lane,sums,6);
        else pairDots(w,x+count*a.cols,a,row,row+1,lane,sums,3);
        for (uint t=0;t<extra;t++) {
            float2 v=simd_sum(sums[t]);
            if (!lane) {
                uint at=(count+t)*a.rows+row;
                finish(y,v.x+readBias(w,a,row),at,grid.z==1 ? a.fusion : 0);
                finish(y,v.y+readBias(w,a,row+1),at+1,grid.z==1 ? a.fusion : 0);
                for (uint i=1;i<grid.z;i++) *(device float2 *)(y+at+a.count*a.rows*i)=float2(0);
            }
        }
        return;
    }
    uint base=gid.x*width, b=gid.y*16, r=base+lane/4, j=(lane%4)*8;
    // The final K barrier separates the weight and epilogue tiles.
    threadgroup float tile[256];
    threadgroup half *wt=(threadgroup half *)tile;
    simdgroup_float8x8 c00=make_filled_simdgroup_matrix<float,8,8>(0);
    simdgroup_float8x8 c01=c00,c10=c00,c11=c00;
    device const half2 *scales=params(w,a);
    half2 p[4];
    for (ushort i=0;i<width/8;++i) p[i]=bits==8 ? scales[r+i*8] : half2(0);
    for (uint k=gid.z*32;k<a.cols;k+=grid.z*32) {
        for (ushort i=0;i<width/8;++i) {
            uint row=r+i*8;
            if (bits<8) p[i]=scales[(row*a.cols+k)/32];
            device const uchar *codes=w+row*(a.cols/8*bits);
            unpack8(codes,k+j,p[i],wt+(row-base)*32+j);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort k0=0;k0<32;k0+=8) {
            simdgroup_float8x8 x0,x1;
            simdgroup_half8x8 w0,w1;
            simdgroup_load(x0,x+(b+a.start)*a.cols+k+k0,a.cols);
            if (!shortBatch) simdgroup_load(x1,x+(b+a.start+8)*a.cols+k+k0,a.cols);
            simdgroup_load(w0,wt+k0,32,ulong2(0),true);
            simdgroup_multiply_accumulate(c00,x0,w0,c00);
            if (!shortBatch) simdgroup_multiply_accumulate(c10,x1,w0,c10);
            if (!narrow) {
                simdgroup_load(w1,wt+8*32+k0,32,ulong2(0),true);
                simdgroup_multiply_accumulate(c01,x0,w1,c01);
                if (!shortBatch) simdgroup_multiply_accumulate(c11,x1,w1,c11);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(c00,tile,16);
    if (!shortBatch) simdgroup_store(c10,tile+128,16);
    if (!narrow) {
        simdgroup_store(c01,tile+8,16);
        if (!shortBatch) simdgroup_store(c11,tile+136,16);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint col=base+lane%width;
    float add=gid.z==0 ? readBias(w,a,col) : 0.f;
    for (uint i=lane/width;i<16 && b+i<count;i+=32/width) {
        uint idx=((gid.z*a.count+b)+i)*a.rows+col;
        float value=tile[i*16+lane%width]+add;
        if (grid.z==1 && a.fusion>=4) {
            float g=gelu(value);
            y[idx]=(a.fusion==4 ? g : gelu(g))+float(pos[idx]);
        } else finish(y,value,idx,grid.z==1 ? a.fusion : 0);
    }
}

// The last reduction stripe is also the residual update and the next
// pre-norm. One SIMD group handles a frame, using the same summation order
// as the standalone LayerNorm. No moments are shared between frames.
kernel void residualNorm(device const float4 *partial [[buffer(0)]],
                         device float4 *residual [[buffer(1)]], device const half4 *ab [[buffer(2)]],
                         device float4 *dst [[buffer(3)]], constant uint4 &a [[buffer(4)]],
                         device const uint *control [[buffer(7)]], uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    if (control[0]) return;
    uint width=a.x/4, stride=width*a.y;
    uint off=row*width;
    float4 value[8], total=0.f;
    for (uint i=lane;i<width;i+=32) {
        float4 v=partial[off+i];
        for (ushort j=1;j<a.z;++j) v+=partial[off+i+j*stride];
        if (!a.w) {
            v+=residual[off+i];
            residual[off+i]=v;
        }
        value[i/32]=v;
        total+=v;
    }
    float mean=simd_sum(dot(total,float4(1.f)))/float(a.x);
    float sq=0.f;
    for (uint i=lane;i<width;i+=32) {
        float4 z=value[i/32]-mean;
        value[i/32]=z;
        sq+=dot(z,z);
    }
    float inv=rsqrt(simd_sum(sq)/float(a.x)+1.e-5f);
    for (uint i=lane;i<width;i+=32) {
        float4 z=value[i/32]*inv*float4(ab[i])+float4(ab[i+width]);
        dst[off+i]=a.w ? float4(gelu(z.x),gelu(z.y),gelu(z.z),gelu(z.w)) : z;
    }
}

// Fold the normalized activation straight into the next stationary
// convolution's three-tap matrix. The SIMD group replacing a halo row
// scatters all its old uses before writing it. No other group accesses
// that history location, even at dilation 16 (two whole chunks).
kernel void normWindows(device const float4 *input [[buffer(0)]], device float4 *halo [[buffer(1)]],
                        device const half4 *ab [[buffer(2)]], device float4 *skip [[buffer(3)]],
                        constant uint4 &a [[buffer(4)]], device float4 *columns [[buffer(5)]],
                        uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint width=a.x/4, stride=width*16;
    float4 value[8], total=0.f;
    for (uint i=lane;i<width;i+=32) {
        float4 v=input[row*width+i];
        for (ushort j=1;j<a.z;++j) v+=input[row*width+i+j*stride];
        value[i/32]=v;
        total+=v;
    }
    float mean=simd_sum(dot(total,float4(1.f)))/float(a.x);
    float sq=0.f;
    for (uint i=lane;i<width;i+=32) {
        float4 z=value[i/32]-mean;
        value[i/32]=z;
        sq+=dot(z,z);
    }
    float inv=rsqrt(simd_sum(sq)/float(a.x)+1.e-5f);
    uint d=a.y;
    for (uint i=lane;i<width;i+=32) {
        float4 z=value[i/32]*inv*float4(ab[i])+float4(ab[i+width]);
        float4 g=float4(gelu(z.x),gelu(z.y),gelu(z.z),gelu(z.w));
        if (a.w) skip[row*width+i]=g;
        columns[(3*row+2)*width+i]=g;
        if (d==16) {
            uint t=row*width+i;
            float4 mid=halo[stride+t];
            columns[3*row*width+i]=halo[t];
            columns[(3*row+1)*width+i]=mid;
            halo[t]=mid;
            halo[stride+t]=g;
            continue;
        }
        if (row+d<16) columns[(3*(row+d)+1)*width+i]=g;
        if (row+2*d<16) columns[3*(row+2*d)*width+i]=g;
        else {
            uint old=row+2*d-16;
            float4 past=halo[old*width+i];
            columns[3*old*width+i]=past;
            if (old>=d) columns[(3*(old-d)+1)*width+i]=past;
            halo[old*width+i]=g;
        }
    }
}

// For the striped stationary frontend, consume the partial projection
// directly. Adapter-tapped CTC keeps its separate pre-GELU tensor.
kernel void reduceEntry(device const float *partials [[buffer(0)]], device float *y [[buffer(1)]],
                        constant uint4 &a [[buffer(2)]], device const half *pos [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i>=a.x) return;
    float v=partials[i];
    for (uint j=1;j<a.y;++j) v+=partials[j*a.x+i];
    float g=gelu(v);
    y[i]=(a.z==4 ? g : gelu(g))+float(pos[i]);
}

// A narrow model can keep an entire GELU layer in one threadgroup per
// token. Larger FFNs use matrix tiles and a fused residual reduction.
inline float rowDot(device const uchar *w, constant Linear &a, uint row, uint lane,
                    device const float4 *x, threadgroup const float4 *temp, bool shared) {
    device const uchar *codes=w+row*(a.cols/8*bits);
    device const half2 *scales=params(w,a);
    half2 p=bits==8 ? scales[row] : half2(0);
    float sum=0;
    for (uint k=lane*4;k<a.cols;k+=128) {
        if (bits<8) p=scales[(row*a.cols+k)/32];
        float4 input=shared ? temp[k/4] : x[k/4];
        sum+=dot(float4(unpackAligned(codes,k,p)),input);
    }
    return simd_sum(sum)+readBias(w,a,row);
}

kernel void compactFFN(device const uchar *w1 [[buffer(0)]], device const uchar *w2 [[buffer(1)]],
                       device const float4 *x [[buffer(2)]], device float *residual [[buffer(3)]],
                       constant Linear &a [[buffer(4)]], constant Linear &b [[buffer(5)]],
                       device const uint *control [[buffer(7)]], uint r [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    if (control[0]) return;
    threadgroup float intermediate[512];
    x+=r*(a.cols/4);
    for (uint i=sg;i<a.rows;i+=4) {
        float val=rowDot(w1,a,i,lane,x,(threadgroup float4 *)intermediate,false);
        if (!lane) intermediate[i]=gelu(val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=sg;i<b.rows;i+=4) {
        float val=rowDot(w2,b,i,lane,x,(threadgroup float4 *)intermediate,true);
        if (!lane) residual[r*b.rows+i]+=val;
    }
}

// A single group can normalize one row once and feed all three projections
// for a compact head. Every row dot uses the same FP32 reduction as GEMV.
kernel void compactQKV(device const uchar *w [[buffer(0)]], device const half4 *ab [[buffer(1)]],
                       device const float4 *src [[buffer(2)]], device float *out [[buffer(3)]],
                       constant Linear &a [[buffer(4)]], device const uint *control [[buffer(7)]],
                       uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    if (control[0]) return;
    threadgroup float4 z[64];
    uint width=a.cols/4;
    src+=row*width;
    if (sg==0) {
        float4 total=0;
        for (uint i=lane;i<width;i+=32) total+=src[i];
        float mean=simd_sum(dot(total,float4(1.f)))/float(a.cols);
        float sq=0.f;
        for (uint i=lane;i<width;i+=32) {
            float4 delta=src[i]-mean;
            sq+=dot(delta,delta);
        }
        float inv=rsqrt(simd_sum(sq)/float(a.cols)+1.e-5f);
        for (uint i=lane;i<width;i+=32) z[i]=((src[i]-mean)*inv)*float4(ab[i])+float4(ab[i+width]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=sg;i<a.rows;i+=4) {
        float val=rowDot(w,a,i,lane,src,z,true);
        if (!lane) out[row*a.rows+i]=val;
    }
}

// A narrow, long-K down-projection has too few output tiles to fill the GPU.
// Reduce its interleaved 32-column stripes, then fuse the residual or GELU.
kernel void reduceLinear(device const float *partials [[buffer(0)]], device float *y [[buffer(1)]],
                         constant uint3 &a [[buffer(2)]], device const uint *control [[buffer(7)]],
                         uint tid [[thread_position_in_grid]]) {
    if (tid>=a.x || control[0]) return;
    float v=partials[tid];
    for (uint i=1;i<a.y;++i) v+=partials[i*a.x+tid];
    finish(y,v,tid,a.z);
}

// The final three draft inputs share a token position but occupy different
// physical beam slots. No branch can attend to a sibling.
kernel void embed(device const uchar *w [[buffer(0)]], device const uint *ids [[buffer(1)]],
                  device const half *pos [[buffer(2)]], device float *out [[buffer(3)]],
                  constant Linear &a [[buffer(4)]], device const uint *control [[buffer(7)]],
                  uint2 tid [[thread_position_in_grid]]) {
    uint j = tid.x*4, b = tid.y;
    if (j >= a.cols || control[0]) return;
    uint id = a.fusion==1 ? control[8+b] : ids[b];
    float4 v = unpack4(w,a,id,j);
    uint shift=a.fusion ? 0 : b;
    // Live proposals use absolute token positions, one per tree level.
    if (beamDraft && a.fusion>=2) {
        uint prefix=a.count-3*(a.fusion-1);
        shift=b<prefix ? b : prefix+(b-prefix)/3;
    }
    uint p=a.start==UINT_MAX ? control[26]+control[2]-1 : a.start+shift;
    for (uint k=0; k<4 && j+k<a.cols; ++k)
        out[b*a.cols+j+k] = v[k] + float(pos[p*a.cols+j+k]);
}

// Per-frame normalization (two-pass FP32 centering, no moments across time).
kernel void norm(device const half *ab [[buffer(0)]], device const float *src [[buffer(1)]],
                 device float *dst [[buffer(2)]], constant uint3 &a [[buffer(3)]],
                 device const uint *control [[buffer(7)]],
                 uint gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (control[0]) return;
    uint d=a.x;
    src += (gid+a.z)*d;
    dst += gid*d;
    if (!(d&3)) {
        float4 total=0;
        for (uint i=lane*4;i<d;i+=128) total+=*(device const float4 *)(src+i);
        float mean=simd_sum(dot(total,float4(1.f)))/float(d);
        float sq=0.f;
        for (uint i=lane*4;i<d;i+=128) {
            float4 z=*(device const float4 *)(src+i)-mean;
            sq+=dot(z,z);
        }
        float inv=rsqrt(simd_sum(sq)/float(d)+1.e-5f);
        for (uint i=lane*4;i<d;i+=128) {
            float4 z=(*(device const float4 *)(src+i)-mean)*inv;
            z=z*float4(*(device const half4 *)(ab+i))+float4(*(device const half4 *)(ab+d+i));
            if (a.y) z=float4(gelu(z.x),gelu(z.y),gelu(z.z),gelu(z.w));
            *(device float4 *)(dst+i)=z;
        }
        return;
    }
    float mean=0, sq=0;
    for (uint i=lane; i<d; i+=32) mean += src[i];
    mean = simd_sum(mean)/float(d);
    for (uint i=lane; i<d; i+=32) { float z=src[i]-mean; sq += z*z; }
    float inv = rsqrt(simd_sum(sq)/float(d)+1.e-5f);
    for (uint i=lane; i<d; i+=32) {
        float z = ((src[i]-mean)*inv)*float(ab[i])+float(ab[i+d]);
        dst[i] = a.y ? gelu(z) : z;
    }
}

// KV is [layer, time, physical slot, {key,value}, d_model]. A beam stores
// only the slot at each position. Duplicating a parent never moves KV.
struct KV {
    uint d, heads, layer, capacity, slots, start, count, sink, len, kind, pitch, cache, page;
};
inline uint ring(uint t, constant KV &a) {
    return t < a.capacity ? t : a.sink + (t - a.sink) % (a.capacity - a.sink);
}
// kind: 0 prefill, 1 beam step, 2 encoder, 3 cross, 4 bidirectional,
// 5...8 draft, with three slots at each of (kind-4) depths.
// Q8_0 stores adjacent signed K/V codes and one half scale for each
// (time, physical slot, K/V, head). Fit the rounded scale before rounding codes.
constant bool packedKV [[function_constant(5)]];
constant bool kv11 [[function_constant(7)]];
constant bool splitScale [[function_constant(9)]];
inline uint scaleBytes() { return splitScale ? 4u : 2u; }
inline uint rowBytes(constant KV &a) {
    if (!packedKV) return 4*a.d;
    return kv11 ? 2*90*a.heads : 2*a.d+2*scaleBytes()*a.heads;
}

struct Page { device uchar *bytes; };

// In a 64-wide source cache, each Flash tile has 32 contiguous heads
// followed by their scales. Readers for adjacent frames can coalesce.
// The paged and row layouts have identical storage requirements.
inline bool headTiles(constant KV &a) { return packedKV && a.page && a.d==64*a.heads; }
inline uint codeOffset(constant KV &a, uint head, uint t) {
    uint payload=kv11 ? 88 : a.d/a.heads;
    return headTiles(a) ? head*(32*(payload+scaleBytes()))+(t&31)*payload : head*payload;
}
inline uint scaleOffset(constant KV &a, uint head, uint t) {
    uint payload=kv11 ? 88 : 64;
    return headTiles(a) ? head*(32*(payload+scaleBytes()))+32*payload+(t&31)*scaleBytes()
                        : 2*(kv11 ? 88*a.heads : a.d)+head*scaleBytes();
}

// Each Flash tile is wholly inside one page. Only the generic FIFO path has
// to resolve an address per key. The decoder tree always has direct storage.
inline device uchar *cacheRow(device uchar *base, constant KV &a, uint layer, uint t, uint slot=0) {
    if (a.page) {
        base=((device const Page *)base)[t>>7].bytes;
        return base+(layer*128+(t&(headTiles(a) ? 96u : 127u)))*rowBytes(a);
    }
    return base+((layer*a.capacity+t)*a.slots+slot)*rowBytes(a);
}

// In Q11, each group of four lanes writes eight low bytes plus one
// triplet of high bytes. The high plane is adjacent to the 64 low bytes.
// Values are stored in offset binary. No atomic or unused padding bits.
inline void write11(float2 value, device uchar *dst, constant KV &a,
                    uint h, uint lane, uint t) {
    half scale=half(simd_max(max(abs(value.x),abs(value.y)))/1023.f);
    if (!lane) *(device half *)(dst+scaleOffset(a,h,t))=scale;
    float2 z=scale>0 ? value/float(scale) : float2(0);
    uint2 code=uint2(clamp(rint(z),-1023.f,1023.f)+1024.f);
    device uchar *p=dst+codeOffset(a,h,t);
    *(device uchar2 *)(p+lane*2)=uchar2(code&255);
    uint high=((code.x>>8)|((code.y>>8)<<3))<<((lane&3)*6);
    high|=simd_shuffle_xor(high,1);
    high|=simd_shuffle_xor(high,2);
    if (!(lane&3)) {
        device uchar *q=p+64+(lane/4)*3;
        q[0]=uchar(high&255); q[1]=uchar((high>>8)&255); q[2]=uchar(high>>16);
    }
}
inline uint upper11(device const uchar *p, uint group) {
    device const uchar *q=p+64+group*3;
    return uint(q[0])|(uint(q[1])<<8)|(uint(q[2])<<16);
}
inline half4 unpack11(uchar4 low, uint high) {
    ushort4 upper=(ushort4(high&4095)>>ushort4(0,3,6,9))&7;
    return half4(short4(ushort4(low)|(upper<<8))-short4(1024));
}

template <typename T>
inline void writePackedKV(device const T *src, device uchar *dst, constant KV &a,
                    uint h, uint lane, uint t=0) {
    if (kv11) {
        write11(float2(src[lane*2],src[lane*2+1]),dst,a,h,lane,t);
        return;
    }
    // Cost two more bytes per 64-element vector. A SIMD group
    // reduces each 32-element half independently.
    if (splitScale) {
        for (uint i=0;i<64;i+=32) {
            float v=float(src[i+lane]);
            half scale=half(simd_max(abs(v))/127.f);
            if (!lane) *(device half *)(dst+scaleOffset(a,h,t)+i/16)=scale;
            float z=scale>0 ? v/float(scale) : 0.f;
            *(device char *)(dst+codeOffset(a,h,t)+i+lane)=char(clamp(rint(z),-127.f,127.f));
        }
        return;
    }
    uint hd=a.d/a.heads;
    float peak=0.f;
    for (uint i=lane;i<hd;i+=32) peak=max(peak,abs(float(src[i])));
    half scale=half(simd_max(peak)/127.f);
    if (!lane) *(device half *)(dst+scaleOffset(a,h,t))=scale;
    device char *codes=(device char *)dst+codeOffset(a,h,t);
    for (uint i=lane;i<hd;i+=32) {
        float value=scale>0 ? float(src[i])/float(scale) : 0.f;
        codes[i]=char(clamp(rint(value),-127.f,127.f));
    }
}

inline void saveHead(float2 value, device uchar *dst, constant KV &kv, uint h, uint lane, uint to) {
    if (kv11) {
        write11(value,dst,kv,h,lane,to);
    } else if (packedKV) {
        float peak=max(abs(value.x),abs(value.y));
        if (splitScale) {
            // The projection gives two adjacent columns to each lane.
            for (ushort bit=1;bit<16;bit*=2) peak=max(peak,simd_shuffle_xor(peak,bit));
        } else peak=simd_max(peak);
        half scale=half(peak/127.f);
        if (!lane || (splitScale && lane==16))
            *(device half *)(dst+scaleOffset(kv,h,to)+(lane/16)*2)=scale;
        float2 z=scale>0 ? value/float(scale) : float2(0);
        *(device char2 *)(dst+codeOffset(kv,h,to)+lane*2)=char2(clamp(rint(z),-127.f,127.f));
    } else {
        *(device half2 *)((device half *)dst+h*64+lane*2)=half2(value);
    }
}

// One bidirectional cross-projection group owns a complete 32 x 64
// (time, head) tile. Dequantize the weight panel once for all 32 rows.
// Reuse the panel to assemble whole heads and write the KV page directly.
kernel void revisionCross(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                          device uchar *cache [[buffer(2)]], constant Linear &a [[buffer(3)]],
                          constant KV &kv [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],
                          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint3 g [[threadgroup_position_in_grid]]) {
    uint start=g.y*32, head=(kv.layer+g.z)*2*kv.heads+g.x;
    uint base=64*head, row=base+tid/4, q=16*(sg/2), col=32*(sg%2);
    threadgroup float shared[32*64];
    threadgroup half *weight=(threadgroup half *)shared;
    simdgroup_float8x8 c[8];
    for (ushort i=0;i<8;++i) c[i]=make_filled_simdgroup_matrix<float,8,8>(0);
    device const half2 *scales=params(w,a);
    half2 scale=bits==8 ? scales[row] : half2(0);
    device const uchar *codes=w+row*(a.cols/8*bits);
    half2 upper=bits==8 ? scales[row+32] : half2(0);
    for (uint k=0;k<a.cols;k+=32) {
        if (bits<8) upper=scales[((row+32)*a.cols+k)/32];
        unpack8(codes+32*(a.cols/8*bits),k+tid%4*8,upper,weight+1024+tid*8);
        if (bits<8) scale=scales[(row*a.cols+k)/32];
        unpack8(codes,k+tid%4*8,scale,weight+tid*8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (start+q<a.count) {
            #pragma clang loop unroll(full)
            for (ushort j=0;j<32;j+=8) {
                simdgroup_float8x8 low,high;
                simdgroup_load(low,x+(start+q)*a.cols+k+j,a.cols);
                simdgroup_load(high,x+(start+q+8)*a.cols+k+j,a.cols);
                for (ushort i=0;i<4;++i) {
                    simdgroup_half8x8 v;
                    simdgroup_load(v,weight+col*32+i*256+j,32,ulong2(0),true);
                    simdgroup_multiply_accumulate(c[i],low,v,c[i]);
                    simdgroup_multiply_accumulate(c[i+4],high,v,c[i+4]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (ushort i=0;i<8;++i)
        simdgroup_store(c[i],shared+(q+i/4*8)*64+col+i%4*8,64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 bias=float2(readBias(w,a,base+lane*2),readBias(w,a,base+lane*2+1));
    for (uint i=sg;i<32 && start+i<a.count;i+=4) {
        float2 value=*(threadgroup float2 *)(shared+i*64+lane*2)+bias;
        saveHead(value,cacheRow(cache,kv,g.z,start+i),kv,g.x,lane,start+i);
    }
}

// A complete 64-channel head fits in four SIMD groups. Store the query in
// FP32. Reduce K/V directly into their per-frame cache slots without a
// device-memory activation or a separate KV append dispatch.
kernel void projectCache(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                         device float *query [[buffer(2)]], constant Linear &a [[buffer(3)]],
                         device uchar *cache [[buffer(4)]], constant KV &kv [[buffer(5)]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint3 g [[threadgroup_position_in_grid]]) {
    bool cross=kv.kind==3;
    uint head=(cross ? (kv.layer+g.z)*2*kv.heads : 0)+g.x;
    uint base=head*64+sg*16;
    threadgroup float shared[16*64];
    threadgroup half *wt=(threadgroup half *)shared+sg*512;
    simdgroup_float8x8 c00=make_filled_simdgroup_matrix<float,8,8>(0);
    simdgroup_float8x8 c01=c00,c10=c00,c11=c00;
    device const half2 *scales=params(w,a);
    uint r=base+lane/4, j=lane%4*8;
    half2 p[2];
    for (ushort i=0;i<2;++i) p[i]=bits==8 ? scales[r+i*8] : half2(0);
    for (uint k=0;k<a.cols;k+=32) {
        for (ushort i=0;i<2;++i) {
            uint row=r+i*8;
            if (bits<8) p[i]=scales[(row*a.cols+k)/32];
            device const uchar *codes=w+row*(a.cols/8*bits);
            unpack8(codes,k+j,p[i],wt+(row-base)*32+j);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort l=0;l<32;l+=8) {
            simdgroup_float8x8 x0,x1;
            simdgroup_half8x8 w0,w1;
            simdgroup_load(x0,x+k+l,a.cols);
            simdgroup_load(x1,x+8*a.cols+k+l,a.cols);
            simdgroup_load(w0,wt+l,32,ulong2(0),true);
            simdgroup_multiply_accumulate(c00,x0,w0,c00);
            simdgroup_multiply_accumulate(c10,x1,w0,c10);
            simdgroup_load(w1,wt+8*32+l,32,ulong2(0),true);
            simdgroup_multiply_accumulate(c01,x0,w1,c01);
            simdgroup_multiply_accumulate(c11,x1,w1,c11);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(c00,shared+sg*16,64);
    simdgroup_store(c10,shared+sg*16+512,64);
    simdgroup_store(c01,shared+sg*16+8,64);
    simdgroup_store(c11,shared+sg*16+520,64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 bias=float2(readBias(w,a,head*64+lane*2),readBias(w,a,head*64+lane*2+1));
    for (uint t=sg;t<kv.count;t+=4) {
        float2 value=*(threadgroup float2 *)(shared+t*64+lane*2)+bias;
        if (!cross && g.x<kv.heads) {
            *(device float2 *)(query+t*3*kv.d+head*64+lane*2)=value;
        } else {
            uint h=cross ? g.x : g.x-kv.heads;
            uint to=ring(kv.start+t,kv);
            device uchar *dst=cacheRow(cache,kv,cross ? g.z : kv.layer,to);
            saveHead(value,dst,kv,h,lane,to);
        }
    }
}

kernel void appendKV(device const float *qkv [[buffer(0)]], device uchar *cache [[buffer(1)]],
                     constant KV &a [[buffer(2)]], device const uint *control [[buffer(7)]],
                     uint2 i [[thread_position_in_grid]]) {
    if (control[0]) return;
    uint t=a.start==UINT_MAX ? control[26]+control[2]-1 : a.start+(a.kind==1 ? 0 : i.y);
    uint slot=a.kind==1 ? i.y : 0;
    if (beamDraft && a.kind>=5) {
        uint prefix=a.len-(a.kind-4);
        if (i.y>=prefix) {
            slot=(i.y-prefix)%3;
            t=prefix+(i.y-prefix)/3;
        }
    }
    device uchar *dst=cacheRow(cache,a,a.layer,ring(t,a),slot);
    device const float *src=qkv+(i.y*3+1)*a.d;
    if (packedKV) {
        uint h=i.x/32;
        if (h<2*a.heads) writePackedKV(src+h*(a.d/a.heads),dst,a,h,i.x%32,ring(t,a));
    } else if (i.x<2*a.d) {
        ((device half *)dst)[i.x]=half(src[i.x]);
    }
}

// The full cross projection is contiguous. Each dispatch writes a slab of
// whole layers so an incremental growth never changes another slab's strides.
kernel void ingest(device const float *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                   constant KV &a [[buffer(2)]], uint3 i [[thread_position_in_grid]]) {
    dst=cacheRow(dst,a,i.z,ring(a.start+i.y,a));
    src+=((a.cache+i.y)*a.pitch+a.layer+i.z)*2*a.d;
    if (packedKV) {
        uint h=i.x/32;
        if (h<2*a.heads) writePackedKV(src+h*(a.d/a.heads),dst,a,h,i.x%32,ring(a.start+i.y,a));
    } else if (i.x<2*a.d) {
        ((device half *)dst)[i.x]=half(src[i.x]);
    }
}
kernel void ingestANE(device const half *k [[buffer(0)]], device const half *v [[buffer(1)]],
                      device uchar *dst [[buffer(2)]], constant KV &a [[buffer(3)]],
                      uint3 i [[thread_position_in_grid]]) {
    uint hd=a.d/a.heads;
    dst=cacheRow(dst,a,i.z,ring(a.start+i.y,a));
    if (packedKV) {
        uint h=i.x/32;
        if (h<2*a.heads) {
            uint src=(((a.layer+i.z)*a.heads+h%a.heads)*a.pitch+i.y)*hd;
            writePackedKV((h<a.heads ? k : v)+src,dst,a,h,i.x%32,ring(a.start+i.y,a));
        }
    } else if (i.x<a.d) {
        uint src=(((a.layer+i.z)*a.heads+i.x/hd)*a.pitch+i.y)*hd+i.x%hd;
        ((device half *)dst)[i.x]=k[src];
        ((device half *)dst)[i.x+a.d]=v[src];
    }
}

inline half readKV(device const uchar *row, uint col, uint head, constant KV &a, uint t) {
    if (!packedKV) return ((device const half *)row)[col];
    half scale=*(device const half *)(row+scaleOffset(a,head,t)+(splitScale ? ((col>>5)&1)*2 : 0));
    if (kv11) {
        device const uchar *p=row+codeOffset(a,head,t);
        uint i=col&63;
        uint upper=(upper11(p,i/8)>>((i&7)*3))&7;
        return half(int(uint(p[i])|(upper<<8))-1024)*scale;
    }
    if (headTiles(a)) col=codeOffset(a,head,t)+(col&63);
    return half(((device const char *)row)[col])*scale;
}

// Four independent online softmax streams per head, merged by log-sum-exp.
// No score matrix is stored. Every new query sees only its causal prefix.
// The FIFO reserves all 16 slots on a terminal partial append, matching v2.
constant ushort headWidth [[function_constant(2)]];
kernel void flash(device const float *q [[buffer(0)]], device uchar *kv [[buffer(1)]],
                  device const uint *ancestry [[buffer(2)]], device float *out [[buffer(3)]],
                  constant KV &a [[buffer(4)]], device const uint *control [[buffer(7)]],
                  uint3 gid [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
                  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    if (control[0]) return;
    uint b=gid.y, h=gid.x*headWidth;
    bool step=a.kind==1, cross=a.kind==3;
    uint n = cross || step || a.kind==4 ? a.len : min(a.len, a.start+b+1);
    // A sibling's logical position may be earlier than its batch row.
    // Each depth adds exactly one visible ancestor, independent of beam width.
    if (beamDraft && a.kind>=5) {
        uint prefix=a.len-(a.kind-4);
        if (b>=prefix) n=prefix+(b-prefix)/3+1;
    }
    if (step && a.len==UINT_MAX) {
        n=control[26]+control[2];
        ancestry+=(control[2]&1)*8*a.cache;
    }
    uint skip = a.pitch > a.capacity ? a.pitch-a.capacity : 0;
    uint visible=n-skip;
    q += b*(cross ? a.d : 3*a.d) + h;
    // Position n-1 belongs to this beam, even when older rows share an
    // ancestor. A single partition therefore needs no separate append.
    if (step && n<=64) {
        device uchar *dst=cacheRow(kv,a,a.layer,n-1,b);
        if (packedKV) {
            if (sg<2) writePackedKV(q+(sg+1)*a.d,dst,a,gid.x+sg*a.heads,lane);
        } else {
            for (uint j=sg*32+lane; j<headWidth; j+=128) {
                ((device half *)dst)[h+j]=half(q[a.d+j]);
                ((device half *)dst)[a.d+h+j]=half(q[2*a.d+j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
    float r[8]={}, acc[8]={};
    for (ushort i=0; i<(headWidth+31)/32; ++i) {
        uint j=lane+i*32;
        if (j<headWidth) r[i]=q[j]*rsqrt(float(headWidth));
    }
    float m=-INFINITY, denom=0;
    for (uint p=sg+4*gid.z; p<visible; p+=4*grid.z) {
        uint t = p<a.sink ? p : p+skip;
        uint slot = step ? ancestry[b*a.cache+t] : 0;
        if (beamDraft && a.kind>=5) {
            uint prefix=a.len-(a.kind-4);
            if (t>=prefix) {
                uint child=b-prefix;
                // Follow only this branch back to the requested token.
                slot=child%3;
                for (uint depth=child/3;depth>t-prefix;--depth)
                    slot=control[32+a.cache+12*(depth-1)+9+slot];
            }
        }
        device const uchar *row=cacheRow(kv,a,a.layer,ring(t,a),slot);
        float raw=0;
        for (ushort i=0; i<(headWidth+31)/32; ++i) {
            uint j=lane+i*32;
            if (j<headWidth) raw += float(readKV(row,h+j,gid.x,a,ring(t,a)))*r[i];
        }
        float score=simd_sum(raw);
        float next=max(score,m), old=fast::exp(m-next), w=fast::exp(score-next);
        denom = denom*old+w;
        for (ushort i=0; i<(headWidth+31)/32; ++i) {
            uint j=lane+i*32;
            if (j<headWidth) acc[i]=acc[i]*old + w*float(readKV(row,a.d+h+j,a.heads+gid.x,a,ring(t,a)));
        }
        m=next;
    }
    threadgroup float parts[4*256], maxima[4], sums[4];
    if (!lane) { maxima[sg]=m; sums[sg]=denom; }
    for (ushort i=0; i<(headWidth+31)/32; ++i) {
        uint j=lane+i*32;
        if (j<headWidth) parts[sg*headWidth+j]=acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak=max(max(maxima[0],maxima[1]),max(maxima[2],maxima[3]));
    uint base=((b*a.heads+gid.x)*grid.z+gid.z)*(headWidth+2);
    bool empty = 4*gid.z >= visible;
    if (empty) peak=0.f;
    for (uint j=sg*32+lane; j<headWidth; j+=128) {
        float num=0.f, den=0.f;
        for (ushort k=0; k<4; ++k) {
            float scale=fast::exp(maxima[k]-peak);
            num += parts[k*headWidth+j]*scale;
            den += sums[k]*scale;
        }
        if (grid.z==1) out[b*a.d+h+j]=num/den;
        else {
            out[base+j]=num;
            if (j==0) {
                out[base+headWidth]=empty ? -INFINITY : peak;
                out[base+headWidth+1]=den;
            }
        }
    }
}

// More independent key partitions keep a single query busy at long context.
// Combine the unnormalized outputs and softmax factors once, in FP32.
kernel void mergeFlash(device const float *parts [[buffer(0)]], device float *out [[buffer(1)]],
                       constant uint &splits [[buffer(2)]], device const uint *control [[buffer(7)]],
                       uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (control[0]) return;
    parts += g*splits*(headWidth+2);
    uint p=lane*(headWidth+2)+headWidth;
    float m=lane<splits ? parts[p] : -INFINITY;
    float scale=fast::exp(m-simd_max(m));
    float denom=simd_sum(lane<splits ? scale*parts[p+1] : 0.f);
    for (ushort j=0;j<(headWidth+31)/32;++j) {
        uint i=j*32+lane;
        float sum=0;
        for (uint s=0;s<splits;++s) {
            float w=simd_broadcast(scale,s);
            if (i<headWidth) sum+=w*parts[s*(headWidth+2)+i];
        }
        if (i<headWidth) out[g*headWidth+i]=sum/denom;
    }
}

// Unpack only the current 32-frame, 64-channel tile, including its scale.
// The same storage holds K, then V. The full cache is never materialized.
inline void fetchTile(device const uchar *rows, threadgroup half *tile, constant KV &a,
                      uint head, uint axis, uint count, uint tid, uint threads) {
    // Adjacent groups of eight lanes unpack one contiguous 64-wide head.
    // Never fetch data beyond the arrived sequence, even on a partial
    // tile or after a session reset. A zero softmax weight cannot mask NaN.
    for (ushort i=tid;i<32*8;i+=threads) {
        uint row=i/8, col=i%8*8;
        threadgroup half4 *dst=(threadgroup half4 *)(tile+i*8);
        if (row>=count) { dst[0]=0; dst[1]=0; continue; }
        device const uchar *src=headTiles(a) ? rows : rows+row*rowBytes(a);
        uint h=axis*a.heads+head, off=codeOffset(a,h,row)+col;
        if (packedKV) {
            half scale=*(device const half *)(src+scaleOffset(a,h,row)+(splitScale ? (col>>5)*2 : 0));
            if (kv11) {
                device const uchar4 *lo=(device const uchar4 *)(src+off);
                uint hi=upper11(src+off-col,col/8);
                dst[0]=unpack11(lo[0],hi)*scale;
                dst[1]=unpack11(lo[1],hi>>12)*scale;
                continue;
            }
            device const char4 *values=(device const char4 *)(src+off);
            dst[0]=half4(values[0])*scale;
            dst[1]=half4(values[1])*scale;
        } else {
            device const half4 *values=(device const half4 *)(src+off*2);
            dst[0]=values[0]; dst[1]=values[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Eight queries share a 32-key tile. One SIMD group computes QK and PV
// against FP16 or a locally expanded quantized tile. The generic online
// kernel handles FIFO wrap and other head widths. For split attention,
// keep the 64-float partials contiguous. A separate float2 per row stores
// (row maximum, denominator), leaving every SIMD store aligned.
kernel void flashMatrix(device const float *q [[buffer(0)]], device uchar *kv [[buffer(1)]],
                        device float *out [[buffer(3)]], constant KV &a [[buffer(4)]],
                        device const uint *control [[buffer(7)]],
                        uint3 g [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint tid [[thread_index_in_threadgroup]], uint3 groupSize [[threads_per_threadgroup]]) {
    if (control[0]) return;
    uint query=g.y*8+sg*8, key=g.z*32, head=g.x*64;
    uint length=a.len==UINT_MAX ? control[27] : a.len;
    uint plane=a.count*a.heads*grid.z*64;
    if (key>=length) {
        // Capacity may exceed visible length. A fully masked tile contributes
        // no values, even when the next page has not been populated.
        for (ushort i=0;i<8 && query+i<a.count;++i) {
            uint element=((query+i)*a.heads+g.x)*grid.z+g.z;
            uint base=element*64;
            out[base+lane]=0.f; out[base+lane+32]=0.f;
            uint norm=plane+element*2;
            if (!lane) { out[norm]=-INFINITY; out[norm+1]=0.f; }
        }
        return;
    }
    uint qs=a.kind==3 ? a.d : 3*a.d;
    kv=cacheRow(kv,a,a.layer,key);
    device const half *fp=(device const half *)kv+head;
    // The expanded 32 x 64 half tile, two 8 x 32 score matrices and two
    // 8 x 64 outputs have disjoint lifetimes. Reuse one 4 KiB allocation.
    // A group barrier ends each lifetime, including the two-SIMD path.
    threadgroup float scratch[2*512];
    threadgroup half *expanded=(threadgroup half *)scratch;
    threadgroup float *scores=scratch+sg*512, *values=scores;
    bool unpack=packedKV || key+32>length;
    if (unpack) fetchTile(kv,expanded,a,g.x,0,length-key,tid,groupSize.x);
    q+=query*qs+head;
    simdgroup_float8x8 logits[4];
    for (ushort i=0;i<4;++i) logits[i]=make_filled_simdgroup_matrix<float,8,8>(0);
    for (ushort j=0;j<64;j+=8) {
        simdgroup_float8x8 x;
        simdgroup_load(x,q+j,qs);
        for (ushort i=0;i<4;++i) {
            simdgroup_half8x8 k;
            if (unpack) simdgroup_load(k,expanded+i*8*64+j,64,ulong2(0),true);
            else simdgroup_load(k,fp+(i*8)*(2*a.d)+j,2*a.d,ulong2(0),true);
            simdgroup_multiply_accumulate(logits[i],x,k,logits[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i=0;i<4;++i) simdgroup_store(logits[i],scores+i*8,32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // Four adjacent lanes reduce one query. A masked suffix must never
    // affect the softmax maximum, even on the last partial chunk.
    uint row=lane/4, col=(lane%4)*8;
    uint end=a.kind>=3 ? length : min(a.start+query+row+1,length);
    float m=-INFINITY, z[8], den=0;
    for (ushort i=0;i<8;++i) {
        z[i]=key+col+i<end ? scores[row*32+col+i]*0.125f : -INFINITY;
        m=max(m,z[i]);
    }
    m=max(m,simd_shuffle_xor(m,1));
    m=max(m,simd_shuffle_xor(m,2));
    for (ushort i=0;i<8;++i) {
        float w=key+col+i<end ? fast::exp(z[i]-m) : 0.f;
        scores[row*32+col+i]=w;
        den+=w;
    }
    den+=simd_shuffle_xor(den,1);
    den+=simd_shuffle_xor(den,2);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 prob[4];
    for (ushort i=0;i<4;++i) simdgroup_load(prob[i],scores+i*8,32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (unpack) fetchTile(kv,expanded,a,g.x,1,length-key,tid,groupSize.x);
    simdgroup_float8x8 result[8];
    #pragma clang loop unroll(full)
    for (ushort j=0;j<64;j+=8) {
        simdgroup_float8x8 acc=make_filled_simdgroup_matrix<float,8,8>(0);
        for (ushort i=0;i<4;++i) {
            simdgroup_half8x8 v;
            if (unpack) simdgroup_load(v,expanded+i*8*64+j,64);
            else simdgroup_load(v,fp+(i*8)*(2*a.d)+a.d+j,2*a.d);
            simdgroup_multiply_accumulate(acc,prob[i],v,acc);
        }
        result[j/8]=acc;
    }
    // Uniform across both SIMD groups. Final partial query rows take
    // the bounded path below, as do single tiles needing normalization.
    if (!(a.count&7) && grid.z>1) {
        uint element=(query*a.heads+g.x)*grid.z+g.z;
        uint stride=a.heads*grid.z*64;
        #pragma clang loop unroll(full)
        for (ushort i=0;i<8;++i) simdgroup_store(result[i],out+element*64+8*i,stride);
        if (!(lane&3)) {
            element+=row*a.heads*grid.z;
            uint norm=plane+element*2;
            *(device float2 *)(out+norm)=float2(m,den);
        }
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort i=0;i<8;++i) simdgroup_store(result[i],values+8*i,64);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i=0;i<8 && query+i<a.count;++i) {
        uint element=((query+i)*a.heads+g.x)*grid.z+g.z;
        uint base=grid.z==1 ? (query+i)*a.d+head : element*64;
        float maximum=simd_broadcast(m,4*i), sum=simd_broadcast(den,4*i);
        float factor=grid.z==1 ? 1.f/sum : 1.f;
        out[base+lane]=values[i*64+lane]*factor;
        out[base+lane+32]=values[i*64+lane+32]*factor;
        if (!lane && grid.z!=1) {
            uint norm=plane+element*2;
            *(device float2 *)(out+norm)=float2(maximum,sum);
        }
    }
}

// Merge at most 128 matrix tiles for each head, renormalizing in FP32.
kernel void mergeMatrix(device const float *parts [[buffer(0)]], device float *out [[buffer(1)]],
                        constant uint &splits [[buffer(2)]], device const uint *control [[buffer(7)]],
                        uint groups [[threadgroups_per_grid]], uint g [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    if (control[0]) return;
    device const float2 *norm=(device const float2 *)(parts+groups*splits*64)+g*splits;
    parts+=g*splits*64;
    threadgroup float scales[128];
    float m=-INFINITY;
    for (uint i=lane;i<splits;i+=32) m=max(m,norm[i].x);
    m=simd_max(m);
    float den=0;
    for (uint i=lane;i<splits;i+=32) {
        float scale=fast::exp(norm[i].x-m);
        scales[i]=scale;
        den+=norm[i].y*scale;
    }
    den=simd_sum(den);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float2 y=0;
    // Load four rows together without reassociating the FP32 sum.
    uint i=0;
    for (;i+3<splits;i+=4) {
        float2 rows[4];
        for (ushort j=0;j<4;++j) rows[j]=*(device const float2 *)(parts+(i+j)*64+lane*2);
        for (ushort j=0;j<4;++j) y+=scales[i+j]*rows[j];
    }
    for (;i<splits;++i) y+=scales[i]*(*(device const float2 *)(parts+i*64+lane*2));
    *(device float2 *)(out+g*64+lane*2)=y/den;
}

// Calibration has the same precision in both passes. The compiler removes
// the inactive load, including its address arithmetic.
constant bool fp32Preprocess [[function_constant(6)]];
inline float calibration(device const uchar *values, uint i) {
    if (fp32Preprocess) return ((device const float *)values)[i];
    return float(((device const half *)values)[i]);
}

// Smooth in chronological order and retain six real input frames per channel.
// The EMA uses only previous samples. Permutation maps physical to native IDs.
kernel void smoothCausal(device const half *x [[buffer(0)]], device const half *valid [[buffer(1)]],
                         device const uchar *coeff [[buffer(2)]], device float *halo [[buffer(3)]],
                         device float *out [[buffer(4)]], constant uint2 &a [[buffer(5)]],
                         uint c [[thread_position_in_grid]]) {
    if (c>=a.x) return;
    float signal[22];
    for (uint i=0;i<6;++i) signal[i]=halo[i*a.x+c];
    float prior=halo[6*a.x+c], alpha=as_type<float>(a.y);
    for (uint t=0;t<16;++t) {
        signal[t+6] = float(x[t*a.x+c])*float(valid[t]);
        float v=0;
        for (uint i=0;i<7;++i) v += calibration(coeff,i)*signal[t+i];
        v *= float(valid[t]);
        out[t*a.x+c] = v-prior;
        prior = fma(v-prior,alpha,prior);
    }
    for (uint i=0;i<6;++i) halo[i*a.x+c]=signal[16+i];
    halo[6*a.x+c]=prior;
}

kernel void dayAffine(device const float *x [[buffer(0)]], device const uchar *blocks [[buffer(1)]],
                      device const uchar *offset [[buffer(2)]], device const uint *order [[buffer(3)]],
                      device const half *valid [[buffer(4)]], device float *out [[buffer(5)]],
                      constant uint &channels [[buffer(6)]], device float *halo [[buffer(8)]],
                      uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint native=order[row], base=row/128*128;
    threadgroup float frames[18];
    uint tid=sg*32+lane;
    if (tid<2) frames[tid]=halo[tid*channels+native];
    float4 sums=0;
    for (uint j=lane;j<128;j+=32) {
        float weight=calibration(blocks,row*128+j);
        uint source=order[base+j];
        for (uint i=0;i<4;++i) sums[i]+=weight*x[(sg*4+i)*channels+source];
    }
    sums=simd_sum(sums);
    if (!lane) for (uint i=0;i<4;++i) {
        uint t=sg*4+i;
        frames[2+t]=(sums[i]+calibration(offset,native))*float(valid[t]);
    }
    // The first convolution always has dilation one. Lower its three taps
    // here, while the day-aligned frames are still in group memory.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid<48) out[tid*channels+native]=frames[tid/3+tid%3];
    if (tid<2) halo[tid*channels+native]=frames[16+tid];
}

// Assemble each dilated three-tap window and advance exactly its own channel's
// halo. Handles dilation 16 (a 32-frame halo), decimation, and nearest skips.
kernel void windows(device const float *x [[buffer(0)]], device const float *skip [[buffer(1)]],
                    device float *halo [[buffer(2)]], device float *col [[buffer(3)]],
                    constant uint4 &a [[buffer(4)]], uint j [[thread_position_in_grid]]) {
    uint c=a.x, n=a.y, dilation=a.z, left=2*dilation;
    if (j>=c) return;
    float signal[48];
    for (uint i=0;i<left;++i) signal[i]=halo[i*c+j];
    for (uint t=0;t<n;++t) {
        if (a.w==2 || a.w==3) {
            uint frame = a.w==3 ? t/2 : t;
            signal[left+t] = j<c/2 ? skip[t*c/2+j] : x[frame*c/2+j-c/2];
        } else signal[left+t]=x[t*(a.w==1 ? 2 : 1)*c+j];
        for (uint i=0;i<3;++i) col[(t*3+i)*c+j]=signal[t+i*dilation];
    }
    for (uint i=0;i<left;++i) halo[i*c+j]=signal[n+i];
}
kernel void positioned(device const float *neural [[buffer(0)]], device const half *pos [[buffer(1)]],
                       device float *out [[buffer(2)]], constant uint2 &a [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i<a.x) {
        float g = gelu(neural[i]);
        out[i] = (a.y ? g : gelu(g)) + float(pos[i]);
    }
}

// The causal frontend has no mode-dependent inputs. Save the activation
// before adding a position or mode. Every write belongs to this arrival.
kernel void saveEntry(device const float *neural [[buffer(0)]], device const half *pos [[buffer(1)]],
                      device float *out [[buffer(2)]], constant uint2 &a [[buffer(3)]],
                      device float *saved [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i<a.x) {
        float g=gelu(neural[i]);
        float value=a.y ? g : gelu(g);
        saved[i]=value;
        out[i]=value+float(pos[i]);
    }
}

kernel void blankProb(device const float *logits [[buffer(0)]], device half *blank [[buffer(1)]],
                      constant uint2 &a [[buffer(2)]], device float *nonblank [[buffer(3)]],
                      uint t [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    logits += t*a.x;
    float maximum=-INFINITY, sum=0;
    for (uint i=lane;i<a.x;i+=32) maximum=max(maximum,logits[i]);
    maximum=simd_max(maximum);
    for (uint i=lane;i<a.x;i+=32) sum+=exp(logits[i]-maximum);
    sum=simd_sum(sum);
    if (!lane) {
        float probability=exp(logits[a.y]-maximum)/sum;
        // Preserve the historical blank trace. The live wake threshold needs
        // the complement before rounding a near-one probability to half.
        nonblank[t]=1.f-probability;
        blank[t]=half(probability);
    }
}

// Lexical constraints affect selection only. The confidence denominator includes
// suppressed tokens, EOS and WAIT, exactly as in the original Swift search.
struct Search {
    uint vocab, eos, wait, beam, first, finalStep, tiles, budget, step, position, cache, forced;
    float penalty, bound;
};
struct Candidates {
    float peak, sum; // After reduceTop: terminal log probability and token ID.
    uint ids[8];
    float scores[8];
};
struct Beam {
    uint done, live, evaluated, resultLength, resultSlot, bestLength;
    float best;
    uint draft; // 3 rows per proposed depth, then the number of verified levels
    // Only Beam-3 capture uses ids[3..7] for K, count and three lengths,
    // and sums[3..5] for ranks. Draft seeds and capture are mutually exclusive.
    uint ids[8];
    float sums[8];
    uint rangeStart, rangeLength, prefix, visible;
    uint pruned[4]; // Two bits per expansion, at most 64 indirect expansions.
    // Then one penalty float per token slot. In a draft session these
    // are followed by three 12-word blocks. Each stores IDs and parents
    // for both current and proposed children of the previous level. The final
    // nine words preserve three candidate IDs per first-level parent.
};
struct Word { uint id; float lp; };

// A single reduction primitive serves the fused projection and generic
// fallback. Log-sum-exp covers every vocabulary ID before applying masks.
inline void summarize(thread float *raw, device const uchar *mask, device Candidates &out,
                      constant Search &s, uint base, uint lane, uint row) {
    float peak=-INFINITY, sum=0.f;
    for (uint j=0;j<4;++j) peak=max(peak,raw[j]);
    peak=simd_max(peak);
    bool massOnly=s.forced || base-lane>=s.eos;
    for (uint j=0;j<4;++j) {
        uint id=base+j*32;
        sum+=exp(raw[j]-peak);
        if (!massOnly && (id>=s.vocab || !(mask[id] & ((s.first && !row) ? 2 : 1)))) raw[j]=-INFINITY;
    }
    sum=simd_sum(sum);
    if (!lane) {out.peak=peak; out.sum=sum;}
    // Suppressed-only tiles have already contributed their exact probability
    // mass. No top-K, lexical stores or tie fallback can consume these rows.
    uint limit=massOnly ? 0 : (s.beam==3 ? 4 : s.beam);
    for (uint k=0;k<limit;++k) {
        float best=-INFINITY;
        uint index=0;
        for (uint j=0;j<4;++j) if (raw[j]>best) { best=raw[j]; index=j; }
        float winner=simd_max(best);
        uint id=simd_min(best==winner ? base+index*32 : UINT_MAX);
        if (!lane) {out.ids[k]=id; out.scores[k]=winner;}
        if (id==base+index*32) raw[index]=-INFINITY;
    }
}

kernel void localTop(device const float *logits [[buffer(0)]], device const uchar *mask [[buffer(1)]],
                     device Candidates *tiles [[buffer(2)]], constant Search &s [[buffer(3)]],
                     device const uint *control [[buffer(7)]], uint2 g [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    if (control[0]) return;
    logits+=g.y*s.vocab;
    uint base=g.x*128+lane;
    float raw[4];
    for (uint j=0;j<4;++j) raw[j]=base+j*32<s.vocab ? logits[base+j*32] : -INFINITY;
    summarize(raw,mask,tiles[g.y*s.tiles+g.x],s,base,lane,g.y);
}

// Eight SIMD groups project 128 lexical rows, sharing each dequantized
// weight across the active beams. Keep the tile local through masking,
// softmax statistics and top-K. Only the three-way tie fallback needs all
// raw scores. Other modes materialize just WAIT, EOS and forced tokens.
kernel void projectTop(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                       device float *logits [[buffer(2)]], constant Linear &a [[buffer(3)]],
                       device const uchar *mask [[buffer(4)]], device Candidates *tiles [[buffer(5)]],
                       constant Search &s [[buffer(6)]], device const uint *control [[buffer(7)]],
                       device const uint *targets [[buffer(8)]],
                       uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    if (control[0]) return;
    threadgroup float tile[13*128];
    bool compact=g>=s.eos/128 && mask[s.vocab+g];
    device const uchar *aliases=mask+s.vocab+s.tiles+g*128;
    // A full beam-8 score tile shares each decoded weight over all
    // eight queries using public 8x8 SIMD-group matrix operations.
    // Preserve paired row reuse and the original reduction order on
    // every tile with suppressed-only or special-token rows.
    // A verified greedy batch must use the scalar reduction of an ordinary
    // one-token projection at every position, including W4/W6 rows.
    bool shared=batch==8 && bits<8 && g<s.eos/128 && (s.beam!=1 || s.forced);
    if (shared) {
        threadgroup half wt[8*16*32];
        threadgroup half *work=wt+sg*16*32;
        uint base=g*128+sg*16, row=base+lane/4, j=lane%4*8;
        simdgroup_float8x8 first=make_filled_simdgroup_matrix<float,8,8>(0), second=first;
        device const half2 *scales=params(w,a);
        for (uint k=0;k<a.cols;k+=32) {
            for (ushort i=0;i<2;++i) {
                uint r=min(row+8*i,s.vocab-1);
                half2 param=bits==16 ? half2(0) : scales[bits==8 ? r : (r*a.cols+k)/32];
                unpack8(w+r*(a.cols/8*bits),k+j,param,work+i*256+lane*8);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (ushort t=0;t<32;t+=8) {
                simdgroup_float8x8 src;
                simdgroup_half8x8 low,high;
                simdgroup_load(src,x+a.start*a.cols+k+t,a.cols);
                simdgroup_load(low,work+t,32,ulong2(0),true);
                simdgroup_load(high,work+256+t,32,ulong2(0),true);
                simdgroup_multiply_accumulate(first,src,low,first);
                simdgroup_multiply_accumulate(second,src,high,second);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        simdgroup_store(first,tile+sg*16,128);
        simdgroup_store(second,tile+sg*16+8,128);
    } else {
        for (uint r=sg*2;r<128;r+=16) {
            if (compact && aliases[r]) continue;
            uint row=g*128+r;
            float2 sums[13]={};
            if (row<s.vocab) pairDots(w,x,a,row,min(row+1,s.vocab-1),lane,sums,batch);
            for (ushort b=0;b<batch;++b) {
                float2 score=simd_sum(sums[b]);
                if (!lane) {
                    tile[b*128+r]=row<s.vocab ? float(half(score.x+readBias(w,a,row))) : -INFINITY;
                    tile[b*128+r+1]=row+1<s.vocab ? float(half(score.y+readBias(w,a,row+1))) : -INFINITY;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint index=sg;index<batch;index+=8) {
        uint base=g*128+lane;
        float raw[4];
        for (uint j=0;j<4;++j) {
            uint id=base+32*j;
            // Restore each original logit before the reduction, preserving
            // both multiplicity and FP32 summation order in the denominator.
            uint pos=lane+j*32;
            uint alias=compact ? aliases[pos] : 0;
            raw[j]=tile[index*128+(alias ? alias-1 : pos)];
            if (shared) raw[j]=float(half(raw[j]+readBias(w,a,id)));
            if (id<s.vocab && ((s.beam==3 && id<s.eos) || id==s.eos || id==s.wait ||
                (s.forced && id==targets[s.forced-1+index]))) logits[index*s.vocab+id]=raw[j];
        }
        summarize(raw,mask,tiles[index*s.tiles+g],s,base,lane,index);
    }
}

inline void sift3(thread uint *ids, thread float *v) {
    uint child=v[1]>v[2] ? 2 : 1;
    if (v[child]<=v[0]) {
        uint t=ids[0]; ids[0]=ids[child]; ids[child]=t;
        float f=v[0]; v[0]=v[child]; v[child]=f;
    }
}

// Match libc++ partial_sort's otherwise ambiguous three-way FP16 tie order.
// Only tied rows need the serial fallback, entirely on the device.
inline void breakTie(device const float *logits, device const uchar *mask, constant Search &s,
                     device const Candidates *tiles, device Candidates &out, uint lane, uint row) {
    uint ids[3]={0,1,2};
    float v[3];
    uint allow=(s.first && !row) ? 2 : 1;
    for (uint i=0;i<3;++i) v[i]=(mask[i]&allow) ? logits[i] : -INFINITY;
    sift3(ids,v);
    // The heap minimum can only increase. Skip losing tiles, then visit
    // improving IDs in original lexical order with a SIMD ballot.
    for (uint tile=0;tile<(s.eos+127)/128;++tile) {
        if (tiles[tile].scores[0]<=v[0]) continue;
        for (uint j=0;j<128;j+=32) {
            uint id=tile*128+j+lane;
            float score=id>=3 && id<s.vocab && (mask[id]&allow) ? logits[id] : -INFINITY;
            uint active=simd_or(score>v[0] ? (1u<<lane) : 0u);
            while (active) {
                uint first=ctz(active);
                float next=simd_broadcast(score,first);
                if (next>v[0]) {
                    ids[0]=tile*128+j+first; v[0]=next; sift3(ids,v);
                }
                active&=active-1;
            }
        }
    }
    if (!lane) {
        uint first=v[1]>v[2] ? 1 : 2;
        for (uint i=0;i<3;++i) {
            uint ix=i==0 ? first : (i==1 ? 3-first : 0);
            out.ids[i]=ids[ix]; out.scores[i]=v[ix];
        }
    }
}

kernel void reduceTop(device const float *logits [[buffer(0)]], device const uchar *mask [[buffer(1)]],
                      device const Candidates *tiles [[buffer(2)]], constant Search &s [[buffer(3)]],
                      device Candidates *result [[buffer(4)]], device const uint *targets [[buffer(5)]],
                      device float *forcedLP [[buffer(6)]], device const uint *control [[buffer(7)]],
                      uint b [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (control[0]) return;
    tiles+=b*s.tiles; logits+=b*s.vocab;
    device Candidates &out=result[b];
    float peak=-INFINITY, sum=0;
    for (uint i=lane;i<s.tiles;i+=32) peak=max(peak,tiles[i].peak);
    peak=simd_max(peak);
    for (uint i=lane;i<s.tiles;i+=32) sum+=tiles[i].sum*exp(tiles[i].peak-peak);
    float logsum=log(simd_sum(sum));
    if (s.forced) {
        if (!lane) forcedLP[s.forced-1+b]=(logits[targets[s.forced-1+b]]-peak)-logsum;
        return;
    }
    uint limit=s.beam==3 ? 4 : s.beam;
    uint winners[8];
    float values[8];
    for (uint k=0;k<limit;++k) {
        float best=-INFINITY;
        uint id=UINT_MAX;
        for (uint i=lane;i<(s.eos+127)/128;i+=32) {
            for (uint j=0;j<=k;++j) {
                float v=tiles[i].scores[j];
                uint token=tiles[i].ids[j];
                if (k>0 && (v>values[k-1] || (v==values[k-1] && token<=winners[k-1]))) continue;
                if (v>best || (v==best && token<id)) { best=v; id=token; }
                break;
            }
        }
        values[k]=simd_max(best);
        winners[k]=simd_min(best==values[k] ? id : UINT_MAX);
    }
    bool tied=s.beam==3 && (values[0]==values[1] || values[1]==values[2] || values[2]==values[3]);
    if (tied) breakTie(logits,mask,s,tiles,out,lane,b);
    if (!lane) {
        if (!tied) for (uint k=0;k<s.beam;++k) {out.ids[k]=winners[k];out.scores[k]=values[k];}
        // A tied WAIT and EOS is EOS. All vocabulary IDs fit exactly in FP32.
        uint stop=!s.finalStep && logits[s.wait]>logits[s.eos] ? s.wait : s.eos;
        out.peak=(logits[stop]-peak)-logsum;
        out.sum=float(stop);
        for (uint k=0;k<s.beam;++k) out.scores[k]=(out.scores[k]-peak)-logsum;
    }
}

// Move whole finished paths, including the raw WAIT/EOS log probability.
// Strict insertion preserves earlier steps and parent order on equal ranks.
inline void insertTerminal(device Beam &state, device Word *path, uint cache, uint nbest,
                           uint source, uint step, float rank, Word stop) {
    device uint &termCount=state.ids[4];
    device uint *termLen=state.ids+5;
    device float *termRank=state.sums+3;
    for (uint r=0;r<nbest;++r) {
        if (!(rank>(r<termCount ? termRank[r] : -INFINITY))) continue;
        for (uint j=min(termCount,nbest-1);j>r;--j) {
            termRank[j]=termRank[j-1];
            termLen[j]=termLen[j-1];
            for (uint i=0;i<=termLen[j];++i) path[(16+j)*cache+i]=path[(15+j)*cache+i];
        }
        termRank[r]=rank;
        termLen[r]=step;
        for (uint i=0;i<step;++i) path[(16+r)*cache+i]=path[source*cache+i];
        path[(16+r)*cache+step]=stop;
        termCount=min(termCount+1,nbest);
        state.best=termRank[0];
        state.bestLength=termLen[0];
        break;
    }
}

// A single lane ranks at most 64 candidates. Scores retain stable parent order.
// Only ancestry indices and short token paths are reordered, never the KV.
inline void advance(device const Candidates *rows, device uint *slots,
                    device Word *path, constant Search &s, device Beam &state, bool joint, uint3 map) {
    if (state.done) return;
    uint nbest=s.beam==3 ? state.ids[3] : 0;
    uint armed=state.rangeLength;
    state.rangeLength=0;
    bool indirect=s.step==UINT_MAX || joint;
    uint step=indirect ? state.evaluated : s.step;
    uint position=indirect ? state.prefix+step : s.position;
    float penalty=indirect ? ((device const float *)&state)[32+step] : s.penalty;
    uint from=(step&1)*8, to=8-from;
    uint ids[8]={}, parents[8]={};
    float scores[8], lp[8]={};
    for (uint i=0;i<8;++i) scores[i]=-INFINITY;
    state.evaluated=step+1;
    for (uint p=0;p<state.live;++p) {
        device const Candidates &row=rows[joint ? map[p]+1 : p];
        if (beamDraft && s.beam==3 && !nbest && step==1) {
            // Preserve the local top three even for a parent with no
            // successors in the global beam. A new commitment can make it
            // the next prompt. The next arrival will verify every ID.
            device uint *next=(device uint *)&state+32+s.cache+36+p*3;
            for (uint j=0;j<3;j++) next[j]=row.ids[j];
        }
        if (!isfinite(row.peak)) {state.done=2;return;}
        float terminal=(state.sums[p]+row.peak)/penalty;
        if (nbest) {
            insertTerminal(state,path,s.cache,nbest,from+p,step,terminal,Word{uint(row.sum),row.peak});
        } else if (s.beam>1 && terminal>state.best) {
            state.best=terminal; state.bestLength=step;
            for (uint i=0;i<step;++i) path[16*s.cache+i]=path[(from+p)*s.cache+i];
            // Save the stop with its winning ancestor, even if a later row
            // triggers the bound. This slot is outside the lexical prefix.
            path[16*s.cache+step]=Word{uint(row.sum),row.peak};
        }
        for (uint k=0;k<s.beam;++k) {
            float sum=state.sums[p]+row.scores[k];
            for (uint at=0;at<s.beam;++at) if (sum>scores[at]) {
                for (uint j=s.beam-1;j>at;--j) {
                    scores[j]=scores[j-1];ids[j]=ids[j-1];parents[j]=parents[j-1];lp[j]=lp[j-1];
                }
                scores[at]=sum; ids[at]=row.ids[k]; parents[at]=p; lp[at]=row.scores[k]; break;
            }
        }
    }
    // Greedy lexical ID wins a tie with either stop. Beam search uses the
    // optimistic maximum-length bound and preserves the best stopped path.
    if (s.beam==1 && rows[0].scores[0]<rows[0].peak) {
        path[from*s.cache+step]=Word{uint(rows[0].sum),rows[0].peak};
        state.done=1;state.resultSlot=from;state.resultLength=step;return;
    }
    if (nbest) {
        uint termCount=state.ids[4];
        device const float *termRank=state.sums+3;
        if (termCount==nbest && scores[0]/s.bound<=termRank[nbest-1]) {
            state.done=1;state.resultSlot=16;state.resultLength=state.bestLength;return;
        }
    }
    // At the last step the ordinary top-one comparison still decides
    // between a finished winner and a capped live path, even with fewer
    // than K stops. All captured terminals remain available either way.
    if (s.beam>1 && (!nbest || step+1==s.budget) && scores[0]/s.bound<=state.best) {
        state.done=1;state.resultSlot=16;state.resultLength=state.bestLength;return;
    }
    state.live=0;
    for (uint b=0;b<s.beam;++b) {
        if (isfinite(scores[b])) ++state.live;
        uint p=from+parents[b], dst=to+b;
        state.sums[b]=scores[b];state.ids[b]=ids[b];
        if (beamDraft && s.beam==3 && !nbest && step>=1 && step<4) {
            device uint *current=(device uint *)&state+32+s.cache+12*(step-1);
            current[b]=ids[b];
            current[3+b]=parents[b];
        }
        for (uint i=0;i<position;++i) slots[dst*s.cache+i]=slots[p*s.cache+i];
        slots[dst*s.cache+position]=b;
        for (uint i=0;i<step;++i) path[dst*s.cache+i]=path[p*s.cache+i];
        path[dst*s.cache+step]=Word{ids[b],lp[b]};
    }
    if (step+1==s.budget) {
        state.done=1;state.resultSlot=to;state.resultLength=s.budget;
    }
    if (!state.done) {
        // A suffix can only decrease a path's log probability and its
        // greatest possible length penalty is bound. Equality cannot
        // replace a terminal because selection above is strictly greater.
        // A losing parent cannot displace any winning descendant either.
        // Keep the same top-three selection within each surviving row.
        if (armed && s.beam==3 && !nbest) {
            uint removed=scores[1]/s.bound<=state.best ? 2 : (scores[2]/s.bound<=state.best ? 1 : 0);
            state.live=3-removed;
            state.pruned[step/16]|=removed<<((step%16)*2);
            state.rangeStart=removed*armed;
        }
        state.rangeLength=armed;
    }
}

// Each row was scored under the proposed prefix ending immediately
// before that decision. Keep the first disagreement (a valid greedy
// choice), then overwrite the unverified suffix using the ordinary ICB.
// The proposal never supplies a probability, stop or committed token.
kernel void followGreedy(device const Candidates *rows [[buffer(0)]], device uint *slots [[buffer(1)]],
                         device Word *path [[buffer(2)]], constant Search &s [[buffer(3)]],
                         device const uint *prompt [[buffer(4)]], device Beam &state [[buffer(7)]]) {
    for (uint i=0;i<s.position;i++) {
        advance(rows+i,slots,path,s,state,false,uint3(0));
        state.draft=i;
        if (state.done || i+1==s.position || state.ids[0]!=prompt[state.prefix+i]) return;
    }
}

kernel void expandBeam(device const Candidates *rows [[buffer(0)]], device uint *slots [[buffer(1)]],
                       device Word *path [[buffer(2)]], constant Search &s [[buffer(3)]],
                       device Beam &state [[buffer(7)]]) {
    bool draftPrompt=beamDraft && s.beam==3 && s.step==0 && !state.ids[3];
    bool forecast=draftPrompt && state.draft>=3;
    uint depth=forecast ? state.draft/3 : 0;
    uint3 map=0;
    if (forecast) {
        state.draft=0;
        uint3 seeds=uint3(state.ids[5],state.ids[6],state.ids[7]);
        for (uint i=0;i<3;i++) {
            uint value=rows[0].ids[i];
            map[i]=seeds.x==value ? 0 : (seeds.y==value ? 1 : (seeds.z==value ? 2 : 3));
        }
    }
    advance(rows, slots, path, s, state, false, map);
    // Slots 5 through 7 are unused at width three. Preserve this arrival's
    // seeds across later expansions. Always rank the new survivors in current
    // parent order. Only their physical KV slots use the previous order.
    if (draftPrompt && !state.done) {
        for (uint j=0;j<3;j++) state.ids[5+j]=state.ids[j];
        for (uint level=0;level<depth && !state.done;level++) {
            if (!level) {
                for (uint j=0;j<state.live;j++) if (map[j]>=3) return;
            } else {
                // Match IDs and the entire ancestor chain. On mismatch the
                // next ordinary step remains armed at the verified prefix.
                device const uint *current=(device const uint *)&state+32+s.cache+12*(level-1);
                uint3 children=0;
                for (uint j=0;j<state.live;j++) {
                    uint parent=map[current[3+j]];
                    uint k=0;
                    while (k<3 && (current[6+k]!=current[j] || current[9+k]!=parent)) ++k;
                    if (k==3) return;
                    children[j]=k;
                }
                map=children;
            }
            uint bank=((level+1)&1)*8;
            for (uint j=0;j<state.live;j++) slots[(bank+j)*s.cache+state.prefix+level]=map[j];
            state.draft=level+1;
            advance(rows+3*level, slots, path, s, state, true, map);
        }
    }
}

// Native revision is a separate invocation after a turn has arrived. The U-Net
// still uses left context. Only encoder attention and the mode embedding change.
kernel void revisionSmooth(device const half *x [[buffer(0)]], device const half *valid [[buffer(1)]],
                           device const uchar *kernelWeights [[buffer(2)]], device float *signal [[buffer(3)]],
                           constant uint4 &a [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
    uint c=i.x;
    if (c>=a.x) return;
    float alpha=as_type<float>(a.z), prior=0.f;
    for (uint t=i.y;t<(a.z ? a.y : i.y+1);++t) {
        float sum=0;
        for (uint k=0;k<7;++k) if (t+k>=6) {
            uint u=t+k-6;
            sum+=calibration(kernelWeights,k)*float(x[u*a.x+c])*float(valid[u]);
        }
        sum*=float(valid[t]);
        signal[t*a.x+c]=sum-prior;
        prior=fma(sum-prior,alpha,prior);
    }
}

kernel void revisionAffine(device const float *x [[buffer(0)]], device const uchar *blocks [[buffer(1)]],
                           device const uchar *offset [[buffer(2)]], device const uint *order [[buffer(3)]],
                           device const half *valid [[buffer(4)]], device float *out [[buffer(5)]],
                           constant uint &channels [[buffer(6)]],
                           uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row=g.x, base=row/128*128, native=order[row];
    float4 sums=0;
    for (uint j=lane;j<128;j+=32) {
        uint src=order[base+j];
        float w=calibration(blocks,row*128+j);
        for (ushort u=0;u<4;++u) sums[u]+=w*x[(g.y*4+u)*channels+src];
    }
    sums=simd_sum(sums);
    if (!lane) for (ushort u=0;u<4;++u) {
        uint t=g.y*4+u;
        out[t*channels+native]=(sums[u]+calibration(offset,native))*float(valid[t]);
    }
}

kernel void revisionWindows(device const float *x [[buffer(0)]], device const float *skip [[buffer(1)]],
                            device float *out [[buffer(2)]], constant uint4 &a [[buffer(3)]],
                            uint2 i [[thread_position_in_grid]]) {
    uint j=i.x, t=i.y, c=a.x;
    if (j>=c) return;
    for (uint tap=0;tap<3;++tap) {
        uint lag=a.z*(2-tap);
        float value=0.f;
        if (t>=lag) {
            uint k=t-lag;
            if (a.w>=2) {
                value=j<c/2 ? skip[k*(c/2)+j] : x[(a.w==3 ? k/2 : k)*(c/2)+j-c/2];
            } else value=x[(a.w==1 ? 2*k : k)*c+j];
        }
        out[(t*3+tap)*c+j]=value;
    }
}

// Restore one 128-frame page. The first page also initializes the
// prefix and the last page clears unused rows in the final 32-key tile.
kernel void revisionSaved(device const float *saved [[buffer(0)]], device const float *position [[buffer(1)]],
                          device float *out [[buffer(2)]], constant uint4 &a [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    uint dst=a.x+i;
    if (dst>=a.w) return;
    if (dst>=a.z) { out[dst]=0; return; }
    float entry=i<a.y ? 0.f : saved[i-a.y];
    out[dst]=position[dst]+entry;
}

kernel void revisionEntry(device const float *neural [[buffer(0)]], device const float *position [[buffer(1)]],
                          device float *out [[buffer(2)]], constant uint4 &a [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    if (i>=a.x) {
        if (i<a.w) out[i]=0.f;
        return;
    }
    float entry=0;
    if (i>=a.y) {
        float g=gelu(neural[i-a.y]);
        entry=a.z ? g : gelu(g);
    }
    out[i]=position[i]+entry;
}

// Four SIMD groups share each 32-key tile. Each holds its eight queries
// across the complete online softmax scan. Q, K, V, probabilities and running
// accumulators all use FP32. The final tile is padded in the QKV projection.
kernel void revisionFlash(device const float *qkv [[buffer(0)]], device float *out [[buffer(1)]],
                          constant uint2 &a [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint d=a.x, n=a.y, stride=3*d, q=g.y*32+8*sg, head=g.x*64;
    uint tid=sg*32+lane;
    threadgroup float scratch[4*512], cache[2*32*64];
    threadgroup float *scores=scratch+sg*512, *values=scores;
    simdgroup_float8x8 queries[8];
    for (ushort i=0;i<8;++i) simdgroup_load(queries[i],qkv+q*stride+head+i*8,stride);
    float m=-INFINITY, den=0.f;
    float2 y[8]={};
    uint row=lane/4, col=lane%4*8;
    for (uint key=0;key<n;key+=32) {
        for (ushort i=0;i<32;i+=8) {
            device const float *entry=qkv+(key+i+tid/16)*stride+d+head+tid%16*4;
            *(threadgroup float4 *)(cache+i*64+tid*4)=*(device const float4 *)entry;
            *(threadgroup float4 *)(cache+2048+i*64+tid*4)=*(device const float4 *)(entry+d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 z[4];
        for (ushort u=0;u<4;++u) z[u]=make_filled_simdgroup_matrix<float,8,8>(0);
        for (ushort j=0;j<8;++j) {
            for (ushort u=0;u<4;++u) {
                simdgroup_float8x8 k;
                simdgroup_load(k,cache+u*512+j*8,64,ulong2(0),true);
                simdgroup_multiply_accumulate(z[u],queries[j],k,z[u]);
            }
        }
        for (ushort u=0;u<4;++u) simdgroup_store(z[u],scores+u*8,32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float peak=m, raw[8], sum=0.f;
        for (ushort u=0;u<8;++u) {
            raw[u]=key+col+u<n ? scores[row*32+col+u]*0.125f : -INFINITY;
            peak=max(peak,raw[u]);
        }
        peak=max(peak,simd_shuffle_xor(peak,1));
        peak=max(peak,simd_shuffle_xor(peak,2));
        float decay=fast::exp(m-peak);
        for (ushort u=0;u<8;++u) {
            float p=fast::exp(raw[u]-peak);
            scores[row*32+col+u]=p;
            sum+=p;
        }
        sum+=simd_shuffle_xor(sum,1);
        sum+=simd_shuffle_xor(sum,2);
        den=den*decay+sum;
        m=peak;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 probs[4];
        for (ushort u=0;u<4;++u) simdgroup_load(probs[u],scores+u*8,32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort j=0;j<64;j+=8) {
            simdgroup_float8x8 acc=make_filled_simdgroup_matrix<float,8,8>(0);
            for (ushort u=0;u<4;++u) {
                simdgroup_float8x8 v;
                simdgroup_load(v,cache+2048+u*512+j,64);
                simdgroup_multiply_accumulate(acc,probs[u],v,acc);
            }
            simdgroup_store(acc,values+j,64);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i=0;i<8;++i)
            y[i]=y[i]*simd_broadcast(decay,4*i)+*(threadgroup float2 *)(values+i*64+lane*2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (ushort i=0;i<8 && q+i<n;++i)
        *(device float2 *)(out+(q+i)*d+head+2*lane)=y[i]/simd_broadcast(den,4*i);
}

kernel void revisionGeneric(device const float *qkv [[buffer(0)]], device float *out [[buffer(1)]],
                            constant uint4 &a [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint d=a.x, n=a.y, hd=a.z, head=g.x*hd, q=g.y;
    float query[8]={}, acc[8]={};
    for (uint j=lane;j<hd;j+=32) query[j/32]=qkv[q*3*d+head+j]*rsqrt(float(hd));
    float peak=-INFINITY, den=0;
    for (uint t=0;t<n;++t) {
        device const float *k=qkv+t*3*d+d+head;
        float dot=0;
        for (uint j=lane;j<hd;j+=32) dot+=query[j/32]*k[j];
        float score=simd_sum(dot), next=max(score,peak);
        float old=fast::exp(peak-next), weight=fast::exp(score-next);
        den=den*old+weight;
        peak=next;
        for (uint j=lane;j<hd;j+=32) acc[j/32]=acc[j/32]*old+weight*k[d+j];
    }
    for (uint j=lane;j<hd;j+=32) out[q*d+head+j]=acc[j/32]/den;
}

#include "TurnSearch.metalh"
