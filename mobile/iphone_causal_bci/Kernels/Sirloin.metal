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
    return half4(fma(float4(q),float4(p.x),float4(p.y)));
}

kernel void gemvAligned(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant Linear &a [[buffer(3)]],
                        device const uint *control [[buffer(7)]],
                        uint lane [[thread_index_in_simdgroup]], uint tid [[thread_position_in_grid]]) {
    uint row=tid>>5;
    if (row>=a.rows || control[0]) return;
    device const uchar *codes=w+row*(a.cols/8*bits);
    device const half2 *scales=params(w,a);
    half2 p=bits==8 ? scales[row] : half2(0);
    float sums[8]={};
    for (uint k=lane*4;k<a.cols;k+=128) {
        if (bits<8) p=scales[(row*a.cols+k)/32];
        float4 v=float4(unpackAligned(codes,k,p));
        for (ushort b=0;b<batch;++b)
            sums[b]+=dot(v,*(device const float4 *)(x+(b+a.start)*a.cols+k));
    }
    for (ushort b=0;b<batch;++b) {
        float v=simd_sum(sums[b]);
        if (!lane) finish(y,v+readBias(w,a,row),b*a.rows+row,a.fusion);
    }
}

// The 16-frame path fetches the full 32-code quantization group at once.
// Four matrix products share one dequantization tile and two barriers.
constant bool narrow [[function_constant(3)]];
constant bool shortBatch [[function_constant(4)]];
kernel void gemmAligned(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                        device float *y [[buffer(2)]], constant Linear &a [[buffer(3)]],
                        device const uint *control [[buffer(7)]],
                        uint lane [[thread_index_in_simdgroup]], uint3 gid [[threadgroup_position_in_grid]],
                        uint3 grid [[threadgroups_per_grid]]) {
    if (control[0]) return;
    uint width=narrow ? 8 : 16;
    uint base=gid.x*width, b=gid.y*16, r=base+lane/8, j=(lane%8)*4;
    threadgroup half wt[16*32];
    threadgroup float tile[256];
    simdgroup_float8x8 c00=make_filled_simdgroup_matrix<float,8,8>(0);
    simdgroup_float8x8 c01=c00,c10=c00,c11=c00;
    device const half2 *scales=params(w,a);
    half2 p[4];
    for (ushort i=0;i<width/4;++i) p[i]=bits==8 ? scales[r+i*4] : half2(0);
    for (uint k=gid.z*32;k<a.cols;k+=grid.z*32) {
        for (ushort i=0;i<width/4;++i) {
            uint row=r+i*4;
            if (bits<8) p[i]=scales[(row*a.cols+k)/32];
            device const uchar *codes=w+row*(a.cols/8*bits);
            *(threadgroup half4 *)(wt+(row-base)*32+j)=unpackAligned(codes,k+j,p[i]);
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
    for (uint i=lane/width;i<16 && b+i<a.count;i+=32/width)
        finish(y,tile[i*16+lane%width]+add,((gid.z*a.count+b)+i)*a.rows+col,grid.z==1 ? a.fusion : 0);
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

kernel void embed(device const uchar *w [[buffer(0)]], device const uint *ids [[buffer(1)]],
                  device const half *pos [[buffer(2)]], device float *out [[buffer(3)]],
                  constant Linear &a [[buffer(4)]], device const uint *control [[buffer(7)]],
                  uint2 tid [[thread_position_in_grid]]) {
    uint j = tid.x*4, b = tid.y;
    if (j >= a.cols || control[0]) return;
    uint id = a.fusion ? control[8+b] : ids[b];
    float4 v = unpack4(w,a,id,j);
    uint p = a.start + (a.fusion ? 0 : b);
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
    uint d, heads, layer, capacity, slots, start, count, sink, len, kind, pitch, cache;
};
inline uint ring(uint t, constant KV &a) {
    return t < a.capacity ? t : a.sink + (t - a.sink) % (a.capacity - a.sink);
}
// kind: 0 prefill, 1 beam step, 2 encoder, 3 cross.
kernel void appendKV(device const float *qkv [[buffer(0)]], device half *cache [[buffer(1)]],
                     constant KV &a [[buffer(2)]], device const uint *control [[buffer(7)]],
                     uint2 i [[thread_position_in_grid]]) {
    if (control[0] || i.x >= a.d*2) return;
    uint t = a.start + (a.kind == 1 ? 0 : i.y);
    uint slot = a.kind == 1 ? i.y : 0;
    uint entry = (a.layer*a.capacity+ring(t,a))*a.slots + slot;
    cache[entry*2*a.d+i.x] = half(qkv[(i.y*3+1)*a.d+i.x]);
}

// Encoder projects all decoder layers in a single matmul. The hybrid variant
// transposes Core ML's page-backed [layer,head,time,dim] chunk in place on GPU.
kernel void ingest(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                   constant KV &a [[buffer(2)]], uint3 i [[thread_position_in_grid]]) {
    if (i.x >= 2*a.d) return;
    uint t=ring(a.start+i.y,a);
    dst[(i.z*a.capacity+t)*2*a.d+i.x] = half(src[(i.y*a.pitch+i.z)*2*a.d+i.x]);
}
kernel void ingestANE(device const half *k [[buffer(0)]], device const half *v [[buffer(1)]],
                      device half *dst [[buffer(2)]], constant KV &a [[buffer(3)]],
                      uint3 i [[thread_position_in_grid]]) {
    if (i.x >= a.d) return;
    uint hd=a.d/a.heads;
    uint src = ((i.z*a.heads + i.x/hd)*a.pitch+i.y)*hd + i.x%hd;
    uint out = (i.z*a.capacity+ring(a.start+i.y,a))*2*a.d + i.x;
    dst[out] = k[src];
    dst[out+a.d] = v[src];
}

// Four independent online softmax streams per head, merged by log-sum-exp.
// No score matrix is stored. Every new query sees only its causal prefix.
// The FIFO reserves all 16 slots on a terminal partial append, matching v2.
constant ushort headWidth [[function_constant(2)]];
kernel void flash(device const float *q [[buffer(0)]], device const half *kv [[buffer(1)]],
                  device const uint *ancestry [[buffer(2)]], device float *out [[buffer(3)]],
                  constant KV &a [[buffer(4)]], device const uint *control [[buffer(7)]],
                  uint3 gid [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
                  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    if (control[0]) return;
    uint b=gid.y, h=gid.x*headWidth;
    bool step=a.kind==1, cross=a.kind==3;
    uint n = cross || step ? a.len : min(a.len, a.start+b+1);
    uint skip = a.pitch > a.capacity ? a.pitch-a.capacity : 0;
    uint visible=n-skip;
    q += b*(cross ? a.d : 3*a.d) + h;
    kv += a.layer*a.capacity*a.slots*2*a.d + h;
    float r[8]={}, acc[8]={};
    for (ushort i=0; i<(headWidth+31)/32; ++i) {
        uint j=lane+i*32;
        if (j<headWidth) r[i]=q[j]*rsqrt(float(headWidth));
    }
    float m=-INFINITY, denom=0;
    for (uint p=sg+4*gid.z; p<visible; p+=4*grid.z) {
        uint t = p<a.sink ? p : p+skip;
        uint slot = step ? ancestry[b*a.cache+t] : 0;
        uint at = (ring(t,a)*a.slots+slot)*2*a.d;
        float raw=0;
        for (ushort i=0; i<(headWidth+31)/32; ++i) {
            uint j=lane+i*32;
            if (j<headWidth) raw += float(kv[at+j])*r[i];
        }
        float score=simd_sum(raw);
        float next=max(score,m), old=fast::exp(m-next), w=fast::exp(score-next);
        denom = denom*old+w;
        for (ushort i=0; i<(headWidth+31)/32; ++i) {
            uint j=lane+i*32;
            if (j<headWidth) acc[i]=acc[i]*old + w*float(kv[at+a.d+j]);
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

// Eight queries share a 32-key tile. One SIMD group computes QK and PV
// directly against the interleaved FP16 cache. Scores exist only in local
// memory. The generic online kernel handles FIFO wrap and other head widths.
kernel void flashMatrix(device const float *q [[buffer(0)]], device const half *kv [[buffer(1)]],
                        device float *out [[buffer(3)]], constant KV &a [[buffer(4)]],
                        device const uint *control [[buffer(7)]],
                        uint3 g [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    if (control[0]) return;
    uint query=g.y*8, key=g.z*32, head=g.x*64;
    uint qs=a.kind==3 ? a.d : 3*a.d;
    kv+=(a.layer*a.capacity+key)*(2*a.d)+head;
    q+=query*qs+head;
    threadgroup float scores[8*32], values[8*64], maxima[8], sums[8];
    simdgroup_float8x8 logits[4];
    for (ushort i=0;i<4;++i) logits[i]=make_filled_simdgroup_matrix<float,8,8>(0);
    for (ushort j=0;j<64;j+=8) {
        simdgroup_float8x8 x;
        simdgroup_load(x,q+j,qs);
        for (ushort i=0;i<4;++i) {
            simdgroup_half8x8 k;
            simdgroup_load(k,kv+(i*8)*(2*a.d)+j,2*a.d,ulong2(0),true);
            simdgroup_multiply_accumulate(logits[i],x,k,logits[i]);
        }
    }
    for (ushort i=0;i<4;++i) simdgroup_store(logits[i],scores+i*8,32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // Four adjacent lanes reduce one query. A masked suffix must never
    // affect the softmax maximum, even on the last partial chunk.
    uint row=lane/4, col=(lane%4)*8;
    uint end=a.kind==3 ? a.len : min(a.start+query+row+1,a.len);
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
    if (!col) { maxima[row]=m; sums[row]=den; }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 prob[4];
    for (ushort i=0;i<4;++i) simdgroup_load(prob[i],scores+i*8,32);
    for (ushort j=0;j<64;j+=8) {
        simdgroup_float8x8 acc=make_filled_simdgroup_matrix<float,8,8>(0);
        for (ushort i=0;i<4;++i) {
            simdgroup_half8x8 v;
            simdgroup_load(v,kv+(i*8)*(2*a.d)+a.d+j,2*a.d);
            simdgroup_multiply_accumulate(acc,prob[i],v,acc);
        }
        simdgroup_store(acc,values+j,64);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i=0;i<8 && query+i<a.count;++i) {
        uint base=grid.z==1 ? (query+i)*a.d+head : (((query+i)*a.heads+g.x)*grid.z+g.z)*66;
        float factor=grid.z==1 ? 1.f/sums[i] : 1.f;
        out[base+lane]=values[i*64+lane]*factor;
        out[base+lane+32]=values[i*64+lane+32]*factor;
        if (!lane && grid.z!=1) {
            out[base+64]=maxima[i];
            out[base+65]=sums[i];
        }
    }
}

// Merge at most 128 matrix tiles for each head, renormalizing in FP32.
kernel void mergeMatrix(device const float *parts [[buffer(0)]], device float *out [[buffer(1)]],
                        constant uint &splits [[buffer(2)]], device const uint *control [[buffer(7)]],
                        uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (control[0]) return;
    parts+=g*splits*66;
    threadgroup float scales[128];
    float m=-INFINITY;
    for (uint i=lane;i<splits;i+=32) m=max(m,parts[i*66+64]);
    m=simd_max(m);
    float den=0;
    for (uint i=lane;i<splits;i+=32) {
        float scale=fast::exp(parts[i*66+64]-m);
        scales[i]=scale;
        den+=parts[i*66+65]*scale;
    }
    den=simd_sum(den);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float2 y=0;
    for (uint i=0;i<splits;++i)
        y+=scales[i]*(*(device const float2 *)(parts+i*66+lane*2));
    *(device float2 *)(out+g*64+lane*2)=y/den;
}

// Smooth in chronological order and retain six real input frames per channel.
// The EMA uses only previous samples. Permutation maps physical to native IDs.
kernel void smoothCausal(device const half *x [[buffer(0)]], device const half *valid [[buffer(1)]],
                         device const half *coeff [[buffer(2)]], device float *halo [[buffer(3)]],
                         device float *out [[buffer(4)]], constant uint2 &a [[buffer(5)]],
                         uint c [[thread_position_in_grid]]) {
    if (c>=a.x) return;
    float signal[22];
    for (uint i=0;i<6;++i) signal[i]=halo[i*a.x+c];
    float prior=halo[6*a.x+c], alpha=as_type<float>(a.y);
    for (uint t=0;t<16;++t) {
        signal[t+6] = float(x[t*a.x+c])*float(valid[t]);
        float v=0;
        for (uint i=0;i<7;++i) v += float(coeff[i])*signal[t+i];
        v *= float(valid[t]);
        out[t*a.x+c] = v-prior;
        prior = fma(v-prior,alpha,prior);
    }
    for (uint i=0;i<6;++i) halo[i*a.x+c]=signal[16+i];
    halo[6*a.x+c]=prior;
}

kernel void dayAffine(device const float *x [[buffer(0)]], device const half *blocks [[buffer(1)]],
                      device const half *offset [[buffer(2)]], device const uint *order [[buffer(3)]],
                      device const half *valid [[buffer(4)]], device float *out [[buffer(5)]],
                      constant uint &channels [[buffer(6)]], device float *halo [[buffer(8)]],
                      uint row [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint native=order[row], base=row/128*128;
    threadgroup float frames[18];
    uint tid=sg*32+lane;
    if (tid<2) frames[tid]=halo[tid*channels+native];
    float4 sums=0;
    for (uint j=lane;j<128;j+=32) {
        float weight=float(blocks[row*128+j]);
        uint source=order[base+j];
        for (uint i=0;i<4;++i) sums[i]+=weight*x[(sg*4+i)*channels+source];
    }
    sums=simd_sum(sums);
    if (!lane) for (uint i=0;i<4;++i) {
        uint t=sg*4+i;
        frames[2+t]=(sums[i]+float(offset[native]))*float(valid[t]);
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

kernel void blankProb(device const float *logits [[buffer(0)]], device half *blank [[buffer(1)]],
                      constant uint2 &a [[buffer(2)]], uint t [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    logits += t*a.x;
    float maximum=-INFINITY, sum=0;
    for (uint i=lane;i<a.x;i+=32) maximum=max(maximum,logits[i]);
    maximum=simd_max(maximum);
    for (uint i=lane;i<a.x;i+=32) sum+=exp(logits[i]-maximum);
    sum=simd_sum(sum);
    if (!lane) blank[t]=half(exp(logits[a.y]-maximum)/sum);
}

// Lexical constraints affect selection only. The confidence denominator includes
// suppressed tokens, EOS and WAIT, exactly as in the original Swift search.
struct Search {
    uint vocab, eos, wait, beam, first, finalStep, tiles, budget, step, position, cache, forced;
    float penalty, bound;
};
struct Candidates {
    float peak, sum;
    uint ids[8];
    float scores[8];
};
struct Beam {
    uint done, live, evaluated, resultLength, resultSlot, bestLength;
    float best;
    uint reserved;
    uint ids[8];
    float sums[8];
};
struct Word { uint id; float lp; };

// A single reduction primitive serves the fused projection and generic
// fallback. Log-sum-exp covers every vocabulary ID before applying masks.
inline void summarize(thread float *raw, device const uchar *mask, device Candidates &out,
                      constant Search &s, uint base, uint lane) {
    float peak=-INFINITY, sum=0.f;
    for (uint j=0;j<4;++j) peak=max(peak,raw[j]);
    peak=simd_max(peak);
    for (uint j=0;j<4;++j) {
        uint id=base+j*32;
        sum+=exp(raw[j]-peak);
        if (id>=s.vocab || !(mask[id] & (s.first ? 2 : 1))) raw[j]=-INFINITY;
    }
    sum=simd_sum(sum);
    if (!lane) {out.peak=peak; out.sum=sum;}
    uint limit=s.forced ? 0 : (s.beam==3 ? 4 : s.beam);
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
    summarize(raw,mask,tiles[g.y*s.tiles+g.x],s,base,lane);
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
    threadgroup float tile[8*128];
    device const half2 *scales=params(w,a);
    for (uint r=sg;r<128;r+=8) {
        uint row=g*128+r;
        float sums[8]={};
        if (row<s.vocab) {
            device const uchar *codes=w+row*(a.cols/8*bits);
            half2 p=bits==8 ? scales[row] : half2(0);
            for (uint k=lane*4;k<a.cols;k+=128) {
                if (bits<8) p=scales[(row*a.cols+k)/32];
                float4 v=float4(unpackAligned(codes,k,p));
                for (ushort b=0;b<batch;++b)
                    sums[b]+=dot(v,*(device const float4 *)(x+(a.start+b)*a.cols+k));
            }
        }
        for (ushort b=0;b<batch;++b) {
            float score=simd_sum(sums[b]);
            if (!lane) tile[b*128+r]=row<s.vocab ? float(half(score+readBias(w,a,row))) : -INFINITY;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg<batch) {
        uint base=g*128+lane;
        float raw[4];
        for (uint j=0;j<4;++j) {
            uint id=base+32*j;
            raw[j]=tile[sg*128+lane+j*32];
            if (id<s.vocab && (s.beam==3 || id==s.eos || id==s.wait ||
                (s.forced && id==targets[s.forced-1+sg]))) logits[sg*s.vocab+id]=raw[j];
        }
        summarize(raw,mask,tiles[sg*s.tiles+g],s,base,lane);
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
                     device const Candidates *tiles, device Candidates &out, uint lane) {
    uint ids[3]={0,1,2};
    float v[3];
    uint allow=s.first ? 2 : 1;
    for (uint i=0;i<3;++i) v[i]=(mask[i]&allow) ? logits[i] : -INFINITY;
    sift3(ids,v);
    // The heap minimum can only increase. Skip losing tiles, then visit
    // improving IDs in original lexical order with a SIMD ballot.
    for (uint tile=0;tile<s.tiles;++tile) {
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
        for (uint i=lane;i<s.tiles;i+=32) {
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
    if (tied) breakTie(logits,mask,s,tiles,out,lane);
    if (!lane) {
        if (!tied) for (uint k=0;k<s.beam;++k) {out.ids[k]=winners[k];out.scores[k]=values[k];}
        float stop=s.finalStep ? logits[s.eos] : max(logits[s.eos],logits[s.wait]);
        out.peak=(stop-peak)-logsum;
        out.sum=stop;
        for (uint k=0;k<s.beam;++k) out.scores[k]=(out.scores[k]-peak)-logsum;
    }
}

// A single lane ranks at most 64 candidates. Scores retain stable parent order.
// Only ancestry indices and short token paths are reordered, never the KV.
kernel void expandBeam(device const Candidates *rows [[buffer(0)]], device uint *slots [[buffer(1)]],
                       device Word *path [[buffer(2)]], constant Search &s [[buffer(3)]],
                       device Beam &state [[buffer(7)]]) {
    if (state.done) return;
    uint from=(s.step&1)*8, to=8-from;
    uint ids[8]={}, parents[8]={};
    float scores[8], lp[8]={};
    for (uint i=0;i<8;++i) scores[i]=-INFINITY;
    state.evaluated=s.step+1;
    for (uint p=0;p<state.live;++p) {
        device const Candidates &row=rows[p];
        if (!isfinite(row.peak)) {state.done=2;return;}
        float terminal=(state.sums[p]+row.peak)/s.penalty;
        if (s.beam>1 && terminal>state.best) {
            state.best=terminal; state.bestLength=s.step;
            for (uint i=0;i<s.step;++i) path[16*s.cache+i]=path[(from+p)*s.cache+i];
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
        state.done=1;state.resultSlot=from;state.resultLength=s.step;return;
    }
    if (s.beam>1 && scores[0]/s.bound<=state.best) {
        state.done=1;state.resultSlot=16;state.resultLength=state.bestLength;return;
    }
    state.live=0;
    for (uint b=0;b<s.beam;++b) {
        if (isfinite(scores[b])) ++state.live;
        uint p=from+parents[b], dst=to+b;
        state.sums[b]=scores[b];state.ids[b]=ids[b];
        for (uint i=0;i<s.position;++i) slots[dst*s.cache+i]=slots[p*s.cache+i];
        slots[dst*s.cache+s.position]=b;
        for (uint i=0;i<s.step;++i) path[dst*s.cache+i]=path[p*s.cache+i];
        path[dst*s.cache+s.step]=Word{ids[b],lp[b]};
    }
    if (s.step+1==s.budget) {
        state.done=1;state.resultSlot=to;state.resultLength=s.budget;
    }
}
