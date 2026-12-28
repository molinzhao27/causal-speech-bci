// Shared SIMD-packed embedding and GEMM entry points live in Qwen35.metal.
// Each OLMo row holds 512 float4s. All cache and residual values stay FP32.
#include <metal_stdlib>
using namespace metal;

inline void olmoStore(device half2 *dst, uint t, uint j, float4 v) {
    uint lane = (t & 4) * 4 + (j & 1) * 8 + (t & 3) * 2;
    uint at = (t / 8 * 256 + j / 2) * 32 + lane;
    dst[at] = half2(v.xy);
    dst[at + 1] = half2(v.zw);
}

inline float olmoInv(device const float4 *x, threadgroup float *sums,
                     uint tid, uint lane, uint sg) {
    float sum = 0;
    for (uint j = tid; j < 512; j += 128) sum += dot(x[j], x[j]);
    sum = simd_sum(sum);
    if (!lane) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return rsqrt((sums[0] + sums[1] + sums[2] + sums[3]) / 2048.f + 1e-6f);
}

// 0 packs the unnormalized embedding, 1 adds a post-normalized branch,
// 2 gathers only the residuals with scored outgoing edges for the final norm.
kernel void olmoResidual(device float4 *x [[buffer(0)]], device const float4 *branch [[buffer(1)]],
                         device const float4 *gain [[buffer(2)]], device half2 *out [[buffer(3)]],
                         device const uint *gather [[buffer(4)]], constant uint &mode [[buffer(5)]],
                         uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[4];
    x += (mode == 2 ? gather[t] : t) * 512;
    branch += t * 512;
    float inv = mode ? olmoInv(mode == 1 ? branch : x, sums, tid, lane, sg) : 1.f;
    for (uint j = tid; j < 512; j += 128) {
        float4 v = x[j];
        if (mode == 1) {
            v += branch[j] * inv * gain[j];
            x[j] = v;
        } else if (mode == 2) v *= inv * gain[j];
        olmoStore(out, t, j, v);
    }
}

// Exactly two threadgroups per token. Each reduces all 16 heads together.
// XOR 16 pairs coordinates d and d+64 within a single 128-wide head.
kernel void olmoRotary(device float4 *mixed [[buffer(0)]], device const uint4 *nodes [[buffer(1)]],
                       device const float4 *gain [[buffer(2)]], uint2 pos [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[4];
    mixed += pos.y * 1536 + pos.x * 512;
    gain += pos.x * 512;
    float inv = olmoInv(mixed, sums, tid, lane, sg);
    float4 r = float4(0,1,2,3) + (lane % 16) * 4;
    float4 angle = float(nodes[pos.y].z) * exp2(r * (-log2(500000.f) / 64.f));
    for (uint j = tid; j < 512; j += 128) {
        float4 a = mixed[j] * inv * gain[j];
        float4 mate = simd_shuffle_xor(a, 16);
        mixed[j] = a * cos(angle) + (lane < 16 ? -mate : mate) * sin(angle);
    }
}

// Walk recent to oldest across both storage regions in one loop. The same
// reduction order applies to a flat path, a fork, and a cached continuation.
kernel void olmoAttention(device const float4 *mixed [[buffer(0)]], device const uint4 *nodes [[buffer(1)]],
                          device half2 *out [[buffer(2)]], device const float4 *cache [[buffer(3)]],
                          constant uint4 &args [[buffer(4)]], uint2 pos [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint j = pos.x * 32 + lane, row = pos.y, p = args.y;
    float4 q = mixed[row * 1536 + j], y = 0;
    float peak = -INFINITY, total = 0;
    while (row != 0xffffffffu || p) {
        device const float4 *kv;
        if (row != 0xffffffffu) {
            kv = mixed + row * 1536 + 512 + j;
            row = nodes[row].y;
        } else {
            kv = cache + ((--p) * 16 + args.x) * 1024 + j;
        }
        float s = simd_sum(dot(q, kv[0])) * 0.08838834764831845f;
        float mx = max(peak, s);
        float a = fast::exp(peak - mx), b = fast::exp(s - mx);
        total = total * a + b;
        y = y * a + kv[512] * b;
        peak = mx;
    }
    olmoStore(out, pos.y, j, y / total);
}

kernel void olmoCommit(device const float4 *mixed [[buffer(0)]], device float4 *cache [[buffer(1)]],
                       constant uint4 &args [[buffer(2)]], uint t [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]]) {
    for (uint j = tid; j < 1024; j += 256)
        cache[((args.y + t) * 16 + args.x) * 1024 + j] = mixed[t * 1536 + 512 + j];
}

// q35Gemm writes 16-logit partials with a fixed scratch stride. Reduce only
// the 100352 real logits, ignoring the unused end of each scratch row.
kernel void olmoFinish(device const float2 *partial [[buffer(0)]], device const uint *starts [[buffer(1)]],
                      device float *target [[buffer(2)]], constant uint &tiles [[buffer(3)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 group[8];
    float hi = -INFINITY, total = 0;
    for (uint i = tid; i < tiles; i += 256) {
        float2 p = partial[t * (248320 / 16) + i];
        float mx = max(hi, p.x);
        total = total * fast::exp(hi - mx) + p.y * fast::exp(p.x - mx);
        hi = mx;
    }
    float mx = simd_max(hi);
    total = simd_sum(total * fast::exp(hi - mx));
    if (!lane) group[sg] = float2(mx, total);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float2 p = lane < 8 ? group[lane] : float2(-INFINITY, 0);
        mx = simd_max(p.x);
        float logZ = mx + log(simd_sum(p.y * fast::exp(p.x - mx)));
        for (uint e = starts[t] + lane; e < starts[t + 1]; e += 32) target[e] -= logZ;
    }
}
