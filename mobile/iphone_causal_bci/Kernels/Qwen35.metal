// Qwen3.5 text-only prefill. All rows in a dispatch are trie nodes, never
// padded sentences. The input allocation has room for a final partial tile.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant ushort qb [[function_constant(0)]];    // weight bits
constant ushort qm [[function_constant(1)]];    // 8-token tiles per SIMD group
constant ushort qn [[function_constant(2)]];    // 8-output tiles per SIMD group
constant ushort op [[function_constant(3)]];    // projection epilogue
constant uint VOCAB = 248320;
constant uint ROOT = 0xffffffff;

struct QNode { uint token, parent, depth, unused; };
struct QShape { uint input, output, count, start; };

inline float4 qsigmoid(float4 x) { return 1.f / (1.f + fast::exp(-x)); }
inline float4 qsilu(float4 x) { return x * qsigmoid(x); }

// Public simdgroup_matrix thread_elements. Lane bits [4,2,1] select
// the row. Bits [3,0] select an adjacent column pair. Pre-packing the
// weights in this order avoids two threadgroup barriers every 32 MACs.
inline uint qrow(uint lane) { return ((lane & 16) >> 2) | ((lane & 6) >> 1); }
inline uint qcol(uint lane) { return ((lane & 8) >> 1) | ((lane & 1) << 1); }
inline uint qpanel() { return qb == 16 ? 512 : qb == 8 ? 272 : qb == 6 ? 224 : 160; }

inline void qdecode(device const uchar *tile, uint lane, thread half2 *out) {
    uint col = qcol(lane);
    if (qb == 16) {
        device const half2 *v = (device const half2 *)tile + lane * 4;
        for (ushort j = 0; j < 4; ++j) out[j] = v[j];
    } else if (qb == 8) {
        half2 scale = *(device const half2 *)(tile + 256 + col * 2);
        uint2 v = ((device const uint2 *)tile)[lane];
        for (ushort j = 0; j < 4; ++j)
            out[j] = half2(as_type<char2>(ushort(v[j / 2] >> ((j & 1) * 16)))) * scale;
    } else {
        uint lo = ((device const uint *)tile)[lane];
        uint hi = qb == 6 ? ((device const ushort *)(tile + 128))[lane] : 0;
        half4 p = *(device const half4 *)(tile + qb * 32 + col * 4);
        for (ushort j = 0; j < 4; ++j) {
            uint2 z = (uint2(lo) >> (uint2(0,4) + j * 8)) & 15;
            if (qb == 6) z |= ((uint2(hi) >> (uint2(0,2) + j * 4)) & 3) << 4;
            out[j] = fma(half2(z), p.xy, p.zw);
        }
    }
}

// Qualify the lane layout during engine creation before trusting packed rows.
kernel void q35Layout(device const half *x [[buffer(0)]], device uint *out [[buffer(1)]],
                      uint lane [[thread_index_in_simdgroup]]) {
    simdgroup_half8x8 a;
    simdgroup_load(a, x, 8);
    uint i = qrow(lane) * 8 + qcol(lane);
    out[lane] = uint(a.thread_elements()[0]) == i && uint(a.thread_elements()[1]) == i + 1;
}

kernel void q35Embed(device const uchar *w [[buffer(0)]], device const QNode *nodes [[buffer(1)]],
                     device float *x [[buffer(2)]], constant uint4 &range [[buffer(3)]],
                     uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint tok = nodes[t].token - range.y, dim = range.x;
    if (tok >= range.z) return;
    for (uint k = tid; k < dim / 4; k += 128) {
        uint lane = ((k & 4) << 2) | ((tok & 4) << 1) | ((k & 3) << 1) | ((tok & 2) >> 1);
        half2 pair[4];
        qdecode(w + (tok / 8 * (dim / 32) + k / 8) * qpanel(), lane, pair);
        for (ushort j = 0; j < 4; ++j)
            x[t * dim + k / 8 * 32 + j * 8 + k % 8] = float(pair[j][tok & 1]);
    }
}

// 128 threads normalize one whole row. The last norm gathers only the rows
// that predict scored tokens. Static prefix logits never enter the LM head.
kernel void q35Norm(device const float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]],
                    device half4 *y [[buffer(2)]], constant uint2 &args [[buffer(3)]],
                    device const uint *gather [[buffer(4)]],
                    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[4];
    uint r = args.y ? gather[t] : t, size = args.x / 4;
    float sum = 0;
    for (uint j = tid; j < size; j += 128) {
        float4 a = x[r * size + j];
        sum += dot(a, a);
    }
    sum = simd_sum(sum);
    if (!lane) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sums[0] + sums[1] + sums[2] + sums[3]) / args.x + 1e-6f);
    for (uint j = tid; j < size; j += 128)
        y[t * size + j] = half4(x[r * size + j] * inv * w[j]);
}

// 0: QKV (and Z or gate), 1: residual, 2: fused adjacent gate/up,
// 3: 32-word tile of the tied vocabulary and its log-sum-exp.
// No projection has a bias. Sums and the residual stream stay in FP32.
kernel void q35Gemm(device const uchar *w [[buffer(0)]], device const half *x [[buffer(1)]],
                    device float *y [[buffer(2)]], constant QShape &a [[buffer(3)]],
                    device const uint *starts [[buffer(4)]], device const uint *tokens [[buffer(5)]],
                    device float *target [[buffer(6)]],
                    uint2 block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = block.y * (qm * 8), col = block.x * (qn * 8);
    simdgroup_float8x8 acc[32];
    for (ushort i = 0; i < qm * qn; ++i) acc[i] = make_filled_simdgroup_matrix<float,8,8>(0);
    for (uint k = 0; k < a.input; k += 32) {
        half2 codes[16];
        for (ushort i = 0; i < qn; ++i) {
            uint panel = (col / 8 + i + (op == 3 ? 0 : a.start / 8)) * (a.input / 32) + k / 32;
            qdecode(w + panel * qpanel(), lane, codes + i * 4);
        }
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            simdgroup_half8x8 v[4];
            for (ushort n = 0; n < qn; ++n) {
                half2 z = codes[n * 4 + j];
                v[n].thread_elements()[0] = z.x;
                v[n].thread_elements()[1] = z.y;
            }
            for (ushort m = 0; m < qm; ++m) {
                simdgroup_half8x8 h;
                simdgroup_load(h, x + (row + m * 8) * a.input + k + j * 8, a.input);
                for (ushort n = 0; n < qn; ++n)
                    simdgroup_multiply_accumulate(acc[m * qn + n], h, v[n], acc[m * qn + n]);
            }
        }
    }
    for (ushort m = 0; m < qm; ++m) {
        uint t = row + m * 8 + qrow(lane);
        if (t >= a.count) continue;
        uint c = col + qcol(lane);
        if (op == 3) {
            c += a.start;
            // Four lanes own adjacent pairs across the same 32 logits. The
            // other lanes run the identical reduction for seven more rows.
            float2 z[4];
            float peak = -INFINITY;
            for (ushort n = 0; n < 4; ++n) {
                z[n] = float2(acc[m * qn + n].thread_elements()[0], acc[m * qn + n].thread_elements()[1]);
                peak = max(peak, max(z[n].x, z[n].y));
            }
            peak = max(peak, simd_shuffle_xor(peak, 1));
            peak = max(peak, simd_shuffle_xor(peak, 8));
            float2 s = 0;
            for (ushort n = 0; n < 4; ++n) s += fast::exp(z[n] - peak);
            float sum = s.x + s.y;
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            if (qcol(lane) == 0)
                ((device float2 *)y)[t * (VOCAB / 32) + a.start / 32 + block.x] = float2(peak, sum);
            for (uint e = starts[t]; e < starts[t + 1]; ++e) {
                uint tok = tokens[e];
                if ((tok & ~25u) == c) {
                    for (ushort n = 0; n < 4; ++n)
                        if ((tok >> 3 & 3) == n) target[e] = z[n][tok & 1];
                }
            }
        } else {
            for (ushort n = 0; n < qn; ++n) {
                float2 z = float2(acc[m * qn + n].thread_elements()[0], acc[m * qn + n].thread_elements()[1]);
                uint at = (t * a.output + c + n * 8) / 2;
                if (op == 2) ((device half *)y)[at] = half(z.x / (1.f + fast::exp(-z.x)) * z.y);
                else if (op == 1) ((device float2 *)y)[at] += z;
                else ((device float2 *)y)[at] = z;
            }
        }
    }
}

kernel void q35Finish(device const float2 *partial [[buffer(0)]], device const uint *starts [[buffer(1)]],
                      device float *target [[buffer(2)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 group[8];
    float hi = -INFINITY, total = 0;
    for (uint i = tid; i < VOCAB / 32; i += 256) {
        float2 p = partial[t * (VOCAB / 32) + i];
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

// Each parent's projected QKV remains addressable for its children. A
// four-element convolution window therefore needs no per-branch state copy.
kernel void q35DeltaPrep(device const float4 *mixed [[buffer(0)]],
                         device const QNode *nodes [[buffer(1)]],
                         device const float4 *conv [[buffer(2)]],
                         device const half4 *x [[buffer(3)]],
                         device const float4 *ab [[buffer(4)]],
                         device const float *gate [[buffer(5)]],
                         device float4 *qkv [[buffer(6)]],
                         device float2 *params [[buffer(7)]], constant uint &dim [[buffer(8)]],
                         uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x, t = pos.y, j = h * 32 + lane, row = t;
    float4 q = 0, k = 0, v = 0;
    for (uint tap = 0; tap < 4 && row != ROOT; ++tap) {
        uint src = row * 2048 + j, w = (3 - tap) * 1536 + j;
        q = fma(mixed[src], conv[w], q);
        k = fma(mixed[src + 512], conv[w + 512], k);
        v = fma(mixed[src + 1024], conv[w + 1024], v);
        row = nodes[row].parent;
    }
    q = qsilu(q);
    k = qsilu(k);
    v = qsilu(v);
    q *= rsqrt(simd_sum(dot(q, q)) + 1e-6f) * 0.08838834764831845f;
    k *= rsqrt(simd_sum(dot(k, k)) + 1e-6f);
    uint i = (t * 16 + h) * 96 + lane;
    qkv[i] = q;
    qkv[i + 32] = k;
    qkv[i + 64] = v;
    float2 dots = 0;
    for (uint c = lane; c < dim / 4; c += 32) {
        float4 a = float4(x[t * (dim / 4) + c]);
        dots += float2(dot(a, ab[h * (dim / 4) + c]), dot(a, ab[(h + 16) * (dim / 4) + c]));
    }
    dots = simd_sum(dots);
    if (!lane) {
        float u = dots.x + gate[16 + h];
        float z = fast::exp(-abs(u));
        float dt = max(u, 0.f) + (z < 1e-4f ? z : log(1.f + z));
        params[t * 16 + h] = float2(fast::exp(-fast::exp(gate[h]) * dt), 1.f / (1.f + fast::exp(-dots.y)));
    }
}

// Exact factored recurrent checkpoint for a short branching prefill.
// S_i = decay_i (I - beta_i k_i k_i^T) S_parent + beta_i k_i v_i^T.
// To read q^T S_i, accumulate c v_i with c = beta_i q^T k_i, then
// replace q by decay_i (q - c k_i) and follow the parent. This keeps the
// live state in two float4 registers per lane, shares each ancestor's
// factors across branches and starts from S_root = 0. No triangular solve
// or copies of the 128x128 matrix are necessary.
kernel void q35Delta(device const float4 *qkv [[buffer(0)]], device const float2 *params [[buffer(1)]],
                     device const QNode *nodes [[buffer(2)]], device const float4 *mixed [[buffer(3)]],
                     device const float4 *gate [[buffer(4)]], device half4 *result [[buffer(5)]],
                     uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x, t = pos.y;
    float4 q = qkv[(t * 16 + h) * 96 + lane], y = 0;
    for (uint row = t; row != ROOT; row = nodes[row].parent) {
        uint at = (row * 16 + h) * 96 + lane;
        float4 k = qkv[at + 32], v = qkv[at + 64];
        float2 p = params[row * 16 + h];
        float c = p.y * simd_sum(dot(q, k));
        y = fma(c, v, y);
        q = p.x * fma(-c, k, q);
    }
    float inv = rsqrt(simd_sum(dot(y, y)) / 128.f + 1e-6f);
    float4 z = mixed[t * 2048 + 1536 + h * 32 + lane];
    result[(t * 16 + h) * 32 + lane] = half4(y * inv * gate[8 + lane] * qsilu(z));
}

// Qwen interleaves each Q head with a 256-dimensional sigmoid gate.
// K and V are contiguous. Only 64 of the 256 Q/K coordinates rotate.
// For text all three multimodal position axes have the same value.
kernel void q35Rotary(device float4 *mixed [[buffer(0)]], device const QNode *nodes [[buffer(1)]],
                      device const float4 *norm [[buffer(2)]],
                      uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x, t = pos.y;
    uint j = t * 1280 + (h < 8 ? h * 128 : 1024 + (h - 8) * 64) + lane;
    uint k = (h < 8 ? 0 : 64) + lane;
    float4 a = mixed[j], b = mixed[j + 32];
    float inv = rsqrt(simd_sum(dot(a, a) + dot(b, b)) / 256.f + 1e-6f);
    a *= inv * norm[k];
    b *= inv * norm[k + 32];
    float4 mate = simd_shuffle_xor(a, 8);
    if (lane < 16) {
        float4 r = float4(0, 1, 2, 3) + (lane % 8) * 4;
        float4 angle = float(nodes[t].depth) * exp2(r * (-23.253496664211536f / 32.f));
        a = a * cos(angle) + (lane < 8 ? -mate : mate) * sin(angle);
    }
    mixed[j] = a;
    mixed[j + 32] = b;
}

kernel void q35GQA(device const float4 *mixed [[buffer(0)]], device const QNode *nodes [[buffer(1)]],
                   device half4 *result [[buffer(2)]], uint2 pos [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint h = pos.x, t = pos.y;
    uint at = t * 1280 + h * 128 + lane;
    float4 q0 = mixed[at], q1 = mixed[at + 32];
    float4 y0 = 0, y1 = 0;
    float total = 0, peak = -INFINITY;
    for (uint row = t; row != ROOT; row = nodes[row].parent) {
        uint k = row * 1280 + 1024 + h / 4 * 64 + lane;
        float score = simd_sum(dot(q0, mixed[k]) + dot(q1, mixed[k + 32])) * 0.0625f;
        float mx = max(peak, score);
        float a = fast::exp(peak - mx), b = fast::exp(score - mx);
        y0 = y0 * a + mixed[k + 128] * b;
        y1 = y1 * a + mixed[k + 160] * b;
        total = total * a + b;
        peak = mx;
    }
    uint out = (t * 8 + h) * 64 + lane;
    result[out] = half4(y0 / total * qsigmoid(mixed[at + 64]));
    result[out + 32] = half4(y1 / total * qsigmoid(mixed[at + 96]));
}

#ifdef QWEN35_VERIFY
kernel void q35Trace(device const float4 *x [[buffer(0)]], device float4 *y [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) { y[i] = x[i]; }

kernel void q35Fold(device const float *logits [[buffer(0)]], device float2 *partial [[buffer(1)]],
                    device const uint *starts [[buffer(2)]], device const uint *tokens [[buffer(3)]],
                    device float *target [[buffer(4)]], constant uint2 &shape [[buffer(5)]],
                    uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint t = pos.y, j = pos.x * 32 + lane;
    float x = logits[t * shape.x + j];
    float hi = simd_max(x);
    float s = simd_sum(fast::exp(x - hi));
    if (!lane) partial[t * (VOCAB / 32) + shape.y / 32 + pos.x] = float2(hi, s);
    for (uint e = starts[t]; e < starts[t + 1]; ++e) if (tokens[e] == j + shape.y) target[e] = x;
}
#endif
