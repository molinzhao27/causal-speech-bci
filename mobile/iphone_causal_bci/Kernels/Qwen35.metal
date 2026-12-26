// Qwen3.5 text-only prefill. All rows in a dispatch are trie nodes, never
// padded sentences. The input allocation has room for a final partial tile.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant ushort qb [[function_constant(0)]];    // weight bits
constant ushort qm [[function_constant(1)]];    // 8-token tiles per SIMD group
constant ushort qn = 2;                         // two 8-column fragments
constant ushort op [[function_constant(2)]];    // projection epilogue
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

// Activations in the same lane order as simdgroup_load, with dense
// consecutive 128-byte loads for a whole 8x8 fragment.
inline uint qpacked(uint t, uint c, uint width) {
    uint lane = (t & 4) * 4 + (c & 4) * 2 + (t & 3) * 2 + ((c & 2) >> 1);
    return t / 8 * width * 8 + c / 8 * 64 + lane * 2 + (c & 1);
}
inline void qstore(device half4 *dst, uint t, uint c, uint width, half4 v) {
    device half2 *p = ((device half2 *)dst) + qpacked(t, c, width) / 2;
    p[0] = v.xy;
    p[1] = v.zw;
}

// 128 threads normalize one whole row. The last norm gathers only the rows
// that predict scored tokens. Static prefix logits never enter the LM head.
// Fold the previous attention or MLP projection into its residual here.
// args = (hidden, gather rows, number of partials, projected row count).
kernel void q35Norm(device float4 *x [[buffer(0)]], device const float4 *w [[buffer(1)]],
                    device half4 *y [[buffer(2)]], constant uint4 &args [[buffer(3)]],
                    device const uint *gather [[buffer(4)]],
                    device const float4 *partial [[buffer(5)]],
                    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[4];
    uint r = args.y ? gather[t] : t, size = args.x / 4;
    float sum = 0;
    for (uint j = tid; j < size; j += 128) {
        float4 a = x[r * size + j];
        // The extra boundary row holds a previously folded prefix residual.
        if (args.z && r < args.w) {
            for (uint z = 0; z < args.z; ++z) a += partial[(z * args.w + r) * size + j];
            x[r * size + j] = a;
        }
        sum += dot(a, a);
    }
    sum = simd_sum(sum);
    if (!lane) sums[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((sums[0] + sums[1] + sums[2] + sums[3]) / args.x + 1e-6f);
    for (uint j = tid; j < size; j += 128)
        qstore(y, t, j * 4, args.x, half4(x[r * size + j] * inv * w[j]));
}

// args = (hidden, destination row, 0, 0).
kernel void q35CopyResidual(device const float4 *src [[buffer(0)]],
                            device float4 *dst [[buffer(1)]],
                            constant uint4 &args [[buffer(2)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint size = args.x / 4;
    for (uint j = tid; j < size; j += 128) dst[args.y * size + j] = src[j];
}

// args = (hidden, source row, pending partials, projected row count).
// Leave the projected row untouched for a subsequent q35Norm gather.
kernel void q35FoldResidual(device const float4 *residual [[buffer(0)]],
                            device const float4 *partial [[buffer(1)]],
                            device float4 *dst [[buffer(2)]],
                            constant uint4 &args [[buffer(3)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint size = args.x / 4;
    for (uint j = tid; j < size; j += 128) {
        float4 a = residual[args.y * size + j];
        for (uint z = 0; z < args.z; ++z) a += partial[(z * args.w + args.y) * size + j];
        dst[j] = a;
    }
}

// 0: QKV (and Z or gate), 1: partial residual, 2: fused adjacent gate/up,
// 3: 16-token tile of the tied vocabulary and its log-sum-exp.
// No projection has a bias. Sums and the residual stream stay in FP32.
kernel void q35Gemm(device const uchar *w [[buffer(0)]], device const half *x [[buffer(1)]],
                    device float *y [[buffer(2)]], constant QShape &a [[buffer(3)]],
                    device const uint *starts [[buffer(4)]], device const uint *tokens [[buffer(5)]],
                    device float *target [[buffer(6)]],
                    uint3 block [[threadgroup_position_in_grid]], uint3 blocks [[threadgroups_per_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint row = block.y * (qm * 8), col = block.x * (qn * 8);
    simdgroup_float8x8 acc[6];
    for (ushort i = 0; i < qm * qn; ++i) acc[i] = make_filled_simdgroup_matrix<float,8,8>(0);
    // Dispatch several independent SIMD groups for a long, narrow
    // projection. Each emits one slab of FP32 partials for q35Norm.
    uint firstK = op == 1 ? block.z * 32 : 0, strideK = op == 1 ? blocks.z * 32 : 32;
    for (uint k = firstK; k < a.input; k += strideK) {
        half2 codes[8];
        for (ushort i = 0; i < qn; ++i) {
            uint panel = (col / 8 + i + (op == 3 ? 0 : a.start / 8)) * (a.input / 32) + k / 32;
            qdecode(w + panel * qpanel(), lane, codes + i * 4);
        }
        #pragma clang loop unroll(full)
        for (ushort j = 0; j < 4; ++j) {
            simdgroup_half8x8 v[2];
            for (ushort n = 0; n < qn; ++n) {
                half2 z = codes[n * 4 + j];
                v[n].thread_elements()[0] = z.x;
                v[n].thread_elements()[1] = z.y;
            }
            for (ushort m = 0; m < qm; ++m) {
                simdgroup_half8x8 h;
                uint panel = ((row / 8 + m) * (a.input / 8) + k / 8 + j);
                half2 hv = ((device const half2 *)x)[panel * 32 + lane];
                h.thread_elements()[0] = hv.x;
                h.thread_elements()[1] = hv.y;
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
            // Four lanes own adjacent pairs across the same 16 logits. The
            // other lanes run the identical reduction for seven more rows.
            float2 z[2];
            float peak = -INFINITY;
            for (ushort n = 0; n < qn; ++n) {
                z[n] = float2(acc[m * qn + n].thread_elements()[0], acc[m * qn + n].thread_elements()[1]);
                peak = max(peak, max(z[n].x, z[n].y));
            }
            peak = max(peak, simd_shuffle_xor(peak, 1));
            peak = max(peak, simd_shuffle_xor(peak, 8));
            float2 s = 0;
            for (ushort n = 0; n < qn; ++n) s += fast::exp(z[n] - peak);
            float sum = s.x + s.y;
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);
            if (qcol(lane) == 0)
                ((device float2 *)y)[t * (VOCAB / 16) + a.start / 16 + block.x] = float2(peak, sum);
            for (uint e = starts[t]; e < starts[t + 1]; ++e) {
                uint tok = tokens[e];
                // A lane owns columns c, c+1, c+8 and c+9.
                if ((tok & ~9u) == c) target[e] = z[(tok >> 3) & 1][tok & 1];
            }
        } else {
            for (ushort n = 0; n < qn; ++n) {
                float2 z = float2(acc[m * qn + n].thread_elements()[0], acc[m * qn + n].thread_elements()[1]);
                uint at = ((t + (op == 1 ? block.z * a.count : 0)) * a.output + c + n * 8) / 2;
                if (op == 2) {
                    uint dst = qpacked(t, (c + n * 8) / 2, a.output / 2);
                    ((device half *)y)[dst] = half(z.x / (1.f + fast::exp(-z.x)) * z.y);
                } else ((device float2 *)y)[at] = z;
            }
        }
    }
}

kernel void q35Finish(device const float2 *partial [[buffer(0)]], device const uint *starts [[buffer(1)]],
                      device float *target [[buffer(2)]], constant uint &tiles [[buffer(3)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 group[8];
    float hi = -INFINITY, total = 0;
    for (uint i = tid; i < tiles; i += 256) {
        float2 p = partial[t * tiles + i];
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
inline void qdeltaPrep(device const float4 *mixed, device const QNode *nodes,
                       device const float4 *conv, device const half4 *x,
                       device const float4 *ab, device const float *gate,
                       device float4 *qkv, device float2 *params, uint dim,
                       device const float4 *deltaConv, uint layer, uint prefixLen,
                       uint2 pos, uint lane) {
    uint h = pos.x, t = pos.y, j = h * 32 + lane, row = t;
    float4 q = 0, k = 0, v = 0;
    uint tailSteps = 0;
    for (; tailSteps < 4 && row != ROOT; ++tailSteps) {
        uint tap = tailSteps;
        uint src = row * 2048 + j, w = (3 - tap) * 1536 + j;
        q = fma(mixed[src], conv[w], q);
        k = fma(mixed[src + 512], conv[w + 512], k);
        v = fma(mixed[src + 1024], conv[w + 1024], v);
        row = nodes[row].parent;
    }
    // Cache slots are oldest first. Skip absent taps, including at a cold start.
    for (uint tap = tailSteps; tap < 4; ++tap) {
        uint back = tap - tailSteps;
        if (back < min(prefixLen, 3u)) {
            uint src = (layer * 3u + 2u - back) * 1536u + j, w = (3u - tap) * 1536u + j;
            q = fma(deltaConv[src], conv[w], q);
            k = fma(deltaConv[src + 512], conv[w + 512], k);
            v = fma(deltaConv[src + 1024], conv[w + 1024], v);
        }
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
        float4 a = float4(x[qpacked(t, c * 4, dim) / 4]);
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

kernel void q35DeltaPrep(device const float4 *mixed [[buffer(0)]],
                         device const QNode *nodes [[buffer(1)]],
                         device const float4 *conv [[buffer(2)]],
                         device const half4 *x [[buffer(3)]],
                         device const float4 *ab [[buffer(4)]],
                         device const float *gate [[buffer(5)]],
                         device float4 *qkv [[buffer(6)]],
                         device float2 *params [[buffer(7)]], constant uint &dim [[buffer(8)]],
                         uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    qdeltaPrep(mixed, nodes, conv, x, ab, gate, qkv, params, dim, nullptr, 0, 0, pos, lane);
}

// args = (hidden, delta layer, prefix length, 0).
kernel void q35DeltaPrepCached(device const float4 *mixed [[buffer(0)]],
                               device const QNode *nodes [[buffer(1)]],
                               device const float4 *conv [[buffer(2)]],
                               device const half4 *x [[buffer(3)]],
                               device const float4 *ab [[buffer(4)]],
                               device const float *gate [[buffer(5)]],
                               device float4 *qkv [[buffer(6)]],
                               device float2 *params [[buffer(7)]],
                               device const float4 *deltaConv [[buffer(8)]],
                               constant uint4 &args [[buffer(9)]],
                               uint2 pos [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    qdeltaPrep(mixed, nodes, conv, x, ab, gate, qkv, params, args.x, deltaConv, args.y, args.z, pos, lane);
}

// Exact factored recurrent checkpoint for a short branching prefill.
// S_i = decay_i (I - beta_i k_i k_i^T) S_parent + beta_i k_i v_i^T.
// To read q^T S_i, accumulate c v_i with c = beta_i q^T k_i, then
// replace q by decay_i (q - c k_i) and follow the parent. This keeps the
// live state in two float4 registers per lane, shares each ancestor's
// factors across branches and starts from a zero or cached root state.
// No triangular solve or copies of the 128x128 matrix are necessary.
inline void qdelta(device const float4 *qkv, device const float2 *params,
                   device const QNode *nodes, device const float4 *mixed,
                   device const float4 *gate, device half4 *result,
                   device const float4 *deltaState, uint layer, uint prefixLen,
                   uint2 pos, uint lane) {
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
    // The remaining query reads the shared prefix state once, after all tail factors.
    if (prefixLen > 0) {
        device const float4 *S = deltaState + (layer * 16u + h) * 128u * 32u;
        for (uint s = 0; s < 32; ++s) {
            float4 q4 = simd_shuffle(q, s);
            uint base = s * 4u * 32u + lane;
            y = fma(q4.x, S[base], y);
            y = fma(q4.y, S[base + 32u], y);
            y = fma(q4.z, S[base + 64u], y);
            y = fma(q4.w, S[base + 96u], y);
        }
    }
    float inv = rsqrt(simd_sum(dot(y, y)) / 128.f + 1e-6f);
    float4 z = mixed[t * 2048 + 1536 + h * 32 + lane];
    qstore(result, t, h * 128 + lane * 4, 2048, half4(y * inv * gate[8 + lane] * qsilu(z)));
}

kernel void q35Delta(device const float4 *qkv [[buffer(0)]], device const float2 *params [[buffer(1)]],
                     device const QNode *nodes [[buffer(2)]], device const float4 *mixed [[buffer(3)]],
                     device const float4 *gate [[buffer(4)]], device half4 *result [[buffer(5)]],
                     uint2 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    qdelta(qkv, params, nodes, mixed, gate, result, nullptr, 0, 0, pos, lane);
}

// args = (delta layer, prefix length, 0, 0).
kernel void q35DeltaCached(device const float4 *qkv [[buffer(0)]],
                           device const float2 *params [[buffer(1)]],
                           device const QNode *nodes [[buffer(2)]],
                           device const float4 *mixed [[buffer(3)]],
                           device const float4 *gate [[buffer(4)]],
                           device half4 *result [[buffer(5)]],
                           device const float4 *deltaState [[buffer(6)]],
                           constant uint4 &args [[buffer(7)]],
                           uint2 pos [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    qdelta(qkv, params, nodes, mixed, gate, result, deltaState, args.x, args.y, pos, lane);
}

// Advance only the linear chain of committed tokens at the start of the trie.
// args = (delta layer, prefix length, committed token count, 0).
kernel void q35DeltaCacheUpdate(device const float4 *qkv [[buffer(0)]],
                                device const float2 *params [[buffer(1)]],
                                device const float4 *mixed [[buffer(2)]],
                                device float4 *deltaState [[buffer(3)]],
                                device float4 *deltaConv [[buffer(4)]],
                                constant uint4 &args [[buffer(5)]],
                                uint h [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 partial_ks[8][32];
    device float4 *S = deltaState + (args.x * 16u + h) * 128u * 32u;
    uint row0 = sg * 16u, prefixLen = args.y, deltaL = args.z;
    float4 regS[16];
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 16; ++r)
        regS[r] = prefixLen ? S[(row0 + r) * 32u + lane] : float4(0);

    for (uint u = 0; u < deltaL; ++u) {
        uint at = (u * 16u + h) * 96u + lane;
        float4 k = qkv[at + 32u], v = qkv[at + 64u];
        float2 p = params[u * 16u + h];
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 16; ++r) regS[r] *= p.x;

        // Each group owns 16 key rows. Reduce k^T (decay * S) by value column.
        float4 localKS = 0;
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 4; ++g) {
            float4 k4 = simd_shuffle(k, sg * 4u + g);
            localKS = fma(k4.x, regS[g * 4], localKS);
            localKS = fma(k4.y, regS[g * 4 + 1], localKS);
            localKS = fma(k4.z, regS[g * 4 + 2], localKS);
            localKS = fma(k4.w, regS[g * 4 + 3], localKS);
        }
        partial_ks[sg][lane] = localKS;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 ks = partial_ks[0][lane];
        #pragma clang loop unroll(full)
        for (uint i = 1; i < 8; ++i) ks += partial_ks[i][lane];
        float4 dv = p.y * (v - ks);
        #pragma clang loop unroll(full)
        for (uint g = 0; g < 4; ++g) {
            float4 k4 = simd_shuffle(k, sg * 4u + g);
            regS[g * 4] = fma(k4.x, dv, regS[g * 4]);
            regS[g * 4 + 1] = fma(k4.y, dv, regS[g * 4 + 1]);
            regS[g * 4 + 2] = fma(k4.z, dv, regS[g * 4 + 2]);
            regS[g * 4 + 3] = fma(k4.w, dv, regS[g * 4 + 3]);
        }
        // All groups must finish reading partial_ks before the next token.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 16; ++r) S[(row0 + r) * 32u + lane] = regS[r];

    if (sg == 0) {
        uint j = h * 32u + lane;
        for (uint c = 0; c < 1536; c += 512) {
            device float4 *history = deltaConv + args.x * 3u * 1536u + j + c;
            float4 o0 = prefixLen ? history[0] : float4(0);
            float4 o1 = prefixLen ? history[1536] : float4(0);
            float4 o2 = prefixLen ? history[3072] : float4(0);
            #pragma clang loop unroll(full)
            for (uint slot = 0; slot < 3; ++slot) {
                uint back = 2u - slot;
                if (back < deltaL) {
                    history[slot * 1536u] = mixed[(deltaL - 1u - back) * 2048u + j + c];
                } else {
                    uint oldSlot = 2u - (back - deltaL);
                    history[slot * 1536u] = oldSlot == 0 ? o0 : oldSlot == 1 ? o1 : o2;
                }
            }
        }
    }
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

inline void qattend(device const float4 *kv, float4 q0, float4 q1,
                    thread float4 &y0, thread float4 &y1, thread float &total, thread float &peak) {
    float score = simd_sum(dot(q0, kv[0]) + dot(q1, kv[32])) * 0.0625f;
    float mx = max(peak, score);
    float a = fast::exp(peak - mx), b = fast::exp(score - mx);
    y0 = y0 * a + kv[128] * b;
    y1 = y1 * a + kv[160] * b;
    total = total * a + b;
    peak = mx;
}

inline void qgqa(device const float4 *mixed, device const QNode *nodes, device half4 *result,
                 device const float4 *gqaKV, uint4 args, uint2 pos, uint lane) {
    uint h = pos.x, t = pos.y;
    uint at = t * 1280 + h * 128 + lane;
    float4 q0 = mixed[at], q1 = mixed[at + 32];
    float4 y0 = 0, y1 = 0;
    float total = 0, peak = -INFINITY;
    for (uint row = t; row != ROOT; row = nodes[row].parent) {
        uint k = row * 1280 + 1024 + h / 4 * 64 + lane;
        qattend(mixed + k, q0, q1, y0, y1, total, peak);
    }
    // Continue the same reverse-order online softmax across the prefix boundary.
    for (uint p = args.y; p > 0u; ) {
        --p;
        uint k = (p * args.z + args.x) * 256u + (h / 4u) * 64u + lane;
        qattend(gqaKV + k, q0, q1, y0, y1, total, peak);
    }
    uint out = h * 256 + lane * 4;
    qstore(result, t, out, 2048, half4(y0 / total * qsigmoid(mixed[at + 64])));
    qstore(result, t, out + 128, 2048, half4(y1 / total * qsigmoid(mixed[at + 96])));
}

kernel void q35GQA(device const float4 *mixed [[buffer(0)]], device const QNode *nodes [[buffer(1)]],
                   device half4 *result [[buffer(2)]], uint2 pos [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
    qgqa(mixed, nodes, result, nullptr, uint4(0), pos, lane);
}

// args = (full layer, prefix length, full layer count, 0).
kernel void q35GQACached(device const float4 *mixed [[buffer(0)]],
                         device const QNode *nodes [[buffer(1)]],
                         device half4 *result [[buffer(2)]],
                         device const float4 *gqaKV [[buffer(3)]],
                         constant uint4 &args [[buffer(4)]],
                         uint2 pos [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    qgqa(mixed, nodes, result, gqaKV, args, pos, lane);
}

// Position-major storage keeps both rotated keys and both values together.
kernel void q35GQACacheWrite(device const float4 *mixed [[buffer(0)]],
                             device float4 *gqaKV [[buffer(1)]],
                             constant uint4 &args [[buffer(2)]],
                             uint u [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    gqaKV[((args.y + u) * args.z + args.x) * 256u + tid] = mixed[u * 1280u + 1024u + tid];
}

#ifdef QWEN35_VERIFY
kernel void q35Trace(device const float4 *x [[buffer(0)]], device float4 *y [[buffer(1)]],
                     device const float4 *partial [[buffer(2)]], constant uint2 &shape [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    float4 v = x[i];
    for (uint z = 0; z < shape.y; ++z) v += partial[shape.x * z + i];
    y[i] = v;
}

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
