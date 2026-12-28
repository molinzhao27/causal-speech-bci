# Vulkan compute shader contract

The [Rust Vulkan backend](../crates/bci-vulkan/src/) binds these GLSL 4.60
compute shaders. Names below omit the `.glsl` suffix. Keep dispatch dimensions,
specialization and descriptor layouts in sync with the Rust host and the
variant order in [build.rs](../crates/bci-vulkan/build.rs).

## Pipeline creation

Build each entry point as compute `main` with `glslc -std=460 -Werror
--target-env=vulkan1.3 --target-spv=spv1.5 -fshader-stage=compute`. Include the
shader directory. Exclude `common_*` from the entry list. Build `coopmat` only
when the compiler supports `GL_KHR_cooperative_matrix`. Compile `gemv_gemm`
again as `gemv_gemm_half_in` with `BCI_FP16_INPUT=1` and as
`gemv_gemm_half_out` with `BCI_FP16_OUTPUT=1`. Each entry gets all eight
variants. With cooperative matrix support this gives 15 × 8 modules.

| Variant index | Name | Preprocessor definitions, each set to 1 |
| --- | --- | --- |
| 0 | normal | none |
| 1 | forced | FORCE_VIRTUAL_SUBGROUP_16 |
| 2 | portable | PORTABLE_SHARED |
| 3 | portable16 | PORTABLE_SHARED, FORCE_VIRTUAL_SUBGROUP_16 |
| 4–7 | rte_normal, rte_forced, rte_portable, rte_portable16 | same as 0–3 plus BCI_FP16_RTE |

Select native shuffle only with compute shader shuffle support and
`computeFullSubgroups`. Request full subgroups when supported. Leave the
physical subgroup size to the driver. Use integer half conversion unless
`shaderRoundingModeRTEFloat16` and the runtime half probe both pass. Use
the RTE variant only for native half conversion. Cache pipelines by shader,
variant, OP, BITS, FUSION, local size and half conversion within the device.

| Specialization ID | Type | Meaning |
| --- | --- | --- |
| 0 | u32 | BITS, default 16, format defined per shader |
| 1 | u32 | FUSION, default 0 |
| 2 | u32 | OP, default 0 |
| 3 | u32 | local_size_x, set explicitly, Y and Z are 1 |
| 4 | VkBool32 | SOFTWARE_HALF, 1 selects integer RTE conversion |
| 5 | VkBool32 | NATIVE_HALF_MUL, only in the two compact FFN modules. Enable W8 half products after an exact probe. |

**The following pipelines require exactly 128 invocations in X.** All 128
invocations do useful work even with forced virtual subgroups. The Rust
host sets these overrides in [`Kernel::local_size`](../crates/bci-vulkan/src/context.rs).
“All” means that the size rule applies to every valid FUSION value for that OP.

| Shader | OP | FUSION |
| --- | --- | --- |
| gemv_gemm and both compact FFN variants | 1, 4 | all |
| sirloin_revision | 5 | all |
| sirloin_attention | 3 | all |
| fettuccine_unet | 4 | all |
| qwen35_projection | 1, 2, 3 | 0 only |
| qwen35_attention | 6 | all |

Use exactly one full physical subgroup for `coopmat`, including on
16-wide devices. Otherwise use `max(32, subgroupSize)`, a multiple of the physical width
at most 128. [Split-lane testing](../crates/bci-vulkan/src/context/device.rs)
requires full compute subgroups with shuffle support and width at most 64.
It uses `max(64, 2 × subgroupSize)`. `common_warp32` defines logical
lanes 0–31. Extra lanes mirror inputs, participate in barriers and never
own writes. XOR reductions use strides 1, 2, 4, 8, 16. Each crossing of a
physical or forced 16-lane boundary needs a write barrier and a read
barrier. With split lanes enabled on 32/64-wide shuffle devices
the owners are the first 16 lanes of each of two physical subgroups.
Limit workgroup storage to 16 KiB. The embedded SPIR-V test sums fixed
workgroup allocations. The largest module, `qwen35_projection`, uses
14,720 bytes. The cooperative tile uses 2,048 bytes.

## Buffers and dispatch notation

- Set 0 has eight single `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER` bindings numbered
  0–7. Bind at byte offset zero, supplying a valid dummy buffer for unused
  bindings. Data is `std430`, little endian, row major. FP32 and u32 are
  one word each. Packed halves are low half first. Dimensions and offsets
  count elements of the specified type. Use a word offset for a slab.
- Push `uint p[32]` at offset zero, 128 bytes, compute stage. Tables list
  words in order starting at zero. Zero unused words. `f(value)` denotes
  the FP32 bit pattern. `NONE` is `0xffffffff`. Booleans use 0/1.
- Grids count workgroups. Omitted components are 1. `ceil(a/b)` is integer
  round-up division. For `E(n)` set `g=ceil(n/32)`, `y=ceil(g/65535)`,
  then dispatch `(ceil(g/y),y)`. Skip empty grids. Flatten as
  `(groupY*numWorkGroups.x + groupX)*32 + lane`.
- Apply compute-write to compute-read/write barriers between dependent
  dispatches. Include indirect-command reads for search grids written by
  a shader. Publish transfer and compute writes to the host before waiting
  and invalidating non-coherent mapped ranges. Keep descriptors and every
  referenced buffer alive through the fence. A failed submission cannot
  publish stream counters or a partially advanced prefix.
- `common_math` supplies packed half operations, finite checks and GELU.
  `common_quant` reads the weight SSBO at binding 0. `common_project`
  shares the four-column vocabulary reduction between speech projections
  and search. `common_frontend`, `common_flash`, `common_search` and
  `common_tile` are detailed with their consumers below.

### Weight planes

Each shard contains its own codes for all rows, then all quantization
parameters, then optional speech biases (one half per row). Pad packed
columns up to 32. W16 stores half weights and has no scale plane. Speech
W8 has a signed byte per coefficient and a half2 per row with the scale
in the low half. Qwen W8 uses one half scale per 32 coefficients. W4/W6
store unsigned fields in a little-endian bit stream with one half2
(scale, offset) per 32 values. Decode to FP32, round the product or affine
FMA to half, then accumulate in FP32. Raw FP32 matrices have unpadded
columns. Limit weight slabs to the minimum of 128 MiB, the allocation
limit and the storage descriptor range. Convert legacy Qwen swizzled
strips to the same linear planes on upload. File lengths, tensor offsets
and positional reads are 64-bit, including 9B packs over 4 GiB. Shader
indices are local to a validated shard. Page both `vocab` and the
separate `lm_head` when present. Use `vocab` for embedding in either case.

## gemv_gemm

Bind 0 packed weights, 1 FP32 input, 2 FP32 result/residual, 3 u32 token
IDs, 4 FP32 positions, 5 u32 search control, **6 the same buffer as 1**
for aligned vec4 reads. Unaligned offsets and tails use scalar loads.
BITS is 4, 6, 8 or 16 for speech. FUSION is 0 plain, 1 add residual after
bias, 2 GELU, 3 round logits to half. The embedding uses FUSION 0.

Push `[K, shardRows, N, xOff, yOff, yStride, firstLocalRow, M,
firstShardToken, position, step]`. A shard covers M selected output rows
of K coefficients and N input vectors. Adjust `yOff` for each shard.
For embedding, `xOff` is the token index and `firstShardToken` is the
global vocabulary base. During a step use `control[8+t]` and
`control[26]+control[2]-1` in place of token and position.

| OP | Grid | Operation |
| --- | --- | --- |
| 0 | `(min(q,65535),ceil(N/4),ceil(q/65535))`, `q=ceil(M/4)` | Four output rows × up to four vectors per virtual warp. Preserve 8-column W4/W6 or 4-column W8/W16 stripes and XOR order. |
| 1 | `(ceil(M/64),ceil(N/64))` | 64 × 64 × 16 shared tile, 4 × 8 register block. |
| 2 | `(ceil(K/32),N)` | Embedding plus position. Visit each vocabulary shard. |
| 3 | `(ceil(M/32),ceil(N/4))` | Vocabulary, one output row per lane. |
| 4 | `(ceil(M/32),1)` | 32 × 16 × 32 shared tile for N ≤ 16, 2 × 2 register block. |
| 5 | `1` | Compact startup probe only, push `[count,packedSignedBytes]`. Store four half values per lane, then load and widen the stored values and their W8 products. |

Use OP 0 for Warp, including live draft verification, and Auto with N ≤ 4.
Use OP 4 for other projections with N ≤ 16, including TurnSearch steps at
beam 8 and 16. Use OP 1 above 16. The U-Net selects Tile even for short
inputs. Both tiles visit K in increasing order and zero-fill tails.
Vocabulary always uses OP 3.

### Optional compact speech FFN

`has_storage16` requires both `storageBuffer16BitAccess` and
`shaderFloat16`. Request the compact path with
`RuntimeConfig.enable_fp16_activations` or `BCI_VULKAN_FP16_ACTIVATIONS=1`.
Require native RTE and passing packed and typed conversion tests, including
signed zeros, ties and subnormals. A failed typed store/load test keeps
the FP32 path. A widened half product keeps the ordinary W8 dequantizer
while allowing compact storage. Device loss propagates to the caller.

Only the two typed modules declare `StorageBuffer16BitAccess`.
`gemv_gemm_half_out` writes GELU to binding 2 as `float16_t`.
`gemv_gemm_half_in` reads the same scratch through `float16_t` at 1
and `f16vec4` at 6. Offsets count elements in the bound type. The FFN
scratch takes two bytes per element, with one conversion between fc1
and fc2. Both projections accumulate in FP32. Residuals, LayerNorm,
attention inputs and output logits keep their original precision.

## sirloin_frontend and sirloin_revision

Both use `common_frontend`. Bind 0 FP32 input, 1 parameters (16-bit packed
or 32-bit floats according to BITS), 2 FP32 secondary input, 3 FP32 output,
4 FP32 history or saved features, 5 u32 channel permutation, 6 u32 frame
validity, 7 u32 status. FUSION 0. C denotes channels, T frames, D model
width, H heads, L head width. Use BITS 16 unless overridden.

| Shader and OP | Push | Grid | Operation |
| --- | --- | --- | --- |
| both 0 | `[C,T,f(alpha)]` | `ceil(C/32)` | Seven-tap smoothing and causal prior. Live history holds six samples and the prior per channel. Revision starts at zero. BITS 16 or 32. |
| both 1 | `[C,T]` | `(C,ceil(T/4))` | Permuted 128-channel day affine with bias at 2. BITS 16 or 32. |
| both 2 | `[C,T,dilation,mode]` | `(ceil(C/32),live ? 1 : T)` | Three tap-major windows. Mode 0 direct, 1 even samples, 2 concatenate skip and input, 3 concatenate skip and repeated input. Live history is `2*dilation*C` floats. |
| frontend 3 | `[C,gelu,xOff,yOff]` | `T` | Frame/LayerNorm, scale then bias, epsilon 1e-5. |
| frontend 4 | `[T*D,singleGelu,saveElements,saveOff,positionOff,yOff]` | `E(T*D)` | Save the first saveElements post-GELU values at saveOff before adding half-rounded position and mode from 2. Write the positioned entry at yOff. |
| frontend 5 | `[classes,blankID,yOff,statusOff]` | `T` | FP32 nonblank to 3. Put half blank probability in bits 0–15 and blank winner in bit 16 at 7. Ties favor lower ID. |
| frontend 6 | `[D,0,deltaOff,yOff,residualOff]` | `T` | Add the biased FP32 delta at 0 to the FP32 residual at 4 in place and write LayerNorm at 3. Scale and bias at 1 match OP 3. |
| revision 3, 4 | `[validElements,sinkElements,singleGelu,totalElements,savedOff]` | `E(totalElements)` | Fresh (3) or saved (4) entry. Add FP32 prefix, position and mode from 2. Zero the padded suffix. |
| revision 5 | `[D,T,64]` | `(H,ceil(T/16))` | Bidirectional tiled attention. Input `[T,3,D]` in Q,K,V order. Output `[T,D]`. |
| revision 6 | `[D,T,L]` | `(H,T)` | Generic bidirectional attention for L other than 64. |

For frontend OP 6, `D` is a multiple of four, at most 2,048. Lane `l` retains
quartets starting at `4*l + 128*i` through both FP32 moment reductions.
Use OP 3 for other widths. The projection writes its biased delta into
retired QKV scratch. The fused dispatch reads each delta and residual once,
updates the residual at `residualOff + deltaOff + t*D` and writes the
normalized row at `yOff + t*D`. The projection and norm still take two
dispatches. This removes the separate global reads of the updated row
for variance and affine output. In the last decoder layer, after the
self-KV append, Warp uses `residualOff` to skip prompt-only rows for the
remaining projections, cross-attention and FFN.

`common_flash` processes 16 queries against 16 keys per FP32 softmax
update. Each group cooperatively loads 256 vec4 keys and 256 vec4 values.
Each adjacent team of eight lanes owns one query. Teams use XOR 1, 2, 4
or shared reductions on portable and narrower devices. Mask before taking
the maximum. An invisible partition has zero mass and an all-zero numerator.

### Deferred gate arrivals

Preserve the causal preprocessing history, U-Net and CTC for every
arrival. With the adapter tap, append positioned entries at
`yOff=pending*D` and defer the full encoder and decoder cross projections.
With the encoder tap, run the causal encoder and append hidden rows
instead. Both use a 144-row FP32 device buffer. The optional Pass-2
frontend save is independent of this buffer and survives a wake.

At reset, a single gate-only call can rebuild 1–144 bins of preroll in
one submission. Later calls accept 1–16 bins. Pad the U-Net to a whole
quantum with invalid frames. For live OP 2 above 16 rows, read taps
directly from the channel halo or input and refresh the halo after all
its windows have been written. Keep decimated per-quantum levels below
16 rows on the portable projection kernel when batching. Return all
unpadded CTC rows and winners in chronological order. Reserve to the
same quantum boundary as a sequence of individual arrivals.

Call `finish_gate_encode` before a full arrival, probe or search. Submit
one batch for the pending projections. Combine complete 16-row quanta
in tiled projections and process a partial final quantum separately
within that submission to retain the original kernel and rounding order.
Expose only the final arrival's hidden rows to probes. A repeated finish
with no pending rows costs zero submissions. If another gate packet
arrives after all 144 rows are filled, drain the block in that packet's
submission before reusing the storage. This preserves earlier causal
history on arbitrarily long streams. A failed wait requires reset.

## fettuccine_unet

Bind 0 FP32 input, 1 parameter words, 2 FP32 bias or skip, 3 FP32 output,
4 FP32 gain, 5 u32 channel permutation, 6 u32 validity. BITS 16 and FUSION 0
are defaults. OP 0 and 1 read raw FP32 parameters irrespective of BITS.

| OP | Push | Grid | Operation |
| --- | --- | --- | --- |
| 0 | `[C,block128,hasGain,hasBias,ignoreValidity]` | `(C,T)` | Dense or permuted block pre-adapter. |
| 1 | `[C,T]` | `(ceil(C/32),T)` | Masked 13-tap Gaussian. |
| 2 | `[C,T,outT]` | `(ceil(C/32),outT)` | Adaptive average pooling for long inputs, otherwise copy and right-pad. |
| 3 | `[C,T,hasSkip,inputT]` | `(ceil(C/32),T)` | Centered windows with right zero padding on ascent. |
| 4 | `[C,T,G,f(epsilon),gelu]` | `G` | One 128-thread group per normalization group, `G=gcd(C,8)`. Scale then bias as packed halves. FP32 mean, centered variance and optional GELU. |
| 5 | `[C]` | `(ceil(C/32),floor(T/2))` | Two-frame max pooling. |

## sirloin_attention

Bind 0 FP32 input, 1 u32 KV slab, 2 u32 ancestry, 3 FP32 output, 4 u32
search control, 5 FP32 split scratch. FUSION 0. Push the following words.

| Words | Values |
| --- | --- |
| 0–4 | `D, H, capacity, slots, sink` |
| 5–8 | `start, visibleEnd, reservedEnd, kind` with absolute exclusive ends |
| 9–14 | `inputOff, inputPitch, outputOff, bankWidth, ancestryStride, layerWordOff` |
| 15–19 | `count, skip, firstQuery, span, parts` for OP 3 and 4 |

Kinds 0 prompt, 1 decoder step, 2 causal encoder and 3 cross-attention.
The query stride is D for cross and 3D otherwise. KV rows use order
`[ringPosition,slot,2*H,headWords]`, all K heads followed by all V heads.
Pin positions below sink. Wrap positions beyond capacity by
`sink + (t-sink) % (capacity-sink)`. A step uses slot `groupY` on append
and reads ancestor slots for the current control bank on attend.

| BITS | Words per head of L elements | Encoding |
| --- | --- | --- |
| 32 | L | FP32 |
| 16 | ceil(L/2) | Packed half |
| 8 | ceil(L/4)+1 | Signed Q8 bytes then low half scale |
| 9 | 17 | L=64, Q8 bytes then two half scales for the two halves of the head |
| 11 | 23 | L=64, biased Q11 codes, 16 low-byte words, six words of contiguous high 3-bit fields, low half scale |

| OP | Grid | Operation |
| --- | --- | --- |
| 0 | `(2*H,count)` | Append K and V from inputOff plus row × inputPitch. |
| 1 | `(H,count)` | Prompt, decoder step or generic head width. |
| 2 | `(2*H,count)` | Unpack slot zero to `[count,2,D]` in quartets with a scalar tail. |
| 3 | `(H,1,parts)` | Tiled encoder/cross attention, L=64. Write final values directly when parts=1. |
| 4 | `(H,min(16,count-firstQuery))` | Merge partitions in increasing order when parts>1. |

Reserve the full arrival but expose only valid keys. Use
`skip=max(0,reservedEnd-capacity)` and `keys=visibleEnd-skip`. Logical key i
maps to i for pinned sinks and i+skip elsewhere. For L=64 and one slot,
allocate up to `min(64,ceil(capacity/128))` partitions subject to the slab
limit. With no scratch use one. Set `span=max(128,align16(ceil(keys/maxParts)))`
and `parts=ceil(keys/span)` independently of the query count. Iterate
firstQuery by 16, synchronizing OP 3 and 4 before reusing the scratch.
Scratch is `[parts,H,16,68]` floats with peak and mass at 0–1, two spare
words and the unnormalized 64 values at 4–67.

For a batched causal encoder layer, append and attend **one quantum at
a time**, with its own visible end, reserved end and partition count.
At row r, append with `inputOff=(3*r+1)*D` and `inputPitch=3*D`.
Attend with `inputOff=3*r*D` and `outputOff=r*D` for both generic and
tiled heads. A later quantum cannot overwrite still-visible keys.
Split cross-cache appends at the unpinned ring capacity so two invocations
never write the same physical row.

## Qwen3.5 graph and incremental state

| Base model | Layers | Hidden | FF | Delta Q/K heads | Delta V heads | GQA Q/KV | Output weights |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tiny validation | 2 | 64 | 128 | 16 | 16 | 8/2 | vocab |
| 0.8B | 24 | 1024 | 3584 | 16 | 16 | 8/2 | vocab |
| 2B | 24 | 2048 | 6144 | 16 | 16 | 8/2 | vocab |
| 4B | 32 | 2560 | 9216 | 16 | 32 | 16/4 | vocab |
| 9B | 32 | 4096 | 12288 | 16 | 32 | 16/4 | lm_head |

The base models use 248,320 vocabulary rows and repeat three DeltaNet
layers followed by one full-attention layer. The tiny pack uses 320 rows
and one of each layer. Check every packed extent and any explicit head
counts or tying flags before upload. Match the manifest to one row of
the table. Delta heads have 128 channels and GQA heads have 256.

A trie node is `uvec4(token,parent,absolutePosition,0)`. Parent is a
tail-local node index or NONE at the cached boundary. Assign parents
before children. N is the number of prediction nodes (≤4096), R the
number of gathered rows, D hidden width (≤4096), P the prefix length,
A the number of nodes being committed and F the number of full-attention
layers. Prediction positions are 0–255. A final scored token can be at
index 256. The first A nodes must be a single common chain. Ordinary
scoring omits the final input token as a node. Prefill includes it.

Deduplicate edges by (parent, target ID). Store the gathered node indices
once each, and group outgoing targets into `tokens[starts[r]..starts[r+1]]`.
If an edge starts at the previous boundary, append virtual node index N at
the end of the gather. The virtual node has a residual but no projection
partials. A batch may consist solely of this boundary row.

### qwen35_projection

Bind 0 weights or FP32 norm scale, 1 input words, 2 output words, 3 u32
gather or edge starts, 4 FP32 partial words or u32 target IDs, 5 FP32
target logits/log probabilities. Weights use BITS 4, 6, 8 or 16. Unless
specified, use FUSION 0 and BITS 16. For dense products let K be columns,
M the local shard rows, W full output width, S splits, B input row base,
J first row in this dispatch and U rows covered by this dispatch.
K is divisible by 32, M by 4 and vocabulary shards by 32.

| OP | Push | Grid | Operation |
| --- | --- | --- | --- |
| 0 | `[D,M,N,shardBase]` | `N` | Embed nodes at 1 into FP32 residual at 2. Visit only shards whose IDs occur in the trie. |
| 1 | `[K,M,N,shardBase,W,B,S,J]` | product grid | Linear, packed half input to FP32 `[S,N,W]`. |
| 2 | same | product grid | Adjacent gate/up pairs, packed half `SiLU(gate)*up` at 2, W/2 values per row. S=1. |
| 3 | same, with N the current gather chunk size | product grid | Full vocabulary LSE. S=1, B is the first global gathered row, W is vocabulary size. |
| 4 | `[W/16,B]` | chunk size | Merge LSE pairs from 1, subtract log normalizers from 5 via starts at 3. |
| 5 | `[D,gatherFlag,S,N]` | `gatherFlag ? R : N` | Fold partials at 4 into FP32 residual at 1, normalize with epsilon 1e-6 and output packed halves at 2. S=0 for no partials. Gather indices at 3. |
| 6 | `[D,N]` | `D/32` | Copy the saved boundary residual at 1 to row N of 2. |
| 7 | `[D,A-1,S,N]` | `D/32` | Fold row A−1 of 1 and partials at 4 into the new saved residual at 2. |

For OP 5 use FUSION 0 through D=2048 and FUSION 1 above it. The first
pass folds and accumulates all columns in the same lane order. Store up
to 2,048 values in existing tile scratch. After the reduction and barrier,
each owning lane rereads only its overflow pairs, folds in the same order
and writes the residual and normalized halves. Gather indices are unique.
No extra workgroup allocation is needed at D=4096.

A 4096-node wide mixed projection would use 192 MiB. If the adapter's
storage-buffer range is smaller, recursively split at a gathered-row
boundary. Retain all ancestors of the selected rows and remap their
parent links in order. Each predicting row keeps all of its target edges.
Evaluate the later rows first with A=0, then the first rows with the
requested advance. This retains one copy of the mutable prefix and lets
every batch read it before any append. Concatenate scores in the original
row order before indexing candidate paths.

For OP 1–3, use **FUSION 0** for N>8. Grid
`(ceil(M/64),ceil(U/32),S)`. `common_tile` stages 64×32 weights and 32×32
activations with a one-float bank pad. A 128-thread group computes a 64×32
tile in 4×4 register blocks. For N≤8 use **FUSION 1** and a virtual warp.
Grid `(ceil(M/32),ceil(U/4),S)` for OP 1 and 3, or
`(ceil(M/128),ceil(U/4),1)` for OP 2. For both paths visit
`base=32*groupZ`, advance by `32*S` and FMA all 32 elements in order
(four successive components per load). S=8 only for the attention-output
and FF-down projections at D=1024. Add split residuals in increasing Z.
Preserve the full N stride between Z planes when slicing a dispatch.

OP 3 writes pairs (maximum, sum of exponentials relative to maximum) at 2
with shape `[chunk,W/16,2]`. Reduce consecutive 16-token blocks, with the
same pairwise reduction tree in both kernels. Gather target logits at 5
using starts at 3 and tokens at 4. Each shard writes distinct tiles and
only the targets in its vocabulary range. Visit **every** shard, then
publish all writes with one barrier before OP 4. The host groups adjacent
512-row pages into shards of up to 16,384
rows for D≥1024, or 512 otherwise. Use the actual shard extent to locate
scale planes. Keep the LSE scratch until the merge. No full logits buffer
is needed. Limit vocabulary work to 64 gathered rows per chunk and
transformer slices to at most 128 rows. Slice projections at multiples of
32 rows using a budget of 2^30 scalar products per heavy dispatch. A
64-row gather with a 16,384 × 2048 shard uses J=0 and J=32 for the two
dispatches, both with N=64.

### olmo2

One virtual warp per workgroup. Bindings 0–6 are FP32 residual or mixed
QKV, FP32 branch, FP32 gain, packed half output, uint4 nodes, FP32 RoPE
table and FP32 KV. Push words 0 and 1 carry layer and cached length.
The RoPE table has 256 rows of 64 cosines followed by 64 sines.
KV uses [position, layer, K/V, head, coordinate] with 16 layers, 16 heads
and 128 coordinates. Only the first advancing chain is committed.

| OP | Grid X × Y | Operation |
| --- | --- | --- |
| 0 | nodes × 1 | Pack the embedding without normalization |
| 1 | nodes × 1 | Add a post-normalized branch and pack the new residual |
| 2 | 2 × nodes | Normalize Q and K separately over 2048 channels, then rotate half-pairs |
| 3 | 16 × nodes | Traverse ancestors followed by cached KV in reverse time |
| 4 | 32 × advance | Copy K and V into the prefix |

Use ordered `qwen35_projection` products, including alternating gate/up
rows, with a separate W8 output head. Final gather and boundary save have
zero pending residual splits. OLMo-2 allocates no DeltaNet state.

### qwen35_attention

Use BITS 16. FUSION 0 specializes the original tiny/0.8B/2B strides.
FUSION 1 reads the wide geometry from the same pushes. Bind 0 FP32
mixed projection, 1 trie nodes,
2 FP32 coefficients or persistent state, 3 packed half activations,
4 FP32 auxiliary weights or RoPE, 5 FP32 gates, 6 FP32 factors,
7 FP32 factor parameters and optional convolution history. Use separate
zero-based layer ordinals L for DeltaNet layers and G for GQA layers.
For OP 1, 5 and 6, X is the number of DeltaNet layers in the default
position-major factor cache. Use X=0 for a stateless call or the dense
layout described below. Keep X constant during a turn.

Let V denote DeltaNet value heads, K DeltaNet key heads, Q GQA query
heads and H GQA KV heads. In **floats**, the convolution width is
`C=(2*K+V)*128` (6144 or 8192), the attention output width
`O=128*V=256*Q`, the Delta mixed width `M=C+O` (8192 or 12288) and
the GQA mixed width `W=512*(Q+H)` (5120 or 10240). The table gives
the leading push words. Complete each push as follows.

- For Delta OP 0, 1, 4, 5, 6 and 7, pad the first four words with
  zero and put `[V,K,C/4,M/4,O/4,4096*V]` at words 4–9.
- For GQA OP 2, 3, 8 and 9, put `[Q,H,64,W/4,O/4]` at words 3–7.
  The 64 is the 256-channel head width in vec4s.

| OP | Push | Grid | Binding details and operation |
| --- | --- | --- | --- |
| 0, 4 | `[D,L,P]` | `(V,N)` | DeltaPrep. Convolution filters at 2, packed normalized input at 3, A/B at 4, gates at 5. Write Q/K/V at 6 and decay/update at 7. OP 4 continues short ancestor chains with the newest cached taps. |
| 1, 5 | `[L,P,X]` | `(V,N)` | Reverse rank-one update over tail ancestors. OP 5 continues from the cached root at 2 using prior factors, or the dense matrix when X=0 and P≥64. Apply gated RMSNorm and write packed output at 3. Use L=0 for the single-layer compact workspace. |
| 2 | `[G,P,F]` | `(Q+H,N)` | Normalize and rotate Q and K heads in place at 0. Q/K scales at 2 and FP32 `[256,64]` cosine/sine table at 4. Rotate the first 64 of 256 dimensions at the absolute position, base 1e7. |
| 3, 8 | `[G,P,F]` | `(Q,N)` | GQA over ancestors, newest first. OP 8 continues the same online softmax over positions P−1 through 0 from 2. Apply sigmoid gates. Output packed halves at 3. |
| 6 | `[L,P,A,X]` | `(V,2)` | DeltaAdvance. Append A factors at 2. When X=0 and P+A≥64, each 128-thread group updates 64 value columns of one head in forward token order. Read current factors at 6/7 and previous compact factors at 4 only on transition. |
| 7 | `[L,P,A]` | `C/128` | ConvAdvance. Keep the last three rows of the unfiltered Q/K/V from 0 at the end of 7, oldest first, zero left padding. |
| 9 | `[G,P,F]` | `(4*H,A)` | GQAAdvance. Append K and V from rotated projection 0 to positions P…P+A−1 at 2. |

- Delta mixed rows store Q, K, V and gate in order. Value head h uses
  Q/K head `floor(h/(V/K))` after filtering. A/B has 2V rows, and the
  gate vector has 2V coefficients followed by 128 RMS scales. Expanded
  factors are `[N,V,3,128]` floats. Parameters are `[N,V,2]` floats.
  For sessions reserve the first `4096*V*2` floats of 7 for these
  parameters, followed by `[deltaLayers,3,C]` floats of history. Each rank-one
  update record is 65 FP32 vec4s in order, 32 K, 32 V and one
  (decay, beta, 0, 0).
- **Default, X=deltaLayers.** State at 2 has shape `[capacity,X,V,65]`
  in vec4s. Grow on demand to the next capacity in 16, 32, 64, 128, 192,
  256 and copy the first `P*X*V*65*16` bytes to the new buffer.
  The record index for zero-based position i and head h is
  `(i*X+L)*V+h`. Iterate from P−1 to 0 after processing the tail to
  preserve the stateless FMA order. OP 6 appends at positions P…P+A−1.
  Leave binding 4 unused for OP 5 and OP 6.
- **Exact compact, X=1.** Set `BCI_VULKAN_QWEN_COMPACT_CACHE=1` before
  creating a session. This layout also applies when the largest
  chronological factor buffer exceeds the descriptor range. Save
  `[deltaLayers,256,D]` packed FP16 inputs immediately after the pre-norm.
  For P>0, stage this layer's P inputs in the unused attention output
  buffer. Rerun its input projection and OP 0 on a linear prefix chain.
  OP 6 with `[0,0,P,1]` rebuilds one layer of chronological factors.
  Run the ordinary tail OP 4 with the actual convolution layer index,
  then OP 5 with `[0,P,1]`. Only the original normalized inputs, OP 7
  convolution history, GQA KV and boundary residual persist across calls.
  This trades additional projections for bit-exact scores. For 4B/9B the
  input cache is 30/48 MiB plus one 8.125 MiB factor buffer, compared
  with 195 MiB of chronological factors at 256 positions. Reserve mixed,
  factor and attention scratch for the larger of P and N.
- **Legacy dense, X=0.** Set `BCI_VK_QWEN_COMPACT_STATE=1` at Cargo build
  time. The explicit runtime exact compact switch takes precedence.
  State at 2 is `[deltaLayers,V,4096]` vec4s. For P≤63 the first
  `65*P` vec4s in each head hold the same chronological records.
  For P≥64 the same bytes hold a 128×128 FP32 matrix in key-major,
  value-minor order. This changes floating-point association.
  **When 0<P≤63 and P+A≥64**, after OP 5 and before OP 6, copy exactly
  one layer (`B=V*65536` bytes) of binding 2 from offset `L*B` into a temporary
  buffer at offset zero. Bind that separate buffer at 4 for OP 6.
  It lets both workgroups read the old factors while overwriting binding
  2. Reuse it across layers after synchronization. When P=0 and A≥64,
  OP 6 starts directly from a zero matrix.
- GQA mixed rows have Q interleaved (query, gate) pairs followed by
  H K and H V heads. Four adjacent queries share one KV head. Persistent
  KV is FP32 `[capacity,F,2,H,256]` in position, layer, K/V, head, column order.
  Start at 64 positions and grow to the next multiple of 64 up to 256.
  Copy the first `P*F*H*512` floats before replacing the buffer.
- At P=0 choose OP 0/1 or 2/3. At P>0 choose OP 4/5 or 2/8. For A>0
  advance *after* the tail reads the previous state and before recycling
  that layer's scratch. Process layers sequentially and split submissions
  at layer boundaries. For a virtual row, projection OP 6 precedes OP 7.
  Both precede final gather normalization.
- A session owns its state, history, KV and final D-float residual. Retain
  prefix IDs and committed token likelihoods. Tokenize all committed words
  except the last, joined by single spaces without suffix, or just the
  format prefix for zero/one words. Require exact BPE prefix agreement,
  including a shared terminal, and never advance through the final scored
  token. A format change, divergence or invalidated state rebuilds the
  prefix. Invalidate before mutating state and publish only after all waits
  and score checks succeed. Memoize ordered texts, format, suffix and
  question mode. A hit with no further advance performs no GPU submission.
- Conversation prefill accepts up to two prior turns, each at most 4,096
  bytes. Use one BOS, the formatted nonblank prior turns without BOS, then
  the current prompt without BOS. Insert a newline after each prior turn
  except for SentPeriod, which already begins with one. Keep the newest
  128 history tokens and trim the oldest further if required to fit the
  longest active path in 257 tokens. Score only the current body and
  suffix. A changed history length invalidates the prefix and memo.
  Within-turn edits preserve history. Reset clears it.
- With question scoring and suffixes enabled, branch at the final body
  node to `.` and `?` for SentPeriod or `."` and `?"` for SpokenPrompt.
  Tokenize each suffix separately. A one-token alternative adds a target
  edge without a transformer row. Return the higher path sum and its
  token scores, keeping the period on ties. RawLower is unchanged.

## Search and teacher scoring

`common_search` binds the u32 control buffer at 7 for both search shaders.
The header is 32 words. Initialize active count [1] to 1, best rank [6]
to negative infinity, prefix [26] to the actual prompt length and other
words to zero. Status [0] is running (0), stopped (1) or failed (2).
Word [2] counts consumed steps, [3–4] select the completed length and
bank, [5] is the best terminal length, [7] counts accepted draft tokens
and [8–23] hold next IDs. Word [24] holds the live terminal count.
Store FP32 `pow(i+1,0.2)` penalties at `32+i` for each cache position.
Set `gridBase=32+cache+32`. The last 32 words before gridBase hold eight
terminal lengths, eight terminal ranks and sixteen live scores in order.
Store up to 64 indirect `(x,y,z)` triples there and the used count at [28].
Use the first prompt directly, then indirect dispatch. Zero all used
triples on halt. Cap slices at four steps and read the actual step counter
before the next slice. Ancestry has two banks of `beam*cache` u32 slots.

For an active non-flush arrival of 1–16 bins, record the frontend, causal
encoder, cross-KV, CTC and first live search slice in one command buffer.
Use the pending visible count and reserve a full 16-bin quantum even on a
partial arrival. A timestamp between stages separates their GPU durations
without an intermediate fence. Publish stream counters only after both
results are readable. A failure after submission requires reset. Flushes
retain separate stages. A zero budget still submits the encoder work.

When `beam_draft` is enabled, verify up to `min(15,budget-1)` proposed
tokens after the prompt in a single greedy prefill. Read predictions in
order through the first mismatch or terminal and resume from the accepted
path. Keep Warp projection order independent of proposal count. Wider
beams ignore proposals because a slot-zero match cannot determine the
other paths, terminal ranking or captured candidates. Capture can be
enabled for a second search on the same encoded arrival and disabled
again for the next greedy search. Every search starts with a fresh count.

### sirloin_classifier

For OP 0–2 bind 0 packed vocabulary, 1 FP32 activations or logits, 2 u32
eligibility mask (bit 0 ordinary, bit 1 initial), 3 tile candidates,
4 raw scores, 5 row candidates, 6 forced target IDs, 7 control. The
candidate stride is 34 words `[peak,sum,ids[16],scores[16]]`. Allocate
`3*capacity` raw words plus `3*tiles*64` extra words for live Beam-3
rounded tie scores. `tiles=ceil(vocab/128)`, capacity covers the maximum
rows in a dispatch. WAIT is NONE for offline search.

Push `[vocab,eos,wait,beam,tiles,final,first,budget,cache,forced,D,
inputRow,shardBase,shardRows,targetBase,verified,gridBase,countOrCapture]`.
For OP 3 and 4 rebind 0 proposed tokens, 4 path pairs, 5 row candidates,
6 ancestry, 7 control. In this phase word 17 is the capture flag.

| OP | Grid | Operation |
| --- | --- | --- |
| 0 | `(ceil(shardRows/128),ceil(count/4))` | Fused vocabulary reduction per shard. Use weight BITS and FUSION 3 for live or 0 for offline. |
| 1 | `(tiles,count)` | Reduce supplied logits directly. |
| 2 | `count` | Merge tiles. Preserve suppressed logits in the denominator. Forced output is in row `targetBase+b`, word 0. |
| 3 | `1` | Advance live beams. Optional Beam-3, Beam-5 or Beam-8 capture, no verified proposal. |
| 4 | `1` | Advance a verified greedy draft, 1–16 verified rows. |

Use BITS 16 and FUSION 0 unless specified. Paths are
`[2*beam+terminalSlots,cache,2]` (token, FP32 log probability). Use
`beam` terminal slots for live widths 3, 5 and 8 and one otherwise.
On capture, insert completed hypotheses by descending length-penalized
rank, retain earlier ties, and continue until the last retained terminal bounds
the best possible live score or the budget is reached. The independent
winner may end at budget. Each captured acoustic sum includes the final
WAIT/EOS log probability and excludes the committed words.

### turn_search

Use BITS 16 and FUSION 0 unless specified. For OP 0–2 push
`[vocab,eos,beam,tiles,prefix,cache,budget,gridBase]` where beam is 8 or
16 and `tiles=ceil(vocab/128)` ≤512. Each row has 50 words
`[eos,rawEOS,lp[16],rawLP[16],ids[16]]`. Use control at 7.

| OP | Grid | Bindings and operation |
| --- | --- | --- |
| 0 | `(tiles,count)` | 0 FP32 logits, 1 masks, 2 six-word statistics per tile, 3 rows. Compute raw and eligible normalizers. |
| 1 | `count` | Same bindings. Merge candidates, retaining raw and normalized scores. |
| 2 | `1` | 1 ancestry, 2 five-word history per step and lane (terminal rank, raw EOS, raw edge, token, parent), 3 rows, 4 scores (16 live and 16 terminal ranks). |

For OP 3–6 push `[vocab,eos,0,tiles,prefix,stride,0,0,D,treeBase,
firstEdge,headWidth,shardBase,shardRows,treeCount,start]` with
`tiles=ceil(vocab/32)`. Populate just the fields used by the operation.
Tree nodes are u32 token/position pairs.

| OP | Grid | Bindings and operation |
| --- | --- | --- |
| 3 | `(ceil(D/32),treeCount)` | 0 vocabulary (weight BITS), 1 nodes, 4 positions, 5 FP32 embeddings. |
| 4 | `(heads,treeCount)` | 0 FP32 QKV, 1 nodes, 2 ancestors with row stride, 5 attention output. |
| 5 | `(ceil(shardRows/32),ceil(sliceRows/4))` | 0 vocabulary (weight BITS), 1 mask, 2 LSE pairs, 4 FP32 input, 5 selected logits, 6 targets. Project up to 16 rows per submission and visit every shard. |
| 6 | `treeEdges` | 2 LSE pairs, 5 selected logits in place, 6 edge parents. Normalize after all projections. |

The causal source, same-weights bidirectional Pass-2 source and ILME
background have separate KV stores. A revision search can rebuild its
source from raw spikes or reuse the saved frontend when the day and
visible extent agree. Run Beam-8 or Beam-16 on the revision source.
Use the same teacher graph for each source and preserve the supplied
path order, splitting unions into batches of at most 16 paths. A new
arrival or a reset invalidates the previous revision source.

## coopmat

Request with `RuntimeConfig.enable_coopmat` (`--coopmat`, off by default).
The device must expose the KHR extension, Vulkan memory model, native RTE,
half storage and arithmetic, and a nonsaturating subgroup-scope 16 × 16 × 16
FP16 × FP16 → FP32 multiply-add in the compute stage. Select only native
full-subgroup mode. Before enabling inference, run both production OPs
with W16, W8 and W4. Check an offset input, 17 tokens, sentinel columns,
split-K planes, speech bias and in-place residuals against exact dyadic
products. Unsupported hardware, missing compiler support or a failed
probe retains the existing projection kernels.

Bindings are 0 packed weight shard, 1 input, 2 output. Use one physical
subgroup per 16-token × 16-column tile. Require at least 16 input rows
and multiples of 16 for K and selected output columns. Zero-fill token
tails, keep every lane in both barriers and mask the final writes. Each
tile stages the activations and transposed weight rows in two 256-half
arrays and stores its accumulator in a 256-float tile. This opt-in mode
rounds speech inputs to half and permits hardware matrix reduction order.

| OP | Push and grid | Operation |
| --- | --- | --- |
| 0 | `[K,shardRows,N,shardBase,W,inputRow,S,start]`, `(shardRows/16,ceil(active/16),S)` | Qwen in/out/down. Read packed halves. Write FP32 at `(z*N+t)*W+shardBase+c` for global token `t`. |
| 1 | `[K,shardRows,N,xOff,yOff,yStride,firstLocalRow,M,activation]`, `(M/16,ceil(N/16))` | Speech Auto/Tile. Apply bias then FUSION 0 plain, 1 add FP32 residual, or 2 GELU. Activation 0 uses FP32, 1 consumes packed halves, 2 emits packed GELU pairs. |

Qwen retains its original 32-coefficient stripes starting at `32*z`
and advancing by `32*S` with S = 1 or 8. Keep the global plane stride
through sliced dispatches and fold planes in the original order. SwiGLU
and vocabulary use their existing kernels. Compact speech offsets and
output strides must be pair-aligned. Keep the ordinary path for W6,
misaligned extents, Warp (including speculative verification), vocabulary
and rounded logits.

The host-only test build defines `BCI_COOPMAT_REFERENCE` to substitute
a scalar FP32 tile product for the KHR instruction. This exercises both
dispatchers, the partial token tile, split-K slicing at 128 rows and the
speech epilogues on hosts without the extension. The reference module
is never embedded in a runtime. KHR execution still needs a capable GPU.

## Probe entry points

Use FUSION 0. OP defaults to 0 and is ignored by these probes. The
rounding test may use OP 1 as a distinct pipeline cache key. The compact
activation and cooperative probes use the production modules above.

| Shader | Push and grid | Bindings and result |
| --- | --- | --- |
| warp_test | Empty, one group per 32 inputs | 0 FP32 inputs, 1 nine FP32 values per input (sum, min, max, XOR 16, broadcast 19, first lane ≥17, empty ballot, forced flag, physical subgroup ID or −1). |
| round_test | `[pairCount]`, `ceil(pairCount/32)` | 0 vec2 inputs, 1 uvec4 per pair (packed half, two rounded FP32 bit patterns, finite flags). Exercise specialization 4. |

Run the [workspace tests and synthetic replay](../README.md).
For Vulkan replay, set `BCI_VULKAN_VALIDATION=1` to enable Khronos
synchronization validation. Add `BCI_VULKAN_FORCE_SPLIT_LANE=1` for the
split-lane check or `BCI_VULKAN_FORCE_VIRTUAL_SUBGROUP_16=1` for the
virtual-16 path. Use `BCI_VULKAN_FORCE_PORTABLE=1` and
`BCI_VULKAN_FORCE_SOFTWARE_HALF=1` to exercise the two fallbacks.
Keep `--val-only` on every replay.

For paired latency measurements, run the release library test
`paired_live_replay_and_compact_activation_parity` with
`--test-threads=1 --nocapture` and `BCI_VULKAN_BENCH=1`. Optionally set
`BCI_VULKAN_BENCH_PACK` to an exported validation architecture stub
containing `pack/` and `trial_0.f32`. Use a pack with at least two
generated tokens. The test alternates order, discards two warmup pairs
and prints 51-pair medians for wall and GPU time. The active-arrival
measurements time the second 16-bin chunk after one untimed quantum.

For idle and wake timing, run `paired_gate_idle_and_batched_wake` with
`BCI_VULKAN_GATE_BENCH_PACKS` containing validation Small fixture paths
separated by the platform path separator. Each fixture supplies `pack/`
and `fp16/trial_0.f32`. The test alternates normal and deferred streams,
checks identical packed caches, CTC, hidden rows, logits and Beam-3
output, and times a fresh 144-bin preroll separately. It discards two
warmup rounds before collecting 99 paired arrivals per tap.

The release test `packed_qwen_geometry_and_fresh_prefix_scores` accepts
additional packed model directories in `BCI_VULKAN_GEOMETRY_PACKS`.
The in-tree wide geometry tests exercise nonuniform weights, untied
classification, the adjacent repeated Delta keys, all four GQA KV heads
and all three incremental layouts across the 64-token transition.
