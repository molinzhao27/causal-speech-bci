#ifndef BCI_WARP32
#define BCI_WARP32
#ifndef FORCE_VIRTUAL_SUBGROUP_16
#define FORCE_VIRTUAL_SUBGROUP_16 0
#endif
#ifndef PORTABLE_SHARED
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#endif
#ifdef BCI_FP16_RTE
#extension GL_EXT_spirv_intrinsics : require
// SPIR-V RoundingModeRTE capability and execution mode, Float16.
spirv_execution_mode(capabilities = [4467], 4462, 16);
#endif

// One logical warp per workgroup. On a wider device we launch a full
// physical subgroup, mirror lanes above 31 for uniform barriers, and allow
// only the first 32 to commit writes. Never request a subgroup size.
layout(local_size_x_id=3, local_size_y=1, local_size_z=1) in;
layout(constant_id=0) const uint BITS=16;
layout(constant_id=1) const uint FUSION=0;
layout(constant_id=2) const uint OP=0;
layout(push_constant, std430) uniform Arguments { uint p[32]; };
const uint NONE=0xffffffffu;
#define NEG_INF uintBitsToFloat(0xff800000u)
#define groupX gl_WorkGroupID.x
#define groupY gl_WorkGroupID.y
#define groupZ gl_WorkGroupID.z
#ifdef PORTABLE_SHARED
#define localIndex gl_LocalInvocationIndex
#else
// Native shuffle variants are used only with computeFullSubgroups.
#if FORCE_VIRTUAL_SUBGROUP_16
// In the wide test each physical subgroup owns just its first 16 lanes.
// The others mirror those lanes and must reach the same barriers.
#define splitLanes (gl_SubgroupSize>=32u && gl_WorkGroupSize.x==2u*gl_SubgroupSize)
#define localIndex (splitLanes ? (gl_SubgroupInvocationID/16u)*32u+gl_SubgroupID*16u+(gl_SubgroupInvocationID&15u) \
                               : gl_SubgroupID*gl_SubgroupSize+gl_SubgroupInvocationID)
#else
#define localIndex (gl_SubgroupID*gl_SubgroupSize+gl_SubgroupInvocationID)
#endif
#endif
#define lane (localIndex & 31u)
#define owner (localIndex < 32u)
#define leader (localIndex == 0u)
#define element (groupX*32u + lane)
#define linearElement ((groupY*gl_NumWorkGroups.x+groupX)*32u+lane)

#ifndef BCI_NO_WARP_OPERATIONS
// Scratch is disjoint between the two simulated 16-wide subgroups. A read
// must finish before another call can recycle the same slot.
shared uint warp32_data[32];
uint warp32_route(uint value, uint source) {
    source &= 31u;
#ifdef PORTABLE_SHARED
    if (owner) warp32_data[lane]=value;
    barrier();
#if FORCE_VIRTUAL_SUBGROUP_16
    uint col=source&15u, bank=source>>4;
    uint result=warp32_data[bank*16u+col];
#else
    uint result=warp32_data[source];
#endif
    barrier();
    return result;
#else
    uint limit=FORCE_VIRTUAL_SUBGROUP_16!=0 ? min(16u,gl_SubgroupSize) : min(32u,gl_SubgroupSize);
    uint physical=gl_SubgroupInvocationID;
    uint src=(physical & ~(limit-1u)) | (source & (limit-1u));
    uint localValue=subgroupShuffle(value,src);
    if (limit==32u) return localValue;
    // All lanes reach both barriers, even when their own source is local.
    if (owner) warp32_data[lane]=value;
    barrier();
    uint result=((source^lane)<limit) ? localValue : warp32_data[source];
    barrier();
    return result;
#endif
}
uint warp32_xor(uint x, uint bit) {
#ifndef PORTABLE_SHARED
    // The stride is uniform. Only a cross-subgroup exchange needs shared
    // storage and two barriers (one such exchange on a 16-wide GPU).
    uint limit=FORCE_VIRTUAL_SUBGROUP_16!=0 ? min(16u,gl_SubgroupSize) : min(32u,gl_SubgroupSize);
    if(bit<limit) return subgroupShuffleXor(x,bit);
#endif
    if(owner) warp32_data[lane]=x;
    barrier();
    uint result=warp32_data[lane^bit];
    barrier();
    return result;
}
float warp32_xor(float x, uint bit) { return uintBitsToFloat(warp32_xor(floatBitsToUint(x),bit)); }
uint warp32_broadcast(uint x, uint src) { return warp32_route(x,src); }
float warp32_broadcast(float x, uint src) { return uintBitsToFloat(warp32_route(floatBitsToUint(x),src)); }
float warp32_sum(float x) {
    precise float v=x;
    for (uint k=1u;k<32u;k*=2u) v=v+warp32_xor(v,k);
    return v;
}
float warp32_max(float x) {
    for (uint k=1u;k<32u;k*=2u) x=max(x,warp32_xor(x,k));
    return x;
}
float warp32_min(float x) {
    for (uint k=1u;k<32u;k*=2u) x=min(x,warp32_xor(x,k));
    return x;
}
uint warp32_min(uint x) {
    for (uint k=1u;k<32u;k*=2u) x=min(x,warp32_xor(x,k));
    return x;
}
// Equivalent to findLSB(ballot(predicate)) within the virtual warp.
// No physical lane index is ever used as a bit shift.
uint warp32_ballot_first(bool predicate) { return warp32_min(predicate ? lane : NONE); }
#endif
#endif
