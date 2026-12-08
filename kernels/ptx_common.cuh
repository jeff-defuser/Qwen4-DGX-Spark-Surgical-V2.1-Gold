#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace qwen4_ptx {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    uint32_t bits = static_cast<uint32_t>(e) << 23;
    return __uint_as_float(bits);
}

// Bit-exact FP8_E4M3x4 (packed uint32_t) -> BF16x4 (two packed uint32_t)
// Verified 0 mismatches across all 254 non-NaN E4M3 codes (incl. subnormals & -0).
__device__ __forceinline__ void fp8x4_to_bf16x4(uint32_t w4, uint32_t& b01, uint32_t& b23) {
    uint32_t v0, v1;
    asm("prmt.b32 %0, %1, 0, 0x1404;" : "=r"(v0) : "r"(w4));
    asm("prmt.b32 %0, %1, 0, 0x3424;" : "=r"(v1) : "r"(w4));
    uint32_t r0 = (v0 & 0x80008000u) | ((v0 & 0x7F007F00u) >> 4);
    uint32_t r1 = (v1 & 0x80008000u) | ((v1 & 0x7F007F00u) >> 4);
    const uint32_t scale_bits = 0x7B807B80u; // 2^120 in bf16x2
    __nv_bfloat162 s = *reinterpret_cast<const __nv_bfloat162*>(&scale_bits);
    __nv_bfloat162 o0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r0), s);
    __nv_bfloat162 o1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&r1), s);
    b01 = *reinterpret_cast<uint32_t*>(&o0);
    b23 = *reinterpret_cast<uint32_t*>(&o1);
}

// Hardware sm_121a 2x FP8_E4M3 -> 2x FP16 (`cvt.rn.f16x2.e4m3x2`)
__device__ __forceinline__ uint32_t fp8x2_to_f16x2_raw(uint16_t raw2) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw2));
    return h2;
}

// Hardware sm_121a 8x FP8_E4M3 (uint2) -> 8x FP16 (uint4) lossless unpack
__device__ __forceinline__ uint4 fp8x8_to_f16x8_raw(uint2 raw8) {
    uint4 out;
    out.x = fp8x2_to_f16x2_raw(static_cast<uint16_t>(raw8.x & 0xFFFFu));
    out.y = fp8x2_to_f16x2_raw(static_cast<uint16_t>(raw8.x >> 16));
    out.z = fp8x2_to_f16x2_raw(static_cast<uint16_t>(raw8.y & 0xFFFFu));
    out.w = fp8x2_to_f16x2_raw(static_cast<uint16_t>(raw8.y >> 16));
    return out;
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    uint32_t addr = __cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)
    );
}

__device__ __forceinline__ uint4 ld_global_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_global_cs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    return pol;
}

__device__ __forceinline__ void cp_async_cg_16(void* dst_smem, const void* src_global) {
    uint32_t dst = __cvta_generic_to_shared(dst_smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src_global));
}

__device__ __forceinline__ void cp_async_cg_16_evict(void* dst_smem, const void* src_global, uint64_t pol) {
    uint32_t dst = __cvta_generic_to_shared(dst_smem);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(src_global), "l"(pol));
}

// Bank-conflict-free SMEM swizzles (verified by Z3 I5):
// - 64B rows for ldmatrix.x4:
__device__ __forceinline__ int swiz64_ldm(int row, int col16) {
    return (col16 ^ ((row >> 1) & 3)) << 4;
}
// - 128B rows for ldmatrix.x4:
__device__ __forceinline__ int swiz128_ldm(int row, int col16) {
    return (col16 ^ (row & 7)) << 4;
}
// - 128B rows for uint4 loads (group_id=lane>>2, tid=lane&3 -> 0 conflicts):
__device__ __forceinline__ int swiz128_u4(int row, int col16) {
    return (col16 ^ (((row & 1) << 2) | ((row >> 1) & 3))) << 4;
}

} // namespace qwen4_ptx
