/* O1: Small-M (M=1..255) W8A16 Tensor Core MoE for Blackwell sm_121a.
 * Adapted from spark-qwen4-native/src/kernels/gemm/moe_w8a16.cu with:
 *   - Explicit topk_ids < 0 || topk_ids >= E bounds guards (zero .item() syncs)
 *   - Direct int32/int64 topk_ids support (zero cast kernel)
 *   - Bank-conflict-free swiz128_u4 SMEM layout (verified by Z3 I5)
 *   - L2::evict_first cache hints on streaming W13/W2 weight loads
 *
 * MIT License - Copyright (c) 2026 sfxnz.
 */
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include "ptx_common.cuh"

namespace {

using namespace qwen4_ptx;

constexpr int kMaxTopK  = 16;
constexpr int kHidden   = 2048;
constexpr int kMoeInter = 512;

template <typename IdxT>
__global__ void moe_w8a16_m1_w13_kernel(
    const __nv_bfloat16* __restrict__ X,       // [2048]
    const uint8_t* __restrict__ W13,           // [E, 1024, 2048]
    const float* __restrict__ S13,             // [E, 8, 16]
    const IdxT* __restrict__ topk_ids,         // [8]
    __nv_bfloat16* __restrict__ w13_out,       // [8, 1024]
    int E)
{
    constexpr int WARPS = 4;
    constexpr int BN = WARPS * 16; // 64
    constexpr int K = kHidden;     // 2048
    constexpr int K_BLOCKS = K >> 7; // 16
    constexpr int N_W13 = 2 * kMoeInter; // 1024

    const int k_slot = blockIdx.x;
    const int64_t expert_id = static_cast<int64_t>(topk_ids[k_slot]);
    if (expert_id < 0 || expert_id >= E) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int r4 = lane >> 3;
    const int c8 = lane & 7;

    const int n_block = blockIdx.y * BN;
    const int warp_n0 = n_block + warp_id * 16;
    const int n_row0 = warp_n0 + group_id;
    const int n_row1 = n_row0 + 8;

    const uint8_t* W_exp = W13 + static_cast<size_t>(expert_id) * N_W13 * K;
    const float* S_exp = S13 + static_cast<size_t>(expert_id) * 8 * K_BLOCKS;
    const int n_scale_idx = warp_n0 >> 7;
    const uint64_t evict_pol = make_evict_first_policy();

    __shared__ __align__(128) uint8_t smem_w[2][WARPS][16][128];
    __shared__ __align__(128) __nv_bfloat16 smem_x[2][128];

    auto issue_stage = [&](int kb, int wst, int xst) {
        const int k_base = kb << 7;
        if (threadIdx.x < 16) {
            int ck = threadIdx.x << 3;
            uint32_t dst = __cvta_generic_to_shared(&smem_x[xst][ck]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                :: "r"(dst), "l"(&X[k_base + ck]));
        }
        __syncwarp();
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int lr = ri * 4 + r4;
            int gr = warp_n0 + lr;
            cp_async_cg_16_evict(
                &smem_w[wst][warp_id][lr][swiz128_u4(lr, c8)],
                &W_exp[static_cast<size_t>(gr) * K + k_base + (c8 << 4)],
                evict_pol);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    issue_stage(0, 0, 0);
    float acc0 = 0.0f, acc2 = 0.0f;

    for (int kb = 0; kb < K_BLOCKS; ++kb) {
        const int wst = kb & 1;
        const int xst = kb & 1;
        if (kb + 1 < K_BLOCKS) {
            issue_stage(kb + 1, wst ^ 1, xst ^ 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_all;\n");
        }
        __syncthreads();

        const float scale = __ldg(&S_exp[n_scale_idx * K_BLOCKS + kb]);
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col16 = half * 4 + tid;
            const int kh = col16 << 4;
            uint4 w0 = *reinterpret_cast<const uint4*>(&smem_w[wst][warp_id][group_id][swiz128_u4(group_id, col16)]);
            uint4 w1 = *reinterpret_cast<const uint4*>(&smem_w[wst][warp_id][group_id + 8][swiz128_u4(group_id + 8, col16)]);
            uint32_t w0_u[4] = {w0.x, w0.y, w0.z, w0.w};
            uint32_t w1_u[4] = {w1.x, w1.y, w1.z, w1.w};

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a2, a1, a3;
                fp8x4_to_bf16x4(w0_u[s], a0, a2);
                fp8x4_to_bf16x4(w1_u[s], a1, a3);
                uint2 xv = (group_id == 0) ? *reinterpret_cast<const uint2*>(&smem_x[xst][kh + s * 4]) : make_uint2(0, 0);
                mma_m16n8k16_bf16(b0, b1, b2, b3, a0, a1, a2, a3, xv.x, xv.y, b0, b1, b2, b3);
            }
        }
        acc0 = fmaf(b0, scale, acc0);
        acc2 = fmaf(b2, scale, acc2);
        __syncthreads();
    }

    if (tid == 0) {
        w13_out[k_slot * N_W13 + n_row0] = __float2bfloat16_rn(acc0);
        w13_out[k_slot * N_W13 + n_row1] = __float2bfloat16_rn(acc2);
    }
}

template <typename IdxT>
__global__ void moe_w8a16_m1_silu_down_kernel(
    const __nv_bfloat16* __restrict__ w13_in,  // [8, 1024]
    const uint8_t* __restrict__ W2,            // [E, 2048, 512]
    const float* __restrict__ S2,              // [E, 16, 4]
    const IdxT* __restrict__ topk_ids,         // [8]
    __nv_bfloat16* __restrict__ down_out,      // [8, 2048]
    int E)
{
    constexpr int WARPS = 4;
    constexpr int BN = WARPS * 16; // 64
    constexpr int K = kMoeInter;   // 512
    constexpr int K_BLOCKS = K >> 7; // 4
    constexpr int N = kHidden;     // 2048

    const int k_slot = blockIdx.x;
    const int64_t expert_id = static_cast<int64_t>(topk_ids[k_slot]);
    if (expert_id < 0 || expert_id >= E) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int r4 = lane >> 3;
    const int c8 = lane & 7;

    const int n_block = blockIdx.y * BN;
    const int warp_n0 = n_block + warp_id * 16;
    const int n_row0 = warp_n0 + group_id;
    const int n_row1 = n_row0 + 8;

    const uint8_t* W_exp = W2 + static_cast<size_t>(expert_id) * N * K;
    const float* S_exp = S2 + static_cast<size_t>(expert_id) * 16 * K_BLOCKS;
    const int n_scale_idx = warp_n0 >> 7;
    const uint64_t evict_pol = make_evict_first_policy();

    __shared__ __align__(128) uint8_t smem_w[2][WARPS][16][128];
    __shared__ __align__(128) __nv_bfloat16 smem_x[512];

    {
        const size_t row_base = static_cast<size_t>(k_slot) * (2 * K);
        uint2 gv = *reinterpret_cast<const uint2*>(&w13_in[row_base + threadIdx.x * 4]);
        uint2 uv = *reinterpret_cast<const uint2*>(&w13_in[row_base + K + threadIdx.x * 4]);
        float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.x));
        float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gv.y));
        float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.x));
        float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uv.y));
        __nv_bfloat162 o0 = __floats2bfloat162_rn(silu_f32(g0.x) * u0.x, silu_f32(g0.y) * u0.y);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(silu_f32(g1.x) * u1.x, silu_f32(g1.y) * u1.y);
        uint2 ov;
        ov.x = *reinterpret_cast<uint32_t*>(&o0);
        ov.y = *reinterpret_cast<uint32_t*>(&o1);
        *reinterpret_cast<uint2*>(&smem_x[threadIdx.x * 4]) = ov;
    }

    auto issue_w = [&](int kb, int st) {
        const int k_base = kb << 7;
        __syncwarp();
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int lr = ri * 4 + r4;
            int gr = warp_n0 + lr;
            cp_async_cg_16_evict(
                &smem_w[st][warp_id][lr][swiz128_u4(lr, c8)],
                &W_exp[static_cast<size_t>(gr) * K + k_base + (c8 << 4)],
                evict_pol);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    issue_w(0, 0);
    float acc0 = 0.0f, acc2 = 0.0f;

    for (int kb = 0; kb < K_BLOCKS; ++kb) {
        const int st = kb & 1;
        if (kb + 1 < K_BLOCKS) {
            issue_w(kb + 1, st ^ 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_all;\n");
        }
        __syncthreads();

        const float scale = __ldg(&S_exp[n_scale_idx * K_BLOCKS + kb]);
        const int k_base = kb << 7;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col16 = half * 4 + tid;
            const int kh = k_base + (col16 << 4);
            uint4 w0 = *reinterpret_cast<const uint4*>(&smem_w[st][warp_id][group_id][swiz128_u4(group_id, col16)]);
            uint4 w1 = *reinterpret_cast<const uint4*>(&smem_w[st][warp_id][group_id + 8][swiz128_u4(group_id + 8, col16)]);
            uint32_t w0_u[4] = {w0.x, w0.y, w0.z, w0.w};
            uint32_t w1_u[4] = {w1.x, w1.y, w1.z, w1.w};

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a2, a1, a3;
                fp8x4_to_bf16x4(w0_u[s], a0, a2);
                fp8x4_to_bf16x4(w1_u[s], a1, a3);
                uint2 xv = (group_id == 0) ? *reinterpret_cast<const uint2*>(&smem_x[kh + s * 4]) : make_uint2(0, 0);
                mma_m16n8k16_bf16(b0, b1, b2, b3, a0, a1, a2, a3, xv.x, xv.y, b0, b1, b2, b3);
            }
        }
        acc0 = fmaf(b0, scale, acc0);
        acc2 = fmaf(b2, scale, acc2);
    }

    if (tid == 0) {
        down_out[k_slot * N + n_row0] = __float2bfloat16_rn(acc0);
        down_out[k_slot * N + n_row1] = __float2bfloat16_rn(acc2);
    }
}

template <typename IdxT, int TOP_K_CONST>
__global__ void moe_m1_reduce_kernel(
    const __nv_bfloat16* __restrict__ down_m1,      // [top_k, 2048]
    const IdxT* __restrict__ topk_ids,              // [top_k]
    const float* __restrict__ topk_weights,         // [top_k]
    __nv_bfloat16* __restrict__ out_bf16,           // [2048]
    int E,
    int top_k)
{
    const int d8 = threadIdx.x * 8; // 256 threads * 8 = 2048
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if constexpr (TOP_K_CONST > 0) {
        #pragma unroll
        for (int k = 0; k < TOP_K_CONST; ++k) {
            const int64_t eid = static_cast<int64_t>(topk_ids[k]);
            if (eid < 0 || eid >= E) continue;
            const float w = topk_weights[k];
            uint4 v = *reinterpret_cast<const uint4*>(&down_m1[static_cast<size_t>(k) * kHidden + d8]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                acc[2 * j]     = fmaf(f.x, w, acc[2 * j]);
                acc[2 * j + 1] = fmaf(f.y, w, acc[2 * j + 1]);
            }
        }
    } else {
        for (int k = 0; k < top_k; ++k) {
            const int64_t eid = static_cast<int64_t>(topk_ids[k]);
            if (eid < 0 || eid >= E) continue;
            const float w = topk_weights[k];
            uint4 v = *reinterpret_cast<const uint4*>(&down_m1[static_cast<size_t>(k) * kHidden + d8]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                acc[2 * j]     = fmaf(f.x, w, acc[2 * j]);
                acc[2 * j + 1] = fmaf(f.y, w, acc[2 * j + 1]);
            }
        }
    }

    uint4 ov;
    ov.x = pack_bf16x2_rn(acc[0], acc[1]);
    ov.y = pack_bf16x2_rn(acc[2], acc[3]);
    ov.z = pack_bf16x2_rn(acc[4], acc[5]);
    ov.w = pack_bf16x2_rn(acc[6], acc[7]);
    *reinterpret_cast<uint4*>(&out_bf16[d8]) = ov;
}

template <int BM, typename IdxT>
__global__ void moe_group_small_m_kernel(
    const IdxT* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ sorted_token_ids,
    float* __restrict__ sorted_weights,
    int32_t* __restrict__ tile_expert_id,
    int32_t* __restrict__ tile_m_start,
    int32_t* __restrict__ tile_m_len,
    int32_t* __restrict__ d_num_tiles,
    int32_t num_pairs,
    int E)
{
    const int tid = threadIdx.x;
    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_offsets[257];
    __shared__ int32_t s_cursor[256];
    __shared__ int32_t s_tile_base[257];

    s_counts[tid] = 0;
    __syncthreads();

    for (int p = tid; p < num_pairs; p += 256) {
        int64_t e = static_cast<int64_t>(topk_ids[p]);
        if (e >= 0 && e < E) {
            atomicAdd(&s_counts[static_cast<int32_t>(e)], 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t off = 0;
        int32_t tbase = 0;
        for (int e = 0; e < E; ++e) {
            int32_t c = s_counts[e];
            s_offsets[e] = off;
            s_cursor[e] = off;
            s_tile_base[e] = tbase;
            off += c;
            tbase += (c + BM - 1) / BM;
        }
        s_offsets[E] = off;
        s_tile_base[E] = tbase;
        d_num_tiles[0] = tbase;
    }
    __syncthreads();

    for (int p = tid; p < num_pairs; p += 256) {
        int64_t e = static_cast<int64_t>(topk_ids[p]);
        if (e >= 0 && e < E) {
            int32_t pos = atomicAdd(&s_cursor[static_cast<int32_t>(e)], 1);
            sorted_token_ids[pos] = p;
            sorted_weights[pos] = topk_weights[p];
        }
    }

    if (tid < E) {
        int32_t c = s_counts[tid];
        int32_t n_tiles = (c + BM - 1) / BM;
        int32_t base_t = s_tile_base[tid];
        int32_t base_p = s_offsets[tid];
        for (int t = 0; t < n_tiles; ++t) {
            tile_expert_id[base_t + t] = tid;
            tile_m_start[base_t + t] = base_p + t * BM;
            tile_m_len[base_t + t] = min(BM, c - t * BM);
        }
    }
}

template <int BM_MAX, int TOP_K_CONST>
__global__ void moe_w8a16_w13_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W13,
    const float* __restrict__ S13,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ tile_expert_id,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ w13_out,
    int top_k)
{
    const int tile_idx = blockIdx.x;
    if (tile_idx >= d_num_tiles[0]) return;

    constexpr int WARPS = 4;
    constexpr int BN = WARPS * 16;
    constexpr int N = 2 * kMoeInter;
    constexpr int K = kHidden;
    constexpr int K_BLOCKS = K >> 7;
    constexpr int MAX_MT = BM_MAX / 8;

    const int expert_id = tile_expert_id[tile_idx];
    const int m_start = tile_m_start[tile_idx];
    const int valid_m = tile_m_len[tile_idx];
    const int active_mt = (valid_m + 7) >> 3;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int r4 = lane >> 3;
    const int c8 = lane & 7;

    const int n_block = blockIdx.y * BN;
    const int warp_n0 = n_block + warp_id * 16;
    const int n_row0 = warp_n0 + group_id;
    const int n_row1 = n_row0 + 8;

    const uint8_t* W_exp = W13 + static_cast<size_t>(expert_id) * N * K;
    const float* S_exp = S13 + static_cast<size_t>(expert_id) * 8 * K_BLOCKS;
    const int n_scale_idx = warp_n0 >> 7;
    const uint64_t evict_pol = make_evict_first_policy();

    __shared__ int32_t s_tok[BM_MAX];
    if (threadIdx.x < valid_m) {
        const int32_t pair_id = sorted_token_ids[m_start + threadIdx.x];
        if constexpr (TOP_K_CONST > 0) {
            s_tok[threadIdx.x] = static_cast<int32_t>(
                static_cast<uint32_t>(pair_id) / static_cast<uint32_t>(TOP_K_CONST));
        } else {
            s_tok[threadIdx.x] = pair_id / top_k;
        }
    }
    __syncthreads();

    __shared__ __align__(128) uint8_t smem_w[2][WARPS][16][128];
    __shared__ __align__(128) __nv_bfloat16 smem_x[3][BM_MAX][136];

    float acc[MAX_MT][4];
    #pragma unroll
    for (int mt = 0; mt < MAX_MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    auto issue_stage = [&](int kb, int wst, int xst) {
        const int k_base = kb << 7;
        #pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) {
            if (mt < active_mt) {
                int rm = mt * 8 + (threadIdx.x >> 4);
                int ck = (threadIdx.x & 15) << 3;
                if (rm < valid_m) {
                    uint32_t dst = __cvta_generic_to_shared(&smem_x[xst][rm][ck]);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                        :: "r"(dst), "l"(&X[static_cast<size_t>(s_tok[rm]) * K + k_base + ck]));
                } else {
                    *reinterpret_cast<uint4*>(&smem_x[xst][rm][ck]) = make_uint4(0, 0, 0, 0);
                }
            }
        }
        __syncwarp();
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int lr = ri * 4 + r4;
            cp_async_cg_16_evict(
                &smem_w[wst][warp_id][lr][swiz128_u4(lr, c8)],
                &W_exp[static_cast<size_t>(warp_n0 + lr) * K + k_base + (c8 << 4)],
                evict_pol);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    issue_stage(0, 0, 0);
    for (int kb = 0; kb < K_BLOCKS; ++kb) {
        const int wst = kb & 1;
        const int xst = kb % 3;
        if (kb + 1 < K_BLOCKS) {
            issue_stage(kb + 1, wst ^ 1, (kb + 1) % 3);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_all;\n");
        }
        __syncthreads();

        const float scale = __ldg(&S_exp[n_scale_idx * K_BLOCKS + kb]);
        float blk[MAX_MT][4];
        #pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) blk[mt][0] = blk[mt][1] = blk[mt][2] = blk[mt][3] = 0.0f;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col16 = half * 4 + tid;
            const int kh = col16 << 4;
            uint4 w0 = *reinterpret_cast<const uint4*>(&smem_w[wst][warp_id][group_id][swiz128_u4(group_id, col16)]);
            uint4 w1 = *reinterpret_cast<const uint4*>(&smem_w[wst][warp_id][group_id + 8][swiz128_u4(group_id + 8, col16)]);
            uint32_t w0_u[4] = {w0.x, w0.y, w0.z, w0.w};
            uint32_t w1_u[4] = {w1.x, w1.y, w1.z, w1.w};

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a2, a1, a3;
                fp8x4_to_bf16x4(w0_u[s], a0, a2);
                fp8x4_to_bf16x4(w1_u[s], a1, a3);
                #pragma unroll
                for (int mt = 0; mt < MAX_MT; ++mt) {
                    if (mt < active_mt) {
                        uint2 xv = *reinterpret_cast<const uint2*>(&smem_x[xst][mt * 8 + group_id][kh + s * 4]);
                        mma_m16n8k16_bf16(blk[mt][0], blk[mt][1], blk[mt][2], blk[mt][3],
                                          a0, a1, a2, a3, xv.x, xv.y,
                                          blk[mt][0], blk[mt][1], blk[mt][2], blk[mt][3]);
                    }
                }
            }
        }
        #pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) {
            if (mt < active_mt) {
                acc[mt][0] = fmaf(blk[mt][0], scale, acc[mt][0]);
                acc[mt][1] = fmaf(blk[mt][1], scale, acc[mt][1]);
                acc[mt][2] = fmaf(blk[mt][2], scale, acc[mt][2]);
                acc[mt][3] = fmaf(blk[mt][3], scale, acc[mt][3]);
            }
        }
    }

    #pragma unroll
    for (int mt = 0; mt < MAX_MT; ++mt) {
        if (mt < active_mt) {
            const int lm0 = mt * 8 + 2 * tid;
            const int lm1 = lm0 + 1;
            if (lm0 < valid_m) {
                w13_out[static_cast<size_t>(m_start + lm0) * N + n_row0] = __float2bfloat16_rn(acc[mt][0]);
                w13_out[static_cast<size_t>(m_start + lm0) * N + n_row1] = __float2bfloat16_rn(acc[mt][2]);
            }
            if (lm1 < valid_m) {
                w13_out[static_cast<size_t>(m_start + lm1) * N + n_row0] = __float2bfloat16_rn(acc[mt][1]);
                w13_out[static_cast<size_t>(m_start + lm1) * N + n_row1] = __float2bfloat16_rn(acc[mt][3]);
            }
        }
    }
}

template <int BM_MAX, int PAIR_STRIDE>
__global__ void moe_w8a16_silu_down_chunk_kernel(
    const __nv_bfloat16* __restrict__ w13_in,
    const uint8_t* __restrict__ W2,
    const float* __restrict__ S2,
    const int32_t* __restrict__ sorted_pair_ids,
    const int32_t* __restrict__ tile_expert_id,
    const int32_t* __restrict__ tile_m_start,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    __nv_bfloat16* __restrict__ pair_out, // [M * 8, 512]
    int n_base)
{
    const int tile_idx = blockIdx.x;
    if (tile_idx >= d_num_tiles[0]) return;

    constexpr int WARPS = 4;
    constexpr int BN = WARPS * 16;
    constexpr int N = kHidden;
    constexpr int K = kMoeInter;
    constexpr int K_BLOCKS = K >> 7;
    constexpr int MAX_MT = BM_MAX / 8;

    const int expert_id = tile_expert_id[tile_idx];
    const int m_start = tile_m_start[tile_idx];
    const int valid_m = tile_m_len[tile_idx];
    const int active_mt = (valid_m + 7) >> 3;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int r4 = lane >> 3;
    const int c8 = lane & 7;

    const int n_block = n_base + blockIdx.y * BN;
    const int warp_n0 = n_block + warp_id * 16;
    const int n_row0 = warp_n0 + group_id;
    const int n_row1 = n_row0 + 8;

    const uint8_t* W_exp = W2 + static_cast<size_t>(expert_id) * N * K;
    const float* S_exp = S2 + static_cast<size_t>(expert_id) * 16 * K_BLOCKS;
    const int n_scale_idx = warp_n0 >> 7;
    const uint64_t evict_pol = make_evict_first_policy();

    __shared__ __align__(128) uint8_t smem_w[2][WARPS][16][128];
    __shared__ __align__(128) __nv_bfloat16 smem_x[3][BM_MAX][136];

    float acc[MAX_MT][4];
    #pragma unroll
    for (int mt = 0; mt < MAX_MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    auto issue_w = [&](int kb, int wst) {
        const int k_base = kb << 7;
        __syncwarp();
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int lr = ri * 4 + r4;
            cp_async_cg_16_evict(
                &smem_w[wst][warp_id][lr][swiz128_u4(lr, c8)],
                &W_exp[static_cast<size_t>(warp_n0 + lr) * K + k_base + (c8 << 4)],
                evict_pol);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto load_x_silu = [&](int kb, int xst) {
        const int k_base = kb << 7;
        #pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) {
            if (mt < active_mt) {
                int rm = mt * 8 + (threadIdx.x >> 4);
                int ck = (threadIdx.x & 15) << 3;
                if (rm < valid_m) {
                    const size_t row_off = static_cast<size_t>(m_start + rm) * (2 * K);
                    uint4 gv = *reinterpret_cast<const uint4*>(&w13_in[row_off + k_base + ck]);
                    uint4 uv = *reinterpret_cast<const uint4*>(&w13_in[row_off + K + k_base + ck]);
                    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
                    const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&uv);
                    uint4 ov;
                    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 gf = __bfloat1622float2(gb[j]);
                        float2 uf = __bfloat1622float2(ub[j]);
                        ob[j] = __floats2bfloat162_rn(silu_f32(gf.x) * uf.x, silu_f32(gf.y) * uf.y);
                    }
                    *reinterpret_cast<uint4*>(&smem_x[xst][rm][ck]) = ov;
                } else {
                    *reinterpret_cast<uint4*>(&smem_x[xst][rm][ck]) = make_uint4(0, 0, 0, 0);
                }
            }
        }
    };

    issue_w(0, 0);
    load_x_silu(0, 0);
    for (int kb = 0; kb < K_BLOCKS; ++kb) {
        const int wst = kb & 1;
        const int xst = kb % 3;
        if (kb + 1 < K_BLOCKS) {
            issue_w(kb + 1, wst ^ 1);
            load_x_silu(kb + 1, (kb + 1) % 3);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_all;\n");
        }
        __syncthreads();

        const float scale = __ldg(&S_exp[n_scale_idx * K_BLOCKS + kb]);
        float blk[MAX_MT][4];
        #pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) blk[mt][0] = blk[mt][1] = blk[mt][2] = blk[mt][3] = 0.0f;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col16 = half * 4 + tid;
            const int kh = col16 << 4;
            uint4 w0 = *reinterpret_cast<const uint4*>(&smem_w[wst][warp_id][group_id][swiz128_u4(group_id, col16)]);
            uint4 w1 = *reinterpret_cast<const uint4*>(&smem_w[wst][warp_id][group_id + 8][swiz128_u4(group_id + 8, col16)]);
            uint32_t w0_u[4] = {w0.x, w0.y, w0.z, w0.w};
            uint32_t w1_u[4] = {w1.x, w1.y, w1.z, w1.w};

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a2, a1, a3;
                fp8x4_to_bf16x4(w0_u[s], a0, a2);
                fp8x4_to_bf16x4(w1_u[s], a1, a3);
                #pragma unroll
                for (int mt = 0; mt < MAX_MT; ++mt) {
                    if (mt < active_mt) {
                        uint2 xv = *reinterpret_cast<const uint2*>(&smem_x[xst][mt * 8 + group_id][kh + s * 4]);
                        mma_m16n8k16_bf16(blk[mt][0], blk[mt][1], blk[mt][2], blk[mt][3],
                                          a0, a1, a2, a3, xv.x, xv.y,
                                          blk[mt][0], blk[mt][1], blk[mt][2], blk[mt][3]);
                    }
                }
            }
        }
        #pragma unroll
        for (int mt = 0; mt < MAX_MT; ++mt) {
            if (mt < active_mt) {
                acc[mt][0] = fmaf(blk[mt][0], scale, acc[mt][0]);
                acc[mt][1] = fmaf(blk[mt][1], scale, acc[mt][1]);
                acc[mt][2] = fmaf(blk[mt][2], scale, acc[mt][2]);
                acc[mt][3] = fmaf(blk[mt][3], scale, acc[mt][3]);
            }
        }
    }

    const int local_n0 = n_row0 - n_base;
    const int local_n1 = n_row1 - n_base;
    #pragma unroll
    for (int mt = 0; mt < MAX_MT; ++mt) {
        if (mt < active_mt) {
            const int lm0 = mt * 8 + 2 * tid;
            const int lm1 = lm0 + 1;
            if (lm0 < valid_m) {
                int p0 = sorted_pair_ids[m_start + lm0];
                pair_out[static_cast<size_t>(p0) * PAIR_STRIDE + local_n0] = __float2bfloat16_rn(acc[mt][0]);
                pair_out[static_cast<size_t>(p0) * PAIR_STRIDE + local_n1] = __float2bfloat16_rn(acc[mt][2]);
            }
            if (lm1 < valid_m) {
                int p1 = sorted_pair_ids[m_start + lm1];
                pair_out[static_cast<size_t>(p1) * PAIR_STRIDE + local_n0] = __float2bfloat16_rn(acc[mt][1]);
                pair_out[static_cast<size_t>(p1) * PAIR_STRIDE + local_n1] = __float2bfloat16_rn(acc[mt][3]);
            }
        }
    }
}

template <typename IdxT, int PAIR_STRIDE, int TOP_K_CONST>
__global__ void moe_small_m_reduce_chunk_kernel(
    const __nv_bfloat16* __restrict__ pair_out,     // [M * top_k, PAIR_STRIDE]
    const IdxT* __restrict__ topk_ids,              // [M, top_k]
    const float* __restrict__ topk_weights,         // [M, top_k]
    __nv_bfloat16* __restrict__ out_bf16,           // [M, 2048]
    int n_base,
    int E,
    int top_k)
{
    const int tok = blockIdx.x;
    const int d8 = threadIdx.x * 8; // 64 threads * 8 = 512 (or 256 * 8 = 2048)
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if constexpr (TOP_K_CONST > 0) {
        #pragma unroll
        for (int k = 0; k < TOP_K_CONST; ++k) {
            const int p = tok * TOP_K_CONST + k;
            const int64_t eid = static_cast<int64_t>(topk_ids[p]);
            if (eid < 0 || eid >= E) continue;
            const float w = topk_weights[p];
            uint4 v = *reinterpret_cast<const uint4*>(&pair_out[static_cast<size_t>(p) * PAIR_STRIDE + d8]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                acc[2 * j]     = fmaf(f.x, w, acc[2 * j]);
                acc[2 * j + 1] = fmaf(f.y, w, acc[2 * j + 1]);
            }
        }
    } else {
        for (int k = 0; k < top_k; ++k) {
            const int p = tok * top_k + k;
            const int64_t eid = static_cast<int64_t>(topk_ids[p]);
            if (eid < 0 || eid >= E) continue;
            const float w = topk_weights[p];
            uint4 v = *reinterpret_cast<const uint4*>(&pair_out[static_cast<size_t>(p) * PAIR_STRIDE + d8]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(b2[j]);
                acc[2 * j]     = fmaf(f.x, w, acc[2 * j]);
                acc[2 * j + 1] = fmaf(f.y, w, acc[2 * j + 1]);
            }
        }
    }

    uint4 ov;
    ov.x = pack_bf16x2_rn(acc[0], acc[1]);
    ov.y = pack_bf16x2_rn(acc[2], acc[3]);
    ov.z = pack_bf16x2_rn(acc[4], acc[5]);
    ov.w = pack_bf16x2_rn(acc[6], acc[7]);
    *reinterpret_cast<uint4*>(&out_bf16[static_cast<size_t>(tok) * kHidden + n_base + d8]) = ov;
}

template <int BM, int TOP_K_CONST, typename IdxT>
void launch_grouped_small_m(
    const __nv_bfloat16* X,
    const uint8_t* W13,
    const float* S13,
    const uint8_t* W2,
    const float* S2,
    const IdxT* topk_ids,
    const float* topk_weights,
    __nv_bfloat16* w13_bf16,
    int32_t* sorted_token_ids,
    float* sorted_weights,
    int32_t* tile_expert_id,
    int32_t* tile_m_start,
    int32_t* tile_m_len,
    int32_t* d_num_tiles,
    __nv_bfloat16* pair_buf,
    bool full_buf,
    __nv_bfloat16* out_bf16,
    int M,
    int E,
    int top_k,
    int num_pairs,
    cudaStream_t stream)
{
    moe_group_small_m_kernel<BM, IdxT><<<1, 256, 0, stream>>>(
        topk_ids, topk_weights,
        sorted_token_ids, sorted_weights,
        tile_expert_id, tile_m_start, tile_m_len, d_num_tiles,
        num_pairs, E);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int max_tiles_launch = std::min(num_pairs, E + (num_pairs / BM));
    moe_w8a16_w13_kernel<BM, TOP_K_CONST><<<dim3(max_tiles_launch, (2 * kMoeInter) / 64), 128, 0, stream>>>(
        X, W13, S13, sorted_token_ids, tile_expert_id, tile_m_start, tile_m_len, d_num_tiles, w13_bf16, top_k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (full_buf) {
        moe_w8a16_silu_down_chunk_kernel<BM, kHidden><<<dim3(max_tiles_launch, kHidden / 64), 128, 0, stream>>>(
            w13_bf16, W2, S2, sorted_token_ids,
            tile_expert_id, tile_m_start, tile_m_len, d_num_tiles, pair_buf, 0);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        moe_small_m_reduce_chunk_kernel<IdxT, kHidden, TOP_K_CONST><<<M, 256, 0, stream>>>(
            pair_buf, topk_ids, topk_weights, out_bf16, 0, E, top_k);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        for (int n_base = 0; n_base < kHidden; n_base += 512) {
            moe_w8a16_silu_down_chunk_kernel<BM, 512><<<dim3(max_tiles_launch, 512 / 64), 128, 0, stream>>>(
                w13_bf16, W2, S2, sorted_token_ids,
                tile_expert_id, tile_m_start, tile_m_len, d_num_tiles, pair_buf, n_base);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            moe_small_m_reduce_chunk_kernel<IdxT, 512, TOP_K_CONST><<<M, 64, 0, stream>>>(
                pair_buf, topk_ids, topk_weights, out_bf16, n_base, E, top_k);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }
}

template <typename IdxT>
void dispatch_moe_w8a16(
    const __nv_bfloat16* X,
    const uint8_t* W13,
    const float* S13,
    const uint8_t* W2,
    const float* S2,
    const IdxT* topk_ids,
    const float* topk_weights,
    __nv_bfloat16* w13_bf16,
    __nv_bfloat16* down8_m1,
    int32_t* sorted_token_ids,
    float* sorted_weights,
    int32_t* tile_expert_id,
    int32_t* tile_m_start,
    int32_t* tile_m_len,
    int32_t* d_num_tiles,
    float* out_fp32,
    int64_t out_fp32_numel,
    __nv_bfloat16* out_bf16,
    int M,
    int E,
    int top_k,
    cudaStream_t stream)
{
    if (M == 1) {
        moe_w8a16_m1_w13_kernel<IdxT><<<dim3(top_k, 1024 / 64), 128, 0, stream>>>(
            X, W13, S13, topk_ids, w13_bf16, E);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        moe_w8a16_m1_silu_down_kernel<IdxT><<<dim3(top_k, 2048 / 64), 128, 0, stream>>>(
            w13_bf16, W2, S2, topk_ids, down8_m1, E);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (top_k == 8) {
            moe_m1_reduce_kernel<IdxT, 8><<<1, 256, 0, stream>>>(
                down8_m1, topk_ids, topk_weights, out_bf16, E, 8);
        } else if (top_k == 12) {
            moe_m1_reduce_kernel<IdxT, 12><<<1, 256, 0, stream>>>(
                down8_m1, topk_ids, topk_weights, out_bf16, E, 12);
        } else if (top_k == 16) {
            moe_m1_reduce_kernel<IdxT, 16><<<1, 256, 0, stream>>>(
                down8_m1, topk_ids, topk_weights, out_bf16, E, 16);
        } else {
            moe_m1_reduce_kernel<IdxT, 0><<<1, 256, 0, stream>>>(
                down8_m1, topk_ids, topk_weights, out_bf16, E, top_k);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    const int num_pairs = M * top_k;
    __nv_bfloat16* pair_buf = reinterpret_cast<__nv_bfloat16*>(out_fp32);
    const bool full_buf = (out_fp32_numel >= static_cast<int64_t>(num_pairs) * (kHidden / 2));

    if (num_pairs <= 256) {
        if (top_k == 8) {
            launch_grouped_small_m<8, 8, IdxT>(
                X, W13, S13, W2, S2, topk_ids, topk_weights, w13_bf16,
                sorted_token_ids, sorted_weights, tile_expert_id, tile_m_start, tile_m_len,
                d_num_tiles, pair_buf, full_buf, out_bf16, M, E, 8, num_pairs, stream);
        } else if (top_k == 12) {
            launch_grouped_small_m<8, 12, IdxT>(
                X, W13, S13, W2, S2, topk_ids, topk_weights, w13_bf16,
                sorted_token_ids, sorted_weights, tile_expert_id, tile_m_start, tile_m_len,
                d_num_tiles, pair_buf, full_buf, out_bf16, M, E, 12, num_pairs, stream);
        } else if (top_k == 16) {
            launch_grouped_small_m<8, 16, IdxT>(
                X, W13, S13, W2, S2, topk_ids, topk_weights, w13_bf16,
                sorted_token_ids, sorted_weights, tile_expert_id, tile_m_start, tile_m_len,
                d_num_tiles, pair_buf, full_buf, out_bf16, M, E, 16, num_pairs, stream);
        } else {
            launch_grouped_small_m<8, 0, IdxT>(
                X, W13, S13, W2, S2, topk_ids, topk_weights, w13_bf16,
                sorted_token_ids, sorted_weights, tile_expert_id, tile_m_start, tile_m_len,
                d_num_tiles, pair_buf, full_buf, out_bf16, M, E, top_k, num_pairs, stream);
        }
    } else {
        if (top_k == 8) {
            launch_grouped_small_m<16, 8, IdxT>(
                X, W13, S13, W2, S2, topk_ids, topk_weights, w13_bf16,
                sorted_token_ids, sorted_weights, tile_expert_id, tile_m_start, tile_m_len,
                d_num_tiles, pair_buf, full_buf, out_bf16, M, E, 8, num_pairs, stream);
        } else if (top_k == 12) {
            launch_grouped_small_m<16, 12, IdxT>(
                X, W13, S13, W2, S2, topk_ids, topk_weights, w13_bf16,
                sorted_token_ids, sorted_weights, tile_expert_id, tile_m_start, tile_m_len,
                d_num_tiles, pair_buf, full_buf, out_bf16, M, E, 12, num_pairs, stream);
        } else if (top_k == 16) {
            launch_grouped_small_m<16, 16, IdxT>(
                X, W13, S13, W2, S2, topk_ids, topk_weights, w13_bf16,
                sorted_token_ids, sorted_weights, tile_expert_id, tile_m_start, tile_m_len,
                d_num_tiles, pair_buf, full_buf, out_bf16, M, E, 16, num_pairs, stream);
        } else {
            launch_grouped_small_m<16, 0, IdxT>(
                X, W13, S13, W2, S2, topk_ids, topk_weights, w13_bf16,
                sorted_token_ids, sorted_weights, tile_expert_id, tile_m_start, tile_m_len,
                d_num_tiles, pair_buf, full_buf, out_bf16, M, E, top_k, num_pairs, stream);
        }
    }
}

} // namespace

void qwen4_moe_w8a16_sm121(
    torch::Tensor x_bf16,
    torch::Tensor w13_u8,
    torch::Tensor w13_scale,
    torch::Tensor w2_u8,
    torch::Tensor w2_scale,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor w13_bf16,
    torch::Tensor down8_m1,
    torch::Tensor sorted_token_ids,
    torch::Tensor sorted_weights,
    torch::Tensor tile_expert_id,
    torch::Tensor tile_m_start,
    torch::Tensor tile_m_len,
    torch::Tensor d_num_tiles,
    torch::Tensor out_fp32,
    torch::Tensor out_bf16)
{
    const int M = static_cast<int>(x_bf16.size(0));
    const int E = static_cast<int>(w13_u8.size(0));
    if (M <= 0) return;
    TORCH_CHECK(M <= 255, "qwen4_moe_w8a16_sm121 supports M <= 255");
    TORCH_CHECK(E <= 256, "qwen4_moe_w8a16_sm121 supports E <= 256");
    TORCH_CHECK(x_bf16.size(1) == kHidden && w13_u8.size(1) == 2 * kMoeInter && w2_u8.size(2) == kMoeInter,
                "qwen4_moe_w8a16_sm121 expects H=2048, I=512");
    TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(0) == M, "topk_ids must be [M, top_k]");
    const int top_k = static_cast<int>(topk_ids.size(1));
    TORCH_CHECK(top_k >= 1 && top_k <= kMaxTopK, "topk_ids.size(1) must be in 1..16");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.size(0) == M && topk_weights.size(1) == top_k,
                "topk_weights must match topk_ids [M, top_k]");
    const int64_t num_pairs = static_cast<int64_t>(M) * top_k;
    TORCH_CHECK(w13_bf16.numel() >= num_pairs * (2 * kMoeInter), "w13_bf16 scratch too small");
    if (M == 1) {
        TORCH_CHECK(down8_m1.numel() >= static_cast<int64_t>(top_k) * kHidden, "down8_m1 scratch too small");
    } else {
        TORCH_CHECK(sorted_token_ids.numel() >= num_pairs && sorted_weights.numel() >= num_pairs,
                    "sorted scratch too small");
        TORCH_CHECK(out_fp32.numel() >= num_pairs * 256, "out_fp32 scratch too small");
    }

    auto stream = c10::cuda::getCurrentCUDAStream();
    const auto* X = reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr());
    const auto* W13 = w13_u8.data_ptr<uint8_t>();
    const auto* S13 = w13_scale.data_ptr<float>();
    const auto* W2 = w2_u8.data_ptr<uint8_t>();
    const auto* S2 = w2_scale.data_ptr<float>();
    const auto* tw = topk_weights.data_ptr<float>();
    auto* w13_b = reinterpret_cast<__nv_bfloat16*>(w13_bf16.data_ptr());
    auto* d8 = reinterpret_cast<__nv_bfloat16*>(down8_m1.data_ptr());
    auto* stid = sorted_token_ids.data_ptr<int32_t>();
    auto* swt = sorted_weights.data_ptr<float>();
    auto* te = tile_expert_id.data_ptr<int32_t>();
    auto* tms = tile_m_start.data_ptr<int32_t>();
    auto* tml = tile_m_len.data_ptr<int32_t>();
    auto* dnt = d_num_tiles.data_ptr<int32_t>();
    auto* of32 = out_fp32.data_ptr<float>();
    auto* obf = reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr());

    if (topk_ids.scalar_type() == torch::kInt32) {
        dispatch_moe_w8a16<int32_t>(
            X, W13, S13, W2, S2, topk_ids.data_ptr<int32_t>(), tw,
            w13_b, d8, stid, swt, te, tms, tml, dnt, of32, out_fp32.numel(), obf, M, E, top_k, stream);
    } else if (topk_ids.scalar_type() == torch::kInt64) {
        dispatch_moe_w8a16<int64_t>(
            X, W13, S13, W2, S2, topk_ids.data_ptr<int64_t>(), tw,
            w13_b, d8, stid, swt, te, tms, tml, dnt, of32, out_fp32.numel(), obf, M, E, top_k, stream);
    } else {
        TORCH_CHECK(false, "topk_ids must be int32 or int64");
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qwen4_moe_w8a16_sm121", &qwen4_moe_w8a16_sm121,
          "Blackwell sm_121a Small-M W8A16 TC MoE (M=1..255)");
}
