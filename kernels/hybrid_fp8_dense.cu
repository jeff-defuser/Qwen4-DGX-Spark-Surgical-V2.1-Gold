/* O2: Blackwell sm_121a Hybrid W8A16 MXFP8 (block-32 UE8M0) & Per-Channel FP8 Small-M Kernels.
 *
 * Upgraded with spark-qwen4-native techniques + sm_121a PTX/SASS optimizations:
 *   - M == 1: Zero-SMEM, zero-barrier warp-coalesced uint4 GEMV with L2 streaming
 *     (`ld.global.cs.v4.u32`), PTX `prmt.b32` `fp8x4_to_bf16x4`, and deterministic split-K.
 *   - M == 2..64: `cp.async.cg` + `L2::evict_first` + bank-conflict-free `swiz128_u4` SMEM +
 *     `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` Tensor Cores + deterministic
 *     non-atomic split-K reduction (zero `tmp_f32.zero_()`, zero `atomicAdd`).
 *   - Supports arbitrary non-128-aligned N >= 1 and K % 32 == 0 (MXFP8) / K % 16 == 0 (per-ch).
 *
 * MIT License - Copyright (c) 2026 sfxnz.
 */
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include "ptx_common.cuh"

namespace {

using namespace qwen4_ptx;

// Non-atomic deterministic split-K reduction: sums [split_k, M, N] FP32 in strict order -> BF16 [M, N]
__global__ void splitk_reduce_bf16_kernel(
    const float* __restrict__ partial_f32, // [split_k, M, N]
    __nv_bfloat16* __restrict__ out_bf16,  // [M, N]
    int split_k,
    int64_t MN)
{
    const int64_t base = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (base + 3 < MN) {
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int sp = 0; sp < split_k; ++sp) {
            float4 v = *reinterpret_cast<const float4*>(&partial_f32[static_cast<int64_t>(sp) * MN + base]);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        uint2 ov;
        ov.x = pack_bf16x2_rn(acc.x, acc.y);
        ov.y = pack_bf16x2_rn(acc.z, acc.w);
        *reinterpret_cast<uint2*>(&out_bf16[base]) = ov;
    } else {
        for (int64_t idx = base; idx < MN; ++idx) {
            float acc = 0.0f;
            for (int sp = 0; sp < split_k; ++sp) {
                acc += partial_f32[static_cast<int64_t>(sp) * MN + idx];
            }
            out_bf16[idx] = __float2bfloat16_rn(acc);
        }
    }
}

// ============================================================================
// M == 1 Zero-SMEM Coalesced L2-Streaming W8A16 GEMV
// ============================================================================
template <bool IS_MXFP8, bool SPLIT_K>
__global__ void w8a16_m1_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,          // [K]
    const uint8_t* __restrict__ w_u8,             // [N, K] FP8 E4M3
    const void* __restrict__ scales,              // [N, K/32] uint8 (MXFP8) or [N] float (per-ch)
    __nv_bfloat16* __restrict__ out_bf16,         // [N] (when !SPLIT_K)
    float* __restrict__ partial_f32,              // [split_k, N] (when SPLIT_K)
    int N, int K, int k_per_split)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int sp = blockIdx.y;
    if (row >= N) return;

    const int k_start = sp * k_per_split;
    int k_end = k_start + k_per_split;
    if (k_end > K) k_end = K;
    if (k_start >= k_end) {
        if constexpr (SPLIT_K) {
            if (lane == 0) partial_f32[static_cast<size_t>(sp) * N + row] = 0.0f;
        }
        return;
    }

    const uint8_t* wrow = w_u8 + static_cast<size_t>(row) * K;
    const uint8_t* srow_u8 = IS_MXFP8 ? (reinterpret_cast<const uint8_t*>(scales) + static_cast<size_t>(row) * (K >> 5)) : nullptr;

    float sum = 0.0f;
    for (int k = k_start + lane * 16; k < k_end; k += 512) {
        uint4 wu = ld_global_cs_u4(wrow + k);
        uint4 x0 = *reinterpret_cast<const uint4*>(x + k);
        uint4 x1 = *reinterpret_cast<const uint4*>(x + k + 8);
        const uint4 h0 = fp8x8_to_f16x8_raw(make_uint2(wu.x, wu.y));
        const uint4 h1 = fp8x8_to_f16x8_raw(make_uint2(wu.z, wu.w));
        const __half2* hp0 = reinterpret_cast<const __half2*>(&h0);
        const __half2* hp1 = reinterpret_cast<const __half2*>(&h1);
        const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&x1);

        float dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf0 = __half22float2(hp0[j]);
            const float2 wf1 = __half22float2(hp1[j]);
            const float2 xf0 = __bfloat1622float2(bx0[j]);
            const float2 xf1 = __bfloat1622float2(bx1[j]);
            dot = fmaf(wf0.x, xf0.x, dot);
            dot = fmaf(wf0.y, xf0.y, dot);
            dot = fmaf(wf1.x, xf1.x, dot);
            dot = fmaf(wf1.y, xf1.y, dot);
        }
        if constexpr (IS_MXFP8) {
            const float sc = ue8m0_to_f32(__ldg(&srow_u8[k >> 5]));
            sum = fmaf(dot, sc, sum);
        } else {
            sum += dot;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }

    if (lane == 0) {
        if constexpr (!IS_MXFP8) {
            sum *= __ldg(&reinterpret_cast<const float*>(scales)[row]);
        }
        if constexpr (SPLIT_K) {
            partial_f32[static_cast<size_t>(sp) * N + row] = sum;
        } else {
            out_bf16[row] = __float2bfloat16_rn(sum);
        }
    }
}

// ============================================================================
// M = 2..64 Tensor Core W8A16 Kernel (cp.async + L2::evict_first + swiz128_u4 + mma.m16n8k16)
// ============================================================================
template <int WARPS, int BM_TILES, bool IS_MXFP8, bool SPLIT_K>
__global__ void w8a16_coal_tc_kernel(
    const __nv_bfloat16* __restrict__ X,          // [M, K]
    const uint8_t* __restrict__ W,                // [N, K]
    const void* __restrict__ scales,              // [N, K/32] uint8 or [N] float
    __nv_bfloat16* __restrict__ out_bf16,         // [M, N] (when !SPLIT_K)
    float* __restrict__ partial_f32,              // [split_k, M, N] (when SPLIT_K)
    int M, int N, int K, int k_per_split)
{
    constexpr int BM = BM_TILES * 8;
    constexpr int BN = WARPS * 16; // 64
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const int r4 = lane >> 3;
    const int c8 = lane & 7;

    const int n_block = blockIdx.x * BN;
    const int m_block = blockIdx.y * BM;
    const int sp = blockIdx.z;

    const int k_start = sp * k_per_split;
    int k_end = k_start + k_per_split;
    if (k_end > K) k_end = K;
    const int kb_start = k_start >> 7;
    const int kb_end = (k_end + 127) >> 7;
    const int valid_m = min(BM, M - m_block);

    const int warp_n0 = n_block + warp_id * 16;
    const int n_row0 = warp_n0 + group_id;
    const int n_row1 = n_row0 + 8;

    if (kb_start >= kb_end) {
        if constexpr (SPLIT_K) {
            float* dst = partial_f32 + static_cast<size_t>(sp) * M * N;
            #pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                const int m0 = m_block + mt * 8 + 2 * tid;
                const int m1 = m0 + 1;
                if (m0 < M) {
                    if (n_row0 < N) dst[static_cast<size_t>(m0) * N + n_row0] = 0.0f;
                    if (n_row1 < N) dst[static_cast<size_t>(m0) * N + n_row1] = 0.0f;
                }
                if (m1 < M) {
                    if (n_row0 < N) dst[static_cast<size_t>(m1) * N + n_row0] = 0.0f;
                    if (n_row1 < N) dst[static_cast<size_t>(m1) * N + n_row1] = 0.0f;
                }
            }
        }
        return;
    }

    const uint64_t evict_pol = make_evict_first_policy();
    __shared__ __align__(128) uint8_t smem_w[2][WARPS][16][128];
    __shared__ __align__(128) __nv_bfloat16 smem_x[3][BM][136];

    float acc[BM_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
    }

    const int num_threads = WARPS * 32;
    auto issue_stage = [&](int kb, int wst, int xst) {
        const int k_base = kb << 7;
        const int rem_k = k_end - k_base;
        const int vec_k = min(16, max(0, rem_k) >> 3); // 8 BF16 per uint4
        for (int idx = threadIdx.x; idx < valid_m * 16; idx += num_threads) {
            int rm = idx >> 4;
            int ck16 = idx & 15;
            if (ck16 < vec_k) {
                uint32_t dst = __cvta_generic_to_shared(&smem_x[xst][rm][ck16 << 3]);
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                    :: "r"(dst), "l"(&X[static_cast<size_t>(m_block + rm) * K + k_base + (ck16 << 3)]));
            } else {
                *reinterpret_cast<uint4*>(&smem_x[xst][rm][ck16 << 3]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (valid_m < BM) {
            for (int idx = threadIdx.x + valid_m * 16; idx < BM * 16; idx += num_threads) {
                int rm = idx >> 4;
                int ck = (idx & 15) << 3;
                *reinterpret_cast<uint4*>(&smem_x[xst][rm][ck]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncwarp();
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            int lr = ri * 4 + r4;
            int g_row = warp_n0 + lr;
            int g_k = k_base + (c8 << 4);
            if (g_row < N && g_k + 15 < k_end) {
                cp_async_cg_16_evict(
                    &smem_w[wst][warp_id][lr][swiz128_u4(lr, c8)],
                    &W[static_cast<size_t>(g_row) * K + g_k],
                    evict_pol);
            } else {
                *reinterpret_cast<uint4*>(&smem_w[wst][warp_id][lr][swiz128_u4(lr, c8)]) = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const uint8_t* sf_u8 = IS_MXFP8 ? reinterpret_cast<const uint8_t*>(scales) : nullptr;
    const int k_sf_stride = K >> 5;

    issue_stage(kb_start, 0, 0);
    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int step = kb - kb_start;
        const int wst = step & 1;
        const int xst = step % 3;
        if (kb + 1 < kb_end) {
            issue_stage(kb + 1, wst ^ 1, (step + 1) % 3);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_all;\n");
        }
        __syncthreads();

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int col16 = half * 4 + tid;
            const int kh = col16 << 4;
            uint4 w0 = *reinterpret_cast<const uint4*>(&smem_w[wst][warp_id][group_id][swiz128_u4(group_id, col16)]);
            uint4 w1 = *reinterpret_cast<const uint4*>(&smem_w[wst][warp_id][group_id + 8][swiz128_u4(group_id + 8, col16)]);
            uint32_t w0_u[4] = {w0.x, w0.y, w0.z, w0.w};
            uint32_t w1_u[4] = {w1.x, w1.y, w1.z, w1.w};

            __nv_bfloat162 sc0_bf2, sc1_bf2;
            if constexpr (IS_MXFP8) {
                const int kb32 = (kb << 2) + half * 2 + (tid >> 1);
                if (kb32 < k_sf_stride) {
                    float s0 = (n_row0 < N) ? ue8m0_to_f32(__ldg(&sf_u8[static_cast<size_t>(n_row0) * k_sf_stride + kb32])) : 0.0f;
                    float s1 = (n_row1 < N) ? ue8m0_to_f32(__ldg(&sf_u8[static_cast<size_t>(n_row1) * k_sf_stride + kb32])) : 0.0f;
                    sc0_bf2 = __bfloat162bfloat162(__float2bfloat16_rn(s0));
                    sc1_bf2 = __bfloat162bfloat162(__float2bfloat16_rn(s1));
                } else {
                    sc0_bf2 = sc1_bf2 = __bfloat162bfloat162(__float2bfloat16_rn(0.0f));
                }
            }

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint32_t a0, a2, a1, a3;
                fp8x4_to_bf16x4(w0_u[s], a0, a2);
                fp8x4_to_bf16x4(w1_u[s], a1, a3);
                if constexpr (IS_MXFP8) {
                    __nv_bfloat162 t0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a0), sc0_bf2);
                    __nv_bfloat162 t2 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a2), sc0_bf2);
                    __nv_bfloat162 t1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a1), sc1_bf2);
                    __nv_bfloat162 t3 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&a3), sc1_bf2);
                    a0 = *reinterpret_cast<const uint32_t*>(&t0);
                    a2 = *reinterpret_cast<const uint32_t*>(&t2);
                    a1 = *reinterpret_cast<const uint32_t*>(&t1);
                    a3 = *reinterpret_cast<const uint32_t*>(&t3);
                }
                const int x_col = kh + s * 4;
                #pragma unroll
                for (int mt = 0; mt < BM_TILES; ++mt) {
                    uint2 xv = *reinterpret_cast<const uint2*>(&smem_x[xst][mt * 8 + group_id][x_col]);
                    mma_m16n8k16_bf16(
                        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                        a0, a1, a2, a3, xv.x, xv.y,
                        acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
                }
            }
        }
    }

    float rscale0 = 1.0f, rscale1 = 1.0f;
    if constexpr (!IS_MXFP8) {
        const float* rscales = reinterpret_cast<const float*>(scales);
        if (n_row0 < N) rscale0 = __ldg(&rscales[n_row0]);
        if (n_row1 < N) rscale1 = __ldg(&rscales[n_row1]);
    }

    float* pdst = SPLIT_K ? (partial_f32 + static_cast<size_t>(sp) * M * N) : nullptr;
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        const int m0 = m_block + mt * 8 + 2 * tid;
        const int m1 = m0 + 1;
        float v00 = acc[mt][0] * rscale0;
        float v01 = acc[mt][2] * rscale1;
        float v10 = acc[mt][1] * rscale0;
        float v11 = acc[mt][3] * rscale1;
        if constexpr (SPLIT_K) {
            if (m0 < M) {
                if (n_row0 < N) pdst[static_cast<size_t>(m0) * N + n_row0] = v00;
                if (n_row1 < N) pdst[static_cast<size_t>(m0) * N + n_row1] = v01;
            }
            if (m1 < M) {
                if (n_row0 < N) pdst[static_cast<size_t>(m1) * N + n_row0] = v10;
                if (n_row1 < N) pdst[static_cast<size_t>(m1) * N + n_row1] = v11;
            }
        } else {
            if (m0 < M) {
                if (n_row0 < N) out_bf16[static_cast<size_t>(m0) * N + n_row0] = __float2bfloat16_rn(v00);
                if (n_row1 < N) out_bf16[static_cast<size_t>(m0) * N + n_row1] = __float2bfloat16_rn(v01);
            }
            if (m1 < M) {
                if (n_row0 < N) out_bf16[static_cast<size_t>(m1) * N + n_row0] = __float2bfloat16_rn(v10);
                if (n_row1 < N) out_bf16[static_cast<size_t>(m1) * N + n_row1] = __float2bfloat16_rn(v11);
            }
        }
    }
}

static inline int choose_split_k_m1(int N, int K) {
    int n_ctas = (N + 3) / 4;
    int split_k = 1;
    if (n_ctas < 192 && K >= 1024) {
        split_k = (192 + n_ctas - 1) / n_ctas;
        int max_sk = K / 512;
        if (split_k > max_sk) split_k = max_sk;
        if (split_k > 8) split_k = 8;
        if (split_k < 1) split_k = 1;
    }
    return split_k;
}

static inline int choose_split_k_tc(int M, int N, int K) {
    int n_ctas = ((N + 63) / 64) * ((M + 15) / 16);
    int split_k = 1;
    if (n_ctas < 96 && K >= 1024) {
        split_k = (96 + n_ctas - 1) / n_ctas;
        int max_sk = K / 512;
        if (split_k > max_sk) split_k = max_sk;
        if (split_k > 8) split_k = 8;
        if (split_k < 1) split_k = 1;
    }
    return split_k;
}

template <bool IS_MXFP8>
void launch_w8a16_dense(
    const __nv_bfloat16* xp,
    const uint8_t* wp,
    const void* sp_ptr,
    __nv_bfloat16* op,
    torch::Tensor& tmp_f32,
    int M, int N, int K,
    cudaStream_t stream)
{
    if (M == 1) {
        const int sk = choose_split_k_m1(N, K);
        const int k_per_split = ((K + sk - 1) / sk + 511) / 512 * 512;
        const int eff_sk = (K + k_per_split - 1) / k_per_split;
        dim3 grid((N + 3) / 4, eff_sk);
        if (eff_sk <= 1) {
            w8a16_m1_gemv_kernel<IS_MXFP8, false><<<grid, 128, 0, stream>>>(
                xp, wp, sp_ptr, op, nullptr, N, K, K);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            int64_t need = static_cast<int64_t>(eff_sk) * N;
            float* pbuf = (tmp_f32.numel() >= need) ? tmp_f32.data_ptr<float>() : nullptr;
            torch::Tensor owned;
            if (!pbuf) {
                owned = torch::empty({need}, tmp_f32.options());
                pbuf = owned.data_ptr<float>();
            }
            w8a16_m1_gemv_kernel<IS_MXFP8, true><<<grid, 128, 0, stream>>>(
                xp, wp, sp_ptr, nullptr, pbuf, N, K, k_per_split);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            int rblk = (N + 4 * 256 - 1) / (4 * 256);
            splitk_reduce_bf16_kernel<<<rblk, 256, 0, stream>>>(pbuf, op, eff_sk, N);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        return;
    }

    const int sk = choose_split_k_tc(M, N, K);
    const int k_per_split = ((K + sk - 1) / sk + 511) / 512 * 512;
    const int eff_sk = (K + k_per_split - 1) / k_per_split;
    const int n_blocks = (N + 63) / 64;

    if (eff_sk <= 1) {
        if (M <= 8) {
            dim3 grid(n_blocks, 1, 1);
            w8a16_coal_tc_kernel<4, 1, IS_MXFP8, false><<<grid, 128, 0, stream>>>(
                xp, wp, sp_ptr, op, nullptr, M, N, K, K);
        } else if (M <= 16) {
            dim3 grid(n_blocks, 1, 1);
            w8a16_coal_tc_kernel<4, 2, IS_MXFP8, false><<<grid, 128, 0, stream>>>(
                xp, wp, sp_ptr, op, nullptr, M, N, K, K);
        } else {
            dim3 grid(n_blocks, (M + 31) / 32, 1);
            w8a16_coal_tc_kernel<4, 4, IS_MXFP8, false><<<grid, 128, 0, stream>>>(
                xp, wp, sp_ptr, op, nullptr, M, N, K, K);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        int64_t mn = static_cast<int64_t>(M) * N;
        int64_t need = static_cast<int64_t>(eff_sk) * mn;
        float* pbuf = (tmp_f32.numel() >= need) ? tmp_f32.data_ptr<float>() : nullptr;
        torch::Tensor owned;
        if (!pbuf) {
            owned = torch::empty({need}, tmp_f32.options());
            pbuf = owned.data_ptr<float>();
        }
        if (M <= 8) {
            dim3 grid(n_blocks, 1, eff_sk);
            w8a16_coal_tc_kernel<4, 1, IS_MXFP8, true><<<grid, 128, 0, stream>>>(
                xp, wp, sp_ptr, nullptr, pbuf, M, N, K, k_per_split);
        } else if (M <= 16) {
            dim3 grid(n_blocks, 1, eff_sk);
            w8a16_coal_tc_kernel<4, 2, IS_MXFP8, true><<<grid, 128, 0, stream>>>(
                xp, wp, sp_ptr, nullptr, pbuf, M, N, K, k_per_split);
        } else {
            dim3 grid(n_blocks, (M + 31) / 32, eff_sk);
            w8a16_coal_tc_kernel<4, 4, IS_MXFP8, true><<<grid, 128, 0, stream>>>(
                xp, wp, sp_ptr, nullptr, pbuf, M, N, K, k_per_split);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        int rblk = static_cast<int>((mn + 4 * 256 - 1) / (4 * 256));
        splitk_reduce_bf16_kernel<<<rblk, 256, 0, stream>>>(pbuf, op, eff_sk, mn);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

} // namespace

void mxfp8_w8a16_sm121(
    torch::Tensor x,
    torch::Tensor w_u8,
    torch::Tensor w_sf_lin,
    torch::Tensor out_bf16,
    torch::Tensor tmp_f32)
{
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(w_u8.is_cuda() && w_u8.is_contiguous() && w_u8.scalar_type() == torch::kUInt8);
    TORCH_CHECK(w_sf_lin.is_cuda() && w_sf_lin.is_contiguous() && w_sf_lin.scalar_type() == torch::kUInt8);
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(w_u8.size(0));
    if (M <= 0 || N <= 0) return;
    TORCH_CHECK(M <= 64, "mxfp8_w8a16_sm121 handles M in 1..64");
    TORCH_CHECK(K % 32 == 0, "MXFP8 requires K % 32 == 0");

    auto stream = c10::cuda::getCurrentCUDAStream();
    launch_w8a16_dense<true>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        w_u8.data_ptr<uint8_t>(),
        w_sf_lin.data_ptr<uint8_t>(),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
        tmp_f32, M, N, K, stream);
}

void fp8_perch_w8a16_sm121(
    torch::Tensor x,
    torch::Tensor w_u8,
    torch::Tensor row_scale,
    torch::Tensor out_bf16,
    torch::Tensor tmp_f32)
{
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(w_u8.is_cuda() && w_u8.is_contiguous() && w_u8.scalar_type() == torch::kUInt8);
    TORCH_CHECK(row_scale.is_cuda() && row_scale.is_contiguous() && row_scale.scalar_type() == torch::kFloat32);
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(w_u8.size(0));
    if (M <= 0 || N <= 0) return;
    TORCH_CHECK(M <= 64, "fp8_perch_w8a16_sm121 handles M in 1..64");
    TORCH_CHECK(K % 16 == 0, "K must be multiple of 16");

    auto stream = c10::cuda::getCurrentCUDAStream();
    launch_w8a16_dense<false>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        w_u8.data_ptr<uint8_t>(),
        row_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
        tmp_f32, M, N, K, stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mxfp8_w8a16_sm121", &mxfp8_w8a16_sm121, "SM121a MXFP8 block-32 W8A16 TC/GEMV");
    m.def("fp8_perch_w8a16_sm121", &fp8_perch_w8a16_sm121, "SM121a per-channel FP8 W8A16 TC/GEMV");
}
