/* O6: DFlash2 Hot-Path CUDA + PTX/SASS Kernels for sm_121a.
 *   1. dflash2_grouped_conv_sm121: Vectorized uint4 grouped conv (replaces Triton).
 *   2. dflash2_kv_append_packed_sm121: Fused K-RMSNorm + RoPE + v_scale + 5-layer
 *      paged KV append directly from token-major [num_ctx, L, 2, nkv, hd] (eliminates
 *      permute.contiguous() + 5x reshape_and_cache_flash launches).
 *   3. dflash2_score_edges_sm121: m16n8k16 Tensor Core candidate edge scoring (B=1..16).
 *
 * MIT License - Copyright (c) 2026 sfxnz.
 */
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include "ptx_common.cuh"

namespace {

using namespace qwen4_ptx;

// ============================================================================
// 1. DFlash2 Grouped Conv (taps == 2, C % 8 == 0)
// Grid: (num_rows,), Block: 256 threads (each thread handles 8 BF16s per iter)
// ============================================================================
__global__ void dflash2_grouped_conv_kernel(
    const __nv_bfloat16* __restrict__ x,     // [num_rows, C]
    const __nv_bfloat16* __restrict__ delta, // [num_rows, 2, num_groups]
    const __nv_bfloat16* __restrict__ base,  // [2, C]
    __nv_bfloat16* __restrict__ out,         // [num_rows, C]
    int64_t stride_x,
    int64_t stride_d_row,
    int64_t stride_d_tap,
    int64_t stride_b_tap,
    int64_t stride_out,
    int32_t num_channels,
    int32_t block_size,
    int32_t group_size)
{
    const int32_t row = blockIdx.x;
    const int32_t pos = row % block_size;
    const int32_t n_vec = num_channels >> 3;

    const __nv_bfloat16* x_cur  = x + static_cast<int64_t>(row) * stride_x;
    const __nv_bfloat16* x_prev = (pos >= 1) ? (x + static_cast<int64_t>(row - 1) * stride_x) : nullptr;
    const __nv_bfloat16* d_row  = delta + static_cast<int64_t>(row) * stride_d_row;
    __nv_bfloat16* out_row      = out + static_cast<int64_t>(row) * stride_out;

    for (int32_t v = threadIdx.x; v < n_vec; v += blockDim.x) {
        const int32_t c0 = v << 3;
        const int32_t g0 = c0 / group_size;
        const int32_t g1 = (c0 + 4) / group_size;

        uint4 xv = *reinterpret_cast<const uint4*>(x_cur + c0);
        uint4 b0v = __ldg(reinterpret_cast<const uint4*>(base + c0));
        const __nv_bfloat162* xb  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* b0b = reinterpret_cast<const __nv_bfloat162*>(&b0v);

        const float d0_lo = __bfloat162float(d_row[g0]);
        const float d0_hi = (g1 == g0) ? d0_lo : __bfloat162float(d_row[g1]);

        float acc[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            float2 bf = __bfloat1622float2(b0b[j]);
            float dv  = (j < 2) ? d0_lo : d0_hi;
            acc[2 * j]     = (bf.x + dv) * xf.x;
            acc[2 * j + 1] = (bf.y + dv) * xf.y;
        }

        if (pos >= 1) {
            uint4 xpv = *reinterpret_cast<const uint4*>(x_prev + c0);
            uint4 b1v = __ldg(reinterpret_cast<const uint4*>(base + stride_b_tap + c0));
            const __nv_bfloat162* xpb = reinterpret_cast<const __nv_bfloat162*>(&xpv);
            const __nv_bfloat162* b1b = reinterpret_cast<const __nv_bfloat162*>(&b1v);
            const float d1_lo = __bfloat162float(d_row[stride_d_tap + g0]);
            const float d1_hi = (g1 == g0) ? d1_lo : __bfloat162float(d_row[stride_d_tap + g1]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xpf = __bfloat1622float2(xpb[j]);
                float2 b1f = __bfloat1622float2(b1b[j]);
                float dv   = (j < 2) ? d1_lo : d1_hi;
                acc[2 * j]     = fmaf(b1f.x + dv, xpf.x, acc[2 * j]);
                acc[2 * j + 1] = fmaf(b1f.y + dv, xpf.y, acc[2 * j + 1]);
            }
        }

        uint4 ov;
        ov.x = pack_bf16x2_rn(acc[0], acc[1]);
        ov.y = pack_bf16x2_rn(acc[2], acc[3]);
        ov.z = pack_bf16x2_rn(acc[4], acc[5]);
        ov.w = pack_bf16x2_rn(acc[6], acc[7]);
        *reinterpret_cast<uint4*>(out_row + c0) = ov;
    }
}

// ============================================================================
// 2. Fused Context K-RMSNorm + RoPE + V-Scale + Multi-Layer Paged KV Append
// Input all_kv: [num_ctx, L, 2, nkv, hd] BF16 (token-major, zero permute copy!)
// Grid: (num_ctx, L, nkv), Block: 128 threads (hd == 128)
// ============================================================================
template <typename PosT, typename CosT>
__global__ void dflash2_kv_append_packed_kernel(
    const __nv_bfloat16* __restrict__ all_kv,        // [num_ctx, L, 2, nkv, hd]
    const __nv_bfloat16* __restrict__ k_norm_w,      // [L, hd]
    const CosT* __restrict__ cos_sin_cache,          // [max_pos, hd]
    const PosT* __restrict__ positions,              // [num_ctx]
    const int64_t* __restrict__ kv_cache_ptrs,       // [L] device ptrs to kv_cache
    const int64_t* __restrict__ slot_mappings,       // [num_ctx] or [L, num_ctx]
    int64_t kv_stride_b,
    int64_t kv_stride_h,
    int64_t kv_stride_t,
    int64_t slot_stride_l,                           // 0 if shared across layers, else num_ctx
    int32_t num_layers,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t block_size,
    float v_scale,
    float eps,
    bool is_neox)
{
    const int32_t ctx = blockIdx.x;
    const int32_t lay = blockIdx.y;
    const int32_t h   = blockIdx.z;
    const int32_t d   = threadIdx.x; // 0..127

    const int64_t slot = slot_mappings[static_cast<int64_t>(lay) * slot_stride_l + ctx];
    if (slot < 0) return;

    const int64_t base_kv = (((static_cast<int64_t>(ctx) * num_layers + lay) * 2) * num_kv_heads);
    const int64_t k_off   = (base_kv + h) * head_dim + d;
    const int64_t v_off   = (base_kv + num_kv_heads + h) * head_dim + d;

    float k_val = __bfloat162float(all_kv[k_off]);
    float v_val = __bfloat162float(all_kv[v_off]) * v_scale;

    // 1. Per-head RMSNorm on K across head_dim=128
    float sq = k_val * k_val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float s_sq[4];
    if ((d & 31) == 0) s_sq[d >> 5] = sq;
    __syncthreads();
    float tot_sq = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
    float inv_rms = rsqrtf(tot_sq / static_cast<float>(head_dim) + eps);
    float k_normed = k_val * inv_rms * __bfloat162float(k_norm_w[static_cast<int64_t>(lay) * head_dim + d]);

    // 2. Apply RoPE in-SMEM (matches vLLM RotaryEmbedding.forward_cuda BF16/F32 cos_sin_cache)
    __shared__ float s_k[128];
    s_k[d] = k_normed;
    __syncthreads();

    const int64_t pos = static_cast<int64_t>(positions[ctx]);
    const int32_t half_d = head_dim >> 1; // 64
    const CosT* cs_row = cos_sin_cache + pos * head_dim;

    float k_rot;
    if (is_neox) {
        const int32_t idx = (d < half_d) ? d : (d - half_d);
        float c, s;
        if constexpr (std::is_same_v<CosT, float>) {
            c = cs_row[idx];
            s = cs_row[half_d + idx];
        } else {
            c = __bfloat162float(cs_row[idx]);
            s = __bfloat162float(cs_row[half_d + idx]);
        }
        float x0 = s_k[idx];
        float x1 = s_k[idx + half_d];
        k_rot = (d < half_d) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    } else {
        const int32_t pair = d >> 1;
        float c, s;
        if constexpr (std::is_same_v<CosT, float>) {
            c = cs_row[pair];
            s = cs_row[half_d + pair];
        } else {
            c = __bfloat162float(cs_row[pair]);
            s = __bfloat162float(cs_row[half_d + pair]);
        }
        float x0 = s_k[(pair << 1) + 0];
        float x1 = s_k[(pair << 1) + 1];
        k_rot = ((d & 1) == 0) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }

    // 3. Store into vLLM paged kv_cache[block, h, tok_off, 0..hd-1 / hd..2*hd-1]
    const int64_t blk = slot / block_size;
    const int64_t off = slot % block_size;
    __nv_bfloat16* kv_ptr = reinterpret_cast<__nv_bfloat16*>(kv_cache_ptrs[lay]);
    const int64_t dst_base = blk * kv_stride_b + static_cast<int64_t>(h) * kv_stride_h + off * kv_stride_t;
    kv_ptr[dst_base + d] = __float2bfloat16_rn(k_rot);
    kv_ptr[dst_base + head_dim + d] = __float2bfloat16_rn(v_val);
}

// ============================================================================
// 3. DFlash2 Tensor Core Candidate Edge Scoring (m16n8k16)
// Computes out[b, s, p, c] = unary[b, s, c] + sum_r (pred[p, r] * h[b, s, r]) * succ[c, r]
// Grid: (B * num_steps), Block: 256 threads
// ============================================================================
template <typename IdxT>
__global__ void dflash2_score_edges_kernel(
    const __nv_bfloat16* __restrict__ pred_tbl,    // [vocab_size, rank]
    const __nv_bfloat16* __restrict__ succ_tbl,    // [vocab_size, rank]
    const IdxT* __restrict__ cand_ids,             // [B, num_steps, top_k]
    const __nv_bfloat16* __restrict__ unary,       // [B, num_steps, top_k]
    const __nv_bfloat16* __restrict__ hidden,      // [B, num_steps, rank]
    const IdxT* __restrict__ anchor_ids,           // [B]
    float* __restrict__ out_scores,                // [B, num_steps, top_k, top_k]
    int64_t anchor_stride,
    int64_t vocab_size,
    int32_t num_steps,
    int32_t top_k,
    int32_t rank)
{
    const int32_t pos = blockIdx.x;
    const int32_t req = pos / num_steps;
    const int32_t step = pos % num_steps;
    const int32_t tid = threadIdx.x;

    // Support top_k <= 16, rank == 256 cleanly (rank % 64 == 0)
    __shared__ __align__(128) uint8_t sA[16][512]; // [16][256 BF16] = 8 KB
    __shared__ __align__(128) uint8_t sB[16][512]; // [16][256 BF16] = 8 KB
    __shared__ float s_unary[16];

    // Load unary[pos, 0..top_k-1]
    if (tid < 16) {
        s_unary[tid] = (tid < top_k) ? __bfloat162float(unary[static_cast<int64_t>(pos) * top_k + tid]) : 0.0f;
    }

    // Cooperative load of A (pred[p] * hidden) and B (succ[c]) across 256 threads:
    // 16 rows * 32 uint4 chunks (256 BF16 = 32 * 8) = 512 chunks -> 2 chunks/thread!
    const __nv_bfloat16* h_ptr = hidden + static_cast<int64_t>(pos) * rank;
    int64_t anc = static_cast<int64_t>(anchor_ids[static_cast<int64_t>(req) * anchor_stride]);
    if (anc < 0) anc = 0;
    if (anc >= vocab_size) anc = vocab_size - 1;

    for (int idx = tid; idx < 16 * (rank >> 3); idx += 256) {
        int r = idx / (rank >> 3);
        int c8 = idx % (rank >> 3); // 0..31 (8 BF16s each)
        int kc = c8 >> 2;           // 0..7 (chunks of 64 bytes? 4 * 8 BF16 = 32 BF16 = 64B = 1 swiz64 row)
        int col16 = c8 & 3;         // 0..3 (16B chunks inside 64B)

        // Store in 4 blocks of [16][64B] swizzled for ldmatrix.x4 (`swiz64_ldm`)
        // Offset in row r: kc * 64 + swiz64_ldm(r, col16)
        uint4 hv = *reinterpret_cast<const uint4*>(&h_ptr[c8 * 8]);
        if (r < top_k) {
            int64_t pid = (step == 0)
                ? anc
                : static_cast<int64_t>(cand_ids[static_cast<int64_t>(pos - 1) * top_k + r]);
            if (pid < 0) pid = 0;
            if (pid >= vocab_size) pid = vocab_size - 1;
            uint4 pv = *reinterpret_cast<const uint4*>(&pred_tbl[pid * rank + c8 * 8]);
            const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hv);
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
            uint4 av;
            __nv_bfloat162* ab = reinterpret_cast<__nv_bfloat162*>(&av);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 hf = __bfloat1622float2(hb[j]);
                float2 pf = __bfloat1622float2(pb[j]);
                ab[j] = __floats2bfloat162_rn(pf.x * hf.x, pf.y * hf.y);
            }
            *reinterpret_cast<uint4*>(&sA[r][kc * 64 + swiz64_ldm(r, col16)]) = av;

            int64_t cid = static_cast<int64_t>(cand_ids[static_cast<int64_t>(pos) * top_k + r]);
            if (cid < 0) cid = 0;
            if (cid >= vocab_size) cid = vocab_size - 1;
            *reinterpret_cast<uint4*>(&sB[r][kc * 64 + swiz64_ldm(r, col16)]) =
                *reinterpret_cast<const uint4*>(&succ_tbl[cid * rank + c8 * 8]);
        } else {
            *reinterpret_cast<uint4*>(&sA[r][kc * 64 + swiz64_ldm(r, col16)]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sB[r][kc * 64 + swiz64_ldm(r, col16)]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    // Warp 0 executes mma.sync.aligned.m16n8k16 across all K=rank
    if (tid < 32) {
        const int lane = tid;
        const int gid = lane >> 2;
        const int t4  = lane & 3;
        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        const int n_k64 = rank >> 5; // rank / 32 (each 64B = 32 BF16)
        for (int kc = 0; kc < n_k64; ++kc) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c16_0 = ks * 2;
                const int c16_1 = ks * 2 + 1;
                uint32_t a0, a1, a2, a3;
                {
                    int r = lane & 15;
                    int c16 = (lane < 16) ? c16_0 : c16_1;
                    ldmatrix_x4(a0, a1, a2, a3, &sA[r][kc * 64 + swiz64_ldm(r, c16)]);
                }
                uint32_t b0, b1, b2, b3;
                {
                    int r = lane & 15;
                    int c16 = (lane < 16) ? c16_0 : c16_1;
                    ldmatrix_x4(b0, b1, b2, b3, &sB[r][kc * 64 + swiz64_ldm(r, c16)]);
                }
                // Wait: ldmatrix.x4 loads 4 8x8 matrices: matrix 0=(r0..7, c0), 1=(r8..15, c0), 2=(r0..7, c1), 3=(r8..15, c1)
                // For m16n8k16 B (col-major = B^T): b_reg[0] needs (N=0..7, K=0..15) = (b0, b2)! b_reg[1] needs (N=8..15, K=0..15) = (b1, b3)!
                mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                                  a0, a1, a2, a3, b0, b2,
                                  acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                                  a0, a1, a2, a3, b1, b3,
                                  acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
            }
        }

        const int p0 = gid;
        const int p1 = gid + 8;
        float* out_p = out_scores + static_cast<int64_t>(pos) * top_k * top_k;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int c0 = n * 8 + t4 * 2;
            const int c1 = c0 + 1;
            if (p0 < top_k) {
                if (c0 < top_k) out_p[p0 * top_k + c0] = acc[n][0] + s_unary[c0];
                if (c1 < top_k) out_p[p0 * top_k + c1] = acc[n][1] + s_unary[c1];
            }
            if (p1 < top_k) {
                if (c0 < top_k) out_p[p1 * top_k + c0] = acc[n][2] + s_unary[c0];
                if (c1 < top_k) out_p[p1 * top_k + c1] = acc[n][3] + s_unary[c1];
            }
        }
    }
}

} // namespace

void qwen4_dflash2_grouped_conv_sm121(
    torch::Tensor x,
    torch::Tensor delta,
    torch::Tensor base,
    torch::Tensor out,
    int64_t block_size,
    int64_t group_size)
{
    const int32_t num_rows = static_cast<int32_t>(x.size(0));
    const int32_t num_channels = static_cast<int32_t>(x.size(1));
    if (num_rows <= 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    dflash2_grouped_conv_kernel<<<num_rows, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(delta.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(base.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        x.stride(0), delta.stride(0), delta.stride(1), base.stride(0), out.stride(0),
        num_channels, static_cast<int32_t>(block_size), static_cast<int32_t>(group_size));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qwen4_dflash2_kv_append_packed_sm121(
    torch::Tensor all_kv,
    torch::Tensor k_norm_w,
    torch::Tensor cos_sin_cache,
    torch::Tensor positions,
    torch::Tensor kv_cache_ptrs,
    torch::Tensor slot_mappings,
    int64_t kv_stride_b,
    int64_t kv_stride_h,
    int64_t kv_stride_t,
    int64_t slot_stride_l,
    int64_t block_size,
    double v_scale,
    double eps,
    bool is_neox)
{
    const int32_t num_ctx = static_cast<int32_t>(all_kv.size(0));
    const int32_t num_layers = static_cast<int32_t>(all_kv.size(1));
    const int32_t num_kv_heads = static_cast<int32_t>(all_kv.size(3));
    const int32_t head_dim = static_cast<int32_t>(all_kv.size(4));
    if (num_ctx <= 0) return;
    TORCH_CHECK(head_dim == 128, "dflash2_kv_append_packed_sm121 expects head_dim=128");

    auto stream = c10::cuda::getCurrentCUDAStream();
    dim3 grid(num_ctx, num_layers, num_kv_heads);

    const auto* kvp = reinterpret_cast<const __nv_bfloat16*>(all_kv.data_ptr());
    const auto* knw = reinterpret_cast<const __nv_bfloat16*>(k_norm_w.data_ptr());
    const auto* ptrs = kv_cache_ptrs.data_ptr<int64_t>();
    const auto* slots = slot_mappings.data_ptr<int64_t>();

    auto launch = [&]<typename PosT, typename CosT>(const PosT* pos_p, const CosT* cs_p) {
        dflash2_kv_append_packed_kernel<PosT, CosT><<<grid, 128, 0, stream>>>(
            kvp, knw, cs_p, pos_p, ptrs, slots,
            kv_stride_b, kv_stride_h, kv_stride_t, slot_stride_l,
            num_layers, num_kv_heads, head_dim, static_cast<int32_t>(block_size),
            static_cast<float>(v_scale), static_cast<float>(eps), is_neox);
    };

    if (positions.scalar_type() == torch::kInt64) {
        if (cos_sin_cache.scalar_type() == torch::kFloat32) {
            launch(positions.data_ptr<int64_t>(), cos_sin_cache.data_ptr<float>());
        } else {
            launch(positions.data_ptr<int64_t>(), reinterpret_cast<const __nv_bfloat16*>(cos_sin_cache.data_ptr()));
        }
    } else {
        if (cos_sin_cache.scalar_type() == torch::kFloat32) {
            launch(positions.data_ptr<int32_t>(), cos_sin_cache.data_ptr<float>());
        } else {
            launch(positions.data_ptr<int32_t>(), reinterpret_cast<const __nv_bfloat16*>(cos_sin_cache.data_ptr()));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qwen4_dflash2_score_edges_sm121(
    torch::Tensor pred_tbl,
    torch::Tensor succ_tbl,
    torch::Tensor cand_ids,
    torch::Tensor unary,
    torch::Tensor hidden,
    torch::Tensor anchor_ids,
    torch::Tensor out_scores)
{
    const int32_t B = static_cast<int32_t>(cand_ids.size(0));
    const int32_t num_steps = static_cast<int32_t>(cand_ids.size(1));
    const int32_t top_k = static_cast<int32_t>(cand_ids.size(2));
    const int32_t rank = static_cast<int32_t>(hidden.size(2));
    if (B <= 0 || num_steps <= 0) return;

    auto stream = c10::cuda::getCurrentCUDAStream();
    const int32_t grid = B * num_steps;
    const int64_t vocab_size = static_cast<int64_t>(pred_tbl.size(0));
    const int64_t anchor_stride = anchor_ids.stride(0);

    const auto* pt = reinterpret_cast<const __nv_bfloat16*>(pred_tbl.data_ptr());
    const auto* st = reinterpret_cast<const __nv_bfloat16*>(succ_tbl.data_ptr());
    const auto* un = reinterpret_cast<const __nv_bfloat16*>(unary.data_ptr());
    const auto* hd = reinterpret_cast<const __nv_bfloat16*>(hidden.data_ptr());
    auto* os = out_scores.data_ptr<float>();

    if (cand_ids.scalar_type() == torch::kInt64) {
        dflash2_score_edges_kernel<int64_t><<<grid, 256, 0, stream>>>(
            pt, st, cand_ids.data_ptr<int64_t>(), un, hd, anchor_ids.data_ptr<int64_t>(),
            os, anchor_stride, vocab_size, num_steps, top_k, rank);
    } else {
        dflash2_score_edges_kernel<int32_t><<<grid, 256, 0, stream>>>(
            pt, st, cand_ids.data_ptr<int32_t>(), un, hd, anchor_ids.data_ptr<int32_t>(),
            os, anchor_stride, vocab_size, num_steps, top_k, rank);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qwen4_dflash2_grouped_conv_sm121", &qwen4_dflash2_grouped_conv_sm121,
          "DFlash2 grouped conv (sm_121a)");
    m.def("qwen4_dflash2_kv_append_packed_sm121", &qwen4_dflash2_kv_append_packed_sm121,
          "DFlash2 fused context K-norm + RoPE + packed multi-layer KV append (sm_121a)");
    m.def("qwen4_dflash2_score_edges_sm121", &qwen4_dflash2_score_edges_sm121,
          "DFlash2 m16n8k16 TC candidate edge scoring (sm_121a)");
}
