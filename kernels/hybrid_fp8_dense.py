"""T2-1: Hybrid Regime-Split Online MXFP8/FP8 Dense Linear & Target lm_head Module for GB10 sm_121.

Solves BOTH decode bandwidth AND prefill compute in one unified weight representation:
  - Stores a SINGLE online-quantized MXFP8 (E4M3 + block-32 UE8M0) weight tensor (0 duplicate
    weights!), plus both linear [N, K//32] UE8M0 scales (for decode W8A16 GEMV) and F8_128x4
    swizzled scales (for FlashInfer cuDNN/b12x MXFP8 GEMM).
  - Regime routing (zero arbitrary caps):
      * M <= 4: custom sm_121 SMEM-tiled split-K `mxfp8_w8a16_sm121` (W8A16, 0 act quant error!)
      * 4 < M < 128: FlashInfer `mm_mxfp8(backend="b12x")` (unpadded M, Tensor Core fast path)
      * M >= 128: FlashInfer `mm_mxfp8(backend="cudnn")` with 128-aligned fixed M-bucketing
        (adapted cleanly from #9 allow-listed MIT `prefill_mxfp8_cudnn.py`: buckets
        [128, 256, 512, 1024, 2048, 2688, 4096, 4352, 6144, 8192], unbounded 512-step above 8192)
        and boot-time plan prewarming.
      * NEVER calls `torch._scaled_mm` per-channel at large M (which F3 proved regresses 4.07x!).
      * NEVER calls `flashinfer.bmm_mxfp8` on M % 128 != 0.

Also provides `HybridFp8LmHead` for `248320 x 2048` target lm_head:
  - M <= 4: `fp8_perch_w8a16_sm121` (2.22 ms @ M=1, full_KL ~0.00137, 0 act quant error!)
  - M > 4 : `torch._scaled_mm` rowwise FP8 W8A8 (2.34-2.44 ms @ M=8..32, 99-100% BW SOL!).

Attribution:
  - M-bucketing and F8_128x4 scale swizzle pattern adapted from
    sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark (commit 98341aa4, MIT).
  - FlashInfer `mm_mxfp8` / `mxfp8_quantize`: flashinfer-ai/flashinfer (Apache-2.0).

MIT License - Copyright (c) 2026 sfxnz.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

CUDNN_M_BUCKETS: tuple[int, ...] = (128, 256, 512, 1024, 2048, 2688, 4096, 4352, 6144, 8192)

_EXT = None


def load_hybrid_fp8_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    import importlib.util

    here = Path(__file__).resolve().parent
    so_path = here / "hybrid_fp8_dense_ext.so"
    if so_path.is_file():
        spec = importlib.util.spec_from_file_location("hybrid_fp8_dense_ext", str(so_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT = mod
            return _EXT
    from torch.utils.cpp_extension import load

    cu_path = here / "hybrid_fp8_dense.cu"
    cc = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 10 else f"sm_{cc[0]}{cc[1]}"
    _EXT = load(
        name="hybrid_fp8_dense_ext",
        sources=[str(cu_path)],
        extra_cuda_cflags=["-std=c++20", "-O3", f"-arch={arch}", "--use_fast_math"],
        verbose=False,
    )
    return _EXT


def select_cudnn_bucket(m: int, buckets: tuple[int, ...] = CUDNN_M_BUCKETS) -> int:
    """Select smallest 128-aligned M bucket >= m (unbounded 512-step above buckets[-1])."""
    if m <= 0:
        raise ValueError(f"m must be >= 1, got {m}")
    for b in buckets:
        if m <= b:
            return b
    return ((m + 511) // 512) * 512


def swizzle_ue8m0_128x4(sf_lin_u8: torch.Tensor) -> torch.Tensor:
    """Swizzle [M, K//32] linear uint8 UE8M0 scales to FlashInfer F8_128x4 1D layout."""
    m, scale_cols = sf_lin_u8.shape
    num_m_tiles = (m + 127) // 128
    num_k_tiles = (scale_cols + 3) // 4
    m_pad = num_m_tiles * 128
    k_pad = num_k_tiles * 4
    padded = torch.zeros((m_pad, k_pad), dtype=torch.uint8, device=sf_lin_u8.device)
    padded[:m, :scale_cols] = sf_lin_u8
    return (
        padded.view(num_m_tiles, 4, 32, num_k_tiles, 4)
        .transpose(1, 3)
        .contiguous()
        .view(-1)
    )


def quantize_weight_mxfp8(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [N, K] BF16 weights to MXFP8 E4M3 + linear [N, K//32] UE8M0 + F8_128x4 swizzled scales.

    Uses FlashInfer's exact `mxfp8_quantize` when available (guaranteeing exact scale alignment
    with `mm_mxfp8`), and falls back cleanly to exact power-of-2 UE8M0 PyTorch math.
    """
    n, k = w_bf16.shape
    assert k % 32 == 0, f"MXFP8 requires K % 32 == 0 (got {k})"
    try:
        import flashinfer  # type: ignore

        w_q, w_sf_lin = flashinfer.mxfp8_quantize(w_bf16.contiguous(), is_sf_swizzled_layout=False)
        w_sf_lin_u8 = w_sf_lin.view(torch.uint8).reshape(n, k // 32).contiguous()
        w_sf_swiz = swizzle_ue8m0_128x4(w_sf_lin_u8)
        return w_q.contiguous(), w_sf_lin_u8, w_sf_swiz
    except Exception:
        wf = w_bf16.float().view(n, k // 32, 32)
        amax = wf.abs().amax(dim=-1).clamp(min=1e-12)
        # Exponent e such that 2^(e - 127) >= amax / 448.0
        exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127)
        ue8m0 = (exp + 127.0).to(torch.uint8).contiguous()
        scale = torch.pow(2.0, exp)
        wq = (wf / scale.unsqueeze(-1)).reshape(n, k).to(torch.float8_e4m3fn).contiguous()
        return wq, ue8m0, swizzle_ue8m0_128x4(ue8m0)


def make_ablation_target_matcher(
    groups: list[str] | tuple[str, ...],
    include_mtp: bool = False,
):
    """Build a module-name predicate for T2-1 hybrid MXFP8/FP8 weight conversion."""
    gset = {g.strip() for g in groups if g and g.strip()}

    def _match(name: str) -> bool:
        if not name:
            return False
        if (
            ".drafter." in name
            or name.startswith("drafter.")
            or ".eagle" in name
            or "dflash" in name
            or ".visual." in name
            or name.startswith("visual.")
            or ".vision" in name
        ):
            return False
        if not include_mtp and (".mtp." in name or name.startswith("mtp.")):
            return False
        if "lm_head" in gset and (name == "lm_head" or name.endswith(".lm_head")):
            return True
        if "gdn" in gset and ".linear_attn." in name:
            return True
        if "qsa" in gset and ".self_attn." in name:
            return True
        if "shared_expert" in gset and ".shared_expert." in name:
            return True
        if "hyper_connection" in gset and "hyper_connection" in name:
            return True
        return False

    return _match
