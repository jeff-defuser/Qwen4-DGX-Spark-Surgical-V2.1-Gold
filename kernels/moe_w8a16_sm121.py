# SPDX-License-Identifier: MIT
# Copyright (c) 2026 sfxnz.
"""O1: Blackwell sm_121a Small-M (M=1..255) W8A16 Tensor Core MoE loader & scratch manager."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

NUM_EXPERTS = 256
TOP_K = 8
MAX_TOP_K = 16
HIDDEN = 2048
INTER = 512
MAX_SMALL_M = 255

_EXT = None
_STATIC_SCRATCH: dict[str, torch.Tensor] = {}


def load_moe_w8a16_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    so_path = Path(__file__).resolve().parent / "moe_w8a16_sm121_ext.so"
    if so_path.is_file():
        spec = importlib.util.spec_from_file_location("moe_w8a16_sm121_ext", str(so_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT = mod
            return _EXT
    from torch.utils.cpp_extension import load

    here = Path(__file__).resolve().parent
    cu_path = here / "moe_w8a16_sm121.cu"
    cc = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 10 else f"sm_{cc[0]}{cc[1]}"
    _EXT = load(
        name="moe_w8a16_sm121_ext",
        sources=[str(cu_path)],
        extra_cuda_cflags=["-std=c++20", "-O3", f"-arch={arch}", "--use_fast_math"],
        verbose=False,
    )
    return _EXT


def init_static_scratch(device: torch.device | str = "cuda") -> dict[str, torch.Tensor]:
    """Pre-allocate fixed static scratch once before CUDA graph capture (zero capture-time allocs)."""
    dev_key = str(device)
    if _STATIC_SCRATCH.get("_device") == dev_key:
        return _STATIC_SCRATCH
    max_pairs = MAX_SMALL_M * MAX_TOP_K
    max_tiles = min(max_pairs, NUM_EXPERTS + (max_pairs // 8)) + 8
    _STATIC_SCRATCH.clear()
    _STATIC_SCRATCH.update({
        "_device": dev_key,  # type: ignore[dict-item]
        "w13_bf16": torch.empty((max_pairs, 2 * INTER), dtype=torch.bfloat16, device=device),
        "down8_m1": torch.empty((MAX_TOP_K, HIDDEN), dtype=torch.bfloat16, device=device),
        "sorted_token_ids": torch.empty((max_pairs,), dtype=torch.int32, device=device),
        "sorted_weights": torch.empty((max_pairs,), dtype=torch.float32, device=device),
        "tile_expert_id": torch.empty((max_tiles,), dtype=torch.int32, device=device),
        "tile_m_start": torch.empty((max_tiles,), dtype=torch.int32, device=device),
        "tile_m_len": torch.empty((max_tiles,), dtype=torch.int32, device=device),
        "d_num_tiles": torch.empty((1,), dtype=torch.int32, device=device),
        "out_fp32": torch.empty((max_pairs, HIDDEN // 2), dtype=torch.float32, device=device),
    })
    return _STATIC_SCRATCH


def run_moe_w8a16_sm121(
    x_bf16: torch.Tensor,
    w13_u8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out_bf16: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run O1 W8A16 TC MoE (M=1..255). CUDA-graph safe, zero host sync, topk_ids guarded."""
    m = int(x_bf16.size(0))
    if out_bf16 is None:
        out_bf16 = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=x_bf16.device)
    if m == 0:
        return out_bf16
    ext = load_moe_w8a16_ext()
    sc = init_static_scratch(x_bf16.device)
    ext.qwen4_moe_w8a16_sm121(
        x_bf16.contiguous(),
        w13_u8.view(torch.uint8).contiguous(),
        w13_scale.contiguous(),
        w2_u8.view(torch.uint8).contiguous(),
        w2_scale.contiguous(),
        topk_ids.contiguous(),
        (topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)).contiguous(),
        sc["w13_bf16"],
        sc["down8_m1"],
        sc["sorted_token_ids"],
        sc["sorted_weights"],
        sc["tile_expert_id"],
        sc["tile_m_start"],
        sc["tile_m_len"],
        sc["d_num_tiles"],
        sc["out_fp32"],
        out_bf16,
    )
    return out_bf16
