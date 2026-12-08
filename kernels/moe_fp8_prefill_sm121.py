# SPDX-License-Identifier: MIT
# Copyright (c) 2026 sfxnz.
"""T2-2 Python loader & runtime wrapper for Blackwell sm_121a FP8 TC prefill MoE."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

NUM_EXPERTS = 256
TOP_K = 8
HIDDEN = 2048
INTER = 512

_EXT = None


def _load_prebuilt_ext(name: str, so_stem: str):
    so_path = Path(__file__).resolve().parent / f"{so_stem}.so"
    if so_path.is_file():
        spec = importlib.util.spec_from_file_location(name, str(so_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    return None


def load_moe_prefill_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    _EXT = _load_prebuilt_ext("moe_fp8_prefill_sm121_ext", "moe_fp8_prefill_sm121_ext")
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load

    here = Path(__file__).resolve().parent
    cu_path = here / "moe_fp8_prefill_sm121.cu"
    cc = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 10 else f"sm_{cc[0]}{cc[1]}"
    _EXT = load(
        name="moe_fp8_prefill_sm121_ext",
        sources=[str(cu_path)],
        extra_cuda_cflags=["-O3", f"-arch={arch}", "--use_fast_math"],
        verbose=False,
    )
    return _EXT


def run_moe_fp8_prefill_sm121(
    x_bf16: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    scratch: dict[str, torch.Tensor] | None = None,
    bm_mode: int = 0,
) -> torch.Tensor:
    """Execute fused Blackwell sm_121a block-128x128 FP8 TC prefill MoE (0 host sync, topk_ids guarded)."""
    ext = load_moe_prefill_ext()
    m = int(x_bf16.size(0))
    top_k = int(topk_ids.size(1))
    e = int(w13_fp8.size(0))
    n_pairs = m * top_k
    dev = x_bf16.device

    if m == 0 or n_pairs == 0:
        return torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=dev)

    flat_ids = topk_ids.reshape(-1)
    # Guard topk_ids < 0 || topk_ids >= e with ZERO .item() syncs: invalid pairs bucket to `e`
    # and are ignored by cumsum[:e] and masked in moe_reduce_weighted_topk_bf16_kernel.
    valid = (flat_ids >= 0) & (flat_ids < e)
    safe_ids = torch.where(valid, flat_ids, e)
    counts = torch.bincount(safe_ids, minlength=e + 1)[:e].to(torch.int32)
    exp_offsets = torch.zeros(e + 1, dtype=torch.int32, device=dev)
    exp_offsets[1:] = torch.cumsum(counts, dim=0, dtype=torch.int32)
    _, sorted_pairs = torch.sort(safe_ids)
    sorted_pairs_i32 = sorted_pairs.to(torch.int32).contiguous()
    flat_ids_i32 = flat_ids.to(torch.int32).contiguous()

    use_bm128 = (bm_mode == 128) or (bm_mode == 0 and n_pairs > 48 * e)
    bm = 128 if use_bm128 else 64
    max_tiles = min(n_pairs, (n_pairs // bm) + e)

    if (
        scratch is None
        or scratch.get("x_fp8", torch.empty(0)).size(0) < m
        or scratch.get("pair_out", torch.empty(0)).size(0) < n_pairs
        or scratch.get("tile_expert", torch.empty(0)).size(0) < max_tiles
    ):
        x_fp8 = torch.empty((m, HIDDEN), dtype=torch.uint8, device=dev)
        x_scale = torch.empty((m, HIDDEN // 64), dtype=torch.float32, device=dev)
        act_fp8 = torch.empty((n_pairs, INTER), dtype=torch.uint8, device=dev)
        act_scale = torch.empty((n_pairs, INTER // 64), dtype=torch.float32, device=dev)
        pair_out = torch.empty((n_pairs, HIDDEN), dtype=torch.bfloat16, device=dev)
        alloc_tiles = max(max_tiles, (n_pairs // 64) + e + 1)
        tile_expert = torch.empty((alloc_tiles,), dtype=torch.int32, device=dev)
        tile_start = torch.empty((alloc_tiles,), dtype=torch.int32, device=dev)
        tile_len = torch.empty((alloc_tiles,), dtype=torch.int32, device=dev)
        num_tiles_t = torch.empty((1,), dtype=torch.int32, device=dev)
        if scratch is not None:
            scratch.update({
                "x_fp8": x_fp8, "x_scale": x_scale, "act_fp8": act_fp8, "act_scale": act_scale,
                "pair_out": pair_out, "tile_expert": tile_expert, "tile_start": tile_start,
                "tile_len": tile_len, "num_tiles_t": num_tiles_t,
            })
    else:
        x_fp8 = scratch["x_fp8"][:m]
        x_scale = scratch["x_scale"][:m]
        act_fp8 = scratch["act_fp8"][:n_pairs]
        act_scale = scratch["act_scale"][:n_pairs]
        pair_out = scratch["pair_out"][:n_pairs]
        tile_expert = scratch["tile_expert"]
        tile_start = scratch["tile_start"]
        tile_len = scratch["tile_len"]
        num_tiles_t = scratch["num_tiles_t"]

    out_bf16 = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=dev)

    ext.qwen4_moe_fp8_prefill_sm121(
        x_bf16.contiguous(),
        w13_fp8.view(torch.uint8).contiguous(),
        w13_scale.contiguous(),
        w2_fp8.view(torch.uint8).contiguous(),
        w2_scale.contiguous(),
        exp_offsets,
        sorted_pairs_i32,
        flat_ids_i32,
        topk_weights.reshape(-1).to(torch.float32).contiguous(),
        x_fp8,
        x_scale,
        act_fp8,
        act_scale,
        pair_out,
        tile_expert,
        tile_start,
        tile_len,
        num_tiles_t,
        out_bf16,
        top_k,
        max_tiles,
        bm_mode,
    )
    return out_bf16
