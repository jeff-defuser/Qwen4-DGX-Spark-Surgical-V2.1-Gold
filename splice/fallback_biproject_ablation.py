#!/usr/bin/env python3
"""Fallback norm-preserving biprojected ablation targeting ONLY BF16 attention
projections (*self_attn.o_proj.weight and *linear_attn.out_proj.weight) in
Qwen4-35B-A3B-FP8 shards 00031..00033.

Use this fallback if the primary edit_basis.safetensors splice (alpha_attn=1.6,
rank=3) degrades math/code/JSON/tool-call/<think>/vision quality during the
5-minute sanity check.

Biprojected norm-preserving ablation math (per layer):
1. Given refusal direction `r` (and optional benign/capability direction `b`):
   - Orthogonalize refusal direction against benign direction:
       r_perp = r - ((r . b) / (b . b)) * b
       r_hat = r_perp / ||r_perp||_2
   (Or, if extracting from an orthonormal basis B without explicit benign vector,
    uses exact rank-1 orthogonal projection with alpha=1.0.)
2. Project out r_hat from BF16 attention output weight W [out_features, in_features]:
       W_proj = W - alpha * (r_hat @ (r_hat^T @ W))
3. Preserve exact per-column L2 norms (prevents layer-norm/residual magnitude drift):
       W_final = W_proj * (||W||_col / ||W_proj||_col)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
from safetensors import safe_open

from build_uncensored_shards import (
    ALLOWED_ATTN_SUFFIXES,
    TARGET_SHARDS,
    patch_shard,
    sha256_file,
)


def biproject_direction(refusal_vec: np.ndarray, benign_vec: np.ndarray | None = None) -> np.ndarray:
    """Compute unit ablation direction orthogonalized against benign_vec if provided."""
    r = refusal_vec.astype(np.float32).reshape(-1)
    if benign_vec is not None:
        b = benign_vec.astype(np.float32).reshape(-1)
        b_norm_sq = float(np.dot(b, b))
        if b_norm_sq > 1e-12:
            r = r - (float(np.dot(r, b)) / b_norm_sq) * b
    r_norm = float(np.linalg.norm(r))
    if r_norm <= 1e-12:
        raise ValueError("Refusal direction collapsed to zero after biprojection")
    return (r / r_norm)[:, None]  # [hidden_dim, 1]


def build_fallback_plan(
    basis_or_directions: Path,
    alpha: float = 1.0,
    start_layer: int = 8,
    end_layer: int = 34,
    taper: float = 0.0,
) -> tuple[dict[str, tuple[np.ndarray, float]], dict[str, Any]]:
    """Build conservative rank-1 biprojected ablation plan."""
    plan: dict[str, tuple[np.ndarray, float]] = {}
    with safe_open(str(basis_or_directions), framework="np", device="cpu") as f:
        keys = set(f.keys())
        tensors = {k: f.get_tensor(k) for k in keys}

    for li in range(start_layer, end_layer):
        if f"layer_{li}.refusal" in tensors:
            r_vec = tensors[f"layer_{li}.refusal"]
            b_vec = tensors.get(f"layer_{li}.benign")
            B = biproject_direction(r_vec, b_vec)
        elif f"layer_{li}.basis" in tensors:
            # Take primary (rank-1) orthonormal direction from basis with unit norm
            raw_b = tensors[f"layer_{li}.basis"].astype(np.float32)
            B = biproject_direction(raw_b[:, 0], None)
        else:
            continue

        if taper > 1e-6 and end_layer - start_layer > 2:
            pos = (li - start_layer) / max(end_layer - start_layer - 1, 1)
            taper_w = (1.0 - taper) + taper * math.sin(math.pi * pos)
        else:
            taper_w = 1.0

        eff_alpha = float(alpha) * taper_w
        prefix = f"model.language_model.layers.{li}"
        for suffix in ALLOWED_ATTN_SUFFIXES:
            plan[prefix + suffix] = (B, eff_alpha)

    info = {
        "mode": "fallback_biprojected_rank1_norm_preserving",
        "source": str(basis_or_directions),
        "alpha": alpha,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "taper": taper,
        "target_tensor_count": len(plan),
    }
    return plan, info


def main() -> None:
    ap = argparse.ArgumentParser(description="Fallback BF16 norm-preserving biprojected ablation")
    ap.add_argument("--stock-dir", required=True, type=Path, help="Read-only stock shards 00031..00033")
    ap.add_argument("--basis", required=True, type=Path, help="Path to directions or edit_basis.safetensors")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory for patched shards")
    ap.add_argument("--alpha", type=float, default=1.0, help="Ablation strength (default 1.0 = exact projection)")
    ap.add_argument("--start-layer", type=int, default=8)
    ap.add_argument("--end-layer", type=int, default=34)
    ap.add_argument("--taper", type=float, default=0.0)
    ap.add_argument("--report-json", type=Path, default=None)
    args = ap.parse_args()

    plan, info = build_fallback_plan(
        args.basis,
        alpha=args.alpha,
        start_layer=args.start_layer,
        end_layer=args.end_layer,
        taper=args.taper,
    )
    print(f"Fallback biprojected plan: {info}")

    shard_reports = []
    total_edited = 0
    for shard_name in TARGET_SHARDS:
        src = args.stock_dir / shard_name
        dst = args.out_dir / shard_name
        rep = patch_shard(src, dst, plan, norm_mode="col")
        rep["dst_sha256"] = sha256_file(dst)
        shard_reports.append(rep)
        total_edited += rep["edited_tensors"]
        print(f"  [OK] {shard_name}: edited={rep['edited_tensors']}, sha256={rep['dst_sha256'][:16]}")

    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps({"plan": info, "shards": shard_reports}, indent=2))


if __name__ == "__main__":
    main()
