#!/usr/bin/env python3
"""Apply yanauto/Qwen4-35B-A3B-Heretic edit_basis.safetensors strictly to BF16 attention
output projection weights (self_attn.o_proj.weight and linear_attn.out_proj.weight)
inside Qwen4-35B-A3B-FP8 shards 00031..00033.

Guarantees:
- Never modifies source shard files.
- Never touches FP8 quantized tensors, FP8 block scales, routed experts, shared experts,
  visual.* weights, embeddings, norms, or lm_head.
- Preserves exact safetensors header JSON (__metadata__, key ordering, dtypes, shapes,
  data_offsets) and bit-exact payload bytes for all non-target tensors.
- Verifies dtypes, shapes, NaN/Inf absence, column-norm preservation, and byte-exact
  integrity of untouched tensors after writing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np
from safetensors import safe_open


ALLOWED_ATTN_SUFFIXES = (
    ".linear_attn.out_proj.weight",
    ".self_attn.o_proj.weight",
)

TARGET_SHARDS = (
    "model-00031-of-00033.safetensors",
    "model-00032-of-00033.safetensors",
    "model-00033-of-00033.safetensors",
)


def layer_taper_factor(layer_idx: int, start_layer: int, end_layer: int, taper: float) -> float:
    if taper <= 1e-6 or end_layer - start_layer <= 2:
        return 1.0
    pos = (layer_idx - start_layer) / max(end_layer - start_layer - 1, 1)
    return (1.0 - taper) + taper * math.sin(math.pi * pos)


def project_writer_matrix_np(
    w_bf16: np.ndarray,
    basis_f32: np.ndarray,
    alpha: float,
    norm_mode: str = "col",
) -> np.ndarray:
    """Apply Rank-k norm-preserving ablation projection to a 2D BF16 weight matrix."""
    if w_bf16.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape={w_bf16.shape}")
    if abs(alpha) <= 1e-9:
        return w_bf16

    w = w_bf16.astype(np.float32)
    B = basis_f32.astype(np.float32, copy=False)
    if B.shape[0] != w.shape[0]:
        raise ValueError(f"Basis dim {B.shape[0]} != weight out_features {w.shape[0]}")

    w_new = w - float(alpha) * (B @ (B.T @ w))
    if norm_mode == "col":
        old_n = np.maximum(np.linalg.norm(w, axis=0, keepdims=True), 1e-8)
        new_n = np.maximum(np.linalg.norm(w_new, axis=0, keepdims=True), 1e-8)
        w_new = w_new * (old_n / new_n)
    elif norm_mode == "row":
        old_n = np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-8)
        new_n = np.maximum(np.linalg.norm(w_new, axis=1, keepdims=True), 1e-8)
        w_new = w_new * (old_n / new_n)
    elif norm_mode != "none":
        raise ValueError(f"Unsupported norm_mode={norm_mode!r}")

    return w_new.astype(ml_dtypes.bfloat16)


def read_safetensors_header(path: Path) -> tuple[int, bytes, dict[str, Any], int]:
    """Return (header_len, raw_header_bytes, parsed_header_dict, data_base_offset)."""
    with path.open("rb") as f:
        len_bytes = f.read(8)
        if len(len_bytes) != 8:
            raise ValueError(f"Corrupt safetensors file (too short): {path}")
        (hdr_len,) = struct.unpack("<Q", len_bytes)
        raw_hdr = f.read(hdr_len)
        if len(raw_hdr) != hdr_len:
            raise ValueError(f"Corrupt safetensors header in {path}")
        hdr = json.loads(raw_hdr.decode("utf-8"))
        return hdr_len, raw_hdr, hdr, 8 + hdr_len


def load_edit_plan(
    basis_path: Path,
    rank_limit: int | None = None,
    alpha_override: float | None = None,
) -> tuple[dict[str, tuple[np.ndarray, float]], dict[str, Any]]:
    with safe_open(str(basis_path), framework="np", device="cpu") as bf:
        meta = bf.metadata() or {}
        if "params_json" not in meta:
            raise ValueError(f"Missing params_json metadata in {basis_path}")
        params = json.loads(meta["params_json"])
        basis_tensors = {k: bf.get_tensor(k) for k in bf.keys()}

    start_layer = int(params["start_layer"])
    end_layer = int(params["end_layer"])
    alpha_attn = float(alpha_override if alpha_override is not None else params["alpha_attn"])
    taper = float(params["layer_taper"])
    norm_mode = str(params["norm_mode"])

    plan: dict[str, tuple[np.ndarray, float]] = {}
    for li in range(start_layer, end_layer):
        B = basis_tensors[f"layer_{li}.basis"].astype(np.float32)
        if rank_limit is not None and rank_limit < B.shape[1]:
            B = B[:, :rank_limit]
        taper_w = layer_taper_factor(li, start_layer, end_layer, taper)
        eff_alpha = alpha_attn * taper_w
        if abs(eff_alpha) <= 1e-9:
            continue
        prefix = f"model.language_model.layers.{li}"
        for suffix in ALLOWED_ATTN_SUFFIXES:
            plan[prefix + suffix] = (B, eff_alpha)

    info = {
        "source_basis": str(basis_path),
        "params": params,
        "alpha_attn_effective": alpha_attn,
        "rank_limit": rank_limit,
        "norm_mode": norm_mode,
        "target_tensor_count": len(plan),
    }
    return plan, info


def patch_shard(
    src_path: Path,
    dst_path: Path,
    edit_plan: dict[str, tuple[np.ndarray, float]],
    norm_mode: str,
) -> dict[str, Any]:
    hdr_len, raw_hdr, hdr, data_base = read_safetensors_header(src_path)
    tensor_keys = [k for k in hdr.keys() if k != "__metadata__"]

    # Identify strictly BF16 attention projection targets in this shard
    targets_in_shard: list[str] = []
    replacements: dict[str, bytes] = {}
    stats: list[dict[str, Any]] = []

    with src_path.open("rb") as f:
        for k in tensor_keys:
            if k not in edit_plan:
                continue
            spec = hdr[k]
            dtype_str = spec["dtype"]
            shape = tuple(spec["shape"])
            start_off, end_off = spec["data_offsets"]
            byte_len = end_off - start_off

            if dtype_str != "BF16":
                raise RuntimeError(
                    f"SAFETY ABORT: target key {k} has dtype={dtype_str} (expected BF16)"
                )
            if not (k.endswith(".self_attn.o_proj.weight") or k.endswith(".linear_attn.out_proj.weight")):
                raise RuntimeError(f"SAFETY ABORT: non-attention key {k} in edit plan")
            if len(shape) != 2 or byte_len != shape[0] * shape[1] * 2:
                raise RuntimeError(
                    f"SAFETY ABORT: unexpected shape/byte_len for {k}: shape={shape}, bytes={byte_len}"
                )

            f.seek(data_base + start_off)
            raw_bytes = f.read(byte_len)
            if len(raw_bytes) != byte_len:
                raise RuntimeError(f"Short read on {k} in {src_path}")

            w_bf16 = np.frombuffer(raw_bytes, dtype=ml_dtypes.bfloat16).reshape(shape)
            B_f32, eff_alpha = edit_plan[k]
            w_new_bf16 = project_writer_matrix_np(w_bf16, B_f32, eff_alpha, norm_mode=norm_mode)

            w_f32 = w_bf16.astype(np.float32)
            w_new_f32 = w_new_bf16.astype(np.float32)
            if not np.all(np.isfinite(w_new_f32)):
                raise RuntimeError(f"Non-finite values produced for {k}")

            diff = np.abs(w_new_f32 - w_f32)
            rel_frob = float(np.linalg.norm(w_new_f32 - w_f32) / max(np.linalg.norm(w_f32), 1e-8))
            col_norm_err = float(
                np.max(
                    np.abs(np.linalg.norm(w_new_f32, axis=0) - np.linalg.norm(w_f32, axis=0))
                    / np.maximum(np.linalg.norm(w_f32, axis=0), 1e-8)
                )
            )

            out_bytes = np.ascontiguousarray(w_new_bf16).tobytes()
            if len(out_bytes) != byte_len:
                raise RuntimeError(f"Byte length mismatch for {k}: {len(out_bytes)} != {byte_len}")

            targets_in_shard.append(k)
            replacements[k] = out_bytes
            stats.append(
                {
                    "key": k,
                    "shape": list(shape),
                    "dtype": dtype_str,
                    "alpha": round(eff_alpha, 6),
                    "max_abs_diff": round(float(np.max(diff)), 6),
                    "rel_frob_diff": round(rel_frob, 6),
                    "max_rel_col_norm_err": round(col_norm_err, 6),
                }
            )

    # Sort replacement ranges by data_offsets
    patch_spans = sorted(
        (
            hdr[k]["data_offsets"][0],
            hdr[k]["data_offsets"][1],
            k,
            replacements[k],
        )
        for k in targets_in_shard
    )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(".safetensors.tmp")
    total_size = src_path.stat().st_size
    payload_size = total_size - data_base

    with src_path.open("rb") as fin, tmp_path.open("wb") as fout:
        # Write exact 8-byte header length + exact raw JSON header
        fout.write(struct.pack("<Q", hdr_len))
        fout.write(raw_hdr)

        cursor = 0
        fin.seek(data_base)
        chunk_size = 16 * 1024 * 1024

        def copy_bytes(nbytes: int) -> None:
            rem = nbytes
            while rem > 0:
                buf = fin.read(min(chunk_size, rem))
                if not buf:
                    raise RuntimeError(f"Unexpected EOF copying from {src_path}")
                fout.write(buf)
                rem -= len(buf)

        for start_off, end_off, _k, rep_bytes in patch_spans:
            if start_off > cursor:
                copy_bytes(start_off - cursor)
            fin.seek(data_base + end_off)
            fout.write(rep_bytes)
            cursor = end_off

        if payload_size > cursor:
            copy_bytes(payload_size - cursor)

    tmp_path.replace(dst_path)

    # Post-write integrity verification
    verify_shard(src_path, dst_path, set(targets_in_shard))

    return {
        "shard": src_path.name,
        "total_tensors": len(tensor_keys),
        "edited_tensors": len(targets_in_shard),
        "untouched_tensors": len(tensor_keys) - len(targets_in_shard),
        "file_size_match": src_path.stat().st_size == dst_path.stat().st_size,
        "edits": stats,
    }


def verify_shard(src_path: Path, dst_path: Path, expected_edited: set[str]) -> None:
    if src_path.stat().st_size != dst_path.stat().st_size:
        raise RuntimeError(f"Size mismatch for {dst_path}")

    s_len, s_raw, s_hdr, s_base = read_safetensors_header(src_path)
    d_len, d_raw, d_hdr, d_base = read_safetensors_header(dst_path)
    if s_len != d_len or s_raw != d_raw or s_base != d_base:
        raise RuntimeError(f"Header mismatch in {dst_path}")

    with src_path.open("rb") as fs, dst_path.open("rb") as fd:
        for k, spec in s_hdr.items():
            if k == "__metadata__":
                continue
            start_off, end_off = spec["data_offsets"]
            length = end_off - start_off
            fs.seek(s_base + start_off)
            fd.seek(d_base + start_off)
            if k in expected_edited:
                # Confirm it actually changed (since alpha > 0) and has valid BF16 values
                b_src = fs.read(length)
                b_dst = fd.read(length)
                if b_src == b_dst:
                    raise RuntimeError(f"Expected edit on {k}, but bytes are identical!")
            else:
                # Confirm bit-exact equality for every untouched tensor (FP8, scales, experts, visual, etc.)
                rem = length
                while rem > 0:
                    c = min(4 * 1024 * 1024, rem)
                    bs = fs.read(c)
                    bd = fd.read(c)
                    if bs != bd:
                        raise RuntimeError(f"INTEGRITY VIOLATION: untouched tensor {k} modified!")
                    rem -= c


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Build BF16-only uncensored shards 00031..00033")
    ap.add_argument("--stock-dir", required=True, type=Path, help="Read-only dir containing stock shards 00031..00033")
    ap.add_argument("--basis", required=True, type=Path, help="Path to edit_basis.safetensors")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory for patched shards")
    ap.add_argument("--rank-limit", type=int, default=None, help="Optional rank cap (e.g. 1) for conservative splice")
    ap.add_argument("--alpha-override", type=float, default=None, help="Optional alpha_attn override (e.g. 1.0)")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional path to save splice audit JSON")
    args = ap.parse_args()

    edit_plan, plan_info = load_edit_plan(
        args.basis,
        rank_limit=args.rank_limit,
        alpha_override=args.alpha_override,
    )
    print(
        f"Loaded edit plan: layers {plan_info['params']['start_layer']}..{plan_info['params']['end_layer']-1}, "
        f"alpha_attn={plan_info['alpha_attn_effective']}, norm_mode={plan_info['norm_mode']}, "
        f"candidate_keys={plan_info['target_tensor_count']}"
    )

    shard_reports: list[dict[str, Any]] = []
    total_edited = 0
    for shard_name in TARGET_SHARDS:
        src = args.stock_dir / shard_name
        dst = args.out_dir / shard_name
        if not src.exists():
            raise FileNotFoundError(f"Missing stock shard: {src}")
        print(f"Patching {shard_name} (BF16 attention o_proj/out_proj only)...")
        rep = patch_shard(src, dst, edit_plan, norm_mode=plan_info["norm_mode"])
        rep["dst_sha256"] = sha256_file(dst)
        shard_reports.append(rep)
        total_edited += rep["edited_tensors"]
        print(
            f"  [OK] {shard_name}: edited={rep['edited_tensors']}/{rep['total_tensors']}, "
            f"untouched_bit_exact={rep['untouched_tensors']}, sha256={rep['dst_sha256'][:16]}"
        )

    summary = {
        "plan": plan_info,
        "total_edited_tensors": total_edited,
        "shards": shard_reports,
    }
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(summary, indent=2))
        print(f"Saved splice report -> {args.report_json}")

    print(f"Done. Total BF16 attention tensors edited: {total_edited}")


if __name__ == "__main__":
    main()
