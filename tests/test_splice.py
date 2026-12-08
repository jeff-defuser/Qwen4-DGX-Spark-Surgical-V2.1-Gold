"""Black-box safetensors integrity tests for splice/build_uncensored_shards.py and splice/fallback_biproject_ablation.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLICE_DIR = REPO_ROOT / "splice"
if str(SPLICE_DIR) not in sys.path:
    sys.path.insert(0, str(SPLICE_DIR))

from build_uncensored_shards import (  # noqa: E402
    TARGET_SHARDS,
    load_edit_plan,
    patch_shard,
    read_safetensors_header,
    sha256_file,
)
from fallback_biproject_ablation import build_fallback_plan  # noqa: E402


def _make_synthetic_shards(stock_dir: Path, hidden: int = 32, in_dim: int = 48) -> dict[str, dict[str, bytes]]:
    rng = np.random.default_rng(12345)
    shard_tensors = {
        TARGET_SHARDS[0]: {
            "model.language_model.layers.10.self_attn.o_proj.weight": rng.normal(
                0, 0.5, (hidden, in_dim)
            ).astype(ml_dtypes.bfloat16),
            "model.language_model.layers.10.mlp.experts.down_proj": rng.integers(
                0, 255, (4, hidden, in_dim), dtype=np.uint8
            ),
            "model.language_model.layers.10.mlp.experts.down_proj_scale_inv": rng.normal(
                1.0, 0.1, (4, 1, 1)
            ).astype(np.float32),
            "model.language_model.layers.10.input_layernorm.weight": rng.normal(
                1.0, 0.05, (hidden,)
            ).astype(ml_dtypes.bfloat16),
        },
        TARGET_SHARDS[1]: {
            "model.language_model.layers.11.linear_attn.out_proj.weight": rng.normal(
                0, 0.5, (hidden, in_dim)
            ).astype(ml_dtypes.bfloat16),
            "model.language_model.layers.11.mlp.shared_expert.down_proj.weight": rng.integers(
                0, 255, (hidden, in_dim), dtype=np.uint8
            ),
            "visual.blocks.0.attn.proj.weight": rng.normal(
                0, 0.5, (hidden, hidden)
            ).astype(ml_dtypes.bfloat16),
        },
        TARGET_SHARDS[2]: {
            "model.language_model.layers.12.self_attn.o_proj.weight": rng.normal(
                0, 0.5, (hidden, in_dim)
            ).astype(ml_dtypes.bfloat16),
            "lm_head.weight": rng.normal(0, 0.2, (64, hidden)).astype(ml_dtypes.bfloat16),
        },
    }

    raw_bytes_map: dict[str, dict[str, bytes]] = {}
    for idx, shard_name in enumerate(TARGET_SHARDS):
        path = stock_dir / shard_name
        meta = {"format": "pt", "shard_tag": f"synthetic_{idx}"}
        save_file(shard_tensors[shard_name], str(path), metadata=meta)
        _, _, hdr, base = read_safetensors_header(path)
        raw_bytes_map[shard_name] = {}
        with path.open("rb") as f:
            for k, spec in hdr.items():
                if k == "__metadata__":
                    continue
                s0, s1 = spec["data_offsets"]
                f.seek(base + s0)
                raw_bytes_map[shard_name][k] = f.read(s1 - s0)
    return raw_bytes_map


def _make_synthetic_basis(path: Path, hidden: int = 32, start_layer: int = 10, end_layer: int = 13) -> None:
    rng = np.random.default_rng(999)
    tensors: dict[str, np.ndarray] = {}
    for li in range(start_layer, end_layer):
        q, _ = np.linalg.qr(rng.normal(size=(hidden, 3)).astype(np.float32))
        tensors[f"layer_{li}.basis"] = q.astype(np.float32)
        tensors[f"layer_{li}.routed_alpha"] = np.array([1.8], dtype=np.float32)
    params = {
        "start_layer": start_layer,
        "end_layer": end_layer,
        "alpha_attn": 1.6,
        "alpha_shared": 1.2,
        "alpha_routed": 1.8,
        "layer_taper": 0.18,
        "norm_mode": "col",
    }
    save_file(tensors, str(path), metadata={"source": "synthetic", "params_json": json.dumps(params)})


def _make_synthetic_directions(path: Path, hidden: int = 32, start_layer: int = 10, end_layer: int = 13) -> None:
    rng = np.random.default_rng(777)
    tensors: dict[str, np.ndarray] = {}
    for li in range(start_layer, end_layer):
        tensors[f"layer_{li}.refusal"] = rng.normal(size=(hidden,)).astype(np.float32)
        tensors[f"layer_{li}.benign"] = rng.normal(size=(hidden,)).astype(np.float32)
    save_file(tensors, str(path), metadata={"kind": "biproject_dirs"})


class TestSpliceIntegrity(unittest.TestCase):
    def _assert_shard_contract(
        self,
        stock_dir: Path,
        out_dir: Path,
        orig_bytes_map: dict[str, dict[str, bytes]],
    ) -> None:
        expected_editable = {
            "model.language_model.layers.10.self_attn.o_proj.weight",
            "model.language_model.layers.11.linear_attn.out_proj.weight",
            "model.language_model.layers.12.self_attn.o_proj.weight",
        }
        for shard_name in TARGET_SHARDS:
            src = stock_dir / shard_name
            dst = out_dir / shard_name
            self.assertTrue(dst.is_file())

            s_len, s_raw, s_hdr, s_base = read_safetensors_header(src)
            d_len, d_raw, d_hdr, d_base = read_safetensors_header(dst)
            self.assertEqual(s_len, d_len)
            self.assertEqual(s_raw, d_raw)
            self.assertEqual(s_base, d_base)
            self.assertEqual(s_hdr["__metadata__"], d_hdr["__metadata__"])

            with dst.open("rb") as fd:
                for k, spec in d_hdr.items():
                    if k == "__metadata__":
                        continue
                    s0, s1 = spec["data_offsets"]
                    fd.seek(d_base + s0)
                    dst_bytes = fd.read(s1 - s0)
                    if k in expected_editable:
                        self.assertNotEqual(dst_bytes, orig_bytes_map[shard_name][k], f"{k} should be edited")
                        w = np.frombuffer(dst_bytes, dtype=ml_dtypes.bfloat16).astype(np.float32)
                        self.assertTrue(np.all(np.isfinite(w)))
                    else:
                        self.assertEqual(
                            dst_bytes,
                            orig_bytes_map[shard_name][k],
                            f"Non-target tensor {k} must be bit-identical",
                        )

    def test_primary_build_uncensored_shards_only_edits_bf16_attn_projections(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            stock_dir = tmp / "stock"
            out_dir = tmp / "out"
            basis_path = tmp / "edit_basis.safetensors"
            stock_dir.mkdir()

            orig_bytes_map = _make_synthetic_shards(stock_dir)
            stock_hashes = {s: sha256_file(stock_dir / s) for s in TARGET_SHARDS}
            _make_synthetic_basis(basis_path)

            plan, info = load_edit_plan(basis_path)
            # Edit plan must ONLY include .self_attn.o_proj.weight and .linear_attn.out_proj.weight
            for k in plan:
                self.assertTrue(
                    k.endswith(".self_attn.o_proj.weight") or k.endswith(".linear_attn.out_proj.weight")
                )

            for shard_name in TARGET_SHARDS:
                rep = patch_shard(stock_dir / shard_name, out_dir / shard_name, plan, norm_mode=info["norm_mode"])
                self.assertEqual(rep["edited_tensors"], 1)
                self.assertTrue(rep["file_size_match"])

            self._assert_shard_contract(stock_dir, out_dir, orig_bytes_map)
            # Source files remain untouched
            for s in TARGET_SHARDS:
                self.assertEqual(sha256_file(stock_dir / s), stock_hashes[s])

    def test_fallback_biproject_ablation_with_directions_and_basis(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            stock_dir = tmp / "stock"
            out_dirs = tmp / "out_dirs"
            out_basis = tmp / "out_basis"
            dirs_path = tmp / "directions.safetensors"
            basis_path = tmp / "edit_basis.safetensors"
            stock_dir.mkdir()

            orig_bytes_map = _make_synthetic_shards(stock_dir)
            _make_synthetic_directions(dirs_path)
            _make_synthetic_basis(basis_path)

            plan_dirs, info_dirs = build_fallback_plan(dirs_path, alpha=1.0, start_layer=10, end_layer=13)
            self.assertEqual(info_dirs["target_tensor_count"], 6)
            for shard_name in TARGET_SHARDS:
                patch_shard(stock_dir / shard_name, out_dirs / shard_name, plan_dirs, norm_mode="col")
            self._assert_shard_contract(stock_dir, out_dirs, orig_bytes_map)

            plan_basis, _ = build_fallback_plan(basis_path, alpha=1.0, start_layer=10, end_layer=13)
            for shard_name in TARGET_SHARDS:
                patch_shard(stock_dir / shard_name, out_basis / shard_name, plan_basis, norm_mode="col")
            self._assert_shard_contract(stock_dir, out_basis, orig_bytes_map)

    def test_safety_abort_on_non_bf16_target_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bad_src = tmp / TARGET_SHARDS[0]
            bad_dst = tmp / "out.safetensors"
            basis_path = tmp / "edit_basis.safetensors"
            _make_synthetic_basis(basis_path)
            plan, info = load_edit_plan(basis_path)

            # Create a tensor with matching name but uint8 dtype (FP8 simulation) -> MUST abort
            save_file(
                {"model.language_model.layers.10.self_attn.o_proj.weight": np.zeros((32, 48), dtype=np.uint8)},
                str(bad_src),
            )
            with self.assertRaises(RuntimeError) as ctx:
                patch_shard(bad_src, bad_dst, plan, norm_mode=info["norm_mode"])
            self.assertIn("SAFETY ABORT", str(ctx.exception))

    def test_real_edit_basis_loads_cleanly_and_targets_only_attn_projections(self) -> None:
        real_basis = SPLICE_DIR / "edit_basis.safetensors"
        self.assertTrue(real_basis.is_file())
        plan, info = load_edit_plan(real_basis)
        self.assertGreater(info["target_tensor_count"], 0)
        for k, (B, _alpha) in plan.items():
            self.assertTrue(k.endswith(".self_attn.o_proj.weight") or k.endswith(".linear_attn.out_proj.weight"))
            self.assertEqual(B.shape, (2048, 3))
            self.assertEqual(B.dtype, np.float32)

        with safe_open(str(real_basis), framework="np", device="cpu") as f:
            self.assertIn("params_json", f.metadata())


if __name__ == "__main__":
    unittest.main()
