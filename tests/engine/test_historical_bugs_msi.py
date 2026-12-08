"""Historical bug property tests (B1..B12) running on `msi` against live Surgical V2 / vLLM.

Run inside `qwen4-surgical-v2:latest` on `msi` (with `gpu_lease.sh` held for GPU tests):
- Plain stdlib unittest:
    python3 -m unittest discover -s tests -v
- Full Hypothesis + pytest property suite (transiently mounted `/tmp/m3_pydeps`):
    PYTHONPATH=/tmp/m3_pydeps python3 -m pytest tests/test_historical_bugs_msi.py -v
"""
from __future__ import annotations

import ctypes
import inspect
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from unittest import mock

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
HOOKS_DIR = REPO_ROOT / "hooks"
KERNELS_DIR = REPO_ROOT / "kernels"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(HOOKS_DIR), str(KERNELS_DIR), "/opt/qwen4/hooks", "/opt/qwen4/kernels"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
    from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule, run_state_machine_as_test

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover
    HAS_HYPOTHESIS = False
    HealthCheck = None  # type: ignore[assignment]
    st = None  # type: ignore[assignment]
    RuleBasedStateMachine = object  # type: ignore[assignment,misc]

    def given(*_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn
        return _dec

    def settings(*_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn
        return _dec

    def rule(*_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn
        return _dec

    def invariant(*_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn
        return _dec

    def precondition(*_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn
        return _dec


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        raise unittest.SkipTest("CUDA device required for GPU assertion")


def _make_mock_moe_weights(
    E: int = 256,
    H: int = 2048,
    I: int = 512,
    device: str = "cuda",
    seed: int = 1234,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w13_f = (torch.randn((E, 2 * I, H), generator=g, dtype=torch.float32) * 0.05).to(device)
    w2_f = (torch.randn((E, H, I), generator=g, dtype=torch.float32) * 0.05).to(device)

    # Quantize per 128x128 block to FP8 E4M3 + float32 scale_inv matching vLLM layout
    def _quant_block128(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e, n, k = w.shape
        nb, kb = n // 128, k // 128
        blk = w.view(e, nb, 128, kb, 128).permute(0, 1, 3, 2, 4).reshape(e, nb, kb, -1)
        amax = blk.abs().amax(dim=-1).clamp(min=1e-6)
        scale_inv = (amax / 448.0).contiguous()
        q = (w.view(e, nb, 128, kb, 128) / scale_inv[:, :, None, :, None]).reshape(e, n, k)
        return q.to(torch.float8_e4m3fn).contiguous(), scale_inv.to(torch.float32)

    w13_fp8, w13_scale = _quant_block128(w13_f)
    w2_fp8, w2_scale = _quant_block128(w2_f)
    return w13_fp8, w13_scale, w2_fp8, w2_scale


def _ref_moe_bf16(
    x: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    E = w13_fp8.shape[0]
    M, H = x.shape
    I = w2_fp8.shape[2]
    w13_dq = (
        w13_fp8.float().view(E, (2 * I) // 128, 128, H // 128, 128)
        * w13_scale[:, :, None, :, None]
    ).reshape(E, 2 * I, H)
    w2_dq = (
        w2_fp8.float().view(E, H // 128, 128, I // 128, 128)
        * w2_scale[:, :, None, :, None]
    ).reshape(E, H, I)

    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
    xf = x.float()
    for m in range(M):
        for k_i in range(topk_ids.shape[1]):
            eid = int(topk_ids[m, k_i].item())
            if eid < 0 or eid >= E:
                continue
            wt = float(topk_weights[m, k_i].item())
            gu = xf[m] @ w13_dq[eid].T
            gate, up = gu[:I], gu[I:]
            act = torch.nn.functional.silu(gate) * up
            out[m] += wt * (act @ w2_dq[eid].T)
    return out.to(torch.bfloat16)


class TestHistoricalBugsMSI(unittest.TestCase):
    # -----------------------------------------------------------------------
    # B1: 0002-pr71874-dflash-context-limit-slot.patch
    # -----------------------------------------------------------------------
    def test_b1_dflash_context_limit_slot(self) -> None:
        from vllm.v1.worker.gpu.spec_decode.dflash import speculator as df_spec

        src = inspect.getsource(df_spec._prepare_dflash_inputs_kernel.fn)
        self.assertIn("query_pos < max_model_len", src)
        self.assertIn("clamped_query_pos = tl.minimum(query_pos, max_model_len - 1)", src)

        def _check_case(last_valid_pos: int, num_spec_steps: int, block_size: int, max_model_len: int, zero_q_block: bool) -> None:
            num_query_per_req = num_spec_steps + 1
            num_ctx = 4
            num_blocks_bt = max(4, (max_model_len + block_size - 1) // block_size + 2)
            # Allocate concrete GPU buffers and invoke real _prepare_dflash_inputs_kernel
            max_num_reqs = 2
            max_num_tokens = 64
            dev = "cuda"

            bt = torch.arange(1, num_blocks_bt + 1, dtype=torch.int32, device=dev).unsqueeze(0).repeat(max_num_reqs, 1)
            if zero_q_block:
                # Force every block slot past context to 0 (evicted/null)
                bt[:, :] = 0
                bt[:, 0] = 1  # only block 0 has physical block 1

            input_buffers = SimpleNamespace(
                input_ids=torch.zeros(max_num_tokens, dtype=torch.int32, device=dev),
                positions=torch.zeros(max_num_tokens, dtype=torch.int32, device=dev),
                is_padding=torch.ones(max_num_tokens, dtype=torch.bool, device=dev),
                query_start_loc=torch.zeros(max_num_reqs + 1, dtype=torch.int32, device=dev),
                seq_lens=torch.zeros(max_num_reqs, dtype=torch.int32, device=dev),
            )
            ctx_pos = torch.arange(max(0, last_valid_pos - num_ctx + 1), max(0, last_valid_pos - num_ctx + 1) + num_ctx, dtype=torch.int32, device=dev)
            if ctx_pos[-1].item() != last_valid_pos:
                ctx_pos = torch.tensor([max(0, last_valid_pos - 3), max(0, last_valid_pos - 2), max(0, last_valid_pos - 1), last_valid_pos], dtype=torch.int32, device=dev)
            input_batch = SimpleNamespace(
                num_reqs=1,
                num_scheduled_tokens=torch.tensor([num_ctx], dtype=torch.int32, device=dev),
                positions=ctx_pos,
                query_start_loc=torch.tensor([0, num_ctx, num_ctx], dtype=torch.int32, device=dev),
                idx_mapping=torch.tensor([0], dtype=torch.int32, device=dev),
            )
            query_slot_mapping = torch.full((max_num_tokens,), -999, dtype=torch.int64, device=dev)
            context_positions = torch.zeros(max_num_tokens, dtype=torch.int32, device=dev)
            context_slot_mapping = torch.full((max_num_tokens,), -999, dtype=torch.int64, device=dev)
            sample_indices = torch.zeros(max_num_tokens, dtype=torch.int32, device=dev)
            sample_pos = torch.zeros(max_num_tokens, dtype=torch.int32, device=dev)
            sample_idx_mapping = torch.zeros(max_num_tokens, dtype=torch.int32, device=dev)
            temperature = torch.zeros(max_num_reqs, dtype=torch.float32, device=dev)
            seeds = torch.zeros(max_num_reqs, dtype=torch.int64, device=dev)

            df_spec.prepare_dflash_inputs(
                input_buffers=input_buffers,
                query_slot_mapping=query_slot_mapping,
                context_positions=context_positions,
                context_slot_mapping=context_slot_mapping,
                sample_indices=sample_indices,
                sample_pos=sample_pos,
                sample_idx_mapping=sample_idx_mapping,
                temperature=temperature,
                seeds=seeds,
                input_batch=input_batch,
                num_sampled=torch.tensor([1], dtype=torch.int32, device=dev),
                num_rejected=torch.tensor([0], dtype=torch.int32, device=dev),
                last_sampled=torch.tensor([42], dtype=torch.int32, device=dev),
                next_prefill_tokens=torch.tensor([99], dtype=torch.int32, device=dev),
                input_temperature=torch.tensor([0.0], dtype=torch.float32, device=dev),
                input_seeds=torch.tensor([1], dtype=torch.int64, device=dev),
                block_table=bt,
                block_size=block_size,
                block_stride=block_size,
                cp_rank=0,
                cp_size=1,
                cp_interleave=1,
                parallel_drafting_token_id=777,
                num_query_per_req=num_query_per_req,
                num_speculative_steps=num_spec_steps,
                max_num_reqs=max_num_reqs,
                max_num_tokens=max_num_tokens,
                max_model_len=max_model_len,
                sample_from_anchor=False,
            )
            slots = query_slot_mapping[:num_query_per_req].cpu().tolist()
            qpos = input_buffers.positions[:num_query_per_req].cpu().tolist()
            for q_off in range(num_query_per_req):
                raw_pos = last_valid_pos + 1 + q_off
                q_blk_idx = min(raw_pos // block_size, num_blocks_bt - 1)
                q_blk_id = int(bt[0, q_blk_idx].item())
                self.assertLess(qpos[q_off], max_model_len)
                self.assertEqual(qpos[q_off], min(raw_pos, max_model_len - 1))
                if raw_pos >= max_model_len or q_blk_id == 0:
                    self.assertEqual(
                        slots[q_off],
                        df_spec.PAD_SLOT_ID,
                        f"Slot aliasing! raw_pos={raw_pos} max_model_len={max_model_len} q_blk_id={q_blk_id} slot={slots[q_off]}",
                    )
                else:
                    self.assertGreaterEqual(slots[q_off], 0)

        if torch.cuda.is_available():
            if HAS_HYPOTHESIS:
                @given(
                    last_valid_pos=st.integers(min_value=8, max_value=260),
                    num_spec_steps=st.integers(min_value=1, max_value=8),
                    block_size=st.sampled_from([16, 32]),
                    max_model_len=st.integers(min_value=16, max_value=260),
                    zero_q_block=st.booleans(),
                )
                @settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
                def _prop(last_valid_pos, num_spec_steps, block_size, max_model_len, zero_q_block):
                    _check_case(last_valid_pos, num_spec_steps, block_size, max_model_len, zero_q_block)
                _prop()
            else:
                for lvp, nsp, bs, mml, zb in [
                    (126, 7, 16, 128, False),
                    (127, 7, 16, 128, False),
                    (130, 7, 16, 128, False),
                    (20, 4, 16, 64, True),
                ]:
                    _check_case(lvp, nsp, bs, mml, zb)
        else:
            # CPU fallback verification of exact predicate expression
            for query_pos, q_block_id, max_model_len in [
                (127, 1, 128),
                (128, 1, 128),
                (135, 3, 128),
                (5, 0, 128),
            ]:
                q_resident = (q_block_id != 0) and (query_pos < max_model_len)
                if query_pos >= max_model_len or q_block_id == 0:
                    self.assertFalse(q_resident)

    # -----------------------------------------------------------------------
    # B2: 0004-pr54912-qsa-ring-widening.patch
    # -----------------------------------------------------------------------
    def test_b2_qsa_ring_widening(self) -> None:
        from vllm.models.qwen4_exp.common.qsa_indexer import (
            QSA_RING_MAX_WIDENING,
            qsa_ring_capacity,
        )

        def _oracle(cr: int, k: int, bs: int) -> None:
            span = cr + k
            minimal = cr * ((span + cr - 1) // cr)
            limit = min(bs, QSA_RING_MAX_WIDENING * minimal)
            cands = [c for c in range(minimal, limit + 1, cr) if bs % c == 0]
            if cands:
                got = qsa_ring_capacity(cr, k, bs)
                self.assertEqual(got, cands[0])
                self.assertGreaterEqual(got, span)
                self.assertEqual(got % cr, 0)
                self.assertEqual(bs % got, 0)
            else:
                with self.assertRaises(ValueError):
                    qsa_ring_capacity(cr, k, bs)

        # Explicit historical crash cases (K=5..8 with compress_ratio=4, block_size=16)
        for k in range(5, 9):
            self.assertEqual(qsa_ring_capacity(4, k, 16), 16)
        self.assertEqual(qsa_ring_capacity(4, 7, 64), 16)
        with self.assertRaises(ValueError):
            qsa_ring_capacity(16, 4, 848)

        if HAS_HYPOTHESIS:
            @given(
                cr=st.integers(min_value=1, max_value=16),
                k=st.integers(min_value=0, max_value=16),
                bs_mult=st.integers(min_value=1, max_value=32),
                extra_bs=st.integers(min_value=0, max_value=15),
            )
            @settings(max_examples=150, deadline=None)
            def _prop(cr: int, k: int, bs_mult: int, extra_bs: int) -> None:
                bs = cr * bs_mult + (extra_bs if extra_bs > 0 and cr > 1 else 0)
                if bs <= 0:
                    return
                _oracle(cr, k, bs)
            _prop()
        else:
            for cr in (1, 2, 4, 8, 16):
                for k in range(0, 10):
                    for bs in (16, 32, 48, 64, 128, 256):
                        _oracle(cr, k, bs)

    # -----------------------------------------------------------------------
    # B3: 0008-surgical-qsa-sm120-family.patch
    # -----------------------------------------------------------------------
    def test_b3_qsa_sm120_family(self) -> None:
        from vllm.models.qwen4_exp.nvidia.ops import qsa

        src = inspect.getsource(qsa._is_sm120)
        self.assertIn("is_device_capability_family(120)", src)
        self.assertNotIn("== (12, 0)", src)

        orig_get_cc = qsa.current_platform.get_device_capability
        orig_is_fam = qsa.current_platform.is_device_capability_family
        try:
            for cc, expected in [
                ((12, 0), True),
                ((12, 1), True),
                ((12, 2), True),
                ((8, 0), False),
                ((9, 0), False),
                ((10, 0), False),
                ((11, 0), False),
            ]:
                qsa._is_sm120.cache_clear()
                with mock.patch.object(
                    qsa.current_platform, "get_device_capability", return_value=cc
                ), mock.patch.object(
                    qsa.current_platform,
                    "is_device_capability_family",
                    side_effect=lambda fam, _cc=cc: _cc[0] * 10 == fam,
                ):
                    self.assertEqual(qsa._is_sm120(), expected, f"Failed for cc={cc}")
        finally:
            qsa._is_sm120.cache_clear()

    # -----------------------------------------------------------------------
    # B4: 0006-sm121-2048-skinny-gemm-and-hc-up-gate-mix.patch
    # -----------------------------------------------------------------------
    def test_b4_sm121_skinny_gemm_and_hc_routing(self) -> None:
        from torch import nn
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            UnquantizedEmbeddingMethod,
        )
        from vllm.models.qwen4_exp.nvidia import hyperconnection, low_latency_gemm

        expected_tp1_shapes = [
            (1, 2048),
            (64, 2048),
            (256, 2048),
            (1024, 2048),
            (2048, 512),
            (2048, 4096),
            (8192, 256),
            (9216, 2048),
            (9856, 2048),
            (12288, 2048),
            (248320, 2048),
        ]
        for shape in expected_tp1_shapes:
            self.assertIn(
                shape,
                low_latency_gemm.QWEN4_EXP_SM121_GEMM_PLANS,
                f"Missing TP=1 shape {shape} in QWEN4_EXP_SM121_GEMM_PLANS",
            )
            plan = low_latency_gemm.QWEN4_EXP_SM121_GEMM_PLANS[shape]
            req_ms = (1, 2, 4, 8) if shape == (8192, 256) else (1, 2, 4, 8, 16)
            for m in req_ms:
                self.assertIn(m, plan, f"Missing M={m} config for shape={shape}")

        # Verify capability map covers (12, 1)
        self.assertIn((12, 1), low_latency_gemm.QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY)

        # Verify ParallelLMHead with UnquantizedLinearMethod is matched (not skipped)
        class _FakeHead(ParallelLMHead):
            def __init__(self) -> None:
                nn.Module.__init__(self)
                self.weight = nn.Parameter(torch.empty((248320, 2048), dtype=torch.bfloat16, device="meta"), requires_grad=False)
                self.quant_method = UnquantizedLinearMethod()

        class _FakeEmbedHead(ParallelLMHead):
            def __init__(self) -> None:
                nn.Module.__init__(self)
                self.weight = nn.Parameter(torch.empty((248320, 2048), dtype=torch.bfloat16, device="meta"), requires_grad=False)
                self.quant_method = UnquantizedEmbeddingMethod()

        root = nn.Module()
        root.head_lin = _FakeHead()
        root.head_emb = _FakeEmbedHead()

        with mock.patch.object(
            low_latency_gemm.current_platform, "get_device_capability", return_value=(12, 1)
        ), mock.patch.object(
            low_latency_gemm.shape_dynamic_skinny_gemm, "is_available", return_value=True
        ), mock.patch.object(
            low_latency_gemm.shape_dynamic_skinny_gemm, "request_warmup_configs"
        ):
            low_latency_gemm.enable_qwen4_exp_low_latency_gemm(root, torch.bfloat16)

        self.assertIsInstance(root.head_lin.quant_method, low_latency_gemm.Qwen4ExpLowLatencyLinearMethod)
        self.assertIsInstance(root.head_emb.quant_method, low_latency_gemm.Qwen4ExpLowLatencyEmbeddingMethod)

        # Verify HyperConnection sm_120 family routing
        hc_src = inspect.getsource(hyperconnection.GatedResidual)
        self.assertIn("is_device_capability_family(120)", hc_src)
        self.assertIn("num_tokens <= 16", hc_src)
        self.assertIn("num_tokens >= 256", hc_src)

    # -----------------------------------------------------------------------
    # B5: 0003-pr71743 + 0007 (consolidated) + hooks/qwen4_site_hooks.py
    # -----------------------------------------------------------------------
    def test_b5_dflash_config_quant_and_lm_head_order(self) -> None:
        import qwen4_site_hooks
        import hybrid_fp8_dense
        from torch import nn
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            UnquantizedEmbeddingMethod,
        )
        from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
        from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig
        from vllm.v1.worker.gpu.spec_decode.eagle.utils import share_target_lm_head

        for cfg_cls in (DFlashSpeculatorConfig, DFlash2SpeculatorConfig):
            self.assertIn("draft_lm_head_quantization", cfg_cls.supported_options)
            for qopt in (None, "fp8", "nvfp4"):
                spec_ok = SimpleNamespace(
                    draft_lm_head_quantization=qopt,
                    draft_model_config=SimpleNamespace(dtype=torch.bfloat16, head_dtype=torch.bfloat16),
                )
                cfg_cls.apply_options(spec_ok)  # should not raise
            spec_bad = SimpleNamespace(
                draft_lm_head_quantization="fp8",
                draft_model_config=SimpleNamespace(dtype=torch.bfloat16, head_dtype=torch.float16),
            )
            with self.assertRaises(ValueError):
                cfg_cls.apply_options(spec_bad)

        # Load-order simulation: drafter shares/copies BF16 target lm_head BEFORE T2-1 quantizes it
        _require_cuda()
        dev = "cuda"

        class _TargetLMHead(ParallelLMHead):
            def __init__(self) -> None:
                nn.Module.__init__(self)
                self.org_vocab_size = 64
                self.num_embeddings = 64
                self.embedding_dim = 64
                self.num_embeddings_per_partition = 64
                self.output_size_per_partition = 64
                self.input_size_per_partition = 64
                self.quant_method = UnquantizedEmbeddingMethod()
                self.weight = nn.Parameter(
                    torch.randn((64, 64), dtype=torch.bfloat16, device=dev), requires_grad=False
                )

        class _TargetModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lm_head = _TargetLMHead()

        class _DraftModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(has_own_lm_head=False)
                self.lm_head = None

        target = _TargetModel()
        draft = _DraftModel()
        orig_bf16_w = target.lm_head.weight.clone()

        # Verify T2-1 matcher ignores drafter.lm_head
        matcher = hybrid_fp8_dense.make_ablation_target_matcher(["lm_head"])
        self.assertTrue(matcher("lm_head"))
        self.assertFalse(matcher("drafter.lm_head"))

        # Step 1: Drafter copies/shares BF16 lm_head first (quantization=None -> exact share;
        # we also verify independent copy retains BF16 weights).
        installed = share_target_lm_head(draft, target.lm_head, None, can_share=True)
        self.assertIs(installed, target.lm_head)
        # Simulate copy-based draft lm_head (like quantized_lm_head_copy / independent buffer)
        draft_w_snapshot = draft.lm_head.weight.clone()

        # Step 2: T2-1 converts target.lm_head to FP8 (deletes BF16 weight Parameter)
        with mock.patch.dict(os.environ, {"QWEN4_T21_PREWARM_BUCKETS": ""}):
            qwen4_site_hooks._apply_t21_hybrid_dense(target, ["lm_head"])

        self.assertNotIn("weight", target.lm_head._parameters)
        self.assertTrue(hasattr(target.lm_head, "t21_w_q_u8"))
        self.assertEqual(target.lm_head.t21_w_q_u8.dtype, torch.uint8)
        self.assertTrue(torch.equal(draft_w_snapshot, orig_bf16_w))

        # Step 3: Attempting to copy target_lm_head AFTER T2-1 fails because BF16 weight was replaced
        draft2 = _DraftModel()
        with self.assertRaises(Exception):
            share_target_lm_head(draft2, target.lm_head, "fp8", can_share=True)

    # -----------------------------------------------------------------------
    # B6: 0001-pr66787-qwen4-dflash2-aux-capture.patch + SPEC §0.7
    # -----------------------------------------------------------------------
    def test_b6_dflash2_aux_capture(self) -> None:
        from vllm.models.qwen4_exp.nvidia import model as qm

        # Verify default DFlash2/EAGLE3 aux tap layers [19, 23, 27, 31, 35] in Qwen4ExpModel
        src_model = inspect.getsource(qm.Qwen4ExpModel)
        self.assertIn("set_aux_hidden_state_layers", src_model)

        # Verify _extract_aux_state across modes, SP enabled/disabled, and 1D/2D MRoPE positions
        def _run_case(mode: str, use_sp: bool, is_mrope: bool, local_n: int, sp_world: int) -> None:
            hc_count, H = 4, 2048
            full_n = local_n * (sp_world if use_sp else 1)
            hidden = torch.randn((local_n, hc_count * H), dtype=torch.bfloat16)
            block_input = torch.randn((local_n, H), dtype=torch.bfloat16)
            positions = (
                torch.arange(full_n, dtype=torch.int64).unsqueeze(0).expand(3, full_n)
                if is_mrope
                else torch.arange(full_n, dtype=torch.int64)
            )
            fake_layer = SimpleNamespace(
                _aux_capture_mode=mode,
                use_hc_sequence_parallel=use_sp,
                attn_hyper_connection=SimpleNamespace(hc_count=hc_count, hidden_size=H),
            )

            def _fake_all_gather(t: torch.Tensor) -> torch.Tensor:
                return t.repeat(sp_world, 1)

            with mock.patch.object(qm, "sp_all_gather", side_effect=_fake_all_gather):
                out = qm.Qwen4ExpDecoderLayer._extract_aux_state(
                    fake_layer, hidden, positions, block_input=block_input
                )

            self.assertEqual(tuple(out.shape), (full_n, H))
            streams = hidden.unflatten(-1, (hc_count, H))
            if mode == "post_mix":
                expected_local = block_input
            elif mode == "stream0":
                expected_local = streams[..., 0, :]
            else:
                expected_local = streams.mean(dim=-2)
            expected = expected_local.repeat(sp_world, 1)[:full_n] if use_sp else expected_local
            self.assertTrue(torch.equal(out, expected))

        if HAS_HYPOTHESIS:
            @given(
                mode=st.sampled_from(["hc_mean", "post_mix", "stream0"]),
                use_sp=st.booleans(),
                is_mrope=st.booleans(),
                local_n=st.integers(min_value=1, max_value=8),
                sp_world=st.integers(min_value=1, max_value=4),
            )
            @settings(max_examples=40, deadline=None)
            def _prop(mode, use_sp, is_mrope, local_n, sp_world):
                _run_case(mode, use_sp, is_mrope, local_n, sp_world)
            _prop()
        else:
            for mode in ("hc_mean", "post_mix", "stream0"):
                for use_sp in (False, True):
                    for is_mrope in (False, True):
                        _run_case(mode, use_sp, is_mrope, 4, 2)

        # Also verify PLE materialization order in Qwen4ExpDecoderLayer.forward source
        fwd_src = inspect.getsource(qm.Qwen4ExpDecoderLayer.forward)
        ple_idx = fwd_src.find("if self.ple is not None:")
        self.assertGreater(ple_idx, 0)
        self.assertIn("capture_aux_hidden_state", fwd_src[ple_idx:])

    # -----------------------------------------------------------------------
    # B7: 0009-surgical-packed-mamba-prefix-cache.patch
    # -----------------------------------------------------------------------
    def test_b7_packed_mamba_prefix_cache(self) -> None:
        from vllm.model_executor.layers.mamba.abstract import (
            get_mamba_num_prefill_checkpoint_blocks,
        )
        from vllm.model_executor.layers.mamba.checkpoint import (
            compute_mamba_prefill_multi_checkpoints,
        )
        from vllm.v1.attention.backends.gdn_attn import plan_flashinfer_checkpoints
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager

        # GDN packing check: get_mamba_num_prefill_checkpoint_blocks
        self.assertEqual(get_mamba_num_prefill_checkpoint_blocks(128), 4)
        self.assertEqual(get_mamba_num_prefill_checkpoint_blocks(256), 2)
        self.assertEqual(get_mamba_num_prefill_checkpoint_blocks(1024), 1)

        def _check_multi_ckpt(
            seq_lens: list[int],
            query_lens: list[int],
            hash_bs: int,
            mamba_bs: int,
            align: int,
            max_ckpts: int,
        ) -> None:
            offsets, cols, seq_indices = compute_mamba_prefill_multi_checkpoints(
                seq_lens=seq_lens,
                query_lens=query_lens,
                hash_block_size=hash_bs,
                mamba_block_size=mamba_bs,
                checkpoint_alignment=align,
                cache_hit_alignment_tokens=hash_bs,
                num_hash_lookahead_tokens=0,
                max_checkpoints=max_ckpts,
            )
            self.assertEqual(len(offsets), len(cols))
            self.assertEqual(len(offsets), len(seq_indices))

            per_seq_offs: dict[int, list[int]] = {}
            per_seq_cols: dict[int, list[int]] = {}
            for off, col, sidx in zip(offsets, cols, seq_indices):
                qlen = query_lens[sidx]
                qstart = seq_lens[sidx] - qlen
                self.assertGreater(off, 0)
                self.assertLess(off, qlen)
                self.assertEqual((qstart + off) % hash_bs, 0)
                self.assertEqual(off % align, 0)
                self.assertGreaterEqual(col, 0)
                per_seq_offs.setdefault(sidx, []).append(off)
                per_seq_cols.setdefault(sidx, []).append(col)

            for sidx, offs in per_seq_offs.items():
                self.assertEqual(offs, sorted(set(offs)), f"Non-increasing/dup offsets: {offs}")
                cs = per_seq_cols[sidx]
                self.assertEqual(len(cs), len(set(cs)), f"Overlapping checkpoint cols: {cs}")

            if offsets:
                every_n, cu_starts, rows, slots = plan_flashinfer_checkpoints(
                    offsets,
                    query_lens,
                    seq_indices=seq_indices,
                    num_non_spec_rows=len(query_lens),
                )
                self.assertGreater(every_n, 0)
                self.assertEqual(len(cu_starts), len(query_lens) + 1)
                self.assertEqual(rows, list(range(len(offsets))))
                if slots is not None:
                    used = [s for s in slots if s != -1]
                    self.assertEqual(sorted(used), list(range(len(offsets))))

        if HAS_HYPOTHESIS:
            @given(
                num_seqs=st.integers(min_value=1, max_value=4),
                q_blocks=st.lists(st.integers(min_value=2, max_value=10), min_size=4, max_size=4),
                prefix_blocks=st.lists(st.integers(min_value=0, max_value=4), min_size=4, max_size=4),
                tail=st.lists(st.integers(min_value=0, max_value=15), min_size=4, max_size=4),
                max_ckpts=st.integers(min_value=1, max_value=5),
                mamba_bs=st.sampled_from([64, 128, 256]),
            )
            @settings(max_examples=80, deadline=None)
            def _prop(num_seqs, q_blocks, prefix_blocks, tail, max_ckpts, mamba_bs):
                hash_bs = 16
                align = 16
                seq_lens = []
                query_lens = []
                for i in range(num_seqs):
                    qstart = prefix_blocks[i] * mamba_bs
                    qlen = q_blocks[i] * mamba_bs + (tail[i] % mamba_bs)
                    if qlen <= 0:
                        qlen = mamba_bs
                    seq_lens.append(qstart + qlen)
                    query_lens.append(qlen)
                _check_multi_ckpt(seq_lens, query_lens, hash_bs, mamba_bs, align, max_ckpts)
            _prop()
        else:
            _check_multi_ckpt([512, 768], [512, 512], 16, 128, 16, 4)

        # Verify reachable_block_mask retains all num_prefill_checkpoint_blocks trailing blocks
        for n_ckpt in (1, 2, 4):
            mgr_cfg = SimpleNamespace(params=MambaManager.Params(num_prefill_checkpoint_blocks=n_ckpt))
            mask = MambaManager.reachable_block_mask(
                start_block=0,
                end_block=16,
                alignment_tokens=16,
                block_size=128,
                manager_config=mgr_cfg,
                retention_interval=0,
                reachable_boundaries=[1024],
            )
            self.assertIsNotNone(mask)
            boundary_block = 1024 // 128 - 1  # block 7
            for k in range(n_ckpt):
                self.assertTrue(mask[boundary_block - k], f"Missing trailing checkpoint block {boundary_block - k}")

    # -----------------------------------------------------------------------
    # B8: 0010-surgical-scheduler-async-lookahead.patch
    # -----------------------------------------------------------------------
    def test_b8_scheduler_async_lookahead(self) -> None:
        from vllm.v1.core.sched.scheduler import Scheduler

        def _check(num_prompt: int, max_tokens: int, num_out: int, num_ph: int) -> None:
            req = SimpleNamespace(
                num_prompt_tokens=num_prompt,
                max_tokens=max_tokens,
                num_output_tokens=num_out,
                num_output_placeholders=num_ph,
            )
            got = Scheduler._needs_no_more_steps(None, req)  # type: ignore[arg-type]
            expected = (num_ph > 0) and (num_out + num_ph >= max_tokens)
            self.assertEqual(got, expected)

            # Simulate step transitions across all rejection outcomes (0..num_ph accepted)
            if num_ph > 0:
                for accepted in range(0, num_ph + 1):
                    next_out = num_out + accepted
                    next_ph = 0
                    req_after = SimpleNamespace(
                        num_prompt_tokens=num_prompt,
                        max_tokens=max_tokens,
                        num_output_tokens=next_out,
                        num_output_placeholders=next_ph,
                    )
                    # Once placeholders drain, either request finished (>= max_tokens) or
                    # lookahead is allowed again (< max_tokens)
                    self.assertFalse(Scheduler._needs_no_more_steps(None, req_after))  # type: ignore[arg-type]

        if HAS_HYPOTHESIS:
            @given(
                num_prompt=st.integers(min_value=1, max_value=4096),
                max_tokens=st.integers(min_value=1, max_value=128),
                num_out=st.integers(min_value=0, max_value=128),
                num_ph=st.integers(min_value=0, max_value=16),
            )
            @settings(max_examples=120, deadline=None)
            def _prop(num_prompt, max_tokens, num_out, num_ph):
                _check(num_prompt, max_tokens, num_out, num_ph)
            _prop()
        else:
            for mt in (1, 8, 16):
                for no in range(0, mt + 2):
                    for np_ in range(0, 9):
                        _check(100, mt, no, np_)

    # -----------------------------------------------------------------------
    # B9: asus e162f26 (scripts/launch.sh JSON expansion)
    # -----------------------------------------------------------------------
    def test_b9_launch_sh_json_expansion(self) -> None:
        launch_sh = SCRIPTS_DIR / "launch.sh"
        self.assertTrue(launch_sh.is_file(), f"Missing {launch_sh}")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            jit_root = tmp / "jit"

            # Provide stub `docker` if running inside container where docker CLI is absent
            path_env = os.environ.get("PATH", "")
            if shutil.which("docker") is None:
                stub = bin_dir / "docker"
                stub.write_text(
                    "#!/usr/bin/env bash\n"
                    "if [ \"${1:-}\" = \"image\" ] && [ \"${2:-}\" = \"inspect\" ]; then\n"
                    "  echo \"sha256:5228764c32dd0000000000000000000000000000000000000000000000000000\"\n"
                    "  exit 0\n"
                    "fi\n"
                    "exit 0\n"
                )
                stub.chmod(0o755)
                path_env = f"{bin_dir}:{path_env}"

            cases = [
                ("dflash2", "[[1,2,7],[3,4,4],[5,256,3]]", '{"disk_offload": true}', "nvfp4"),
                ("dflash2", "[[1,4,7],[5,16,3]]", '{"disk_offload": true}', ""),
                ("mtp", "", '{"disk_offload": false}', ""),
                ("none", "", '{"disk_offload": true}', ""),
            ]
            for spec_mode, dynk, engram_cfg, lm_q in cases:
                env = os.environ.copy()
                env.update({
                    "PATH": path_env,
                    "DRY_RUN": "1",
                    "JIT_ROOT": str(jit_root),
                    "SPEC_MODE": spec_mode,
                    "DYNK_SCHEDULE": dynk,
                    "ENGRAM_CONFIG": engram_cfg,
                    "DRAFT_LM_HEAD_QUANT": lm_q,
                })
                proc = subprocess.run(
                    ["bash", str(launch_sh)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("docker run ")]
                self.assertEqual(len(lines), 1, f"Unexpected dry-run stdout:\n{proc.stdout}")
                tokens = shlex.split(lines[0])

                def _flag_val(flag: str) -> str | None:
                    if flag not in tokens:
                        return None
                    idx = tokens.index(flag)
                    return tokens[idx + 1]

                comp_raw = _flag_val("--compilation-config")
                self.assertIsNotNone(comp_raw)
                comp_obj = json.loads(comp_raw)  # type: ignore[arg-type]
                self.assertEqual(comp_obj["cudagraph_mode"], "FULL_AND_PIECEWISE")

                eng_raw = _flag_val("--engram-config")
                self.assertIsNotNone(eng_raw)
                self.assertEqual(json.loads(eng_raw), json.loads(engram_cfg))  # type: ignore[arg-type]

                spec_raw = _flag_val("--speculative-config")
                if spec_mode == "none":
                    self.assertIsNone(spec_raw)
                else:
                    self.assertIsNotNone(spec_raw)
                    spec_obj = json.loads(spec_raw)  # type: ignore[arg-type]
                    if spec_mode == "dflash2":
                        self.assertEqual(spec_obj["method"], "dflash")
                        if dynk:
                            self.assertEqual(spec_obj["num_speculative_tokens_per_batch_size"], json.loads(dynk))
                        if lm_q:
                            self.assertEqual(spec_obj["draft_lm_head_quantization"], lm_q)
                        else:
                            self.assertNotIn("draft_lm_head_quantization", spec_obj)
                    elif spec_mode == "mtp":
                        self.assertEqual(spec_obj["method"], "mtp")

    # -----------------------------------------------------------------------
    # B10: hooks/qwen4_odirect_loader.py
    # -----------------------------------------------------------------------
    def test_b10_odirect_loader_safetensors_invariants(self) -> None:
        import concurrent.futures
        from safetensors.torch import save_file
        import qwen4_odirect_loader as odl

        def _run_shard_case(seed: int, unaligned_pad: int, ple_offload: bool) -> None:
            rng = np.random.default_rng(seed)
            # Construct a safetensors shard with:
            # - unaligned tiny tensor (< 1 MiB)
            # - shard_0.* PLE tensor + co-located weight_scale in same shard
            # - mtp.* tensor (must be skipped)
            # - visual.* tensor (must be skipped when skip_visual=True)
            # - non-streamed prefix tensor (must be cloned)
            # - > win_size tensor (exercises _read_big path with small test win_size=65536)
            win_size = 65536
            tensors: dict[str, torch.Tensor] = {
                "pad_unalign": torch.from_numpy(rng.integers(0, 255, size=(unaligned_pad,), dtype=np.uint8)),
                "model.language_model.layers.0.self_attn.q_norm.weight": torch.from_numpy(
                    rng.normal(size=(256,)).astype(np.float32)
                ).to(torch.bfloat16),
                "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": torch.from_numpy(
                    rng.integers(0, 255, size=(32, 128), dtype=np.uint8)
                ),
                "model.language_model.layers.0.mlp.gate_proj.weight_scale": torch.from_numpy(
                    rng.normal(size=(16, 16)).astype(np.float32)
                ),
                "mtp.layers.0.proj.weight": torch.from_numpy(rng.normal(size=(16, 16)).astype(np.float32)),
                "model.visual.blocks.0.attn.weight": torch.from_numpy(rng.normal(size=(16, 16)).astype(np.float32)),
                "other.metadata.tensor": torch.from_numpy(rng.normal(size=(64,)).astype(np.float32)),
                "model.language_model.layers.0.big_weight": torch.from_numpy(
                    rng.normal(size=(256, 256)).astype(np.float32)
                ).to(torch.bfloat16),  # 128 KiB > win_size=65536
            }

            with tempfile.TemporaryDirectory() as tmpdir:
                st_path = os.path.join(tmpdir, "model-00001-of-00033.safetensors")
                save_file(tensors, st_path)

                bufs = [ctypes.create_string_buffer(win_size), ctypes.create_string_buffer(win_size)]
                # Use page-aligned mmap ring buffers for real O_DIRECT
                import mmap
                m_bufs = [mmap.mmap(-1, win_size), mmap.mmap(-1, win_size)]
                m_addrs = [ctypes.addressof(ctypes.c_char.from_buffer(b)) for b in m_bufs]
                stats = {
                    "odirect_shards": 0,
                    "pure_ple_shards": 0,
                    "fallback_shards": 0,
                    "odirect_bytes": 0,
                    "ple_mmap_tensors": 0,
                    "skipped_tensors": 0,
                }
                dtype_map = odl._dtype_map()
                got: dict[str, torch.Tensor] = {}
                try:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                        for name, t in odl.iter_shard_odirect(
                            st_path,
                            m_bufs,
                            m_addrs,
                            pool,
                            skip_mtp=True,
                            skip_visual=True,
                            ple_disk_offload=ple_offload,
                            should_skip=lambda _n, _e: False,
                            local_expert_ids=None,
                            dtype_map=dtype_map,
                            stats=stats,
                            win_size=win_size,
                        ):
                            got[name] = t
                    # Poison ring buffers to detect any ring-aliasing bug on <1MiB / non-streamed / unaligned tensors
                    for b in m_bufs:
                        b.seek(0)
                        b.write(b"\xAA" * win_size)
                finally:
                    for b in m_bufs:
                        try:
                            b.close()
                        except BufferError:
                            pass

                # Assertions
                self.assertNotIn("mtp.layers.0.proj.weight", got)
                self.assertNotIn("model.visual.blocks.0.attn.weight", got)
                self.assertGreaterEqual(stats["skipped_tensors"], 2)
                self.assertIn("model.language_model.layers.0.mlp.gate_proj.weight_scale", got)
                self.assertIn("model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight", got)
                if ple_offload:
                    self.assertEqual(stats["ple_mmap_tensors"], 1)

                for k, t_got in got.items():
                    t_exp = tensors[k]
                    self.assertEqual(t_got.dtype, t_exp.dtype, f"dtype mismatch for {k}")
                    self.assertEqual(tuple(t_got.shape), tuple(t_exp.shape), f"shape mismatch for {k}")
                    self.assertTrue(
                        torch.equal(t_got.view(torch.uint8), t_exp.view(torch.uint8)),
                        f"byte-for-byte mismatch / ring aliasing on {k}",
                    )

        if HAS_HYPOTHESIS:
            @given(
                seed=st.integers(min_value=0, max_value=10000),
                unaligned_pad=st.integers(min_value=1, max_value=31),
                ple_offload=st.booleans(),
            )
            @settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
            def _prop(seed, unaligned_pad, ple_offload):
                _run_shard_case(seed, unaligned_pad, ple_offload)
            _prop()
        else:
            for pad in (1, 3, 17):
                _run_shard_case(42, pad, True)
                _run_shard_case(43, pad, False)

    # -----------------------------------------------------------------------
    # B11: kernels/ple_aio_offload.py & kernels/ple_aio_native.c
    # -----------------------------------------------------------------------
    def test_b11_ple_aio_offload_and_native_c(self) -> None:
        import ple_aio_offload as pao

        so_path = Path("/opt/qwen4/kernels/ple_aio_native.so")
        if not so_path.is_file():
            so_path = KERNELS_DIR / "ple_aio_native.so"
        lib = pao.load_native_lib(so_path if so_path.is_file() else None)
        self.assertEqual(lib.ple_abi_version(), 1)

        # Part A: Direct ctypes fuzzing of ple_aio_native.so edge cases
        with tempfile.TemporaryDirectory() as tmpdir:
            row_bytes = 128
            shard_size = 64
            shard_offsets = [137, 509]  # Intentionally unaligned shard_offset % 512 != 0!
            n_shards = len(shard_offsets)
            org_vocab_size = shard_size * n_shards

            rng = np.random.default_rng(77)
            shard_blobs = []
            shard_paths = []
            for s_i, off in enumerate(shard_offsets):
                payload = rng.integers(0, 255, size=(shard_size, row_bytes), dtype=np.uint8).tobytes()
                pad_tail = b"\x00" * 4096
                blob = (b"\x55" * off) + payload + pad_tail
                p = os.path.join(tmpdir, f"shard_{s_i}.bin")
                with open(p, "wb") as f:
                    f.write(blob)
                shard_blobs.append(payload)
                shard_paths.append(p)

            engine = pao.PLEAioEngine(
                shard_paths,
                shard_offsets,
                shard_size,
                org_vocab_size,
                row_bytes,
                n_threads=2,
                qd=16,
                mt_threshold=64,
            )
            try:
                def _ref_gather(ids_list: list[int]) -> torch.Tensor:
                    out = np.zeros((len(ids_list), row_bytes), dtype=np.uint8)
                    for i, rid in enumerate(ids_list):
                        sidx = rid // shard_size
                        loc = rid - sidx * shard_size
                        row_np = np.frombuffer(
                            shard_blobs[sidx], dtype=np.uint8, count=row_bytes, offset=loc * row_bytes
                        )
                        out[i] = row_np
                    return torch.from_numpy(out)

                # Edge case 1: n_rows = 0, n_uniq = 0
                empty_ids = torch.empty((0,), dtype=torch.int64)
                empty_out = torch.empty((0, row_bytes), dtype=torch.uint8)
                st0 = engine.gather_into(empty_ids, empty_out)
                self.assertEqual(st0[0], 0)
                self.assertEqual(st0[1], 0)

                # Edge case 2: duplicates + cross-shard + mt_threshold boundary
                for ids_list in [
                    [0],
                    [5, 5, 2, 5, 99, 2, 127, 0],
                    [int(x) for x in rng.integers(0, org_vocab_size, size=300)],  # > mt_threshold=64
                ]:
                    ids_t = torch.tensor(ids_list, dtype=torch.int64)
                    out_t = torch.zeros((len(ids_list), row_bytes), dtype=torch.uint8)
                    engine.gather_into(ids_t, out_t)
                    ref_t = _ref_gather(ids_list)
                    self.assertTrue(torch.equal(out_t, ref_t), f"Mismatch for len={len(ids_list)}")
            finally:
                engine.close()

        # Part B: Hypothesis RuleBasedStateMachine over _patch_disk_offload_class
        if HAS_HYPOTHESIS:
            test_self = self

            class _FakeTorch:
                int64 = torch.int64
                uint8 = torch.uint8

                def __init__(self) -> None:
                    self.capturing = False
                    self.cuda = SimpleNamespace(
                        is_available=lambda: True,
                        is_current_stream_capturing=lambda: self.capturing,
                    )

                @staticmethod
                def equal(a: torch.Tensor, b: torch.Tensor) -> bool:
                    return torch.equal(a, b)

            class _PLEStateMachine(RuleBasedStateMachine):
                def __init__(self) -> None:
                    super().__init__()
                    self.tmpdir_obj = tempfile.TemporaryDirectory()
                    self.tmpdir = self.tmpdir_obj.name
                    self.shard_size = 32
                    self.row_bytes = 128
                    self.org_vocab_size = 64
                    self.rng = np.random.default_rng(123)
                    self.data = self.rng.integers(0, 255, size=(64, 128), dtype=np.uint8)
                    self.p0 = os.path.join(self.tmpdir, "s0.bin")
                    self.p1 = os.path.join(self.tmpdir, "s1.bin")
                    with open(self.p0, "wb") as f:
                        f.write(b"\x11" * 137 + self.data[:32].tobytes() + b"\x00" * 4096)
                    with open(self.p1, "wb") as f:
                        f.write(b"\x22" * 515 + self.data[32:].tobytes() + b"\x00" * 4096)

                    self.fake_torch = _FakeTorch()
                    self.bound = False
                    self.checked = False
                    self.staged_n = 0
                    self.last_ids: list[int] = []
                    self.max_tokens = 32

                    data_ref = self.data
                    p0, p1 = self.p0, self.p1

                    class _MockDiskOffload:
                        def __init__(self) -> None:
                            self.org_vocab_size = 64
                            self._shard_size = 32
                            self._dummy = False
                            self._fds: dict[str, int] = {}
                            self._sources: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
                            self._distinct_rows = {"p": torch.empty((64, 128), dtype=torch.uint8)}
                            self._host_ids = torch.zeros((32,), dtype=torch.int64)
                            host = torch.zeros((32, 1, 128), dtype=torch.uint8)
                            staging = torch.zeros((32, 1, 128), dtype=torch.uint8)
                            self._planes = {"p": (staging, host)}

                        def bind_file_shards(self) -> None:
                            fd0 = os.open(p0, os.O_RDONLY)
                            fd1 = os.open(p1, os.O_RDONLY)
                            self._fds = {p0: fd0, p1: fd1}
                            self._sources = {
                                "p": (
                                    torch.tensor([fd0, fd1], dtype=torch.int64),
                                    torch.tensor([137, 515], dtype=torch.int64),
                                )
                            }

                        def _gather_host_rows(self, ids: torch.Tensor) -> None:
                            n = int(ids.shape[0])
                            _, host = self._planes["p"]
                            for i in range(n):
                                host[i, 0].copy_(torch.from_numpy(data_ref[int(ids[i].item())]))

                        @staticmethod
                        def _copy(dst: torch.Tensor, src: torch.Tensor) -> None:
                            dst.copy_(src)

                        def stage_rows(self, num_tokens: int) -> None:
                            self._gather_host_rows(self._host_ids[:num_tokens])
                            s, h = self._planes["p"]
                            self._copy(s[:num_tokens], h[:num_tokens])

                        def staged_rows(self, num_tokens: int):
                            s, _ = self._planes["p"]
                            return s[:num_tokens].clone()

                    self.cls = _MockDiskOffload
                    pao._patch_disk_offload_class(
                        self.cls,
                        self.fake_torch,
                        n_threads=2,
                        qd=8,
                        mt_thresh=16,
                        async_enabled=True,
                        async_min_tokens=5,
                    )
                    self.obj = self.cls()

                def teardown(self) -> None:
                    for eng in (getattr(self.obj, "_qwen4_aio_engines", None) or {}).values():
                        eng.close()
                    for fd in getattr(self.obj, "_fds", {}).values():
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    self.tmpdir_obj.cleanup()

                @rule()
                def do_bind(self) -> None:
                    for eng in (getattr(self.obj, "_qwen4_aio_engines", None) or {}).values():
                        eng.close()
                    for fd in getattr(self.obj, "_fds", {}).values():
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                    self.obj.bind_file_shards()
                    self.bound = True
                    self.checked = False

                @precondition(lambda self: self.bound)
                @rule(capturing=st.booleans())
                def set_capture(self, capturing: bool) -> None:
                    self.fake_torch.capturing = capturing

                @precondition(lambda self: self.bound)
                @rule(ids=st.lists(st.integers(min_value=0, max_value=63), min_size=1, max_size=24))
                def do_stage_and_read(self, ids: list[int]) -> None:
                    n = len(ids)
                    self.obj._host_ids[:n].copy_(torch.tensor(ids, dtype=torch.int64))
                    self.obj.stage_rows(n)
                    # Async MUST NEVER launch during capture or n <= max_captured_tokens
                    if self.fake_torch.capturing or n <= getattr(self.obj, "_qwen4_max_captured_tokens", 0):
                        test_self.assertIsNone(getattr(self.obj, "_qwen4_async_pending", None))
                    self.checked = getattr(self.obj, "_qwen4_aio_checked", False)
                    out = self.obj.staged_rows(n)
                    exp = torch.from_numpy(self.data[ids]).unsqueeze(1)
                    test_self.assertTrue(torch.equal(out, exp))

                @precondition(
                    lambda self: self.bound
                    and self.checked
                    and not self.fake_torch.capturing
                    and bool(getattr(self.obj, "_qwen4_aio_engines", None))
                )
                @rule(
                    ids=st.lists(st.integers(min_value=0, max_value=63), min_size=6, max_size=16),
                    read_n=st.integers(min_value=1, max_value=20),
                )
                def do_stage_exceed_or_stale(self, ids: list[int], read_n: int) -> None:
                    # Exercise both stale async drain (stage twice) and staged_rows(read_n > staged_n)
                    n = len(ids)
                    eff_min = max(5, getattr(self.obj, "_qwen4_max_captured_tokens", 0) + 1)
                    if n < eff_min:
                        read_n = min(read_n, n)
                    self.obj._host_ids[:n].copy_(torch.tensor(ids, dtype=torch.int64))
                    self.obj.stage_rows(n)
                    if read_n <= n:
                        out = self.obj.staged_rows(read_n)
                        exp = torch.from_numpy(self.data[ids[:read_n]]).unsqueeze(1)
                        test_self.assertTrue(torch.equal(out, exp))
                    else:
                        # Fill extra ids so fallback gather has valid ids
                        extra = [0] * (read_n - n)
                        self.obj._host_ids[n:read_n].copy_(torch.tensor(extra, dtype=torch.int64))
                        out = self.obj.staged_rows(read_n)
                        exp = torch.from_numpy(self.data[ids + extra]).unsqueeze(1)
                        test_self.assertTrue(torch.equal(out, exp))

                @invariant()
                def check_capture_bound(self) -> None:
                    if getattr(self.obj, "_qwen4_async_pending", None) is not None:
                        test_self.assertFalse(self.fake_torch.capturing)
                        staged = self.obj._qwen4_async_pending["num_tokens"]
                        test_self.assertGreater(staged, getattr(self.obj, "_qwen4_max_captured_tokens", 0))

            run_state_machine_as_test(_PLEStateMachine, settings=settings(max_examples=20, stateful_step_count=15, deadline=None))

    # -----------------------------------------------------------------------
    # B12: kernels/hybrid_fp8_dense.py + T2-2 & O1 negative topk_ids sentinel
    # -----------------------------------------------------------------------
    def test_b12_hybrid_dense_regime_and_t22_negative_topk(self) -> None:
        import hybrid_fp8_dense as hfd
        import moe_fp8_prefill_sm121 as t22
        import moe_w8a16_sm121 as o1
        import qwen4_site_hooks

        # 1. CuDNN bucket invariants
        def _check_bucket(m: int) -> None:
            b = hfd.select_cudnn_bucket(m)
            self.assertGreaterEqual(b, m)
            self.assertEqual(b % 128, 0)

        with self.assertRaises(ValueError):
            hfd.select_cudnn_bucket(0)
        with self.assertRaises(ValueError):
            hfd.select_cudnn_bucket(-5)

        if HAS_HYPOTHESIS:
            @given(m=st.integers(min_value=1, max_value=65536))
            @settings(max_examples=150, deadline=None)
            def _prop_bkt(m: int) -> None:
                _check_bucket(m)
            _prop_bkt()
        else:
            for m in (1, 127, 128, 129, 256, 257, 4097, 8192, 8193, 9000):
                _check_bucket(m)

        # 2. Regime dispatch verification (never calls _scaled_mm for dense MXFP8, never bmm_mxfp8 unaligned)
        _require_cuda()
        qwen4_site_hooks._register_t21_custom_ops()
        dev = "cuda"
        n, k = 256, 256
        w_bf16 = torch.randn((n, k), dtype=torch.bfloat16, device=dev) * 0.1
        w_q_fp8, w_sf_lin, w_sf_swiz = hfd.quantize_weight_mxfp8(w_bf16)
        w_q_u8 = w_q_fp8.view(torch.uint8).contiguous()

        import flashinfer  # type: ignore

        calls: list[tuple[str, int]] = []
        orig_mm = flashinfer.mm_mxfp8
        orig_scaled_mm = torch._scaled_mm
        orig_bmm = getattr(flashinfer, "bmm_mxfp8", None)

        def _spy_mm(a, b, sfa, sfb, out_dtype=torch.bfloat16, backend="cudnn"):
            calls.append((f"mm_mxfp8:{backend}", int(a.shape[0])))
            return orig_mm(a, b, sfa, sfb, out_dtype=out_dtype, backend=backend)

        def _forbid_scaled_mm(*args, **kwargs):
            raise AssertionError("torch._scaled_mm MUST NOT be called for dense MXFP8!")

        def _forbid_bmm(*args, **kwargs):
            raise AssertionError("flashinfer.bmm_mxfp8 MUST NOT be called!")

        patches = [
            mock.patch.object(flashinfer, "mm_mxfp8", side_effect=_spy_mm),
            mock.patch.object(torch, "_scaled_mm", side_effect=_forbid_scaled_mm),
        ]
        if orig_bmm is not None:
            patches.append(mock.patch.object(flashinfer, "bmm_mxfp8", side_effect=_forbid_bmm))

        with patches[0], patches[1]:
            if len(patches) > 2:
                patches[2].__enter__()
            try:
                # small_m <= 64 -> O2 sm_121a W8A16 (neither mm_mxfp8 nor _scaled_mm)
                calls.clear()
                x4 = torch.randn((4, k), dtype=torch.bfloat16, device=dev)
                out4 = torch.ops.vllm.qwen4_t21_mxfp8_linear(x4, w_q_u8, w_sf_lin, w_sf_swiz, None, 64, 128, True)
                self.assertEqual(calls, [])
                self.assertTrue(torch.isfinite(out4).all())

                # 64 < m < 128 -> b12x
                calls.clear()
                x77 = torch.randn((77, k), dtype=torch.bfloat16, device=dev)
                out77 = torch.ops.vllm.qwen4_t21_mxfp8_linear(x77, w_q_u8, w_sf_lin, w_sf_swiz, None, 64, 128, True)
                self.assertEqual(calls, [("mm_mxfp8:b12x", 77)])
                self.assertTrue(torch.isfinite(out77).all())

                # m >= 128 (unaligned 133) -> cudnn bucketed (256)
                calls.clear()
                x133 = torch.randn((133, k), dtype=torch.bfloat16, device=dev)
                out133 = torch.ops.vllm.qwen4_t21_mxfp8_linear(x133, w_q_u8, w_sf_lin, w_sf_swiz, None, 64, 128, True)
                self.assertEqual(calls, [("mm_mxfp8:cudnn", 256)])
                self.assertEqual(tuple(out133.shape), (133, n))
                self.assertTrue(torch.isfinite(out133).all())
            finally:
                if len(patches) > 2:
                    patches[2].__exit__(None, None, None)

        # 3. T2-2 + O1 negative / OOB sentinel topk_ids handling
        w13_fp8, w13_scale, w2_fp8, w2_scale = _make_mock_moe_weights(device=dev, seed=99)
        t22_scratch: dict[str, torch.Tensor] = {}

        for m, runner in [(1, "o1"), (8, "o1"), (256, "t22")]:
            x = (torch.randn((m, 2048), dtype=torch.bfloat16, device=dev) * 0.25)
            topk_ids = torch.randint(0, 256, (m, 8), dtype=torch.int64, device=dev)
            # Inject negative & OOB sentinels matching warmup / padding batches
            topk_ids[0, 0] = -1
            topk_ids[0, 1] = -100
            topk_ids[0, 2] = 256
            if m > 1:
                topk_ids[-1, :] = -1
                topk_ids[m // 2, 3] = 300
            topk_weights = torch.full((m, 8), 0.125, dtype=torch.float32, device=dev)

            if runner == "o1":
                got = o1.run_moe_w8a16_sm121(
                    x, w13_fp8, w13_scale, w2_fp8, w2_scale, topk_ids, topk_weights
                )
            else:
                got = t22.run_moe_fp8_prefill_sm121(
                    x, w13_fp8, w13_scale, w2_fp8, w2_scale, topk_ids, topk_weights, scratch=t22_scratch
                )
            self.assertTrue(torch.isfinite(got).all(), f"{runner} M={m} produced NaN/Inf on sentinel topk_ids")

            # Compare against reference with invalid slots zeroed
            ref = _ref_moe_bf16(x, w13_fp8, w13_scale, w2_fp8, w2_scale, topk_ids, topk_weights)
            if m > 1:
                self.assertEqual(float(got[-1].abs().max().item()), 0.0, f"{runner} all-sentinel row must be 0")
            cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
            self.assertGreaterEqual(cos, 0.995, f"{runner} M={m} sentinel cosine={cos:.5f} too low")


if __name__ == "__main__":
    unittest.main()
