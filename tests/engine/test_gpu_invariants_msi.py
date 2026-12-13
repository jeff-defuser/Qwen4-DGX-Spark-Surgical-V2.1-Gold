"""GPU & Runtime Property-Based / Fuzz Invariant Searches (I8..I14) on `msi` GB10.

Run inside `qwen4-surgical-v2:latest` on `msi` (ALWAYS acquire `gpu_lease.sh` first!):
- Standard unittest:
    python3 -m unittest tests/test_gpu_invariants_msi.py -v
- Full Hypothesis + pytest fuzz suite:
    PYTHONPATH=/tmp/m3_pydeps python3 -m pytest tests/test_gpu_invariants_msi.py -v
- Compute-sanitizer memcheck target for I8 / I12:
    /opt/compute-sanitizer/compute-sanitizer --tool memcheck python3 tests/test_gpu_invariants_msi.py --i12-memcheck
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import math
import os
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
HOOKS_DIR = REPO_ROOT / "hooks"
KERNELS_DIR = REPO_ROOT / "kernels"
for p in (str(HOOKS_DIR), str(KERNELS_DIR), "/opt/qwen4/hooks", "/opt/qwen4/kernels"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover
    HAS_HYPOTHESIS = False
    HealthCheck = None  # type: ignore[assignment]
    st = None  # type: ignore[assignment]

    def given(*_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn
        return _dec

    def settings(*_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _dec(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn
        return _dec


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        raise unittest.SkipTest("CUDA device required")


def _metrics(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    gf = got.float().reshape(-1)
    rf = ref.float().reshape(-1)
    max_abs = float((gf - rf).abs().max().item()) if gf.numel() else 0.0
    r_norm = float(rf.norm().item())
    diff_norm = float((gf - rf).norm().item())
    rel_rms = diff_norm / max(r_norm, 1e-8)
    if r_norm < 1e-7 and float(gf.norm().item()) < 1e-7:
        cos = 1.0
    elif r_norm < 1e-7 or float(gf.norm().item()) < 1e-7:
        cos = 0.0
    else:
        cos = float(torch.nn.functional.cosine_similarity(gf, rf, dim=0).item())
    return rel_rms, cos, max_abs


def _make_moe_weights(
    E: int = 256,
    H: int = 2048,
    I: int = 512,
    device: str = "cuda",
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    w13_f = (torch.randn((E, 2 * I, H), generator=g, dtype=torch.float32) * 0.05).to(device)
    w2_f = (torch.randn((E, H, I), generator=g, dtype=torch.float32) * 0.05).to(device)

    def _quant(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e, n, k = w.shape
        nb, kb = n // 128, k // 128
        blk = w.view(e, nb, 128, kb, 128).permute(0, 1, 3, 2, 4).reshape(e, nb, kb, -1)
        amax = blk.abs().amax(dim=-1).clamp(min=1e-6)
        sc = (amax / 448.0).contiguous()
        q = (w.view(e, nb, 128, kb, 128) / sc[:, :, None, :, None]).reshape(e, n, k)
        return q.to(torch.float8_e4m3fn).contiguous(), sc.to(torch.float32)

    return (*_quant(w13_f), *_quant(w2_f))


def _ref_moe(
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
    xf = x.float()
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
    for m in range(M):
        for k_i in range(topk_ids.shape[1]):
            eid = int(topk_ids[m, k_i].item())
            if eid < 0 or eid >= E:
                continue
            wt = float(topk_weights[m, k_i].item())
            gu = xf[m] @ w13_dq[eid].T
            act = torch.nn.functional.silu(gu[:I]) * gu[I:]
            out[m] += wt * (act @ w2_dq[eid].T)
    return out


class TestGPUInvariantsMSI(unittest.TestCase):
    # -----------------------------------------------------------------------
    # I8: MoE Small-M (O1) & Prefill (T2-2) Parity + Repeatability
    # -----------------------------------------------------------------------
    def test_i8_moe_small_m_and_prefill_parity_and_repeatability(self) -> None:
        _require_cuda()
        import moe_fp8_prefill_sm121 as t22
        import moe_w8a16_sm121 as o1
        import qwen4_site_hooks

        qwen4_site_hooks._register_o1_custom_ops()
        dev = "cuda"
        w13_fp8, w13_scale, w2_fp8, w2_scale = _make_moe_weights(device=dev, seed=2026)
        t22_scratch: dict[str, torch.Tensor] = {}

        m_list = [1, 2, 3, 4, 5, 7, 8, 16, 17, 63, 64, 65, 127, 128, 255, 256, 257, 513, 1024]
        for m in m_list:
            for regime in ("uniform", "hot_expert", "duplicates", "neg_sentinel"):
                g = torch.Generator(device="cpu").manual_seed(m * 17 + hash(regime) % 97)
                x = (torch.randn((m, 2048), generator=g, dtype=torch.float32) * 0.3).to(torch.bfloat16).to(dev)
                if regime == "uniform":
                    topk_ids = torch.randint(0, 256, (m, 8), generator=g, dtype=torch.int64).to(dev)
                elif regime == "hot_expert":
                    # All tokens route heavily to expert 0 and expert 1
                    topk_ids = torch.arange(8, dtype=torch.int64).unsqueeze(0).repeat(m, 1).to(dev)
                elif regime == "duplicates":
                    topk_ids = torch.full((m, 8), 7, dtype=torch.int64, device=dev)
                else:
                    topk_ids = torch.randint(0, 256, (m, 8), generator=g, dtype=torch.int64).to(dev)
                    topk_ids[0, 0] = -1
                    topk_ids[-1, -1] = -1
                topk_weights = torch.full((m, 8), 0.125, dtype=torch.float32, device=dev)

                if m <= 255:
                    y1 = o1.run_moe_w8a16_sm121(x, w13_fp8, w13_scale, w2_fp8, w2_scale, topk_ids, topk_weights)
                    y2 = o1.run_moe_w8a16_sm121(x, w13_fp8, w13_scale, w2_fp8, w2_scale, topk_ids, topk_weights)
                else:
                    y1 = t22.run_moe_fp8_prefill_sm121(
                        x, w13_fp8, w13_scale, w2_fp8, w2_scale, topk_ids, topk_weights, scratch=t22_scratch
                    )
                    y2 = t22.run_moe_fp8_prefill_sm121(
                        x, w13_fp8, w13_scale, w2_fp8, w2_scale, topk_ids, topk_weights, scratch=t22_scratch
                    )

                self.assertTrue(torch.isfinite(y1).all(), f"I8 NaN/Inf at M={m}, regime={regime}")
                rep_diff = float((y1.float() - y2.float()).abs().max().item())
                self.assertEqual(rep_diff, 0.0, f"I8 non-deterministic at M={m}, regime={regime}: {rep_diff}")

                # Check accuracy vs unquantized-activation FP32 reference (_ref_moe):
                # - O1 (m <= 255) is W8A16 (unquantized BF16 activations), so rel_rms <= 0.02.
                # - T2-2 (m >= 256) is W8A8 FP8xFP8 (quantizes activations and SiLU intermediates
                #   to float8_e4m3fn), adding inherent FP8 activation quantization RMS (~0.0419),
                #   so allow rel_rms <= 0.05 while keeping cos >= 0.999 and rep_diff == 0.0.
                ref = _ref_moe(x, w13_fp8, w13_scale, w2_fp8, w2_scale, topk_ids, topk_weights)
                rel_rms, cos, _ = _metrics(y1, ref)
                max_rel_rms = 0.02 if m <= 255 else 0.05
                self.assertLessEqual(
                    rel_rms, max_rel_rms, f"I8 rel_rms={rel_rms:.5f} > {max_rel_rms} at M={m} regime={regime}"
                )
                self.assertGreaterEqual(cos, 0.999, f"I8 cos={cos:.6f} < 0.999 at M={m} regime={regime}")

        # CUDA Graph capture + replay check on O1 (both top_k=8 and V2.3/V2.31 top_k=12)
        for cg_topk in (8, 12):
            x_cg = torch.randn((8, 2048), dtype=torch.bfloat16, device=dev) * 0.25
            ids_cg = torch.randint(0, 256, (8, cg_topk), dtype=torch.int64, device=dev)
            wts_cg = torch.full((8, cg_topk), 1.0 / cg_topk, dtype=torch.float32, device=dev)
            eager = torch.ops.vllm.qwen4_o1_moe_w8a16(x_cg, w13_fp8, w13_scale, w2_fp8, w2_scale, ids_cg, wts_cg)
            ref_cg = _ref_moe(x_cg, w13_fp8, w13_scale, w2_fp8, w2_scale, ids_cg, wts_cg)
            rel_cg, cos_cg, _ = _metrics(eager, ref_cg)
            self.assertLessEqual(rel_cg, 0.02, f"I8 O1 top_k={cg_topk} rel_rms={rel_cg}")
            self.assertGreaterEqual(cos_cg, 0.999, f"I8 O1 top_k={cg_topk} cos={cos_cg}")
            g_cap = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_cap):
                cap_out = torch.ops.vllm.qwen4_o1_moe_w8a16(x_cg, w13_fp8, w13_scale, w2_fp8, w2_scale, ids_cg, wts_cg)
            g_cap.replay()
            torch.cuda.synchronize()
            self.assertEqual(float((eager.float() - cap_out.float()).abs().max().item()), 0.0)

    # -----------------------------------------------------------------------
    # I9: Hybrid Dense (O2) & lm_head Regime-Split + Extreme Dynamic Ranges
    # -----------------------------------------------------------------------
    def test_i9_hybrid_dense_and_lm_head_regimes_and_extremes(self) -> None:
        _require_cuda()
        import hybrid_fp8_dense as hfd
        import qwen4_site_hooks

        qwen4_site_hooks._register_t21_custom_ops()
        dev = "cuda"

        # Test both 128-aligned N and non-128-aligned N across M regime boundaries
        for n, k, can_cudnn in [(256, 2048, True), (288, 256, False), (2112, 256, False)]:
            w_bf16 = (torch.randn((n, k), dtype=torch.float32, device=dev) * 0.1).to(torch.bfloat16)
            w_q_fp8, w_sf_lin, w_sf_swiz = hfd.quantize_weight_mxfp8(w_bf16)
            w_q_u8 = w_q_fp8.view(torch.uint8).contiguous()
            w_dq = (
                w_q_fp8.float().view(n, k // 32, 32)
                * torch.pow(2.0, w_sf_lin.float() - 127.0).unsqueeze(-1)
            ).reshape(n, k).to(torch.bfloat16)

            for m in (1, 4, 16, 17, 64, 65, 127, 128, 256, 513):
                for range_mode in ("normal", "zeros", "tiny_1e-6", "large_1e3", "subnormal"):
                    if range_mode == "normal":
                        x = (torch.randn((m, k), dtype=torch.float32, device=dev) * 0.5).to(torch.bfloat16)
                    elif range_mode == "zeros":
                        x = torch.zeros((m, k), dtype=torch.bfloat16, device=dev)
                    elif range_mode == "tiny_1e-6":
                        x = (torch.randn((m, k), dtype=torch.float32, device=dev) * 1e-6).to(torch.bfloat16)
                    elif range_mode == "large_1e3":
                        x = (torch.randn((m, k), dtype=torch.float32, device=dev) * 1e3).to(torch.bfloat16)
                    else:
                        x = torch.full((m, k), 1e-38, dtype=torch.bfloat16, device=dev)

                    got = torch.ops.vllm.qwen4_t21_mxfp8_linear(
                        x, w_q_u8, w_sf_lin, w_sf_swiz, None, 64, 128, can_cudnn
                    )
                    self.assertTrue(torch.isfinite(got).all(), f"I9 NaN/Inf n={n} m={m} mode={range_mode}")
                    ref = torch.nn.functional.linear(x, w_dq)
                    if range_mode in ("zeros", "subnormal"):
                        self.assertLessEqual(float(got.float().abs().max().item()), 1e-5)
                    else:
                        _, cos, _ = _metrics(got, ref)
                        self.assertGreaterEqual(
                            cos, 0.995, f"I9 dense cos={cos:.5f} < 0.995 at n={n} m={m} mode={range_mode}"
                        )

        # Test lm_head path across M <= 4 (W8A16) and M > 4 (_scaled_mm)
        vocab, hidden = 1024, 2048
        w_head = (torch.randn((vocab, hidden), dtype=torch.float32, device=dev) * 0.05).to(torch.bfloat16)
        row_s = (w_head.float().abs().amax(dim=-1).clamp(min=1e-6) / 448.0).contiguous()
        w_head_q = (w_head.float() / row_s[:, None]).to(torch.float8_e4m3fn).contiguous()
        w_head_dq = (w_head_q.float() * row_s[:, None]).to(torch.bfloat16)
        w_head_u8 = w_head_q.view(torch.uint8)

        for m in (1, 2, 4, 5, 8, 16):
            x = (torch.randn((m, hidden), dtype=torch.float32, device=dev) * 0.5).to(torch.bfloat16)
            got = torch.ops.vllm.qwen4_t21_fp8_lm_head(x, w_head_u8, row_s, None, 4)
            self.assertTrue(torch.isfinite(got).all())
            ref = torch.nn.functional.linear(x, w_head_dq)
            _, cos, _ = _metrics(got, ref)
            self.assertGreaterEqual(cos, 0.995, f"I9 lm_head cos={cos:.5f} at M={m}")

    # -----------------------------------------------------------------------
    # I10: Active O6 (DFlash2), O2 (Shape-Split MXFP8 / lm_head), HC + CUDA Graph
    # -----------------------------------------------------------------------
    def test_i10_active_o6_o2_hc_and_cudagraph(self) -> None:
        _require_cuda()
        import dflash2_sm121 as o6
        import hybrid_fp8_dense as hfd
        import qwen4_site_hooks
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.distributed import init_distributed_environment, initialize_model_parallel
        from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
        from vllm.model_executor.models import qwen3_dflash2 as df2_mod
        from vllm.models.qwen4_exp.nvidia import model as qm
        from vllm.models.qwen4_exp.nvidia.hyperconnection import (
            GatedResidual,
            GatedSharedMoEOutput,
            HyperConnectionConfig,
        )
        from vllm.models.qwen4_exp.nvidia.ops import hc as vllm_hc
        from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as df2_spec

        dev = "cuda"

        def _ensure_tp1() -> None:
            if not torch.distributed.is_initialized():
                os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
                os.environ.setdefault("MASTER_PORT", "29509")
                init_distributed_environment(
                    world_size=1,
                    rank=0,
                    distributed_init_method="env://",
                    local_rank=0,
                )
                initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)

        # --- 1. vLLM Active HC (CuTeDSL + Triton + post_mix aux tap + CUDA Graph) ---
        with set_current_vllm_config(VllmConfig()):
            _ensure_tp1()
            hc_cfg = HyperConnectionConfig(
                hc_count=4,
                hidden_size=2048,
                params_dtype=torch.bfloat16,
                hc_lowrank=256,
                rms_norm_eps=1e-6,
                hc_per_branch_norm=True,
            )
            gr = GatedResidual(hc_cfg, use_combine=True).to(dev)
            with torch.no_grad():
                gr.hc_norm.weight.fill_(0.9)
                gr.input_mix_weight_down_block_inject.weight.copy_(
                    (torch.randn_like(gr.input_mix_weight_down_block_inject.weight, dtype=torch.float32) * 0.03).to(
                        torch.bfloat16
                    )
                )
                gr.input_mix_weight_up.weight.copy_(
                    (torch.randn_like(gr.input_mix_weight_up.weight, dtype=torch.float32) * 0.03).to(torch.bfloat16)
                )
            self.assertTrue(gr._use_hc_down_silu)
            self.assertTrue(gr._use_hc_up_gate_mix_small_m)
            self.assertTrue(gr._use_hc_up_gate_mix_triton)

            w_norm = gr.hc_norm.weight
            w_down_full = gr.input_mix_weight_down_block_inject.weight
            w_up = gr.input_mix_weight_up.weight

            for m in (1, 4, 16, 64, 256):
                res = (torch.randn((m, 4 * 2048), dtype=torch.float32, device=dev) * 0.3).to(torch.bfloat16)
                bout = (torch.randn((m, 2048), dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)
                sout = (torch.randn((m, 2048), dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)
                sgate = (torch.randn((m, 1), dtype=torch.float32, device=dev) * 0.5).to(torch.bfloat16)
                pinj = (torch.randn((m, 4), dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)

                out_res, block_input, inj = gr.combine_and_mix(
                    res,
                    GatedSharedMoEOutput(routed=bout, shared=sout, shared_gate=sgate),
                    pinj,
                )

                # vLLM Triton oracle (GatedSharedMoEOutput + 2*sigmoid(pinj/4) + (1+w_norm) + silu(x/4))
                combined_bf, xn_ref = vllm_hc.hc_combine_norm(
                    res,
                    GatedSharedMoEOutput(routed=bout, shared=sout, shared_gate=sgate),
                    pinj,
                    w_norm,
                    1e-6,
                    4,
                )
                down_all = torch.nn.functional.linear(xn_ref, w_down_full)
                lr_raw, inj_ref, _ = down_all.split([256, 4, gr.pad_size], dim=-1)
                lr_ref = vllm_hc.hc_silu(lr_raw, 4)
                bi_ref = vllm_hc.hc_gate_mix(xn_ref, torch.nn.functional.linear(lr_ref, w_up), 4)

                _, c_res, _ = _metrics(out_res, combined_bf)
                _, c_bi, _ = _metrics(block_input, bi_ref)
                _, c_inj, _ = _metrics(inj, inj_ref)
                self.assertGreaterEqual(c_res, 0.999, f"I10 HC out_res cos={c_res} at M={m}")
                self.assertGreaterEqual(c_bi, 0.999, f"I10 HC block_input cos={c_bi} at M={m}")
                self.assertGreaterEqual(c_inj, 0.999, f"I10 HC inj cos={c_inj} at M={m}")

                # Verify post_mix aux tap + SP slicing contract on active HC block_input
                if m >= 4:
                    pos = torch.arange(m - 1, dtype=torch.int64)
                    fake_layer = SimpleNamespace(
                        _aux_capture_mode="post_mix",
                        use_hc_sequence_parallel=True,
                        attn_hyper_connection=SimpleNamespace(hc_count=4, hidden_size=2048),
                    )
                    with torch.no_grad(), unittest.mock.patch.object(qm, "sp_all_gather", side_effect=lambda t: t):
                        aux = qm.Qwen4ExpDecoderLayer._extract_aux_state(
                            fake_layer, out_res, pos, block_input=block_input
                        )
                    self.assertEqual(tuple(aux.shape), (m - 1, 2048))
                    self.assertTrue(torch.equal(aux, block_input[: m - 1]))

            # Active HC CUDA Graph capture/replay (CuTeDSL M=8 and Triton M=256)
            for m_cg in (8, 256):
                res_g = torch.randn((m_cg, 4 * 2048), dtype=torch.bfloat16, device=dev) * 0.2
                bout_g = torch.randn((m_cg, 2048), dtype=torch.bfloat16, device=dev) * 0.2
                e_res, e_bi, e_inj = gr.combine_and_mix(res_g, bout_g, None)
                torch.cuda.synchronize()
                cg_hc = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg_hc):
                    g_res, g_bi, g_inj = gr.combine_and_mix(res_g, bout_g, None)
                cg_hc.replay()
                torch.cuda.synchronize()
                self.assertEqual(float((e_res - g_res).abs().max().item()), 0.0)
                self.assertEqual(float((e_bi - g_bi).abs().max().item()), 0.0)
                self.assertEqual(float((e_inj - g_inj).abs().max().item()), 0.0)

        # --- 2. O2 Shape-Split Routing, N>=128 MXFP8 Filter, lm_head<=32 + CUDA Graph ---
        def _make_lin(k_in: int, n_out: int) -> LinearBase:
            lin = LinearBase(k_in, n_out, params_dtype=torch.bfloat16, disable_tp=True)
            lin.weight = torch.nn.Parameter(
                (torch.randn((n_out, k_in), dtype=torch.float32, device=dev) * 0.05).to(torch.bfloat16),
                requires_grad=False,
            )
            return lin

        class _MockO2Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                layer0 = torch.nn.Module()
                layer0.linear_attn = torch.nn.Module()
                layer0.linear_attn.in_proj_ba = _make_lin(2048, 64)
                layer0.linear_attn.in_proj_qkv = _make_lin(2048, 12288)
                layer0.mlp = torch.nn.Module()
                layer0.mlp.shared_expert = torch.nn.Module()
                layer0.mlp.shared_expert.gate_up_proj = _make_lin(2048, 1024)
                layer0.mlp.shared_expert.down_proj = _make_lin(512, 2048)
                layer0.self_attn = torch.nn.Module()
                layer0.self_attn.qkv_proj = _make_lin(2048, 5120)
                layer0.self_attn.o_proj = _make_lin(4096, 4096)
                layers = torch.nn.ModuleList([layer0])
                lm = torch.nn.Module()
                lm.layers = layers
                self.model = torch.nn.Module()
                self.model.language_model = lm
                self.lm_head = ParallelLMHead(1024, 2048, params_dtype=torch.bfloat16, disable_tp=True).to(dev)
                with torch.no_grad():
                    self.lm_head.weight.copy_(
                        (torch.randn((1024, 2048), dtype=torch.float32, device=dev) * 0.05).to(torch.bfloat16)
                    )

        with set_current_vllm_config(VllmConfig()):
            mock_o2 = _MockO2Model()
        with unittest.mock.patch.dict(
            os.environ,
            {
                "QWEN4_O2_DENSE_TC": "1",
                "QWEN4_O2_SHAPE_SPLIT": "1",
                "QWEN4_T21_SMALL_M_MAX": "32",
                "QWEN4_T21_PREFILL_MIN_M": "128",
                "QWEN4_T21_LM_HEAD_W8A16_MAX_M": "32",
                "QWEN4_T21_PREWARM_BUCKETS": "",
            },
        ):
            qwen4_site_hooks._apply_t21_hybrid_dense(mock_o2, ["lm_head", "shared_expert", "gdn", "qsa"])

            layer0 = mock_o2.model.language_model.layers[0]
            # N=64 (<128) gdn.in_proj_ba must remain UnquantizedLinearMethod
            self.assertIsInstance(layer0.linear_attn.in_proj_ba.quant_method, UnquantizedLinearMethod)
            self.assertTrue(hasattr(layer0.linear_attn.in_proj_ba, "weight"))
            self.assertFalse(hasattr(layer0.linear_attn.in_proj_ba, "t21_w_q_u8"))

            # Shape-split thresholds
            self.assertEqual(layer0.linear_attn.in_proj_qkv.t21_small_m_max, 12)
            self.assertEqual(layer0.mlp.shared_expert.gate_up_proj.t21_small_m_max, 16)
            self.assertEqual(layer0.mlp.shared_expert.down_proj.t21_small_m_max, 16)
            self.assertEqual(layer0.self_attn.qkv_proj.t21_small_m_max, 2)
            self.assertEqual(layer0.self_attn.o_proj.t21_small_m_max, 1)

            # Verify gate_up_proj [1024, 2048] across O2 W8A16 (M=1, 16) and b12x (M=17) + CG
            gu = layer0.mlp.shared_expert.gate_up_proj
            gu_w_dq = (
                gu.t21_w_q_u8.view(torch.float8_e4m3fn).float().view(1024, 2048 // 32, 32)
                * torch.pow(2.0, gu.t21_w_sf_lin.float() - 127.0).unsqueeze(-1)
            ).reshape(1024, 2048).to(torch.bfloat16)
            for m_gu in (1, 16, 17):
                x_gu = (torch.randn((m_gu, 2048), dtype=torch.float32, device=dev) * 0.4).to(torch.bfloat16)
                y_gu = gu.quant_method.apply(gu, x_gu)
                ref_gu = torch.nn.functional.linear(x_gu, gu_w_dq)
                _, cos_gu, _ = _metrics(y_gu, ref_gu)
                self.assertGreaterEqual(cos_gu, 0.995, f"I10 O2 gate_up_proj cos={cos_gu} at M={m_gu}")

            x_gu_cg = (torch.randn((16, 2048), dtype=torch.float32, device=dev) * 0.4).to(torch.bfloat16)
            e_gu = gu.quant_method.apply(gu, x_gu_cg)
            cg_o2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg_o2):
                g_gu = gu.quant_method.apply(gu, x_gu_cg)
            cg_o2.replay()
            torch.cuda.synchronize()
            self.assertEqual(float((e_gu - g_gu).abs().max().item()), 0.0)

            # Verify lm_head up to M=32 (W8A16) and M=33 (_scaled_mm) + CUDA Graph replay
            head = mock_o2.lm_head
            head_w_dq = (
                head.t21_w_q_u8.view(torch.float8_e4m3fn).float() * head.t21_row_scale[:, None]
            ).to(torch.bfloat16)
            for m_hd in (1, 16, 32, 33):
                x_hd = (torch.randn((m_hd, 2048), dtype=torch.float32, device=dev) * 0.4).to(torch.bfloat16)
                y_hd = head.quant_method.apply(head, x_hd)
                ref_hd = torch.nn.functional.linear(x_hd, head_w_dq)
                _, cos_hd, _ = _metrics(y_hd, ref_hd)
                self.assertGreaterEqual(cos_hd, 0.995, f"I10 O2 lm_head cos={cos_hd} at M={m_hd}")

            for m_hd_cg in (32, 33):
                x_hd_cg = (torch.randn((m_hd_cg, 2048), dtype=torch.float32, device=dev) * 0.4).to(torch.bfloat16)
                e_hd = head.quant_method.apply(head, x_hd_cg)
                cg_hd = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg_hd):
                    g_hd = head.quant_method.apply(head, x_hd_cg)
                cg_hd.replay()
                torch.cuda.synchronize()
                self.assertEqual(float((e_hd - g_hd).abs().max().item()), 0.0)

        # --- 3. O6 DFlash2 kernels (kv_append_packed, grouped_conv, score_edges, walk, CG) ---
        df_ext = o6.load_dflash2_ext()

        # 3a. kv_append_packed_sm121 (shared & per-layer slots, NeoX & non-NeoX, -1 sentinel, CG)
        for shared_slots, is_neox, pos_dtype, cs_dtype in (
            (True, True, torch.int64, torch.float32),
            (False, False, torch.int32, torch.bfloat16),
        ):
            num_ctx, L, nkv, hd = 6, 3, 2, 128
            num_blocks, block_size = 8, 16
            v_scale, eps = 0.75, 1e-6
            all_kv = (torch.randn((num_ctx, L, 2, nkv, hd), dtype=torch.float32, device=dev) * 0.3).to(torch.bfloat16)
            k_norm_w = (torch.randn((L, hd), dtype=torch.float32, device=dev) * 0.2 + 1.0).to(torch.bfloat16)
            cos_sin = (torch.randn((64, hd), dtype=torch.float32, device=dev) * 0.5).to(cs_dtype)
            positions = torch.tensor([0, 3, 7, 15, 22, 31], dtype=pos_dtype, device=dev)
            kv_caches = [
                torch.full((num_blocks, nkv, block_size, 2 * hd), 0.125, dtype=torch.bfloat16, device=dev)
                for _ in range(L)
            ]
            kv_ptrs = torch.tensor([int(c.data_ptr()) for c in kv_caches], dtype=torch.int64, device=dev)
            if shared_slots:
                slot_mappings = torch.tensor([5, 17, 23, 35, 49, -1], dtype=torch.int64, device=dev)
                slot_stride_l = 0
            else:
                slot_mappings = torch.tensor(
                    [
                        [5, 17, 23, 35, 49, -1],
                        [6, 18, 24, 36, 50, -1],
                        [7, 19, 25, 37, 51, -1],
                    ],
                    dtype=torch.int64,
                    device=dev,
                )
                slot_stride_l = num_ctx

            kv0 = kv_caches[0]
            df_ext.qwen4_dflash2_kv_append_packed_sm121(
                all_kv,
                k_norm_w,
                cos_sin,
                positions,
                kv_ptrs,
                slot_mappings,
                int(kv0.stride(0)),
                int(kv0.stride(1)),
                int(kv0.stride(2)),
                slot_stride_l,
                block_size,
                v_scale,
                eps,
                is_neox,
            )

            # Pure PyTorch reference for RMSNorm + RoPE + v_scale scatter
            half_d = hd // 2
            for lay in range(L):
                for ctx in range(num_ctx):
                    sl = int(slot_mappings[ctx].item() if shared_slots else slot_mappings[lay, ctx].item())
                    if sl < 0:
                        continue
                    blk, off = sl // block_size, sl % block_size
                    pos_c = int(positions[ctx].item())
                    cs_row = cos_sin[pos_c].float()
                    c_vec, s_vec = cs_row[:half_d], cs_row[half_d:]
                    for h in range(nkv):
                        k_raw = all_kv[ctx, lay, 0, h].float()
                        v_raw = all_kv[ctx, lay, 1, h].float() * v_scale
                        inv_rms = torch.rsqrt(k_raw.pow(2).mean() + eps)
                        kn = k_raw * inv_rms * k_norm_w[lay].float()
                        if is_neox:
                            x0, x1 = kn[:half_d], kn[half_d:]
                            k_rot = torch.cat([x0 * c_vec - x1 * s_vec, x1 * c_vec + x0 * s_vec], dim=-1)
                        else:
                            x0, x1 = kn[0::2], kn[1::2]
                            k_rot = torch.stack([x0 * c_vec - x1 * s_vec, x1 * c_vec + x0 * s_vec], dim=-1).flatten()
                        got_kv = kv_caches[lay][blk, h, off]
                        _, cos_k, _ = _metrics(got_kv[:hd], k_rot)
                        _, cos_v, _ = _metrics(got_kv[hd:], v_raw)
                        self.assertGreaterEqual(cos_k, 0.999, f"I10 O6 kv_append K cos={cos_k}")
                        self.assertGreaterEqual(cos_v, 0.999, f"I10 O6 kv_append V cos={cos_v}")
                # Sentinel slot 0 untouched
                self.assertTrue(torch.all(kv_caches[lay][0, :, 0] == 0.125))

        # CUDA Graph capture/replay on kv_append_packed_sm121
        kv_cg = [torch.zeros_like(c) for c in kv_caches]
        kv_ptrs_cg = torch.tensor([int(c.data_ptr()) for c in kv_cg], dtype=torch.int64, device=dev)
        cg_kv = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_kv):
            df_ext.qwen4_dflash2_kv_append_packed_sm121(
                all_kv,
                k_norm_w,
                cos_sin,
                positions,
                kv_ptrs_cg,
                slot_mappings,
                int(kv0.stride(0)),
                int(kv0.stride(1)),
                int(kv0.stride(2)),
                slot_stride_l,
                block_size,
                v_scale,
                eps,
                is_neox,
            )
        cg_kv.replay()
        torch.cuda.synchronize()
        for lay in range(L):
            for ctx in range(num_ctx - 1):
                sl = int(slot_mappings[lay, ctx].item())
                blk, off = sl // block_size, sl % block_size
                self.assertEqual(
                    float((kv_caches[lay][blk, :, off] - kv_cg[lay][blk, :, off]).abs().max().item()),
                    0.0,
                )

        # 3b. grouped_conv, score_edges, _selector_walk_kernel USE_FP64 + CUDA Graph
        for B in (1, 4, 16):
            num_steps, top_k, rank, vocab = 5, 16, 64, 128
            # grouped_conv
            x_c = torch.randn((B * 4, 128), dtype=torch.bfloat16, device=dev)
            delta_c = torch.randn((B * 4, 2, 8), dtype=torch.bfloat16, device=dev)
            base_c = torch.randn((2, 128), dtype=torch.bfloat16, device=dev)
            out_c = torch.empty_like(x_c)
            df_ext.qwen4_dflash2_grouped_conv_sm121(x_c, delta_c, base_c, out_c, 4, 16)
            ref_c = df2_mod.dflash2_grouped_conv_impl(x_c, delta_c, base_c, 4, 16)
            _, cos_c, _ = _metrics(out_c, ref_c)
            self.assertGreaterEqual(cos_c, 0.999, f"I10 grouped_conv B={B} cos={cos_c}")

            # score_edges
            pred_t = torch.randn((vocab, rank), dtype=torch.bfloat16, device=dev) * 0.2
            succ_t = torch.randn((vocab, rank), dtype=torch.bfloat16, device=dev) * 0.2
            cand_ids = torch.randint(0, vocab, (B, num_steps, top_k), dtype=torch.int64, device=dev)
            unary = torch.randn((B, num_steps, top_k), dtype=torch.bfloat16, device=dev)
            hidden = torch.randn((B, num_steps, rank), dtype=torch.bfloat16, device=dev) * 0.2
            anchors = torch.randint(0, vocab, (B,), dtype=torch.int64, device=dev)
            out_e = df2_mod._score_edges_output(cand_ids)
            df_ext.qwen4_dflash2_score_edges_sm121(pred_t, succ_t, cand_ids, unary, hidden, anchors, out_e)
            ref_e = df2_mod._score_edges_reference(pred_t, succ_t, cand_ids, unary, hidden, anchors, top_k)
            _, cos_e, _ = _metrics(out_e, ref_e)
            self.assertGreaterEqual(cos_e, 0.999, f"I10 score_edges B={B} cos={cos_e}")

            # Verify Triton _selector_walk_kernel executes cleanly for B=1..16 with USE_FP64=True & False
            for use_fp64 in (True, False):
                tokens_out = torch.empty((B, num_steps), dtype=torch.int32, device=dev)
                realized = torch.empty((B, num_steps, top_k), dtype=torch.float32, device=dev)
                sample_pos = torch.arange(10, 10 + num_steps, dtype=torch.int32, device=dev).unsqueeze(0).repeat(B, 1)
                req_state = torch.arange(B, dtype=torch.int32, device=dev).unsqueeze(1).repeat(1, num_steps)
                temps = torch.full((B,), 0.8, dtype=torch.float32, device=dev)
                seeds = torch.arange(100, 100 + B, dtype=torch.int64, device=dev)
                df2_spec._selector_walk_kernel[(B,)](
                    out_e,
                    cand_ids.to(torch.int32),
                    sample_pos,
                    req_state,
                    temps,
                    seeds,
                    tokens_out,
                    realized,
                    num_steps=num_steps,
                    top_k=top_k,
                    BLOCK_K=16,
                    SAMPLE_PROBABILISTIC=True,
                    USE_FP64=use_fp64,
                )
                for b_i in range(B):
                    for s_i in range(num_steps):
                        self.assertIn(int(tokens_out[b_i, s_i].item()), cand_ids[b_i, s_i].tolist())

        # DFlash2 CUDA Graph capture/replay check on score_edges
        cg_df = torch.cuda.CUDAGraph()
        out_cg = torch.empty_like(out_e)
        with torch.cuda.graph(cg_df):
            df_ext.qwen4_dflash2_score_edges_sm121(pred_t, succ_t, cand_ids, unary, hidden, anchors, out_cg)
        cg_df.replay()
        torch.cuda.synchronize()
        self.assertEqual(float((out_e - out_cg).abs().max().item()), 0.0)

    # -----------------------------------------------------------------------
    # I11: PLE AIO & O_DIRECT Concurrent Fuzz
    # -----------------------------------------------------------------------
    def test_i11_ple_aio_and_odirect_concurrent_fuzz(self) -> None:
        import ple_aio_offload as pao
        import qwen4_odirect_loader as odl
        import mmap
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmpdir:
            row_bytes = 128
            shard_size = 512
            n_shards = 4
            org_vocab_size = shard_size * n_shards
            rng = np.random.default_rng(1111)
            data = rng.integers(0, 255, size=(org_vocab_size, row_bytes), dtype=np.uint8)
            shard_paths = []
            shard_offsets = [128, 512, 777, 4096]
            for s in range(n_shards):
                p = os.path.join(tmpdir, f"ple_s{s}.bin")
                chunk = data[s * shard_size : (s + 1) * shard_size].tobytes()
                with open(p, "wb") as f:
                    f.write(b"\x33" * shard_offsets[s] + chunk + b"\x00" * 4096)
                shard_paths.append(p)

            # Reference preadv
            fds_ref = [os.open(p, os.O_RDONLY) for p in shard_paths]
            try:
                def _preadv_ref(ids_list: list[int]) -> torch.Tensor:
                    out = np.empty((len(ids_list), row_bytes), dtype=np.uint8)
                    for i, rid in enumerate(ids_list):
                        sidx = rid // shard_size
                        loc = rid - sidx * shard_size
                        buf = bytearray(row_bytes)
                        os.preadv(fds_ref[sidx], [buf], shard_offsets[sidx] + loc * row_bytes)
                        out[i] = np.frombuffer(buf, dtype=np.uint8)
                    return torch.from_numpy(out)

                eng = pao.PLEAioEngine(
                    shard_paths, shard_offsets, shard_size, org_vocab_size, row_bytes, n_threads=4, qd=32, mt_threshold=256
                )
                try:
                    for n_uniq in (0, 1, 255, 256, 257, 2048):
                        if n_uniq == 0:
                            ids_list: list[int] = []
                        elif n_uniq == 1:
                            ids_list = [org_vocab_size - 1, 0, org_vocab_size - 1]
                        else:
                            pool_ids = rng.choice(org_vocab_size, size=min(n_uniq, org_vocab_size), replace=False).tolist()
                            # Duplicate first and last ids to stress dup_of scatter
                            ids_list = pool_ids + [pool_ids[0], pool_ids[-1], 0, org_vocab_size - 1]

                        ids_t = torch.tensor(ids_list, dtype=torch.int64)
                        out_async = torch.zeros((len(ids_list), row_bytes), dtype=torch.uint8)
                        eng.submit_async(ids_t, out_async)
                        stats = eng.wait_async()
                        self.assertIsNotNone(stats)
                        ref_t = _preadv_ref(ids_list)
                        self.assertTrue(
                            torch.equal(out_async, ref_t),
                            f"I11 bitwise mismatch vs preadv at n_uniq={n_uniq}",
                        )
                finally:
                    eng.close()
            finally:
                for fd in fds_ref:
                    os.close(fd)

            # Concurrent O_DIRECT safetensors fuzz
            st_path = os.path.join(tmpdir, "concurrent.safetensors")
            tensors = {
                f"model.language_model.layers.{i}.w": torch.from_numpy(
                    rng.normal(size=(64, 64)).astype(np.float32)
                ).to(torch.bfloat16)
                for i in range(8)
            }
            save_file(tensors, st_path)
            win = 16384
            mbufs = [mmap.mmap(-1, win), mmap.mmap(-1, win)]
            maddrs = [ctypes.addressof(ctypes.c_char.from_buffer(b)) for b in mbufs]
            stats_d = {"odirect_shards": 0, "pure_ple_shards": 0, "fallback_shards": 0, "odirect_bytes": 0, "ple_mmap_tensors": 0, "skipped_tensors": 0}
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    loaded = dict(
                        odl.iter_shard_odirect(
                            st_path, mbufs, maddrs, pool,
                            skip_mtp=True, skip_visual=True, ple_disk_offload=False,
                            should_skip=lambda _n, _e: False, local_expert_ids=None,
                            dtype_map=odl._dtype_map(), stats=stats_d, win_size=win,
                        )
                    )
                for k, v in tensors.items():
                    self.assertTrue(torch.equal(loaded[k].view(torch.uint8), v.view(torch.uint8)))
            finally:
                for b in mbufs:
                    b.close()

    # -----------------------------------------------------------------------
    # I12: O1 & T2-2 topk_ids Bounds Safety (and compute-sanitizer target)
    # -----------------------------------------------------------------------
    def test_i12_moe_topk_ids_bounds_safety(self) -> None:
        _require_cuda()
        _run_i12_bounds_fuzz(self)

    # -----------------------------------------------------------------------
    # I13: Active GDN Speculative Rollback & float16 Packed Prefix Cache
    # -----------------------------------------------------------------------
    def test_i13_gdn_spec_rollback_and_fp16_prefix_cache(self) -> None:
        _require_cuda()
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
        from vllm.platforms import current_platform
        from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (
            fused_gdn_decode_post_conv_mtp_triton,
        )

        dev = "cuda"
        pdl_conv = current_platform.is_arch_support_pdl()

        # Emulate vLLM packed Mamba KV buffer: non-unit slot stride (packed prefix cache slots)
        num_blocks = 32
        max_qlen = 8
        conv_state_len = 3 + max_qlen - 1  # 10 (kernel_width=4 -> 3 history + up to 7 spec)
        conv_w = (torch.randn((8192, 4), dtype=torch.float32, device=dev) * 0.1).to(torch.bfloat16)
        A_log = torch.randn((32,), dtype=torch.float32, device=dev) * 0.2
        dt_bias = torch.randn((32,), dtype=torch.float32, device=dev) * 0.2
        norm_w = torch.ones((128,), dtype=torch.bfloat16, device=dev)

        for commit_len in range(0, 9):
            seqlen = max(1, commit_len) if commit_len > 0 else 4
            num_acc_val = max(1, commit_len)
            conv_state = (torch.randn((num_blocks, 8192, conv_state_len), dtype=torch.float32, device=dev) * 0.1).to(
                torch.bfloat16
            )
            # Packed ssm_state stride simulation (extra padding along slot dimension)
            ssm_backing = torch.randn((num_blocks, 32 * 128 * 128 + 4096), dtype=torch.float16, device=dev) * 0.05
            ssm_state = ssm_backing[:, : 32 * 128 * 128].view(num_blocks, 32, 128, 128)
            conv_state_ref = conv_state.clone()
            ssm_state_ref = ssm_state.clone()
            ssm_backing_tri = ssm_backing.clone()
            ssm_state_tri = ssm_backing_tri[:, : 32 * 128 * 128].view(num_blocks, 32, 128, 128)

            # 3 requests: slots 2..9, slots 12..19, and slot 0 null block (must not crash or corrupt slot 0)
            B = 3
            cu_seqlens = torch.tensor([0, seqlen, 2 * seqlen, 3 * seqlen], dtype=torch.int32, device=dev)
            tot = B * seqlen
            mqkv = (torch.randn((tot, 8192), dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)
            a_in = (torch.randn((tot, 32), dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)
            b_in = (torch.randn((tot, 32), dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)
            z_in = (torch.randn((tot, 32, 128), dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)
            state_indices = torch.zeros((B, max_qlen), dtype=torch.int32, device=dev)
            state_indices[0, :max_qlen] = torch.arange(2, 2 + max_qlen, dtype=torch.int32, device=dev)
            state_indices[1, :max_qlen] = torch.arange(12, 12 + max_qlen, dtype=torch.int32, device=dev)
            # state_indices[2] stays all 0 (NULL_BLOCK_ID)
            num_acc = torch.tensor([num_acc_val, num_acc_val, num_acc_val], dtype=torch.int32, device=dev)

            # 1. Active vLLM causal_conv1d_update with speculative rollback
            conv_y = causal_conv1d_update(
                mqkv.clone(),
                conv_state,
                conv_w,
                None,
                "silu",
                conv_state_indices=state_indices[:, 0],
                num_accepted_tokens=num_acc,
                query_start_loc=cu_seqlens,
                max_query_len=max_qlen,
                validate_data=False,
                enable_pdl=pdl_conv,
            )
            self.assertTrue(torch.isfinite(conv_y).all())
            # Null block 0 conv_state must remain untouched
            self.assertEqual(float((conv_state[0] - conv_state_ref[0]).abs().max().item()), 0.0)

            # 2. Active vLLM CUDA + Triton fused_gdn_decode_post_conv_mtp on packed float16 state
            out_cuda = torch.empty((tot, 32, 128), dtype=torch.bfloat16, device=dev)
            out_tri = torch.empty((tot, 32, 128), dtype=torch.bfloat16, device=dev)
            torch.ops._C.fused_gdn_decode_post_conv_mtp(
                conv_y,
                a_in,
                b_in,
                A_log,
                dt_bias,
                state_indices,
                cu_seqlens,
                num_acc,
                ssm_state,
                z_in,
                norm_w,
                out_cuda,
                128.0 ** -0.5,
                1e-6,
                "sigmoid",
            )
            fused_gdn_decode_post_conv_mtp_triton(
                conv_y,
                a_in,
                b_in,
                A_log,
                dt_bias,
                state_indices,
                cu_seqlens,
                num_acc,
                ssm_state_tri,
                z_in,
                norm_w,
                out_tri,
                128.0 ** -0.5,
                1e-6,
                "sigmoid",
            )
            self.assertTrue(torch.isfinite(out_cuda).all())
            # Null block 0 ssm_state must remain untouched, and null-block outputs must be zero
            self.assertEqual(float((ssm_state[0] - ssm_state_ref[0]).abs().max().item()), 0.0)
            self.assertEqual(float(out_cuda[2 * seqlen :].abs().max().item()), 0.0)
            _, cos_tri, _ = _metrics(out_cuda, out_tri)
            self.assertGreaterEqual(cos_tri, 0.9999, f"I13 CUDA vs Triton cos={cos_tri} at commit_len={commit_len}")

            # 3. Independent pure-PyTorch conv1d rollback + FP32/FP16 delta-rule reference
            for r in range(2):
                conv_sl = int(state_indices[r, 0].item())
                offset = num_acc_val - 1
                cs_orig = conv_state_ref[conv_sl].float()  # [8192, 10]
                x_req = mqkv[r * seqlen : (r + 1) * seqlen].float()  # [seqlen, 8192]
                # Check rolled conv_state over effective_state_len = 3 + (seqlen - 1):
                # prefix keep = effective_state_len - seqlen (= 2) from cs_orig[offset+1 : offset+1+keep], tail = x_req.T
                eff_state_len = 3 + seqlen - 1
                keep = eff_state_len - seqlen
                expected_cs = torch.cat([cs_orig[:, offset + 1 : offset + 1 + keep], x_req.T], dim=-1)
                cs_diff = float((conv_state[conv_sl, :, :eff_state_len].float() - expected_cs).abs().max().item())
                self.assertLessEqual(cs_diff, 1e-3, f"I13 conv_state rollback diff={cs_diff} at commit_len={commit_len}")

                col0, col1, col2 = cs_orig[:, offset], cs_orig[:, offset + 1], cs_orig[:, offset + 2]
                src_sl = int(state_indices[r, num_acc_val - 1].item())
                st_r = ssm_state_ref[src_sl].float()
                for t in range(seqlen):
                    tok = r * seqlen + t
                    win = torch.stack([col0, col1, col2, x_req[t]], dim=-1)  # [8192, 4]
                    row_c = torch.nn.functional.silu((win * conv_w.float()).sum(dim=-1))
                    col0, col1, col2 = col1, col2, x_req[t]
                    _, cos_c, _ = _metrics(conv_y[tok], row_c)
                    self.assertGreaterEqual(cos_c, 0.999, f"I13 conv_y cos={cos_c} at commit_len={commit_len} t={t}")

                    row_c = row_c.to(torch.bfloat16).float()
                    q_r = row_c[:2048].view(16, 128)
                    k_r = row_c[2048:4096].view(16, 128)
                    v_r = row_c[4096:].view(32, 128)
                    q_r = q_r * torch.rsqrt(q_r.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (128.0 ** -0.5)
                    k_r = k_r * torch.rsqrt(k_r.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
                    decay = torch.exp(-torch.exp(A_log) * torch.nn.functional.softplus(a_in[tok].float() + dt_bias))
                    beta = torch.sigmoid(b_in[tok].float())
                    for hv in range(32):
                        hk = hv // 2
                        st_r[hv] = st_r[hv] * decay[hv]
                        pred = st_r[hv] @ k_r[hk]
                        delta = (v_r[hv] - pred) * beta[hv]
                        st_r[hv] = st_r[hv] + torch.outer(delta, k_r[hk])
                        y_hv = st_r[hv] @ q_r[hk]
                        rms = torch.rsqrt(y_hv.pow(2).mean() + 1e-6)
                        o_hv = (y_hv * rms * norm_w.float()) * torch.sigmoid(z_in[tok, hv].float())
                        _, cos, _ = _metrics(out_cuda[tok, hv], o_hv)
                        self.assertGreaterEqual(cos, 0.999, f"I13 GDN spec cos={cos} at commit_len={commit_len} t={t}")
                    dst_sl = int(state_indices[r, t].item())
                    ssm_state_ref[dst_sl] = st_r.to(torch.float16)
                    ssm_diff = float((ssm_state[dst_sl].float() - ssm_state_ref[dst_sl].float()).abs().max().item())
                    self.assertLessEqual(ssm_diff, 5e-3, f"I13 FP16 ssm_state diff={ssm_diff} at commit_len={commit_len}")

        # CUDA Graph capture/replay on active GDN spec path (commit_len=4)
        seqlen_g = 4
        tot_g = 2 * seqlen_g
        cu_g = torch.tensor([0, seqlen_g, tot_g], dtype=torch.int32, device=dev)
        si_g = torch.zeros((2, max_qlen), dtype=torch.int32, device=dev)
        si_g[0] = torch.arange(2, 2 + max_qlen, dtype=torch.int32, device=dev)
        si_g[1] = torch.arange(12, 12 + max_qlen, dtype=torch.int32, device=dev)
        nacc_g = torch.tensor([4, 4], dtype=torch.int32, device=dev)
        mqkv_g = (torch.randn((tot_g, 8192), dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)
        a_g = (torch.randn((tot_g, 32), dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)
        b_g = (torch.randn((tot_g, 32), dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)
        z_g = (torch.randn((tot_g, 32, 128), dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)
        cs_base = (torch.randn((num_blocks, 8192, conv_state_len), dtype=torch.float32, device=dev) * 0.1).to(
            torch.bfloat16
        )
        ss_base = torch.randn((num_blocks, 32, 128, 128), dtype=torch.float16, device=dev) * 0.05

        cs_e, ss_e = cs_base.clone(), ss_base.clone()
        out_e_g = torch.empty((tot_g, 32, 128), dtype=torch.bfloat16, device=dev)
        cy_e = causal_conv1d_update(
            mqkv_g.clone(),
            cs_e,
            conv_w,
            None,
            "silu",
            conv_state_indices=si_g[:, 0],
            num_accepted_tokens=nacc_g,
            query_start_loc=cu_g,
            max_query_len=max_qlen,
            validate_data=False,
            enable_pdl=pdl_conv,
        )
        torch.ops._C.fused_gdn_decode_post_conv_mtp(
            cy_e, a_g, b_g, A_log, dt_bias, si_g, cu_g, nacc_g, ss_e, z_g, norm_w, out_e_g, 128.0 ** -0.5, 1e-6, "sigmoid"
        )

        cs_c, ss_c = cs_base.clone(), ss_base.clone()
        mqkv_buf = mqkv_g.clone()
        out_c_g = torch.empty((tot_g, 32, 128), dtype=torch.bfloat16, device=dev)
        cg_gdn = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_gdn):
            cy_c = causal_conv1d_update(
                mqkv_buf,
                cs_c,
                conv_w,
                None,
                "silu",
                conv_state_indices=si_g[:, 0],
                num_accepted_tokens=nacc_g,
                query_start_loc=cu_g,
                max_query_len=max_qlen,
                validate_data=False,
                enable_pdl=pdl_conv,
            )
            torch.ops._C.fused_gdn_decode_post_conv_mtp(
                cy_c, a_g, b_g, A_log, dt_bias, si_g, cu_g, nacc_g, ss_c, z_g, norm_w, out_c_g, 128.0 ** -0.5, 1e-6, "sigmoid"
            )
        # Reset state before replay so replay starts from exact same initial state as eager
        cs_c.copy_(cs_base)
        ss_c.copy_(ss_base)
        mqkv_buf.copy_(mqkv_g)
        cg_gdn.replay()
        torch.cuda.synchronize()
        self.assertEqual(float((out_e_g - out_c_g).abs().max().item()), 0.0)

    # -----------------------------------------------------------------------
    # I14: Active QSA Head-Interleaved [Q_h(256), G_h(256)] & Partial 3D MRoPE
    # -----------------------------------------------------------------------
    def test_i14_qsa_head_interleaved_and_partial_3d_mrope(self) -> None:
        _require_cuda()
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers.layernorm import GemmaRMSNorm
        from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding
        from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

        dev = "cuda"

        # Verify head-interleaved [Q_h(256), G_h(256)] indexing (8192 = 16 * 512)
        # and rotary_dim=64 (0.25 * 256) partial 3D interleaved MRoPE (mrope_section=[11, 11, 10])
        N = 6
        nqh, nkvh, hd = 16, 2, 256
        rotary_dim = 64
        mrope_section = [11, 11, 10]
        self.assertEqual(sum(mrope_section) * 2, rotary_dim)

        with set_current_vllm_config(VllmConfig()):
            rope = MRotaryEmbedding(
                head_size=hd,
                rotary_dim=rotary_dim,
                max_position_embeddings=4096,
                base=1000000.0,
                is_neox_style=True,
                dtype=torch.bfloat16,
                mrope_section=mrope_section,
                mrope_interleaved=True,
            ).to(dev)
            q_norm = GemmaRMSNorm(hd, eps=1e-6).to(dev).to(torch.bfloat16)
            k_norm = GemmaRMSNorm(hd, eps=1e-6).to(dev).to(torch.bfloat16)

        q_and_gate = (torch.randn((N, nqh * 2 * hd), dtype=torch.float32, device=dev) * 0.4).to(torch.bfloat16)
        self.assertEqual(q_and_gate.shape[-1], 8192)
        # Head-interleaved unpack: [N, 16, 2, 256] -> Q=[N, 16, 256], G=[N, 16, 256]
        qg_heads = q_and_gate.view(N, nqh, 2, hd)
        q_raw = qg_heads[:, :, 0, :].contiguous()
        g_raw = qg_heads[:, :, 1, :].contiguous()

        k_raw = (torch.randn((N, nkvh, hd), dtype=torch.float32, device=dev) * 0.4).to(torch.bfloat16)
        v_raw = (torch.randn((N, nkvh, hd), dtype=torch.float32, device=dev) * 0.4).to(torch.bfloat16)

        # 3D multimodal positions [3, N] with distinct T, H, W coordinates
        positions_3d = torch.tensor(
            [
                [0, 1, 2, 3, 4, 5],
                [0, 10, 11, 20, 21, 30],
                [0, 5, 6, 7, 8, 9],
            ],
            dtype=torch.int64,
            device=dev,
        )

        # Apply Q/K GemmaRMSNorm then partial 3D interleaved MRoPE (64 of 256 dims rotated, 192 pass-through!)
        q_normed = q_norm(q_raw)
        k_normed = k_norm(k_raw)
        q_rot, k_rot = rope(positions_3d, q_normed.view(N, -1), k_normed.view(N, -1))
        q_rot = q_rot.view(N, nqh, hd)
        k_rot = k_rot.view(N, nkvh, hd)

        # Verify pass-through tail [64:] is unchanged by MRoPE while [:64] is rotated
        self.assertTrue(torch.equal(q_rot[:, :, rotary_dim:], q_normed[:, :, rotary_dim:]))
        self.assertFalse(torch.equal(q_rot[1:, :, :rotary_dim], q_normed[1:, :, :rotary_dim]))

        # Store into paged KV cache and compare vLLM active QSA kernel vs PyTorch oracle on post-MRoPE Q/K
        for dtype in (torch.float8_e4m3fn, torch.bfloat16):
            page_size, num_blocks, compress_ratio = 16, 4, 4
            k_cache = torch.zeros((num_blocks, page_size, nkvh, hd), dtype=dtype, device=dev)
            v_cache = torch.zeros((num_blocks, page_size, nkvh, hd), dtype=dtype, device=dev)
            k_cache[1, :N] = k_rot.to(dtype)
            v_cache[1, :N] = v_raw.to(dtype)
            q_in = q_rot.to(dtype)

            indices = torch.tensor([[0, 1]] * N, dtype=torch.int32, device=dev)
            pos_1d = torch.arange(N, dtype=torch.int64, device=dev)
            block_table = torch.tensor([[1, 2]], dtype=torch.int32, device=dev)
            token_to_req = torch.zeros((N,), dtype=torch.int32, device=dev)
            sm_scale = hd ** -0.5
            k_scale = 1.0 if dtype == torch.float8_e4m3fn else None
            v_scale = 1.0 if dtype == torch.float8_e4m3fn else None

            for use_prefill_config in (False, True):
                out_qsa = torch.empty((N, nqh, hd), dtype=torch.bfloat16, device=dev)
                qsa_sparse_paged_attention(
                    q_in,
                    k_cache,
                    v_cache,
                    indices,
                    block_table,
                    token_to_req,
                    use_prefill_config,
                    out_qsa,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    output_gate=g_raw,
                    positions=pos_1d,
                    compress_ratio=compress_ratio,
                )

                # Reference using exact post-MRoPE Q/K and head-interleaved gate G_h
                ref = torch.zeros((N, nqh, hd), dtype=torch.float32, device=dev)
                for r in range(N):
                    K_t = k_cache[1, : r + 1].float()
                    V_t = v_cache[1, : r + 1].float()
                    for h in range(nqh):
                        kvh = h // (nqh // nkvh)
                        logits = (q_in[r, h].float() @ K_t[:, kvh].T) * sm_scale
                        probs = torch.softmax(logits, dim=-1)
                        ref[r, h] = (probs @ V_t[:, kvh]) * torch.sigmoid(g_raw[r, h].float())
                _, cos, _ = _metrics(out_qsa, ref)
                self.assertGreaterEqual(
                    cos,
                    0.999,
                    f"I14 QSA MRoPE + interleaved gate cos={cos} dtype={dtype} prefill={use_prefill_config}",
                )

        # CUDA Graph capture/replay on active QSA decode path (BF16)
        out_qsa_cg = torch.empty((N, nqh, hd), dtype=torch.bfloat16, device=dev)
        cg_qsa = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg_qsa):
            qsa_sparse_paged_attention(
                q_in,
                k_cache,
                v_cache,
                indices,
                block_table,
                token_to_req,
                False,
                out_qsa_cg,
                output_gate=g_raw,
                positions=pos_1d,
                compress_ratio=compress_ratio,
            )
        cg_qsa.replay()
        torch.cuda.synchronize()
        out_qsa_eager = torch.empty((N, nqh, hd), dtype=torch.bfloat16, device=dev)
        qsa_sparse_paged_attention(
            q_in,
            k_cache,
            v_cache,
            indices,
            block_table,
            token_to_req,
            False,
            out_qsa_eager,
            output_gate=g_raw,
            positions=pos_1d,
            compress_ratio=compress_ratio,
        )
        torch.cuda.synchronize()
        self.assertEqual(float((out_qsa_eager - out_qsa_cg).abs().max().item()), 0.0)


def _run_i12_bounds_fuzz(testcase: unittest.TestCase | None = None) -> None:
    import moe_fp8_prefill_sm121 as t22
    import moe_w8a16_sm121 as o1

    dev = "cuda"
    E = 256
    w13_fp8, w13_scale, w2_fp8, w2_scale = _make_moe_weights(E=E, device=dev, seed=1212)
    t22_scratch: dict[str, torch.Tensor] = {}

    for top_k in (8, 12, 16):
        for m in (1, 2, 4, 8, 64, 255, 256, 300):
            x = (torch.randn((m, 2048), dtype=torch.float32, device=dev) * 0.25).to(torch.bfloat16)
            topk_ids = torch.randint(0, E, (m, top_k), dtype=torch.int64, device=dev)
            # Mix negative & OOB sentinels across rows and slots
            bad_vals = [-1, -100, E, E + 7]
            for idx, bv in enumerate(bad_vals):
                topk_ids[idx % m, idx % top_k] = bv
            if m >= 2:
                topk_ids[-1, :] = -1
            topk_weights = torch.full((m, top_k), 1.0 / top_k, dtype=torch.float32, device=dev)

            if m <= 255:
                got = o1.run_moe_w8a16_sm121(x, w13_fp8, w13_scale, w2_fp8, w2_scale, topk_ids, topk_weights)
            else:
                got = t22.run_moe_fp8_prefill_sm121(
                    x, w13_fp8, w13_scale, w2_fp8, w2_scale, topk_ids, topk_weights, scratch=t22_scratch
                )
            torch.cuda.synchronize()
            assert torch.isfinite(got).all(), f"I12 NaN/Inf at M={m}, top_k={top_k}"

            # Valid rows / clean version comparison
            clean_weights = torch.where((topk_ids >= 0) & (topk_ids < E), topk_weights, torch.zeros_like(topk_weights))
            clean_ids = torch.where((topk_ids >= 0) & (topk_ids < E), topk_ids, torch.zeros_like(topk_ids))
            if m <= 255:
                got_clean = o1.run_moe_w8a16_sm121(x, w13_fp8, w13_scale, w2_fp8, w2_scale, clean_ids, clean_weights)
            else:
                got_clean = t22.run_moe_fp8_prefill_sm121(
                    x, w13_fp8, w13_scale, w2_fp8, w2_scale, clean_ids, clean_weights, scratch=t22_scratch
                )
            torch.cuda.synchronize()
            if m >= 2:
                assert float(got[-1].abs().max().item()) == 0.0, f"I12 all-invalid row non-zero at M={m}, top_k={top_k}"
            _, cos, _ = _metrics(got, got_clean)
            if testcase is not None:
                testcase.assertGreaterEqual(cos, 0.999, f"I12 valid-vs-sentinel cos={cos} at M={m}, top_k={top_k}")
            else:
                assert cos >= 0.999, f"I12 valid-vs-sentinel cos={cos} at M={m}, top_k={top_k}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--i12-memcheck", action="store_true")
    args, remaining = parser.parse_known_args()
    if args.i12_memcheck:
        _run_i12_bounds_fuzz(None)
        print("I12_MEMCHECK_PASS")
    else:
        unittest.main(argv=[sys.argv[0], *remaining])
