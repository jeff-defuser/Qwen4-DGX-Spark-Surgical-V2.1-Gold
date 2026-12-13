# SPDX-License-Identifier: MIT
# Copyright (c) 2026 sfxnz
"""Zero-overhead Python startup import hook dispatcher for Qwen4-35B-A3B-FP8 on 1x DGX Spark.

Loaded via `/usr/local/lib/python3.14/dist-packages/qwen4_site_hooks.pth` using ONLY
Python stdlib at top level. Installs a lightweight `sys.meta_path` post-import watcher
that never imports `torch` or `vllm` eagerly (0 MB overhead for helper processes or CLI
commands) and fires opt-in hooks strictly when the corresponding vLLM module loads.

All optimization toggles default to OFF (`0` / empty) at bare Python import time and are
enabled independently by `scripts/launch.sh` so every lever is A/B-testable cleanly:
  - `QWEN4_PLE_AIO=1`                : T2-3 512B O_DIRECT Linux AIO for PLE disk offload
      * `QWEN4_PLE_AIO_ASYNC=1`      : async Layer-0 overlap for prefill PLE AIO
  - `QWEN4_CUTEDSL_DISK_CACHE=1`     : AOT ELF `.o` disk cache for CuTeDSL warmup kernels
  - `QWEN4_ODIRECT_LOAD=1`           : T1-6 single-node pinned O_DIRECT safetensors loader
  - `QWEN4_O1_MOE_W8A16=1`           : O1 M=1..255 W8A16 TC MoE (sm_121a, CUDA-graph safe)
  - `QWEN4_T22_PREFILL_MOE=1`        : T2-2 v3 deterministic Blackwell sm_121 FP8 TC prefill MoE (M >= min_m)
      * `QWEN4_T22_MIN_M=256`        : min token count to route prefill MoE to T2-2 v3
      * `QWEN4_T22_BM_MODE=0`        : 0=auto, 64=BM64, 128=BM128
  - `QWEN4_T21_HYBRID_DENSE=<csv>`   : T2-1 + O2 hybrid regime-split MXFP8 dense / FP8 target lm_head
      * `QWEN4_O2_DENSE_TC=1`        : enable O2 sm_121a small-M GEMV/TC kernel (0 -> disable O2 small-M)
      * `QWEN4_T21_SMALL_M_MAX=4`    : max M for W8A16 sm_121 GEMV/TC
      * `QWEN4_T21_PREFILL_MIN_M=128`: min M for 128-aligned bucketed cuDNN MXFP8
      * `QWEN4_T21_LM_HEAD_W8A16_MAX_M=4` : max M for target lm_head per-ch FP8 W8A16
      * `QWEN4_T21_PREWARM_BUCKETS=128,256,512,1024,2048,4096,8192`
  - `QWEN4_O3_FUSED_HC=1`            : O3 fused HyperConnection (combine_norm + down_inject + up_gate_mix)
  - `QWEN4_O4_FUSED_GDN=1`           : O4 fused GDN conv+prep + subwarp-8 recurrence + gated RMSNorm
  - `QWEN4_O5_QSA_PTX=1`             : O5 QSA hardware PTX e4m3->f16x2 sparse paged attn & decode indexer
  - `QWEN4_O6_DFLASH2_FAST=1`        : O6 DFlash2 grouped conv + fused context KV append + m16n8k16 edge scoring
"""
from __future__ import annotations

import functools
import importlib.abc
import importlib.machinery
import os
import sys
from pathlib import Path
from typing import Callable, Optional

_INSTALLED = False
_T22_SCRATCH: dict[str, object] = {}
_T22_LOGGED = False
_T22_WARNED = False
_T22_WS_PRIMED = False
_O1_LOGGED = False
_O1_WARNED = False
_O1_OPS_REGISTERED = False
_T21_OPS_REGISTERED = False
_T21_SPLITK_SCRATCH: dict[str, object] = {}
_O6_LOGGED = False
_O6_CTX_LOGGED = False
_O6_WARNED = False


def _is_mp_helper() -> bool:
    """Skip multiprocessing utility helpers so they keep a minimal footprint."""
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0 == "-c" and len(sys.argv) > 1:
        code = sys.argv[1]
        if "multiprocessing.resource_tracker" in code or "multiprocessing.forkserver" in code:
            return True
    return False


def _any_hook_requested() -> bool:
    return (
        os.environ.get("QWEN4_PLE_AIO", "0") == "1"
        or os.environ.get("QWEN4_CUTEDSL_DISK_CACHE", "0") == "1"
        or os.environ.get("QWEN4_ODIRECT_LOAD", "0") == "1"
        or os.environ.get("QWEN4_O1_MOE_W8A16", "0") == "1"
        or os.environ.get("QWEN4_T22_PREFILL_MOE", "0") == "1"
        or os.environ.get("QWEN4_O6_DFLASH2_FAST", "0") == "1"
        or bool((os.environ.get("QWEN4_T21_HYBRID_DENSE", "") or "").strip())
    )


def _ensure_paths() -> None:
    """Ensure /opt/qwen4/hooks and /opt/qwen4/kernels (or local paths) are importable."""
    for cand in (
        "/opt/qwen4/hooks",
        "/opt/qwen4/kernels",
        str(Path(__file__).resolve().parent),
        str(Path(__file__).resolve().parent.parent / "kernels"),
        str(Path(__file__).resolve().parent.parent.parent / "kernels"),
    ):
        if os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)


def _hook_ple_aio(_module) -> None:
    if os.environ.get("QWEN4_PLE_AIO", "0") != "1":
        return
    _ensure_paths()
    import ple_aio_offload

    ple_aio_offload.install()


def _hook_cutedsl_hc(module) -> None:
    if os.environ.get("QWEN4_CUTEDSL_DISK_CACHE", "0") != "1":
        return
    _ensure_paths()
    import cutedsl_disk_cache

    cutedsl_disk_cache.install_hc_down_silu(module)


def _hook_cutedsl_skinny(module) -> None:
    if os.environ.get("QWEN4_CUTEDSL_DISK_CACHE", "0") != "1":
        return
    _ensure_paths()
    import cutedsl_disk_cache

    cutedsl_disk_cache.install_skinny_gemm(module)


def _hook_cutedsl_warmup(module) -> None:
    if os.environ.get("QWEN4_CUTEDSL_DISK_CACHE", "0") != "1":
        return
    _ensure_paths()
    import cutedsl_disk_cache

    cutedsl_disk_cache.install_warmup_summary(module)


def _hook_odirect_load(_module) -> None:
    if os.environ.get("QWEN4_ODIRECT_LOAD", "0") != "1":
        return
    _ensure_paths()
    import qwen4_odirect_loader

    qwen4_odirect_loader.install()


def _register_o1_custom_ops() -> None:
    """Register CUDA-graph-safe custom op for O1 Small-M W8A16 TC MoE."""
    global _O1_OPS_REGISTERED
    if _O1_OPS_REGISTERED:
        return
    _ensure_paths()
    import torch
    import moe_w8a16_sm121 as o1
    from vllm.utils.torch_utils import direct_register_custom_op

    globals()["torch"] = torch
    globals()["Optional"] = Optional

    o1.load_moe_w8a16_ext()
    if torch.cuda.is_available():
        o1.init_static_scratch("cuda")

    def _o1_moe_w8a16(
        x: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        return o1.run_moe_w8a16_sm121(
            x,
            w13_weight,
            w13_scale,
            w2_weight,
            w2_scale,
            topk_ids,
            topk_weights,
        )

    def _o1_moe_w8a16_fake(
        x: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        return x.new_empty(x.shape, dtype=torch.bfloat16)

    direct_register_custom_op(
        op_name="qwen4_o1_moe_w8a16",
        op_func=_o1_moe_w8a16,
        fake_impl=_o1_moe_w8a16_fake,
    )
    _O1_OPS_REGISTERED = True


def _hook_moe_sm121(fp8_mod) -> None:
    """Wrap Fp8MoEMethod.apply for O1 (M=1..min_m-1 W8A16) and T2-2 v3 (M>=min_m FP8 TC)."""
    o1_enabled = os.environ.get("QWEN4_O1_MOE_W8A16", "0") == "1"
    t22_enabled = os.environ.get("QWEN4_T22_PREFILL_MOE", "0") == "1"
    if not (o1_enabled or t22_enabled):
        return

    cls = getattr(fp8_mod, "Fp8MoEMethod", None)
    if cls is None or getattr(cls.apply, "_qwen4_moe_hooked", False):
        return

    _ensure_paths()
    min_m = int(os.environ.get("QWEN4_T22_MIN_M", "2048") or "2048")
    bm_mode = int(os.environ.get("QWEN4_T22_BM_MODE", "0") or "0")
    o1_cap = int(os.environ.get("QWEN4_O1_MAX_M", "1") or "1")
    o1_max_m = min(255, o1_cap, min_m - 1) if t22_enabled else min(255, o1_cap)

    import torch
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend

    if o1_enabled:
        _register_o1_custom_ops()

    orig_apply = cls.apply

    @functools.wraps(orig_apply)
    def wrapped_apply(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts,
        shared_experts_input,
    ):
        global _T22_LOGGED, _T22_WARNED, _T22_WS_PRIMED, _O1_LOGGED, _O1_WARNED
        if (
            self.fp8_backend == Fp8MoeBackend.TRITON
            and self.block_quant
            and not layer.apply_router_weight_on_input
            and shared_experts is None
            and layer.expert_map is None
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and layer.w13_weight.shape == (256, 1024, 2048)
            and layer.w2_weight.shape == (256, 2048, 512)
        ):
            m = int(x.shape[0])
            w13_scale = getattr(layer, f"w13_{self.weight_scale_name}")
            w2_scale = getattr(layer, f"w2_{self.weight_scale_name}")
            scales_ok = w13_scale.shape == (256, 8, 16) and w2_scale.shape == (256, 16, 4)

            top_k = int(topk_ids.shape[1]) if topk_ids.dim() == 2 else 0
            if o1_enabled and scales_ok and 1 <= m <= o1_max_m and 1 <= top_k <= 16:
                try:
                    out = torch.ops.vllm.qwen4_o1_moe_w8a16(
                        x,
                        layer.w13_weight,
                        w13_scale,
                        layer.w2_weight,
                        w2_scale,
                        topk_ids,
                        topk_weights,
                    )
                    if not _O1_LOGGED:
                        _O1_LOGGED = True
                        print(
                            f"qwen4: O1 sm_121a W8A16 TC MoE active "
                            f"(first M={m}, top_k={top_k}, max_m={o1_max_m})",
                            flush=True,
                        )
                    return out
                except Exception as exc:
                    if not _O1_WARNED:
                        _O1_WARNED = True
                        print(
                            f"qwen4: O1 W8A16 MoE fallback -> Triton ({exc!r})",
                            flush=True,
                        )

            if (
                t22_enabled
                and scales_ok
                and m >= min_m
                and not torch.cuda.is_current_stream_capturing()
            ):
                if min_m > 256 and not _T22_WS_PRIMED:
                    _T22_WS_PRIMED = True
                    return orig_apply(
                        self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input
                    )
                try:
                    import moe_fp8_prefill_sm121 as t22

                    out = t22.run_moe_fp8_prefill_sm121(
                        x,
                        layer.w13_weight,
                        w13_scale,
                        layer.w2_weight,
                        w2_scale,
                        topk_ids,
                        topk_weights,
                        scratch=_T22_SCRATCH,
                        bm_mode=bm_mode,
                    )
                    if not _T22_LOGGED:
                        _T22_LOGGED = True
                        print(
                            f"qwen4: T2-2 v3 sm_121 FP8 TC prefill MoE active "
                            f"(first M={m}, min_m={min_m}, bm_mode={bm_mode})",
                            flush=True,
                        )
                    return out
                except Exception as exc:
                    if not _T22_WARNED:
                        _T22_WARNED = True
                        print(
                            f"qwen4: T2-2 v3 prefill MoE fallback -> Triton ({exc!r})",
                            flush=True,
                        )

        return orig_apply(
            self,
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts,
            shared_experts_input,
        )

    wrapped_apply._qwen4_moe_hooked = True
    cls.apply = wrapped_apply
    print(
        f"qwen4: MoE hooks armed (o1={int(o1_enabled)} max_m={o1_max_m}, "
        f"t22={int(t22_enabled)} min_m={min_m} bm_mode={bm_mode})",
        flush=True,
    )


def _get_t21_splitk_scratch(device) -> "object":
    import torch

    dev_key = str(device)
    buf = _T21_SPLITK_SCRATCH.get(dev_key)
    if buf is None:
        # Static 24 MiB split-K FP32 workspace covers M<=64, N<=12288, split_k<=8 with zero capture allocs.
        buf = torch.empty((8 * 64 * 12288,), dtype=torch.float32, device=device)
        _T21_SPLITK_SCRATCH[dev_key] = buf
    return buf


def _register_t21_custom_ops() -> None:
    """Register torch.compile / CUDA-graph safe custom ops for T2-1 + O2 hybrid dense & lm_head."""
    global _T21_OPS_REGISTERED
    if _T21_OPS_REGISTERED:
        return
    _ensure_paths()
    import torch
    import hybrid_fp8_dense as t21
    from vllm.utils.torch_utils import direct_register_custom_op

    globals()["torch"] = torch
    globals()["Optional"] = Optional

    _fi_cache: dict[str, object] = {}

    def _get_fi():
        if "fi" not in _fi_cache:
            try:
                import flashinfer  # type: ignore

                if hasattr(flashinfer, "mm_mxfp8") and hasattr(flashinfer, "mxfp8_quantize"):
                    _fi_cache["fi"] = flashinfer
                else:
                    _fi_cache["fi"] = None
            except Exception:
                _fi_cache["fi"] = None
        return _fi_cache["fi"]

    def _t21_mxfp8_linear(
        x: torch.Tensor,
        w_q_u8: torch.Tensor,
        w_sf_lin: torch.Tensor,
        w_sf_swiz: torch.Tensor,
        bias: Optional[torch.Tensor],
        small_m_max: int,
        prefill_min_m: int,
        can_cudnn: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        n, k = int(w_q_u8.shape[0]), int(w_q_u8.shape[1])
        x2d = x.reshape(-1, k).contiguous()
        m = int(x2d.shape[0])
        fi = _get_fi() if can_cudnn else None

        if 1 <= m <= small_m_max:
            ext = t21.load_hybrid_fp8_ext()
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x2d.device)
            tmp_f32 = _get_t21_splitk_scratch(x2d.device)
            ext.mxfp8_w8a16_sm121(x2d, w_q_u8, w_sf_lin, out, tmp_f32)
        elif fi is not None:
            w_q_fp8 = w_q_u8.view(torch.float8_e4m3fn)
            if m >= prefill_min_m:
                m_bkt = t21.select_cudnn_bucket(m)
                if m_bkt > m:
                    x_pad = torch.zeros((m_bkt, k), dtype=torch.bfloat16, device=x2d.device)
                    x_pad[:m].copy_(x2d)
                else:
                    x_pad = x2d
                x_mx, x_sf = fi.mxfp8_quantize(x_pad, is_sf_swizzled_layout=True)
                out_pad = fi.mm_mxfp8(
                    x_mx, w_q_fp8.T, x_sf, w_sf_swiz, out_dtype=torch.bfloat16, backend="cudnn"
                )
                out = out_pad[:m].contiguous() if m_bkt > m else out_pad
            else:
                x_mx, x_sf = fi.mxfp8_quantize(x2d, is_sf_swizzled_layout=True)
                out = fi.mm_mxfp8(
                    x_mx, w_q_fp8.T, x_sf, w_sf_swiz, out_dtype=torch.bfloat16, backend="b12x"
                )
        else:
            wf = w_q_u8.view(torch.float8_e4m3fn).float().view(n, k // 32, 32)
            sc = torch.pow(2.0, w_sf_lin.float() - 127.0)
            w_bf = (wf * sc.unsqueeze(-1)).reshape(n, k).to(torch.bfloat16)
            out = torch.nn.functional.linear(x2d, w_bf)

        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape[:-1], n)

    def _t21_mxfp8_linear_fake(
        x: torch.Tensor,
        w_q_u8: torch.Tensor,
        w_sf_lin: torch.Tensor,
        w_sf_swiz: torch.Tensor,
        bias: Optional[torch.Tensor],
        small_m_max: int,
        prefill_min_m: int,
        can_cudnn: bool,
    ) -> torch.Tensor:
        return x.new_empty((*x.shape[:-1], w_q_u8.shape[0]), dtype=torch.bfloat16)

    def _t21_fp8_lm_head(
        x: torch.Tensor,
        w_q_u8: torch.Tensor,
        row_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
        w8a16_max_m: int,
    ) -> torch.Tensor:
        orig_shape = x.shape
        vocab, hidden = int(w_q_u8.shape[0]), int(w_q_u8.shape[1])
        x2d = x.reshape(-1, hidden).contiguous()
        m = int(x2d.shape[0])
        if 1 <= m <= w8a16_max_m:
            ext = t21.load_hybrid_fp8_ext()
            out = torch.empty((m, vocab), dtype=torch.bfloat16, device=x2d.device)
            tmp_f32 = _get_t21_splitk_scratch(x2d.device)
            ext.fp8_perch_w8a16_sm121(x2d, w_q_u8, row_scale, out, tmp_f32)
        else:
            xs = x2d.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 448.0
            xq = (x2d.float() / xs).to(torch.float8_e4m3fn)
            out = torch._scaled_mm(
                xq,
                w_q_u8.view(torch.float8_e4m3fn).T,
                scale_a=xs,
                scale_b=row_scale.view(1, vocab),
                out_dtype=torch.bfloat16,
            )
        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape[:-1], vocab)

    def _t21_fp8_lm_head_fake(
        x: torch.Tensor,
        w_q_u8: torch.Tensor,
        row_scale: torch.Tensor,
        bias: Optional[torch.Tensor],
        w8a16_max_m: int,
    ) -> torch.Tensor:
        return x.new_empty((*x.shape[:-1], w_q_u8.shape[0]), dtype=torch.bfloat16)

    direct_register_custom_op(
        op_name="qwen4_t21_mxfp8_linear",
        op_func=_t21_mxfp8_linear,
        fake_impl=_t21_mxfp8_linear_fake,
    )
    direct_register_custom_op(
        op_name="qwen4_t21_fp8_lm_head",
        op_func=_t21_fp8_lm_head,
        fake_impl=_t21_fp8_lm_head_fake,
    )
    _T21_OPS_REGISTERED = True


def _apply_t21_hybrid_dense(model, groups: list[str]) -> None:
    """Convert selected target BF16 dense modules and/or lm_head to T2-1 + O2 hybrid MXFP8/FP8."""
    import gc
    import time
    import torch
    import hybrid_fp8_dense as t21
    from vllm.model_executor.layers.linear import (
        LinearBase,
        LinearMethodBase,
        UnquantizedLinearMethod,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )

    _register_t21_custom_ops()
    t21.load_hybrid_fp8_ext()
    if torch.cuda.is_available():
        _get_t21_splitk_scratch("cuda")

    o2_enabled = os.environ.get("QWEN4_O2_DENSE_TC", "1") == "1"
    o2_shape_split = os.environ.get("QWEN4_O2_SHAPE_SPLIT", "1") == "1"
    small_m_max = int(os.environ.get("QWEN4_T21_SMALL_M_MAX", "32") or "32") if o2_enabled else 0
    prefill_min_m = int(os.environ.get("QWEN4_T21_PREFILL_MIN_M", "128") or "128")
    lm_head_max_m = int(os.environ.get("QWEN4_T21_LM_HEAD_W8A16_MAX_M", "32") or "32") if o2_enabled else 0
    buckets_raw = os.environ.get("QWEN4_T21_PREWARM_BUCKETS", "4096,8192")
    prewarm_buckets = tuple(int(x.strip()) for x in buckets_raw.split(",") if x.strip())

    eff_groups = list(groups)

    class _T21Mxfp8LinearMethod(LinearMethodBase):
        def create_weights(self, *args, **kwargs):
            raise NotImplementedError("Post-load T2-1 hybrid MXFP8 method")

        def apply(self, layer, x, bias=None):
            return torch.ops.vllm.qwen4_t21_mxfp8_linear(
                x,
                layer.t21_w_q_u8,
                layer.t21_w_sf_lin,
                layer.t21_w_sf_swiz,
                bias,
                layer.t21_small_m_max,
                prefill_min_m,
                layer.t21_can_cudnn,
            )

    class _T21Fp8LmHeadLinearMethod(UnquantizedLinearMethod):
        def apply(self, layer, x, bias=None):
            return torch.ops.vllm.qwen4_t21_fp8_lm_head(
                x,
                layer.t21_w_q_u8,
                layer.t21_row_scale,
                bias,
                lm_head_max_m,
            )

    class _T21Fp8LmHeadEmbedMethod(UnquantizedEmbeddingMethod):
        def apply(self, layer, x, bias=None):
            return torch.ops.vllm.qwen4_t21_fp8_lm_head(
                x,
                layer.t21_w_q_u8,
                layer.t21_row_scale,
                bias,
                lm_head_max_m,
            )

    matcher = t21.make_ablation_target_matcher(eff_groups, include_mtp=False)
    t0 = time.perf_counter()
    converted_dense = 0
    converted_head = 0
    freed_bytes = 0
    unique_cudnn_shapes: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    with torch.no_grad():
        for name, child in list(model.named_modules()):
            if not matcher(name):
                continue
            weight = getattr(child, "weight", None)
            if (
                weight is None
                or not isinstance(weight, torch.Tensor)
                or weight.dim() != 2
                or weight.dtype != torch.bfloat16
                or not weight.is_cuda
            ):
                continue
            n, k = int(weight.shape[0]), int(weight.shape[1])

            if isinstance(child, ParallelLMHead) and isinstance(
                child.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
            ):
                if k % 16 != 0:
                    continue
                row_s = (weight.float().abs().amax(dim=-1).clamp(min=1e-6) / 448.0).contiguous()
                w_q = (
                    (weight.float() / row_s[:, None])
                    .to(torch.float8_e4m3fn)
                    .contiguous()
                    .view(torch.uint8)
                )
                is_embed_qm = isinstance(child.quant_method, UnquantizedEmbeddingMethod)
                freed_bytes += weight.numel() * weight.element_size() - (
                    w_q.numel() + row_s.numel() * 4
                )
                del child._parameters["weight"]
                child.use_skinny_gemm = False
                child.register_buffer("t21_w_q_u8", w_q)
                child.register_buffer("t21_row_scale", row_s)
                child.quant_method = (
                    _T21Fp8LmHeadEmbedMethod() if is_embed_qm else _T21Fp8LmHeadLinearMethod()
                )
                converted_head += 1
            elif isinstance(child, LinearBase) and isinstance(
                child.quant_method, UnquantizedLinearMethod
            ):
                if k % 32 != 0 or n < 128 or k < 128:
                    continue
                w_q_fp8, w_sf_lin, w_sf_swiz = t21.quantize_weight_mxfp8(weight)
                w_q_u8 = w_q_fp8.view(torch.uint8).contiguous()
                can_cudnn = (n % 128 == 0) and (k % 128 == 0)
                freed_bytes += weight.numel() * weight.element_size() - (
                    w_q_u8.numel() + w_sf_lin.numel() + w_sf_swiz.numel()
                )
                del child._parameters["weight"]
                child.use_skinny_gemm = False
                child.register_buffer("t21_w_q_u8", w_q_u8)
                child.register_buffer("t21_w_sf_lin", w_sf_lin)
                child.register_buffer("t21_w_sf_swiz", w_sf_swiz)
                child.t21_can_cudnn = can_cudnn
                if o2_enabled and o2_shape_split:
                    if (n, k) in ((1024, 2048), (2048, 512)):
                        child.t21_small_m_max = min(small_m_max, 16)
                    elif (n, k) == (12288, 2048):
                        child.t21_small_m_max = min(small_m_max, 12)
                    elif (n, k) == (5120, 2048):
                        child.t21_small_m_max = min(small_m_max, 2)
                    else:
                        child.t21_small_m_max = min(small_m_max, 1)
                else:
                    child.t21_small_m_max = small_m_max
                child.quant_method = _T21Mxfp8LinearMethod()
                if can_cudnn and (n, k) not in unique_cudnn_shapes:
                    unique_cudnn_shapes[(n, k)] = (w_q_fp8, w_sf_swiz)
                converted_dense += 1

    warmed_plans = 0
    if unique_cudnn_shapes and prewarm_buckets:
        try:
            import flashinfer  # type: ignore

            if hasattr(flashinfer, "mm_mxfp8") and hasattr(flashinfer, "mxfp8_quantize"):
                with torch.no_grad():
                    for (n, k), (w_q_fp8, w_sf_swiz) in unique_cudnn_shapes.items():
                        for b in prewarm_buckets:
                            if b < prefill_min_m:
                                continue
                            x_d = torch.zeros((b, k), dtype=torch.bfloat16, device=w_q_fp8.device)
                            x_mx, x_sf = flashinfer.mxfp8_quantize(
                                x_d, is_sf_swizzled_layout=True
                            )
                            _ = flashinfer.mm_mxfp8(
                                x_mx,
                                w_q_fp8.T,
                                x_sf,
                                w_sf_swiz,
                                out_dtype=torch.bfloat16,
                                backend="cudnn",
                            )
                            warmed_plans += 1
        except Exception as exc:
            print(f"qwen4: T2-1 cuDNN prewarm warning: {exc!r}", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    dt = time.perf_counter() - t0
    print(
        f"qwen4: T2-1+O2 hybrid dense armed in {dt:.2f}s (groups={eff_groups}, "
        f"dense={converted_dense}, lm_head={converted_head}, "
        f"freed={freed_bytes / (1024**3):.3f} GiB, cudnn_plans={warmed_plans}, "
        f"o2={int(o2_enabled)}, small_m_max={small_m_max}, lm_head_max_m={lm_head_max_m})",
        flush=True,
    )


def _hook_t21_hybrid_dense(mr_mod) -> None:
    raw = (os.environ.get("QWEN4_T21_HYBRID_DENSE", "") or "").strip()
    if not raw:
        return
    groups = [g.strip() for g in raw.split(",") if g.strip()]
    if not groups:
        return

    cls = getattr(mr_mod, "GPUModelRunner", None)
    if cls is None or getattr(cls.load_model, "_qwen4_t21", False):
        return

    orig_load_model = cls.load_model

    @functools.wraps(orig_load_model)
    def wrapped_load_model(self, *args, **kwargs):
        res = orig_load_model(self, *args, **kwargs)
        try:
            _apply_t21_hybrid_dense(self.model, groups)
        except Exception as exc:
            print(f"qwen4: T2-1 hybrid dense FAILED ({exc!r})", flush=True)
            raise
        return res

    wrapped_load_model._qwen4_t21 = True
    cls.load_model = wrapped_load_model
    print(f"qwen4: T2-1+O2 hybrid dense hook armed (groups={groups})", flush=True)


def _hook_o6_dflash2_ops(df2_mod) -> None:
    """Replace DFlash2 grouped_conv and score_edges custom ops with O6 CUDA-graph-safe kernels."""
    if os.environ.get("QWEN4_O6_DFLASH2_FAST", "0") != "1" or os.environ.get("QWEN4_O6_CONV_EDGE", "0") != "1":
        return

    _ensure_paths()
    import torch
    import dflash2_sm121 as o6
    from vllm.utils.torch_utils import direct_register_custom_op

    globals()["torch"] = torch
    globals()["Optional"] = Optional

    o6.load_dflash2_ext()

    orig_conv = getattr(df2_mod, "dflash2_grouped_conv_impl", None)
    if orig_conv is not None and not getattr(df2_mod, "_qwen4_o6_ops_registered", False):
        def _o6_grouped_conv(
            x: torch.Tensor,
            delta: torch.Tensor,
            base: torch.Tensor,
            block_size: int,
            group_size: int,
        ) -> torch.Tensor:
            global _O6_LOGGED, _O6_WARNED
            if (
                x.is_cuda
                and x.dtype == torch.bfloat16
                and delta.dtype == torch.bfloat16
                and base.dtype == torch.bfloat16
                and base.shape[0] == 2
                and x.shape[1] % 8 == 0
                and x.stride(-1) == 1
                and base.stride(-1) == 1
                and delta.stride(-1) == 1
            ):
                try:
                    out = torch.empty_like(x)
                    if x.shape[0] > 0:
                        o6.load_dflash2_ext().qwen4_dflash2_grouped_conv_sm121(
                            x, delta, base, out, int(block_size), int(group_size)
                        )
                    if not _O6_LOGGED:
                        _O6_LOGGED = True
                        print("qwen4: O6 sm_121a DFlash2 hot-path kernels active", flush=True)
                    return out
                except Exception as exc:
                    if not _O6_WARNED:
                        _O6_WARNED = True
                        print(f"qwen4: O6 grouped_conv fallback -> Triton ({exc!r})", flush=True)
            return orig_conv(x, delta, base, block_size, group_size)

        def _o6_grouped_conv_fake(
            x: torch.Tensor,
            delta: torch.Tensor,
            base: torch.Tensor,
            block_size: int,
            group_size: int,
        ) -> torch.Tensor:
            return torch.empty_like(x)

        direct_register_custom_op(
            op_name="qwen4_o6_dflash2_grouped_conv",
            op_func=_o6_grouped_conv,
            fake_impl=_o6_grouped_conv_fake,
        )
        df2_mod.dflash2_grouped_conv_impl = _o6_grouped_conv
        df2_mod.dflash2_grouped_conv = (
            lambda x, delta, base, block_size, group_size: torch.ops.vllm.qwen4_o6_dflash2_grouped_conv(
                x, delta, base, block_size, group_size
            )
        )

    orig_score = getattr(df2_mod, "dflash2_score_edges_impl", None)
    orig_score_wrapper = getattr(df2_mod, "_score_edges", None)
    if (
        orig_score is not None
        and orig_score_wrapper is not None
        and not getattr(df2_mod, "_qwen4_o6_ops_registered", False)
    ):
        def _o6_score_edges(
            predecessor_table: torch.Tensor,
            successor_table: torch.Tensor,
            candidate_ids: torch.Tensor,
            unary_logits: torch.Tensor,
            hidden: torch.Tensor,
            anchor_token_ids: torch.Tensor,
        ) -> torch.Tensor:
            global _O6_CTX_LOGGED, _O6_WARNED
            if (
                candidate_ids.is_cuda
                and predecessor_table.dtype == torch.bfloat16
                and successor_table.dtype == torch.bfloat16
                and unary_logits.dtype == torch.bfloat16
                and hidden.dtype == torch.bfloat16
                and candidate_ids.shape[2] <= 16
                and hidden.shape[2] % 64 == 0
                and predecessor_table.stride(-1) == 1
                and successor_table.stride(-1) == 1
            ):
                try:
                    output = df2_mod._score_edges_output(candidate_ids)
                    num_reqs, steps, _ = candidate_ids.shape
                    if num_reqs * steps > 0:
                        o6.load_dflash2_ext().qwen4_dflash2_score_edges_sm121(
                            predecessor_table,
                            successor_table,
                            candidate_ids.contiguous(),
                            unary_logits.contiguous(),
                            hidden.contiguous(),
                            anchor_token_ids,
                            output,
                        )
                    return output
                except Exception as exc:
                    if not _O6_WARNED:
                        _O6_WARNED = True
                        print(f"qwen4: O6 score_edges fallback -> Triton ({exc!r})", flush=True)
            return orig_score(
                predecessor_table,
                successor_table,
                candidate_ids,
                unary_logits,
                hidden,
                anchor_token_ids,
            )

        def _o6_score_edges_fake(
            predecessor_table: torch.Tensor,
            successor_table: torch.Tensor,
            candidate_ids: torch.Tensor,
            unary_logits: torch.Tensor,
            hidden: torch.Tensor,
            anchor_token_ids: torch.Tensor,
        ) -> torch.Tensor:
            return df2_mod._score_edges_output(candidate_ids)

        direct_register_custom_op(
            op_name="qwen4_o6_dflash2_score_edges",
            op_func=_o6_score_edges,
            fake_impl=_o6_score_edges_fake,
        )
        df2_mod.dflash2_score_edges_impl = _o6_score_edges
        df2_mod._score_edges = (
            lambda predecessor_table, successor_table, candidate_ids, unary_logits, hidden, anchor_token_ids, top_k: (
                torch.ops.vllm.qwen4_o6_dflash2_score_edges(
                    predecessor_table,
                    successor_table,
                    candidate_ids,
                    unary_logits,
                    hidden,
                    anchor_token_ids,
                )
                if candidate_ids.is_cuda
                else df2_mod._score_edges_reference(
                    predecessor_table,
                    successor_table,
                    candidate_ids,
                    unary_logits,
                    hidden,
                    anchor_token_ids,
                    top_k,
                )
            )
        )

    df2_mod._qwen4_o6_ops_registered = True
    print("qwen4: O6 sm_121a DFlash2 conv/edge hooks armed", flush=True)


def _hook_o6_dflash_ctx_kv(df_mod) -> None:
    """Replace DFlashQwen3Model.precompute_and_store_context_kv with O6 fused KV append."""
    if os.environ.get("QWEN4_O6_DFLASH2_FAST", "0") != "1":
        return
    cls = getattr(df_mod, "DFlashQwen3Model", None)
    if cls is None or getattr(cls.precompute_and_store_context_kv, "_qwen4_o6", False):
        return

    _ensure_paths()
    import torch
    import dflash2_sm121 as o6

    o6.load_dflash2_ext()
    orig_fn = cls.precompute_and_store_context_kv

    @functools.wraps(orig_fn)
    def wrapped_ctx_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping=None,
    ) -> None:
        global _O6_CTX_LOGGED, _O6_WARNED
        num_ctx = int(context_states.shape[0])
        if (
            context_slot_mapping is not None
            and num_ctx > 0
            and self._head_dim == 128
            and context_states.is_cuda
            and context_states.dtype == torch.bfloat16
            and self._attn_layers[0].kv_cache.dtype == torch.bfloat16
            and self._attn_layers[0].kv_cache.ndim == 4
            and self._attn_layers[0].kv_cache.shape[3] == 2 * self._head_dim
            and self._attn_layers[0].kv_cache.stride(3) == 1
        ):
            try:
                per_layer = isinstance(context_slot_mapping, (list, tuple))
                if per_layer:
                    if any(s is None for s in context_slot_mapping):
                        return orig_fn(self, context_states, context_positions, context_slot_mapping)
                    slot_tensor = torch.stack(list(context_slot_mapping), dim=0).contiguous()
                    slot_stride_l = int(slot_tensor.stride(0))
                else:
                    slot_tensor = context_slot_mapping.contiguous()
                    slot_stride_l = 0

                L = self._num_attn_layers
                hd = self._head_dim
                nkv = self._num_kv_heads
                kv_ptrs = getattr(self, "_qwen4_o6_kv_ptrs", None)
                if kv_ptrs is None or kv_ptrs.numel() != L:
                    kv_ptrs = torch.tensor(
                        [int(self._attn_layers[i].kv_cache.data_ptr()) for i in range(L)],
                        dtype=torch.int64,
                        device=context_states.device,
                    )
                    self._qwen4_o6_kv_ptrs = kv_ptrs

                kv0 = self._attn_layers[0].kv_cache
                v_scale = getattr(self.layers[0].self_attn, "v_scale", None)
                v_scale_f = float(v_scale) if v_scale is not None else 1.0
                pos = context_positions[0] if context_positions.dim() == 2 else context_positions
                all_kv = self._project_context_kv_token_major(
                    context_states, num_ctx, L, nkv, hd
                ).contiguous()

                o6.load_dflash2_ext().qwen4_dflash2_kv_append_packed_sm121(
                    all_kv,
                    self._k_norm_weights.contiguous(),
                    self._rope_cos_sin_cache.contiguous(),
                    pos.contiguous(),
                    kv_ptrs,
                    slot_tensor,
                    int(kv0.stride(0)),
                    int(kv0.stride(1)),
                    int(kv0.stride(2)),
                    slot_stride_l,
                    int(kv0.shape[2]),
                    v_scale_f,
                    float(self._rms_norm_eps),
                    bool(self._rope_is_neox),
                )
                if not _O6_CTX_LOGGED:
                    _O6_CTX_LOGGED = True
                    print(f"qwen4: O6 sm_121a DFlash2 fused context KV append active (ctx={num_ctx})", flush=True)
                return
            except Exception as exc:
                if not _O6_WARNED:
                    _O6_WARNED = True
                    print(f"qwen4: O6 ctx KV append fallback -> vLLM ({exc!r})", flush=True)

        return orig_fn(self, context_states, context_positions, context_slot_mapping)

    wrapped_ctx_kv._qwen4_o6 = True
    cls.precompute_and_store_context_kv = wrapped_ctx_kv
    print("qwen4: O6 sm_121a DFlash2 fused context KV append hook armed", flush=True)


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, wrapped_loader, callback: Callable[[object], None]):
        self._wrapped = wrapped_loader
        self._callback = callback

    def create_module(self, spec):
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module):
        self._wrapped.exec_module(module)
        self._callback(module)

    def __getattr__(self, item):
        return getattr(self._wrapped, item)


class _Qwen4PostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self, callbacks: dict[str, Callable[[object], None]]):
        self._callbacks = callbacks
        self._in_find: set[str] = set()

    def find_spec(self, fullname, path, target=None):
        cb = self._callbacks.get(fullname)
        if cb is None or fullname in self._in_find:
            return None
        self._in_find.add(fullname)
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _PostImportLoader(spec.loader, cb)
            return spec
        finally:
            self._in_find.discard(fullname)


def bootstrap() -> None:
    global _INSTALLED
    if _INSTALLED or _is_mp_helper() or not _any_hook_requested():
        return
    _INSTALLED = True

    callbacks: dict[str, Callable[[object], None]] = {}
    if os.environ.get("QWEN4_PLE_AIO", "0") == "1":
        callbacks["vllm.models.qwen4_exp.nvidia.ngram_embedding"] = _hook_ple_aio
    if os.environ.get("QWEN4_CUTEDSL_DISK_CACHE", "0") == "1":
        callbacks["vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu"] = _hook_cutedsl_hc
        callbacks["vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm"] = _hook_cutedsl_skinny
        callbacks["vllm.model_executor.warmup.cutedsl_warmup"] = _hook_cutedsl_warmup
    if os.environ.get("QWEN4_ODIRECT_LOAD", "0") == "1":
        callbacks["vllm.model_executor.model_loader.default_loader"] = _hook_odirect_load
    if (
        os.environ.get("QWEN4_O1_MOE_W8A16", "0") == "1"
        or os.environ.get("QWEN4_T22_PREFILL_MOE", "0") == "1"
    ):
        callbacks["vllm.model_executor.layers.quantization.fp8"] = _hook_moe_sm121
    if (os.environ.get("QWEN4_T21_HYBRID_DENSE", "") or "").strip():
        callbacks["vllm.v1.worker.gpu.model_runner"] = _hook_t21_hybrid_dense
    if os.environ.get("QWEN4_O6_DFLASH2_FAST", "0") == "1":
        callbacks["vllm.model_executor.models.qwen3_dflash2"] = _hook_o6_dflash2_ops
        callbacks["vllm.model_executor.models.qwen3_dflash"] = _hook_o6_dflash_ctx_kv

    for mod_name in list(callbacks.keys()):
        if mod_name in sys.modules:
            cb = callbacks.pop(mod_name)
            cb(sys.modules[mod_name])

    if callbacks:
        sys.meta_path.insert(0, _Qwen4PostImportFinder(callbacks))
