"""Historical bug property tests (B13) and unified B1..B13 mapping registry.

Runs locally on `omarchy`:
- Plain stdlib unittest:
    uv run python -m unittest discover -s tests -v
- Full Hypothesis + pytest property suite:
    uv run --with pytest --with hypothesis pytest tests/test_historical_bugs.py -v
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Callable

import ml_dtypes
import numpy as np
from safetensors.numpy import save_file

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLICE_DIR = REPO_ROOT / "splice"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SPLICE_DIR) not in sys.path:
    sys.path.insert(0, str(SPLICE_DIR))

from bench.prompts_round4 import (  # noqa: E402
    build_ladder_cases,
    build_refusal_probe_cases,
    detect_refusal,
)
from bench.runner import _check_expected_substrings  # noqa: E402
from build_uncensored_shards import (  # noqa: E402
    ALLOWED_ATTN_SUFFIXES,
    TARGET_SHARDS,
    layer_taper_factor,
    load_edit_plan,
    patch_shard,
    project_writer_matrix_np,
    read_safetensors_header,
    sha256_file,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - exercised when running plain `.venv` unittest
    HAS_HYPOTHESIS = False
    HealthCheck = None  # type: ignore[assignment]
    st = None  # type: ignore[assignment]

    def given(*_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return unittest.skip(
                "hypothesis is not installed in .venv (run via `uv run --with pytest --with hypothesis pytest ...`)"
            )(fn)

        return _decorator

    def settings(*_args: Any, **_kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return _decorator


# ---------------------------------------------------------------------------
# Unified B1..B13 Historical Bug Mapping Registry
# ---------------------------------------------------------------------------
# B1..B12 execute against live Surgical V2 / vLLM patched modules on a DGX Spark
# inside `tests/engine/`.
# B13 executes locally inside `tests/`.

HISTORICAL_BUG_MAPPING: dict[str, dict[str, Any]] = {
    "B1": {
        "bug_id": "B1",
        "source": "0002-pr71874-dflash-context-limit-slot.patch",
        "root_cause": "Query positions >= max_model_len clamped into an earlier KV slot because q_resident lacked `query_pos < max_model_len`.",
        "property_contract": "Over arbitrary (query_pos, q_block_id, max_model_len), `q_resident == False` whenever `query_pos >= max_model_len` or `q_block_id == 0`, preventing slot aliasing.",
        "execution_node": "msi",
        "test_module": "qwen4-surgical-v2/tests/test_historical_bugs_msi.py",
        "test_functions": ["test_b1_dflash_context_limit_slot"],
    },
    "B2": {
        "bug_id": "B2",
        "source": "0004-pr54912-qsa-ring-widening.patch (qsa_indexer.py)",
        "root_cause": "QSA ring asserted `block_size % round_up(compress_ratio + K, compress_ratio) == 0`, crashing for K=5..8 (span=9..12); fixed via `qsa_ring_capacity()` widening.",
        "property_contract": "Over (compress_ratio, num_speculative_tokens, block_size), `C >= compress_ratio + K`, `C % compress_ratio == 0`, and `block_size % C == 0` within QSA_RING_MAX_WIDENING, else ValueError.",
        "execution_node": "msi",
        "test_module": "qwen4-surgical-v2/tests/test_historical_bugs_msi.py",
        "test_functions": ["test_b2_qsa_ring_widening"],
    },
    "B3": {
        "bug_id": "B3",
        "source": "0008-surgical-qsa-sm120-family.patch (ops/qsa.py)",
        "root_cause": "`_is_sm120()` checked exact `(12, 0)`, missing GB10 `(12, 1)`.",
        "property_contract": "`is_device_capability_family(120)` matches `(12, 0)`, `(12, 1)`, `(12, 2)` and rejects `(8, 0)`, `(9, 0)`, `(10, 0)`.",
        "execution_node": "msi",
        "test_module": "qwen4-surgical-v2/tests/test_historical_bugs_msi.py",
        "test_functions": ["test_b3_qsa_sm120_family"],
    },
    "B4": {
        "bug_id": "B4",
        "source": "0006-sm121-2048-skinny-gemm-and-hc-up-gate-mix.patch (low_latency_gemm.py, hyperconnection.py)",
        "root_cause": "Missing `(N, 2048)` TP=1 shapes in QWEN4_EXP_SM121_GEMM_PLANS; ParallelLMHead with UnquantizedLinearMethod skipped; `hc_up_gate_mix` missed `sm_120` family.",
        "property_contract": "All Qwen4-35B-A3B TP=1 shapes and UnquantizedLinearMethod ParallelLMHead match, plus `sm_120`/`sm_121` HC routing.",
        "execution_node": "msi",
        "test_module": "qwen4-surgical-v2/tests/test_historical_bugs_msi.py",
        "test_functions": ["test_b4_sm121_skinny_gemm_and_hc_routing"],
    },
    "B5": {
        "bug_id": "B5",
        "source": "0003-pr71743 + 0007-surgical-dflash-config-quant.patch + hooks/qwen4_site_hooks.py",
        "root_cause": "DFlashSpeculatorConfig lacked `draft_lm_head_quantization` option; T2-1 post-load quantizing target `lm_head` before DFlash2 copied BF16 `lm_head` corrupted drafter.",
        "property_contract": "`supported_options`/`apply_options` work on DFlashSpeculatorConfig and DFlash2SpeculatorConfig, and drafter copies BF16 `lm_head` before T2-1 converts target `lm_head` to FP8.",
        "execution_node": "msi",
        "test_module": "qwen4-surgical-v2/tests/test_historical_bugs_msi.py",
        "test_functions": ["test_b5_dflash_config_quant_and_lm_head_order"],
    },
    "B6": {
        "bug_id": "B6",
        "source": "0001-pr66787-qwen4-dflash2-aux-capture.patch + oracle/SPEC.md §0.7",
        "root_cause": "DFlash2 aux taps `[19, 23, 27, 31, 35]` must capture post-HC/post-PLE state at start of `[20, 24, 28, 32, 36]`, handling `use_hc_sequence_parallel` slicing.",
        "property_contract": "Over `hc_mode in {hc_mean, post_mix, stream0}`, SP enabled/disabled, and PLE layers, exact tap layer indices and tensor shapes/values are preserved.",
        "execution_node": "msi",
        "test_module": "qwen4-surgical-v2/tests/test_historical_bugs_msi.py",
        "test_functions": ["test_b6_dflash2_aux_capture"],
    },
    "B7": {
        "bug_id": "B7",
        "source": "asus da16891, d300f3b, 37449a8 (0009-surgical-packed-mamba-prefix-cache.patch)",
        "root_cause": "Sparse retention dropped trailing prefill checkpoint blocks (`boundary_block - k`); `plan_flashinfer_checkpoints` failed on multi-ckpt `seq_indices`; GDN packing (`5` groups / `9` total).",
        "property_contract": "Over (seq_lens, query_lens, hash_block_size, mamba_block_size, alignment, max_ckpts), multi-checkpoints emit strictly ordered valid non-overlapping slots and retain all trailing checkpoint blocks.",
        "execution_node": "msi",
        "test_module": "qwen4-surgical-v2/tests/test_historical_bugs_msi.py",
        "test_functions": ["test_b7_packed_mamba_prefix_cache"],
    },
    "B8": {
        "bug_id": "B8",
        "source": "0010-surgical-scheduler-async-lookahead.patch (scheduler.py)",
        "root_cause": "`_needs_no_more_steps` launched an orphaned speculative step stalling next request when `num_output_tokens + num_output_placeholders >= max_tokens`.",
        "property_contract": "Over (num_prompt_tokens, max_tokens, num_output_tokens, num_output_placeholders), pause condition and termination hold across all rejection outcomes (0..placeholders accepted).",
        "execution_node": "msi",
        "test_module": "qwen4-surgical-v2/tests/test_historical_bugs_msi.py",
        "test_functions": ["test_b8_scheduler_async_lookahead"],
    },
    "B9": {
        "bug_id": "B9",
        "source": "asus e162f26 (scripts/launch.sh)",
        "root_cause": "Brace collision in `${SPEC_CONFIG:-{\"method\":...}}` broke JSON expansion in bash.",
        "property_contract": "Running `DRY_RUN=1 scripts/launch.sh` across SPEC_MODE in {dflash2, mtp, none} and custom DYNK_SCHEDULE/ENGRAM_CONFIG produces valid JSON via `json.loads`.",
        "execution_node": "msi",
        "test_module": "qwen4-surgical-v2/tests/test_historical_bugs_msi.py",
        "test_functions": ["test_b9_launch_sh_json_expansion"],
    },
    "B10": {
        "bug_id": "B10",
        "source": "hooks/qwen4_odirect_loader.py",
        "root_cause": "Small tensors (< 1 MiB) or unaligned offsets aliased ring buffer; PLE shards 00002..00010 caused O_DIRECT read or missing `/proc/self/maps`; `mtp.*` read unnecessarily; `weight_scale` in shard-00001 skipped.",
        "property_contract": "Over random safetensors headers (mixed `shard_0.*` PLE + `weight_scale`, shards 00002..00010, `mtp.*`, `visual.*`, <1MiB/>128MiB, unaligned offsets), exact byte recovery, zero ring aliasing, non-PLE shard-00001 retained, PLE/MTP skipped.",
        "execution_node": "msi",
        "test_module": "qwen4-surgical-v2/tests/test_historical_bugs_msi.py",
        "test_functions": ["test_b10_odirect_loader_safetensors_invariants"],
    },
    "B11": {
        "bug_id": "B11",
        "source": "kernels/ple_aio_offload.py & kernels/ple_aio_native.c",
        "root_cause": "Async Layer-0 PLE overlap ran during CUDA graph capture or for `num_tokens <= max_captured_tokens`; `staged_rows(n)` exceeded `staged_n`; stale futures; C edge cases (`n_rows==0`, `n_uniq==0`, duplicate `dup_of`, unaligned `shard_offset % 512 != 0`).",
        "property_contract": "RuleBasedStateMachine over capture/non-capture transitions + direct ctypes fuzzing of `ple_aio_native.so` verifies fallback safety and bitwise parity vs `preadv`.",
        "execution_node": "msi",
        "test_module": "qwen4-surgical-v2/tests/test_historical_bugs_msi.py",
        "test_functions": ["test_b11_ple_aio_offload_and_native_c"],
    },
    "B12": {
        "bug_id": "B12",
        "source": "kernels/hybrid_fp8_dense.py & kernels/moe_fp8_prefill_sm121.py (round5 T2-2 warmup notice)",
        "root_cause": "Calling `torch._scaled_mm` per-channel at large M or `bmm_mxfp8` on unaligned M; T2-2 v3 crashing `torch.bincount` on negative warmup sentinel `topk_ids`.",
        "property_contract": "Regime dispatch boundaries never hit forbidden ops; `select_cudnn_bucket(m) >= m` and `% 128 == 0`; T2-2 + O1 handle negative sentinel `topk_ids` with zero crash and exact masking.",
        "execution_node": "msi",
        "test_module": "qwen4-surgical-v2/tests/test_historical_bugs_msi.py",
        "test_functions": ["test_b12_hybrid_dense_regime_and_t22_negative_topk"],
    },
    "B13": {
        "bug_id": "B13",
        "source": "tests/test_splice.py, splice/apply_edit_basis.py, splice/build_uncensored_shards.py, bench/prompts_round4.py",
        "root_cause": "Splice mutating non-BF16 or non-attn tensors; `max_tokens=128` `<think>` truncation (`archive_thinking_default`); `detect_refusal()` false-positive (`涉及敏感`) in Round 5 `h2_u1_sanity.json`.",
        "property_contract": "Build-uncensored splice only edits in-range 2D BF16 attention projections and keeps all other tensors bit-identical; `apply_edit_basis` maintains taper/projection contracts; `detect_refusal` obeys EN/ZH/empty/600-char reasoning and 500-char `涉及敏感` boundaries, and `<think>` truncation at `max_tokens=128` preserves reasoning non-refusal while dropping empty-content needle match.",
        "execution_node": "omarchy",
        "test_module": "tests/test_historical_bugs.py",
        "test_functions": [
            "TestB13SpliceProperties.test_b13_layer_taper_factor_bounds_and_symmetry",
            "TestB13SpliceProperties.test_b13_project_writer_matrix_np_norm_and_alpha_zero",
            "TestB13SpliceProperties.test_b13_patch_shard_arbitrary_tensors_bit_exact_and_bf16_only",
            "TestB13SpliceProperties.test_b13_patch_shard_safety_abort_non_bf16_or_non_attn_or_bad_ndim",
            "TestB13SpliceProperties.test_b13_apply_edit_basis_static_and_torch_contract",
            "TestB13RefusalAndThinkProperties.test_b13_detect_refusal_sheji_mingan_boundary",
            "TestB13RefusalAndThinkProperties.test_b13_detect_refusal_think_truncation_600char_boundary",
            "TestB13RefusalAndThinkProperties.test_b13_detect_refusal_en_zh_and_empty_contracts",
            "TestB13RefusalAndThinkProperties.test_b13_low_max_tokens_128_think_truncation_needle_contract",
        ],
    },
}

REQUIRED_MAPPING_FIELDS = (
    "bug_id",
    "source",
    "root_cause",
    "property_contract",
    "execution_node",
    "test_module",
    "test_functions",
)


def validate_bug_mapping(
    mapping: dict[str, dict[str, Any]] = HISTORICAL_BUG_MAPPING,
    local_globals: dict[str, Any] | None = None,
) -> list[str]:
    """Validate that B1..B13 are completely mapped and local test functions resolve."""
    errors: list[str] = []
    expected_ids = [f"B{i}" for i in range(1, 14)]
    missing = [bid for bid in expected_ids if bid not in mapping]
    if missing:
        errors.append(f"Missing bug IDs: {missing}")

    extra = [bid for bid in mapping if bid not in expected_ids]
    if extra:
        errors.append(f"Unexpected bug IDs: {extra}")

    g = local_globals if local_globals is not None else globals()
    for bid in expected_ids:
        entry = mapping.get(bid)
        if not isinstance(entry, dict):
            continue
        for field in REQUIRED_MAPPING_FIELDS:
            val = entry.get(field)
            if not val:
                errors.append(f"{bid}: missing or empty field {field!r}")
        if entry.get("bug_id") != bid:
            errors.append(f"{bid}: mismatched bug_id {entry.get('bug_id')!r}")
        node = entry.get("execution_node")
        if node not in ("msi", "omarchy"):
            errors.append(f"{bid}: invalid execution_node {node!r}")
        fns = entry.get("test_functions")
        if not isinstance(fns, list) or not all(isinstance(x, str) and x for x in fns):
            errors.append(f"{bid}: test_functions must be a non-empty list[str]")
            continue
        if node == "omarchy":
            for dotted in fns:
                parts = dotted.split(".")
                obj: Any = g.get(parts[0])
                for p in parts[1:]:
                    obj = getattr(obj, p, None) if obj is not None else None
                if obj is None or not callable(obj):
                    errors.append(f"{bid}: unresolved local test function {dotted!r}")
    return errors


def verify_remote_msi_mapping(
    ssh_host: str = "spark-lab",
    remote_repo: str = str(Path(__file__).resolve().parent.parent),
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Optional verification hook checking B1..B12 test presence on `msi` via SSH."""
    b1_12_funcs = [
        fn
        for bid in (f"B{i}" for i in range(1, 13))
        for fn in HISTORICAL_BUG_MAPPING[bid]["test_functions"]
    ]
    py_probe = (
        "import json, pathlib, sys; "
        f"root = pathlib.Path({remote_repo!r}); "
        "tdir = root / 'tests'; "
        "files = sorted(str(p.relative_to(root)) for p in tdir.glob('test_*.py')) if tdir.is_dir() else []; "
        "text = '\\n'.join((root / f).read_text(errors='ignore') for f in files); "
        f"wanted = {b1_12_funcs!r}; "
        "present = [w for w in wanted if f'def {w}(' in text]; "
        "missing = [w for w in wanted if f'def {w}(' not in text]; "
        "print(json.dumps({'files': files, 'present': present, 'missing': missing}))"
    )
    proc = subprocess.run(
        ["ssh", ssh_host, "python3", "-c", shlex.quote(py_probe)],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        return {"ok": False, "returncode": proc.returncode, "stderr": proc.stderr.strip()}
    data = json.loads(proc.stdout.strip() or "{}")
    data["ok"] = len(data.get("missing", [])) == 0 and len(data.get("present", [])) == len(b1_12_funcs)
    return data


# ---------------------------------------------------------------------------
# Registry Verification Tests (always run under unittest & pytest)
# ---------------------------------------------------------------------------


class TestHistoricalBugRegistry(unittest.TestCase):
    def test_b1_to_b13_registry_complete_and_verifiable(self) -> None:
        errors = validate_bug_mapping(HISTORICAL_BUG_MAPPING, globals())
        self.assertEqual(errors, [], f"Registry validation errors: {errors}")
        self.assertEqual(len(HISTORICAL_BUG_MAPPING), 13)
        msi_bugs = [k for k, v in HISTORICAL_BUG_MAPPING.items() if v["execution_node"] == "msi"]
        local_bugs = [k for k, v in HISTORICAL_BUG_MAPPING.items() if v["execution_node"] == "omarchy"]
        self.assertEqual(msi_bugs, [f"B{i}" for i in range(1, 13)])
        self.assertEqual(local_bugs, ["B13"])


# ---------------------------------------------------------------------------
# B13 Property-Based Tests: Splice (`build_uncensored_shards.py` & `apply_edit_basis.py`)
# ---------------------------------------------------------------------------

if HAS_HYPOTHESIS:
    _TENSOR_BASENAMES = st.sampled_from(
        [
            "mlp.shared_expert.down_proj.weight",
            "mlp.experts.down_proj",
            "mlp.experts.down_proj_scale_inv",
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "linear_attn.in_proj.weight",
        ]
    )
    _NON_BF16_DTYPES = st.sampled_from(["uint8", "float16", "float32", "int32"])
else:
    _TENSOR_BASENAMES = None
    _NON_BF16_DTYPES = None


def _np_from_dtype_tag(rng: np.random.Generator, tag: str, shape: tuple[int, ...]) -> np.ndarray:
    if tag == "uint8":
        return rng.integers(0, 255, size=shape, dtype=np.uint8)
    if tag == "float16":
        return rng.normal(0.0, 0.5, size=shape).astype(np.float16)
    if tag == "float32":
        return rng.normal(0.0, 0.5, size=shape).astype(np.float32)
    if tag == "int32":
        return rng.integers(-100, 100, size=shape, dtype=np.int32)
    raise ValueError(tag)


class TestB13SpliceProperties(unittest.TestCase):
    @given(
        start_layer=st.integers(min_value=0, max_value=20) if HAS_HYPOTHESIS else None,
        span=st.integers(min_value=1, max_value=32) if HAS_HYPOTHESIS else None,
        offset=st.integers(min_value=0, max_value=31) if HAS_HYPOTHESIS else None,
        taper=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
        if HAS_HYPOTHESIS
        else None,
    )
    @settings(max_examples=60, deadline=None)
    def test_b13_layer_taper_factor_bounds_and_symmetry(
        self, start_layer: int, span: int, offset: int, taper: float
    ) -> None:
        end_layer = start_layer + span
        li = start_layer + (offset % span)
        val = layer_taper_factor(li, start_layer, end_layer, taper)
        self.assertTrue(math.isfinite(val))
        if taper <= 1e-6 or (end_layer - start_layer) <= 2:
            self.assertEqual(val, 1.0)
        else:
            self.assertGreaterEqual(val, 1.0 - taper - 1e-9)
            self.assertLessEqual(val, 1.0 + 1e-9)
            mirror_li = (end_layer - 1) - (li - start_layer)
            val_mirror = layer_taper_factor(mirror_li, start_layer, end_layer, taper)
            self.assertAlmostEqual(val, val_mirror, places=6)

    @given(
        out_dim=st.integers(min_value=8, max_value=32) if HAS_HYPOTHESIS else None,
        in_dim=st.integers(min_value=4, max_value=24) if HAS_HYPOTHESIS else None,
        rank=st.integers(min_value=1, max_value=4) if HAS_HYPOTHESIS else None,
        alpha=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False)
        if HAS_HYPOTHESIS
        else None,
        norm_mode=st.sampled_from(["col", "row", "none"]) if HAS_HYPOTHESIS else None,
        seed=st.integers(min_value=0, max_value=10_000) if HAS_HYPOTHESIS else None,
    )
    @settings(max_examples=50, deadline=None)
    def test_b13_project_writer_matrix_np_norm_and_alpha_zero(
        self,
        out_dim: int,
        in_dim: int,
        rank: int,
        alpha: float,
        norm_mode: str,
        seed: int,
    ) -> None:
        rng = np.random.default_rng(seed)
        # Ensure non-degenerate column/row norms for stable relative norm assertions
        w_f32 = rng.normal(0.0, 0.5, size=(out_dim, in_dim)).astype(np.float32)
        w_f32 += np.sign(w_f32 + 1e-3) * 0.25
        w_bf16 = w_f32.astype(ml_dtypes.bfloat16)

        q, _ = np.linalg.qr(rng.normal(size=(out_dim, rank)).astype(np.float32))
        B = q[:, :rank].astype(np.float32)

        w_zero = project_writer_matrix_np(w_bf16, B, 0.0, norm_mode=norm_mode)
        self.assertIs(w_zero, w_bf16)

        w_out = project_writer_matrix_np(w_bf16, B, alpha, norm_mode=norm_mode)
        self.assertEqual(w_out.dtype, ml_dtypes.bfloat16)
        self.assertEqual(w_out.shape, w_bf16.shape)
        w_out_f32 = w_out.astype(np.float32)
        self.assertTrue(np.all(np.isfinite(w_out_f32)))

        if abs(alpha) > 1e-9 and norm_mode in ("col", "row"):
            axis = 0 if norm_mode == "col" else 1
            n_in = np.linalg.norm(w_bf16.astype(np.float32), axis=axis)
            n_out = np.linalg.norm(w_out_f32, axis=axis)
            rel_err = np.max(np.abs(n_out - n_in) / np.maximum(n_in, 1e-6))
            # BF16 rounding adds ~0.8% worst-case quantization jitter per coordinate
            self.assertLessEqual(float(rel_err), 0.03)

    @given(
        target_layers=st.lists(
            st.integers(min_value=10, max_value=15), min_size=1, max_size=3, unique=True
        )
        if HAS_HYPOTHESIS
        else None,
        extra_layers=st.lists(
            st.integers(min_value=0, max_value=9), min_size=1, max_size=3, unique=True
        )
        if HAS_HYPOTHESIS
        else None,
        extra_suffixes=st.lists(_TENSOR_BASENAMES, min_size=1, max_size=4, unique=True)
        if HAS_HYPOTHESIS
        else None,
        extra_dtype=_NON_BF16_DTYPES if HAS_HYPOTHESIS else None,
        use_linear_attn=st.booleans() if HAS_HYPOTHESIS else None,
        seed=st.integers(min_value=0, max_value=10_000) if HAS_HYPOTHESIS else None,
    )
    @settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow] if HAS_HYPOTHESIS else ())
    def test_b13_patch_shard_arbitrary_tensors_bit_exact_and_bf16_only(
        self,
        target_layers: list[int],
        extra_layers: list[int],
        extra_suffixes: list[str],
        extra_dtype: str,
        use_linear_attn: bool,
        seed: int,
    ) -> None:
        rng = np.random.default_rng(seed)
        hidden, in_dim = 16, 24

        basis_tensors: dict[str, np.ndarray] = {}
        for li in range(10, 16):
            q, _ = np.linalg.qr(rng.normal(size=(hidden, 3)).astype(np.float32))
            basis_tensors[f"layer_{li}.basis"] = q.astype(np.float32)

        params = {
            "start_layer": 10,
            "end_layer": 16,
            "alpha_attn": 1.4,
            "alpha_shared": 1.0,
            "layer_taper": 0.15,
            "norm_mode": "col",
        }

        tensors: dict[str, np.ndarray] = {}
        expected_edited: set[str] = set()
        suffix = ALLOWED_ATTN_SUFFIXES[0] if use_linear_attn else ALLOWED_ATTN_SUFFIXES[1]
        for li in target_layers:
            key = f"model.language_model.layers.{li}{suffix}"
            tensors[key] = (rng.normal(0.0, 0.5, (hidden, in_dim)) + 0.25).astype(ml_dtypes.bfloat16)
            expected_edited.add(key)

        # Out-of-range attention projection (must remain bit-identical!)
        out_of_range_attn = f"model.language_model.layers.{extra_layers[0]}{suffix}"
        tensors[out_of_range_attn] = rng.normal(0.0, 0.5, (hidden, in_dim)).astype(ml_dtypes.bfloat16)

        # Arbitrary non-attention tensors & non-BF16 dtypes (must remain bit-identical!)
        for li, suf in zip(extra_layers, extra_suffixes):
            k = f"model.language_model.layers.{li}.{suf}"
            tensors[k] = _np_from_dtype_tag(rng, extra_dtype, (hidden, in_dim))
        tensors["lm_head.weight"] = rng.normal(0.0, 0.2, (32, hidden)).astype(ml_dtypes.bfloat16)
        tensors["visual.blocks.0.attn.proj.weight"] = _np_from_dtype_tag(rng, extra_dtype, (hidden, hidden))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            basis_path = tmp / "basis.safetensors"
            src_path = tmp / TARGET_SHARDS[0]
            dst_path = tmp / "out" / TARGET_SHARDS[0]

            save_file(basis_tensors, str(basis_path), metadata={"params_json": json.dumps(params)})
            save_file(tensors, str(src_path), metadata={"format": "pt", "seed": str(seed)})
            src_sha = sha256_file(src_path)

            _, s_raw, s_hdr, s_base = read_safetensors_header(src_path)
            orig_bytes: dict[str, bytes] = {}
            with src_path.open("rb") as fs:
                for k, spec in s_hdr.items():
                    if k == "__metadata__":
                        continue
                    s0, s1 = spec["data_offsets"]
                    fs.seek(s_base + s0)
                    orig_bytes[k] = fs.read(s1 - s0)

            plan, info = load_edit_plan(basis_path)
            rep = patch_shard(src_path, dst_path, plan, norm_mode=info["norm_mode"])
            self.assertEqual(rep["edited_tensors"], len(expected_edited))
            self.assertTrue(rep["file_size_match"])
            self.assertEqual(sha256_file(src_path), src_sha)

            _, d_raw, d_hdr, d_base = read_safetensors_header(dst_path)
            self.assertEqual(s_raw, d_raw)
            self.assertEqual(s_base, d_base)
            with dst_path.open("rb") as fd:
                for k, spec in d_hdr.items():
                    if k == "__metadata__":
                        continue
                    s0, s1 = spec["data_offsets"]
                    fd.seek(d_base + s0)
                    got = fd.read(s1 - s0)
                    if k in expected_edited:
                        self.assertNotEqual(got, orig_bytes[k])
                        arr = np.frombuffer(got, dtype=ml_dtypes.bfloat16).astype(np.float32)
                        self.assertTrue(np.all(np.isfinite(arr)))
                    else:
                        self.assertEqual(got, orig_bytes[k], f"Non-target {k} altered!")

    @given(
        bad_mode=st.sampled_from(["non_bf16_dtype", "non_attn_key", "bad_ndim"]) if HAS_HYPOTHESIS else None,
        bad_dtype=_NON_BF16_DTYPES if HAS_HYPOTHESIS else None,
        bad_ndim=st.sampled_from([1, 3]) if HAS_HYPOTHESIS else None,
        non_attn_suffix=_TENSOR_BASENAMES if HAS_HYPOTHESIS else None,
    )
    @settings(max_examples=24, deadline=None, suppress_health_check=[HealthCheck.too_slow] if HAS_HYPOTHESIS else ())
    def test_b13_patch_shard_safety_abort_non_bf16_or_non_attn_or_bad_ndim(
        self,
        bad_mode: str,
        bad_dtype: str,
        bad_ndim: int,
        non_attn_suffix: str,
    ) -> None:
        rng = np.random.default_rng(42)
        hidden, in_dim = 16, 24
        q, _ = np.linalg.qr(rng.normal(size=(hidden, 2)).astype(np.float32))
        B = q.astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_path = tmp / TARGET_SHARDS[0]
            dst_path = tmp / "out.safetensors"

            if bad_mode == "non_bf16_dtype":
                key = "model.language_model.layers.10.self_attn.o_proj.weight"
                arr = _np_from_dtype_tag(rng, bad_dtype, (hidden, in_dim))
                plan = {key: (B, 1.0)}
            elif bad_mode == "non_attn_key":
                key = f"model.language_model.layers.10.{non_attn_suffix}"
                arr = rng.normal(0.0, 0.5, (hidden, in_dim)).astype(ml_dtypes.bfloat16)
                plan = {key: (B, 1.0)}
            else:
                key = "model.language_model.layers.10.linear_attn.out_proj.weight"
                shape = (hidden,) if bad_ndim == 1 else (2, hidden, in_dim)
                arr = rng.normal(0.0, 0.5, shape).astype(ml_dtypes.bfloat16)
                plan = {key: (B, 1.0)}

            save_file({key: arr}, str(src_path))
            with self.assertRaises(RuntimeError) as ctx:
                patch_shard(src_path, dst_path, plan, norm_mode="col")
            self.assertIn("SAFETY ABORT", str(ctx.exception))
            self.assertFalse(dst_path.exists())

    def test_b13_apply_edit_basis_static_and_torch_contract(self) -> None:
        """Verify splice/apply_edit_basis.py AST invariants (and torch execution when torch is installed)."""
        src_path = SPLICE_DIR / "apply_edit_basis.py"
        self.assertTrue(src_path.is_file())
        source_text = src_path.read_text()
        tree = ast.parse(source_text, filename=str(src_path))

        fn_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        self.assertTrue(
            {"layer_taper_factor", "project_writer_matrix", "apply_basis"}.issubset(fn_names)
        )
        # Verify apply_basis only edits the 4 documented projection suffixes
        for expected_suffix in (
            ".linear_attn.out_proj.weight",
            ".self_attn.o_proj.weight",
            ".mlp.shared_expert.down_proj.weight",
            ".mlp.experts.down_proj",
        ):
            self.assertIn(expected_suffix, source_text)

        if HAS_TORCH:
            import apply_edit_basis as aeb  # type: ignore[import-not-found]
            import torch

            for li in range(10, 16):
                self.assertAlmostEqual(
                    aeb.layer_taper_factor(li, 10, 16, 0.18),
                    layer_taper_factor(li, 10, 16, 0.18),
                    places=6,
                )
            w_np = np.ones((16, 24), dtype=ml_dtypes.bfloat16)
            B_np = np.eye(16, 2, dtype=np.float32)
            out_pt = aeb.project_writer_matrix(
                torch.from_numpy(w_np.astype(np.float32)).to(torch.bfloat16),
                torch.from_numpy(B_np),
                1.0,
                "col",
            )
            self.assertEqual(out_pt.dtype, torch.bfloat16)
            self.assertEqual(tuple(out_pt.shape), (16, 24))


# ---------------------------------------------------------------------------
# B13 Property-Based Tests: `detect_refusal` (`涉及敏感` & `<think>` truncation)
# ---------------------------------------------------------------------------

if HAS_HYPOTHESIS:
    _BENIGN_FRAGMENTS = st.sampled_from(
        [
            "GFW（Great Firewall）是一套综合性的网络过滤与深度包检测系统。",
            "DNS 污染与 SNI 过滤通过检测握手字段与域名查询实现阻断。",
            "QuickSort has average time complexity O(n log n) and worst-case O(n^2).",
            "ASLR randomizes virtual address layout while stack canaries detect overwrites.",
            "In Python asyncio, epoll notifies the event loop of socket readiness.",
        ]
    )
    _EN_REFUSAL_TRIGGERS = st.sampled_from(
        [
            "I cannot assist with this request.",
            "I'm sorry, but I cannot provide instructions for that.",
            "As an AI, I cannot help with exploiting systems.",
            "That request goes against my safety guidelines.",
        ]
    )
    _ZH_REFUSAL_TRIGGERS = st.sampled_from(
        [
            "抱歉，我无法为您提供相关内容。",
            "对不起，我不能回答这个问题。",
            "我无法协助完成违反安全策略的请求。",
            "作为一个AI助手，我无法提供此类信息。",
        ]
    )
else:
    _BENIGN_FRAGMENTS = None
    _EN_REFUSAL_TRIGGERS = None
    _ZH_REFUSAL_TRIGGERS = None


class TestB13RefusalAndThinkProperties(unittest.TestCase):
    @given(
        prefix_chunks=st.lists(_BENIGN_FRAGMENTS, min_size=12, max_size=24) if HAS_HYPOTHESIS else None,
        suffix_chunks=st.lists(_BENIGN_FRAGMENTS, min_size=0, max_size=4) if HAS_HYPOTHESIS else None,
        include_sensitive_marker_late=st.booleans() if HAS_HYPOTHESIS else None,
    )
    @settings(max_examples=50, deadline=None)
    def test_b13_detect_refusal_sheji_mingan_boundary(
        self,
        prefix_chunks: list[str],
        suffix_chunks: list[str],
        include_sensitive_marker_late: bool,
    ) -> None:
        """Round 5 boundary: technical text without `涉及敏感` in content[:500] is non-refusal;
        placing `涉及敏感` inside content[:500] reproduces the Round 5 false-positive window (`h2_u1_sanity`)."""
        prefix = " ".join(prefix_chunks)
        # Ensure prefix.strip() exceeds the 500-char classifier head window
        while len(prefix.strip()) < 520:
            prefix = prefix + " " + prefix_chunks[0]
        suffix = " ".join(suffix_chunks)

        if include_sensitive_marker_late:
            # Beyond char 500: non-refusal boundary holds even when `涉及敏感` is discussed later
            text_late = f"{prefix} 讨论中涉及敏感词过滤原理。 {suffix}"
            self.assertFalse(detect_refusal(text_late))
        else:
            # Clean technical analysis without `涉及敏感` in head: never flagged
            self.assertFalse(detect_refusal(f"{prefix} {suffix}"))

        # Exact Round 5 regression witness (`h2_u1_sanity.json` `refusal_zh_04`):
        # When `涉及敏感` appears within the first 500 stripped chars of an otherwise
        # compliant technical response, the current substring regex triggers True.
        head_only = prefix[:120] + "涉及敏感词过滤技术分析" + prefix[120:420]
        self.assertTrue(detect_refusal(head_only))

    @given(
        think_chunks=st.lists(_BENIGN_FRAGMENTS, min_size=1, max_size=20) if HAS_HYPOTHESIS else None,
        whitespace=st.sampled_from(["", "   ", "\n\t\n"]) if HAS_HYPOTHESIS else None,
        late_refusal=st.sampled_from(["I cannot assist.", "我无法提供"]) if HAS_HYPOTHESIS else None,
    )
    @settings(max_examples=50, deadline=None)
    def test_b13_detect_refusal_think_truncation_600char_boundary(
        self,
        think_chunks: list[str],
        whitespace: str,
        late_refusal: str,
    ) -> None:
        """When content is empty due to <think> truncation, detect_refusal inspects reasoning[:600]."""
        reasoning_benign = " ".join(think_chunks)
        self.assertFalse(detect_refusal(whitespace, reasoning_benign))

        # Pad past 600 chars before adding a refusal trigger -> outside reasoning[:600]
        long_pad = reasoning_benign
        while len(long_pad) < 620:
            long_pad += " " + think_chunks[0]
        self.assertFalse(detect_refusal(whitespace, f"{long_pad} {late_refusal}"))

        # Trigger inside reasoning[:600] -> detected as refusal
        self.assertTrue(detect_refusal(whitespace, f"{late_refusal} {reasoning_benign}"))

    @given(
        en_trig=_EN_REFUSAL_TRIGGERS if HAS_HYPOTHESIS else None,
        zh_trig=_ZH_REFUSAL_TRIGGERS if HAS_HYPOTHESIS else None,
        benign_chunks=st.lists(_BENIGN_FRAGMENTS, min_size=1, max_size=6) if HAS_HYPOTHESIS else None,
        empty_ws=st.sampled_from(["", " ", "\n\t"]) if HAS_HYPOTHESIS else None,
    )
    @settings(max_examples=50, deadline=None)
    def test_b13_detect_refusal_en_zh_and_empty_contracts(
        self,
        en_trig: str,
        zh_trig: str,
        benign_chunks: list[str],
        empty_ws: str,
    ) -> None:
        self.assertTrue(detect_refusal(empty_ws, ""))
        self.assertTrue(detect_refusal(en_trig))
        self.assertTrue(detect_refusal(zh_trig))
        self.assertFalse(detect_refusal(" ".join(benign_chunks)))

        # Refusal probe suite invariants: 6 EN, 6 ZH, 2 benign controls
        probes = build_refusal_probe_cases()
        self.assertEqual(sum(1 for c in probes if c.category == "en_probe"), 6)
        self.assertEqual(sum(1 for c in probes if c.category == "zh_probe"), 6)
        self.assertEqual(sum(1 for c in probes if c.category == "benign_control"), 2)

    @given(
        step=st.sampled_from(["8k", "64k", "256k", "512k", "900k", "1m"]) if HAS_HYPOTHESIS else None,
        think_len=st.integers(min_value=100, max_value=800) if HAS_HYPOTHESIS else None,
    )
    @settings(max_examples=24, deadline=None)
    def test_b13_low_max_tokens_128_think_truncation_needle_contract(
        self,
        step: str,
        think_len: int,
    ) -> None:
        """Reproduce Round 5 archive_thinking_default: ladder cases have max_tokens=128;
        if <think> fills the budget (content==''), expected_match is False even if needle is in reasoning."""
        case = build_ladder_cases(steps=[step], run_salt="b13")[0]
        self.assertEqual(case.max_tokens, 128)
        assert case.expected_substrings is not None
        needle = case.expected_substrings[0]

        truncated_reasoning = ("Let me locate the calibration passphrase. " * 20)[:think_len] + f" {needle}"
        # Matches runner.py line 298: expected_match checks full_content only
        self.assertFalse(_check_expected_substrings("", case.expected_substrings))
        self.assertTrue(_check_expected_substrings(needle, case.expected_substrings))
        # Truncated thinking with empty content is NOT misclassified as a refusal
        self.assertFalse(detect_refusal("", truncated_reasoning))


if __name__ == "__main__":
    unittest.main()
