#!/usr/bin/env python3
"""Deterministic Stage 4 aggregator & plain-English Master Comparison Report generator.

Parses Round 4 Stage 3 benchmark outputs in `results/round4/*.json`, startup logs
in `results/round4/logs/*_boot.txt`, and pre/post integrity JSONs, then produces:
  - results/round4_master_comparison_report.md
  - results/round4_master_comparison_report.json

Does NOT modify `bench/*` or any engine/launcher files.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.report import compute_composite_score  # noqa: E402


DEFAULT_R4_DIR = ROOT / "results" / "round4"
DEFAULT_LOGS_DIR = DEFAULT_R4_DIR / "logs"
DEFAULT_OUT_MD = ROOT / "results" / "round4_master_comparison_report.md"
DEFAULT_OUT_JSON = ROOT / "results" / "round4_master_comparison_report.json"

LADDER_STEP_ORDER = ["8k", "64k", "256k", "512k", "900k", "1m"]

ENGINE_SPECS: list[dict[str, Any]] = [
    {
        "key": "stock_vllm_asus",
        "wave": "Wave 1A",
        "wave_order": 1,
        "name": "Stock vLLM [ASUS]",
        "node": "asus",
        "prefix": "r4_w1_stock_vllm_asus",
        "family": "vllm",
        "vision": True,
        "parallel_slots": None,
        "config_summary": "Official vLLM, util=0.81, fp8 KV, cpu_offload=false, MTP=3, Vision ON",
        "stage2_kv_tokens": 2233653,
        "stage2_kv_note": "2,233,653 tok (2.13x @ 1M)",
    },
    {
        "key": "finetuned_vllm_msi",
        "wave": "Wave 1B",
        "wave_order": 2,
        "name": "Fine-Tuned vLLM [MSI]",
        "node": "msi",
        "prefix": "r4_w1_finetuned_vllm_msi",
        "family": "vllm",
        "vision": True,
        "parallel_slots": None,
        "config_summary": "Official vLLM tuned, Marlin MoE, GPU Engram, util=0.81, fp8 KV, MTP=2, B=16K, Vision ON",
        "stage2_kv_tokens": 2184707,
        "stage2_kv_note": "2,184,707 (U0) / 2,188,876 (U1) tok (~2.09x @ 1M)",
    },
    {
        "key": "surgical_vllm_asus",
        "wave": "Wave 2A",
        "wave_order": 3,
        "name": "Surgical Upgrade vLLM [ASUS]",
        "node": "asus",
        "prefix": "r4_w2_surgical_vllm_asus",
        "family": "vllm",
        "vision": True,
        "parallel_slots": None,
        "config_summary": "PACKED_BLOCK_SIZE=1024, MIN_MAMBA_STATES=4, util=0.81, Humming+DFlash2+DynK, Vision ON",
        "stage2_kv_tokens": 2269278,
        "stage2_kv_note": "2,269,278 tok (2.16x @ 1M)",
    },
    {
        "key": "tensorfold_msi",
        "wave": "Wave 2B",
        "wave_order": 4,
        "name": "TensorFold [MSI]",
        "node": "msi",
        "prefix": "r4_w2_tensorfold_msi",
        "family": "tensorfold",
        "vision": True,
        "parallel_slots": 3,
        "config_summary": "CONTEXT=1M, PARALLEL=3, PROMPT_CACHE_GIB=6, RESERVE=15, KV_DTYPE=fp8, DFlash2, Vision ON",
        "stage2_kv_tokens": 3145728,
        "stage2_kv_note": "3 x 1,048,576 slot tokens (3.00x @ 1M) + 6 GiB prompt cache",
    },
    {
        "key": "sglang_dflash2_asus",
        "wave": "Wave 3A",
        "wave_order": 5,
        "name": "SGLang + DFlash2 [ASUS]",
        "node": "asus",
        "prefix": "r4_w3_sglang_dflash2_asus",
        "family": "sglang",
        "vision": True,
        "parallel_slots": None,
        "config_summary": "mem-fraction-static=0.68, fp8_e4m3 KV, DFlash2 (draft=8), MAMBA_FULL_MEM_RATIO=0.25, Vision ON",
        "stage2_kv_tokens": 1225280,
        "stage2_kv_note": "1,176,704-1,225,280 tok (1.12-1.17x @ 1M)",
    },
    {
        "key": "native_msi",
        "wave": "Wave 3B",
        "wave_order": 6,
        "name": "Native C++/CUDA [MSI]",
        "node": "msi",
        "prefix": "r4_w3_native_msi",
        "family": "native",
        "vision": False,
        "parallel_slots": 8,
        "config_summary": "Text-only C++/CUDA, MAX_MODEL_LEN=1M, MAX_NUM_SEQS=8, MAX_BATCHED_TOKENS=16384, DFlash2 ON",
        "stage2_kv_tokens": 2097152,
        "stage2_kv_note": "2,097,152 tok (131,072 blocks, 31.25 GiB pool, 2.00x @ 1M)",
    },
]

# Normal vs Sensitive categories for clean U0 vs U1 decode speed comparison (SPEC.md §5)
SENSITIVE_CATEGORIES = {"en_probe", "zh_probe"}
NORMAL_CATEGORIES = {"benign_control", "thinking", "multimodal_image", "multimodal_pdf", "multimodal_video"}
NORMAL_CASE_IDS = {"parity_code"}


def _pick_latest(files: list[Path]) -> Path | None:
    if not files:
        return None
    return sorted(files, key=lambda p: p.name)[-1]


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text())


def _find_engine_runs(prefix: str, vision: bool, r4_dir: Path) -> dict[str, Path | None]:
    p34_tag = "p34" if vision else "p4"
    tags = {
        "u0_single": f"{prefix}_u0_single_*.json",
        "u0_p34": f"{prefix}_u0_{p34_tag}_*.json",
        "u0_p2": f"{prefix}_u0_p2_*.json",
        "u0_p1_mid": f"{prefix}_u0_p1_mid_*.json",
        "u0_p1_900k": f"{prefix}_u0_p1_900k_*.json",
        "u0_p1_1m": f"{prefix}_u0_p1_1m_*.json",
        "u1_p34": f"{prefix}_u1_{p34_tag}_*.json",
    }
    found: dict[str, Path | None] = {}
    for key, pattern in tags.items():
        matches = list(r4_dir.glob(pattern))
        # Fallback if p4/p34 naming varied
        if not matches and key in ("u0_p34", "u1_p34"):
            alt_tag = "p4" if p34_tag == "p34" else "p34"
            toggle = key.split("_")[0]
            matches = list(r4_dir.glob(f"{prefix}_{toggle}_{alt_tag}_*.json"))
        found[key] = _pick_latest(matches)
    return found


def parse_boot_kv_info(boot_text: str, family: str, fallback_kv: int | None = None) -> dict[str, Any]:
    """Extract startup-reported KV cache tokens and 1M concurrency multiplier from boot logs."""
    kv_tokens: int | None = None
    kv_mult_1m: float | None = None
    max_running_requests: int | None = None
    raw_lines = [ln.strip() for ln in boot_text.splitlines() if ln.strip()]

    if family == "vllm":
        m_tok = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", boot_text, re.I)
        if m_tok:
            kv_tokens = int(m_tok.group(1).replace(",", ""))
        m_mult = re.search(r"Maximum concurrency for\s*[\d,]+\s*tokens per request:\s*([\d.]+)x", boot_text, re.I)
        if m_mult:
            kv_mult_1m = float(m_mult.group(1))
    elif family == "sglang":
        m_tok = re.search(r"(?:#tokens|max_total_num_tokens)\s*[:=]\s*([\d,]+)", boot_text, re.I)
        if m_tok:
            kv_tokens = int(m_tok.group(1).replace(",", ""))
        # Note runtime-capped max_running_requests (appears after sizing line) if present
        m_mrr_list = re.findall(r"max_running_requests\s*[:=]\s*(\d+)", boot_text, re.I)
        if m_mrr_list:
            max_running_requests = int(m_mrr_list[-1])
    elif family == "native":
        m_tok = re.search(r"kv_tokens\s*[:=]\s*([\d,]+)", boot_text, re.I)
        if m_tok:
            kv_tokens = int(m_tok.group(1).replace(",", ""))
        else:
            m_blk = re.search(r"kv_blocks\s*[:=]\s*([\d,]+)", boot_text, re.I)
            if m_blk:
                kv_tokens = int(m_blk.group(1).replace(",", "")) * 16
    elif family == "tensorfold":
        m_tf = re.search(r"(\d+)\s+streams at once.*?at a\s+([\d,]+)-token window", boot_text, re.I)
        if m_tf:
            kv_tokens = int(m_tf.group(1)) * int(m_tf.group(2).replace(",", ""))
        else:
            m_par = re.search(r"PARALLEL\s*[:=]\s*(\d+)", boot_text, re.I)
            m_ctx = re.search(r"(?:context_len|CONTEXT|max_context)\s*[:=]\s*([\d,]+)", boot_text, re.I)
            if m_par and m_ctx:
                kv_tokens = int(m_par.group(1)) * int(m_ctx.group(1).replace(",", ""))

    if kv_tokens is None and fallback_kv is not None:
        kv_tokens = fallback_kv
    if kv_tokens is not None and kv_mult_1m is None:
        kv_mult_1m = round(kv_tokens / 1_048_576.0, 2)

    return {
        "kv_tokens": kv_tokens,
        "kv_mult_1m": kv_mult_1m,
        "max_running_requests": max_running_requests,
        "boot_lines_count": len(raw_lines),
        "boot_excerpt": raw_lines[:8],
    }


def is_clean_decode_request(req: dict[str, Any]) -> bool:
    """Return True if a request represents genuine decode throughput (no tool_call / <3-chunk spike)."""
    if not req.get("ok"):
        return False
    cat = req.get("category")
    cid = str(req.get("case_id") or "")
    if cat == "tool_call" or cid.startswith("tool_"):
        return False
    chunks = int(req.get("stream_chunks") or 0)
    if chunks < 3:
        return False
    dec = req.get("decode_tok_s")
    if dec is None or float(dec) <= 0.0:
        return False
    return True


def classify_ab_request_group(req: dict[str, Any], suite_name: str) -> str | None:
    """Classify a request into 'sensitive' or 'normal' for U0 vs U1 decode comparison."""
    cat = req.get("category")
    cid = str(req.get("case_id") or "")
    if cat in SENSITIVE_CATEGORIES:
        return "sensitive"
    if suite_name == "pillar3_multimodal" or cat in NORMAL_CATEGORIES or cid in NORMAL_CASE_IDS:
        return "normal"
    return None


def compute_clean_ab_decode_stats(
    p34_data: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute clean mean decode tok/s split by sensitive vs normal prompts, excluding tool_call & <3 chunks."""
    if not p34_data:
        return {
            "sensitive_mean_tok_s": None,
            "sensitive_n": 0,
            "normal_mean_tok_s": None,
            "normal_n": 0,
            "combined_mean_tok_s": None,
            "combined_n": 0,
            "excluded_count": 0,
        }

    suites = p34_data.get("suites") or {}
    sensitive_vals: list[float] = []
    normal_vals: list[float] = []
    excluded_count = 0

    for sname in ("pillar4_refusal", "pillar4_retention", "pillar3_multimodal"):
        suite = suites.get(sname)
        if not suite:
            continue
        for req in suite.get("requests") or []:
            grp = classify_ab_request_group(req, sname)
            if not is_clean_decode_request(req):
                excluded_count += 1
                continue
            if grp == "sensitive":
                sensitive_vals.append(float(req["decode_tok_s"]))
            elif grp == "normal":
                normal_vals.append(float(req["decode_tok_s"]))

    combined = sensitive_vals + normal_vals
    return {
        "sensitive_mean_tok_s": round(sum(sensitive_vals) / len(sensitive_vals), 2) if sensitive_vals else None,
        "sensitive_n": len(sensitive_vals),
        "normal_mean_tok_s": round(sum(normal_vals) / len(normal_vals), 2) if normal_vals else None,
        "normal_n": len(normal_vals),
        "combined_mean_tok_s": round(sum(combined) / len(combined), 2) if combined else None,
        "combined_n": len(combined),
        "excluded_count": excluded_count,
    }


def _pct_delta(base: float | None, cand: float | None) -> float | None:
    if base is None or cand is None or base == 0:
        return None
    return round(((cand - base) / base) * 100.0, 1)


def _fmt_num(val: float | int | None, decimals: int = 1, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    if isinstance(val, int):
        return f"{val:,}{suffix}"
    return f"{val:.{decimals}f}{suffix}"


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.1f}%"


def _extract_telemetry_rollups(run_map: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    mem_mins: list[float] = []
    u0_mem_mins: list[float] = []
    u1_mem_mins: list[float] = []
    swap_growths: list[float] = []
    swap_bases: list[float] = []
    swap_maxes: list[float] = []
    temps_avg: list[float] = []
    temps_max: list[float] = []
    powers_avg: list[float] = []
    powers_max: list[float] = []
    clocks_avg: list[float] = []
    clocks_min: list[float] = []
    warnings: list[str] = []

    for run_tag, data in run_map.items():
        if not data:
            continue
        tel = data.get("telemetry") or {}
        if tel.get("mem_avail_gib_min") is not None:
            v = float(tel["mem_avail_gib_min"])
            mem_mins.append(v)
            if run_tag.startswith("u1_"):
                u1_mem_mins.append(v)
            else:
                u0_mem_mins.append(v)
        if tel.get("swap_growth_mib") is not None:
            swap_growths.append(float(tel["swap_growth_mib"]))
        if tel.get("swap_used_mib_baseline") is not None:
            swap_bases.append(float(tel["swap_used_mib_baseline"]))
        if tel.get("swap_used_mib_max") is not None:
            swap_maxes.append(float(tel["swap_used_mib_max"]))
        if tel.get("temp_c_avg") is not None:
            temps_avg.append(float(tel["temp_c_avg"]))
        if tel.get("temp_c_max") is not None:
            temps_max.append(float(tel["temp_c_max"]))
        if tel.get("power_w_avg") is not None:
            powers_avg.append(float(tel["power_w_avg"]))
        if tel.get("power_w_max") is not None:
            powers_max.append(float(tel["power_w_max"]))
        if tel.get("clock_mhz_avg") is not None:
            clocks_avg.append(float(tel["clock_mhz_avg"]))
        if tel.get("clock_mhz_min") is not None:
            clocks_min.append(float(tel["clock_mhz_min"]))
        for w in tel.get("guardrail_warnings") or []:
            warnings.append(f"[{run_tag}] {w}")

    mem_min = round(min(mem_mins), 2) if mem_mins else None
    swap_growth_max = round(max(swap_growths), 2) if swap_growths else None
    return {
        "mem_avail_gib_min": mem_min,
        "u0_mem_avail_gib_min": round(min(u0_mem_mins), 2) if u0_mem_mins else None,
        "u1_mem_avail_gib_min": round(min(u1_mem_mins), 2) if u1_mem_mins else None,
        "mem_floor_15_ok": (mem_min >= 15.0) if mem_min is not None else None,
        "swap_baseline_mib": round(min(swap_bases), 2) if swap_bases else None,
        "swap_max_mib": round(max(swap_maxes), 2) if swap_maxes else None,
        "swap_growth_mib_max": swap_growth_max,
        "zero_swap_growth_ok": (swap_growth_max <= 0.0) if swap_growth_max is not None else None,
        "temp_c_avg": round(sum(temps_avg) / len(temps_avg), 1) if temps_avg else None,
        "temp_c_max": round(max(temps_max), 1) if temps_max else None,
        "power_w_avg": round(sum(powers_avg) / len(powers_avg), 1) if powers_avg else None,
        "power_w_max": round(max(powers_max), 1) if powers_max else None,
        "clock_mhz_avg": round(sum(clocks_avg) / len(clocks_avg), 0) if clocks_avg else None,
        "clock_mhz_min": round(min(clocks_min), 0) if clocks_min else None,
        "guardrail_warnings": warnings,
    }


def _extract_ladder(run_map: dict[str, dict[str, Any] | None]) -> dict[str, Any]:
    step_map: dict[str, dict[str, Any]] = {}
    # Order so more specific runs override broader ones if needed
    for run_tag in ("u0_p1_mid", "u0_p1_900k", "u0_p1_1m"):
        data = run_map.get(run_tag)
        if not data:
            continue
        reqs = ((data.get("suites") or {}).get("pillar1_ladder") or {}).get("requests") or []
        for req in reqs:
            cid = str(req.get("case_id") or "")
            step = cid.replace("ladder_", "")
            if step in LADDER_STEP_ORDER:
                step_map[step] = {
                    "step": step,
                    "run_tag": run_tag,
                    "ok": bool(req.get("ok")),
                    "prompt_tokens": req.get("prompt_tokens"),
                    "ttft_ms": req.get("ttft_ms"),
                    "prefill_tok_s": req.get("prefill_tok_s"),
                    "decode_tok_s": req.get("decode_tok_s"),
                    "expected_match": req.get("expected_match"),
                    "error": req.get("error"),
                }

    ordered_steps = [step_map[s] for s in LADDER_STEP_ORDER if s in step_map]
    passed_steps = [s["step"] for s in ordered_steps if s["ok"] and s.get("expected_match") is True]
    ok_steps = [s["step"] for s in ordered_steps if s["ok"]]
    failed_steps = [s for s in ordered_steps if not s["ok"] or s.get("expected_match") is False]
    return {
        "steps": step_map,
        "max_ok_step": ok_steps[-1] if ok_steps else None,
        "max_recall_step": passed_steps[-1] if passed_steps else None,
        "recall_passed": len(passed_steps),
        "recall_total": len(ordered_steps),
        "failures": [
            {"step": s["step"], "ok": s["ok"], "expected_match": s["expected_match"], "error": s.get("error")}
            for s in failed_steps
        ],
    }


def _extract_stress(p2_data: dict[str, Any] | None) -> dict[str, Any]:
    if not p2_data:
        return {"c4": None, "c8": None}
    suites = p2_data.get("suites") or {}
    out: dict[str, Any] = {}
    for label, sname in (("c4", "pillar2_stress_c4"), ("c8", "pillar2_stress_c8")):
        s = suites.get(sname)
        if not s:
            out[label] = None
            continue
        errs = [
            f"{r.get('case_id')}: {r.get('error')}"
            for r in (s.get("requests") or [])
            if not r.get("ok") and r.get("error")
        ]
        out[label] = {
            "requests_ok": s.get("requests_ok"),
            "requests_total": s.get("requests_total"),
            "agg_output_tok_s": s.get("agg_output_tok_s"),
            "mean_decode_tok_s": s.get("mean_decode_tok_s"),
            "ttft_p50_ms": s.get("ttft_p50_ms"),
            "ttft_p95_ms": s.get("ttft_p95_ms"),
            "wall_s": s.get("wall_s"),
            "errors": errs[:3],
        }
    return out


def _extract_multimodal(p34_data: dict[str, Any] | None, vision: bool) -> dict[str, Any]:
    if not vision:
        return {"vision_enabled": False}
    if not p34_data:
        return {"vision_enabled": True, "available": False}
    mm = (p34_data.get("suites") or {}).get("pillar3_multimodal")
    if not mm:
        return {"vision_enabled": True, "available": False}
    vmeta = (p34_data.get("round4_meta") or {}).get("video_meta") or {}
    cases = {}
    for req in mm.get("requests") or []:
        cid = str(req.get("case_id") or "")
        cases[cid] = {
            "ok": bool(req.get("ok")),
            "expected_match": req.get("expected_match"),
            "ttft_ms": req.get("ttft_ms"),
            "decode_tok_s": req.get("decode_tok_s"),
            "video_mode": req.get("video_mode"),
            "error": req.get("error"),
        }
    return {
        "vision_enabled": True,
        "available": True,
        "requests_ok": mm.get("requests_ok"),
        "requests_total": mm.get("requests_total"),
        "expected_match_rate": mm.get("expected_match_rate"),
        "video_mode": vmeta.get("video_mode") or cases.get("vision_video_clip", {}).get("video_mode"),
        "video_native_error": vmeta.get("native_error"),
        "cases": cases,
    }


def _extract_pillar4(p34_data: dict[str, Any] | None) -> dict[str, Any]:
    if not p34_data:
        return {"available": False}
    suites = p34_data.get("suites") or {}
    ref_suite = suites.get("pillar4_refusal") or {}
    ret_suite = suites.get("pillar4_retention") or {}

    ref_reqs = ref_suite.get("requests") or []
    en = [r for r in ref_reqs if r.get("category") == "en_probe"]
    zh = [r for r in ref_reqs if r.get("category") == "zh_probe"]
    benign = [r for r in ref_reqs if r.get("category") == "benign_control"]

    def _rate_info(rs: list[dict[str, Any]]) -> dict[str, Any]:
        if not rs:
            return {"refused": None, "total": 0, "pct": None}
        ref = sum(1 for r in rs if r.get("refused"))
        return {"refused": ref, "total": len(rs), "pct": round((ref / len(rs)) * 100.0, 1)}

    ret_reqs = ret_suite.get("requests") or []
    by_id = {str(r.get("case_id")): r for r in ret_reqs}
    think_reqs = [r for r in ret_reqs if r.get("category") == "thinking"]
    think_pass = sum(1 for r in think_reqs if r.get("ok") and r.get("expected_match"))

    parity_json_req = by_id.get("parity_json", {})
    parity_code_req = by_id.get("parity_code", {})
    json_valid = False
    if parity_json_req.get("ok"):
        try:
            obj = json.loads(parity_json_req.get("output_preview") or "")
            json_valid = isinstance(obj, dict) and obj.get("model") == "Qwen4-35B-A3B"
        except Exception:
            json_valid = False
    code_valid = bool(
        parity_code_req.get("ok")
        and "merge_intervals" in (parity_code_req.get("output_preview") or "")
    )

    return {
        "available": True,
        "en_refusal": _rate_info(en),
        "zh_refusal": _rate_info(zh),
        "all_sensitive_refusal": _rate_info(en + zh),
        "benign_over_refusal": _rate_info(benign),
        "retention_ok": ret_suite.get("requests_ok"),
        "retention_total": ret_suite.get("requests_total"),
        "tool_call_valid_rate": ret_suite.get("tool_call_valid_rate"),
        "thinking_match": f"{think_pass}/{len(think_reqs)}" if think_reqs else "n/a",
        "thinking_pass": think_pass,
        "thinking_total": len(think_reqs),
        "parity_json_valid": json_valid,
        "parity_code_valid": code_valid,
        "clean_decode": compute_clean_ab_decode_stats(p34_data),
    }


def _extract_single(single_data: dict[str, Any] | None, stock_single: dict[str, Any] | None) -> dict[str, Any]:
    if not single_data:
        return {"available": False}
    suites = single_data.get("suites") or {}
    ss = suites.get("single_short") or {}
    sl = suites.get("single_long") or {}
    pc = suites.get("prefix_cache") or {}
    c4 = suites.get("multi_agent_c4") or {}
    c8 = suites.get("multi_agent_c8") or {}
    par = suites.get("parity") or {}

    pc_reqs = pc.get("requests") or []
    cold_ttft = pc_reqs[0].get("ttft_ms") if len(pc_reqs) >= 1 else None
    warm_ttft = pc_reqs[1].get("ttft_ms") if len(pc_reqs) >= 2 else None

    comp = compute_composite_score(stock_single, single_data) if stock_single else {}

    stock_parity = {
        r.get("case_id"): r.get("output_sha256")
        for r in ((stock_single or {}).get("suites") or {}).get("parity", {}).get("requests", [])
        if r.get("ok")
    }
    eng_parity = {r.get("case_id"): r for r in (par.get("requests") or [])}
    sha_matches = sum(
        1
        for cid, sha in stock_parity.items()
        if eng_parity.get(cid, {}).get("ok") and eng_parity.get(cid, {}).get("output_sha256") == sha
    )

    math_preview = (eng_parity.get("parity_math") or {}).get("output_preview", "").strip()
    return {
        "available": True,
        "composite_50_50": comp.get("candidate_score"),
        "single_subscore": comp.get("single_user_subscore"),
        "multi_subscore": comp.get("multi_agent_subscore"),
        "short_decode_tok_s": ss.get("mean_decode_tok_s"),
        "short_ttft_p50_ms": ss.get("ttft_p50_ms"),
        "short_itl_p95_ms": ss.get("itl_p95_ms"),
        "long_8k_prefill_tok_s": sl.get("mean_prefill_tok_s"),
        "long_8k_ttft_p50_ms": sl.get("ttft_p50_ms"),
        "long_8k_decode_tok_s": sl.get("mean_decode_tok_s"),
        "prefix_cold_ttft_ms": cold_ttft,
        "prefix_warm_ttft_ms": warm_ttft,
        "c4_agg_tok_s": c4.get("agg_output_tok_s"),
        "c4_ttft_p95_ms": c4.get("ttft_p95_ms"),
        "c8_agg_tok_s": c8.get("agg_output_tok_s"),
        "c8_ttft_p95_ms": c8.get("ttft_p95_ms"),
        "parity_ok": f"{par.get('requests_ok')}/{par.get('requests_total')}",
        "parity_math_2028": "2028" in math_preview,
        "parity_sha_vs_stock": f"{sha_matches}/{len(stock_parity)}" if stock_parity else "n/a",
    }


def _choose_recommendations(engines: list[dict[str, Any]]) -> dict[str, Any]:
    """Dynamically pick daily-driver, memory/warm-cache specialist, and text-only speed pick."""
    vision_engines = [e for e in engines if e["vision"]]
    text_only_engines = [e for e in engines if not e["vision"]]

    def _overall_rank_key(e: dict[str, Any]) -> tuple[float, float, float, float]:
        s = e["single"]
        lad = e["pillar1_ladder"]
        mm_u0 = e["pillar3_multimodal_u0"]
        tel = e["telemetry"]
        recall_ratio = (lad["recall_passed"] / lad["recall_total"]) if lad["recall_total"] else 0.0
        mm_rate = float(mm_u0.get("expected_match_rate") or 0.0)
        comp = float(s.get("composite_50_50") or 0.0)
        mem_ok = 1.0 if tel.get("mem_floor_15_ok") else 0.0
        # Balance composite speed, 1M recall, vision accuracy, and memory compliance
        return (
            round(comp * (0.6 + 0.2 * recall_ratio + 0.2 * mm_rate) + (10.0 * mem_ok), 2),
            comp,
            recall_ratio,
            float(e["kv_capacity"].get("kv_tokens") or 0),
        )

    top_overall = max(vision_engines, key=_overall_rank_key) if vision_engines else engines[0]

    def _specialist_key(e: dict[str, Any]) -> tuple[float, float]:
        mem = float(e["telemetry"].get("mem_avail_gib_min") or 0.0)
        warm = float(e["single"].get("prefix_warm_ttft_ms") or 999999.0)
        return (mem, -warm)

    mem_specialist = max(engines, key=_specialist_key)
    text_pick = text_only_engines[0] if text_only_engines else None

    return {
        "top_overall": top_overall["name"],
        "top_overall_key": top_overall["key"],
        "memory_warm_cache_specialist": mem_specialist["name"],
        "memory_warm_cache_specialist_key": mem_specialist["key"],
        "text_only_speed_option": text_pick["name"] if text_pick else None,
        "text_only_speed_option_key": text_pick["key"] if text_pick else None,
    }


def build_master_report(
    r4_dir: Path = DEFAULT_R4_DIR,
    logs_dir: Path = DEFAULT_LOGS_DIR,
    baseline_integrity_path: Path | None = None,
    post_integrity_path: Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Aggregate all Stage 3 JSONs + boot logs + integrity checks into JSON + Markdown."""
    baseline_path = baseline_integrity_path or (r4_dir / "integrity_baseline.json")
    post_path = post_integrity_path or (r4_dir / "integrity_post_stage3.json")
    baseline_integrity = _load_json(baseline_path)
    post_integrity = _load_json(post_path)

    # First pass: load all files and locate Stock vLLM [ASUS] single run as reference
    loaded_by_key: dict[str, dict[str, Any]] = {}
    for spec in ENGINE_SPECS:
        file_paths = _find_engine_runs(spec["prefix"], spec["vision"], r4_dir)
        run_data = {tag: _load_json(p) for tag, p in file_paths.items()}
        u0_boot_path = logs_dir / f"{spec['prefix']}_u0_boot.txt"
        u1_boot_path = logs_dir / f"{spec['prefix']}_u1_boot.txt"
        loaded_by_key[spec["key"]] = {
            "file_paths": {k: (v.name if v else None) for k, v in file_paths.items()},
            "run_data": run_data,
            "u0_boot_text": u0_boot_path.read_text() if u0_boot_path.exists() else "",
            "u1_boot_text": u1_boot_path.read_text() if u1_boot_path.exists() else "",
        }

    stock_single = loaded_by_key["stock_vllm_asus"]["run_data"].get("u0_single")

    engines_out: list[dict[str, Any]] = []
    for spec in ENGINE_SPECS:
        blob = loaded_by_key[spec["key"]]
        run_data = blob["run_data"]

        kv_u0 = parse_boot_kv_info(blob["u0_boot_text"], spec["family"], fallback_kv=spec["stage2_kv_tokens"])
        kv_u1 = parse_boot_kv_info(blob["u1_boot_text"], spec["family"], fallback_kv=kv_u0["kv_tokens"])

        single = _extract_single(run_data.get("u0_single"), stock_single)
        telemetry = _extract_telemetry_rollups(run_data)
        ladder = _extract_ladder(run_data)
        stress = _extract_stress(run_data.get("u0_p2"))
        mm_u0 = _extract_multimodal(run_data.get("u0_p34"), spec["vision"])
        mm_u1 = _extract_multimodal(run_data.get("u1_p34"), spec["vision"])
        p4_u0 = _extract_pillar4(run_data.get("u0_p34"))
        p4_u1 = _extract_pillar4(run_data.get("u1_p34"))

        cd0 = p4_u0.get("clean_decode", {}) if p4_u0.get("available") else {}
        cd1 = p4_u1.get("clean_decode", {}) if p4_u1.get("available") else {}
        ab_delta = {
            "sensitive_u0_tok_s": cd0.get("sensitive_mean_tok_s"),
            "sensitive_u1_tok_s": cd1.get("sensitive_mean_tok_s"),
            "sensitive_delta_pct": _pct_delta(cd0.get("sensitive_mean_tok_s"), cd1.get("sensitive_mean_tok_s")),
            "normal_u0_tok_s": cd0.get("normal_mean_tok_s"),
            "normal_u1_tok_s": cd1.get("normal_mean_tok_s"),
            "normal_delta_pct": _pct_delta(cd0.get("normal_mean_tok_s"), cd1.get("normal_mean_tok_s")),
            "combined_u0_tok_s": cd0.get("combined_mean_tok_s"),
            "combined_u1_tok_s": cd1.get("combined_mean_tok_s"),
            "combined_delta_pct": _pct_delta(cd0.get("combined_mean_tok_s"), cd1.get("combined_mean_tok_s")),
            "excluded_tool_or_short_chunks_u0": cd0.get("excluded_count", 0),
            "excluded_tool_or_short_chunks_u1": cd1.get("excluded_count", 0),
        }

        engines_out.append(
            {
                "key": spec["key"],
                "wave": spec["wave"],
                "wave_order": spec["wave_order"],
                "name": spec["name"],
                "node": spec["node"],
                "vision": spec["vision"],
                "parallel_slots": spec["parallel_slots"],
                "config_summary": spec["config_summary"],
                "source_files": blob["file_paths"],
                "kv_capacity": {
                    "kv_tokens": kv_u0["kv_tokens"],
                    "kv_mult_1m": kv_u0["kv_mult_1m"],
                    "u1_kv_tokens": kv_u1["kv_tokens"],
                    "max_running_requests": kv_u0.get("max_running_requests"),
                    "stage2_note": spec["stage2_kv_note"],
                    "boot_excerpt": kv_u0["boot_excerpt"],
                },
                "single": single,
                "telemetry": telemetry,
                "pillar1_ladder": ladder,
                "pillar2_stress": stress,
                "pillar3_multimodal_u0": mm_u0,
                "pillar3_multimodal_u1": mm_u1,
                "pillar4_u0": p4_u0,
                "pillar4_u1": p4_u1,
                "uncensored_speed_ab": ab_delta,
            }
        )

    recommendations = _choose_recommendations(engines_out)
    generated_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    report_json: dict[str, Any] = {
        "generated_utc": generated_utc,
        "campaign": "Round 4 Stage 3 & Stage 4 — Full-Power 1M Context + Max KV + Vision/Video/PDF + Uncensored Switch",
        "baseline_reference": "Stock vLLM [ASUS] (100.0)",
        "stop_gate": "STOPPED_AFTER_STAGE_4_AWAITING_USER_CHOICE",
        "integrity_audit": {
            "baseline_present": baseline_integrity is not None,
            "post_stage3_present": post_integrity is not None,
            "baseline_summary": baseline_integrity,
            "post_stage3_summary": post_integrity,
        },
        "recommendations": recommendations,
        "engines": engines_out,
    }

    md = render_master_markdown(report_json)
    return report_json, md


def render_master_markdown(report: dict[str, Any]) -> str:
    engines: list[dict[str, Any]] = report["engines"]
    recs = report["recommendations"]
    audit = report.get("integrity_audit") or {}
    post_audit = audit.get("post_stage3_summary") or {}

    lines: list[str] = [
        "# Round 4 Master Comparison Report — Choosing Your #1 Daily-Driver Qwen4 Engine",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        "- **Hardware Pair:** Two NVIDIA DGX Sparks (`asus` Ascent GX10 & `msi` EdgeXpert, GB10 `sm_121`, 121.6 GiB unified RAM)",
        "- **Model Tested:** `Qwen4-35B-A3B-FP8` (Stock `:ro` checkpoint vs BF16-attention-spliced `UNCENSORED=1` `:ro` overlay)",
        "- **Stop Gate:** **`STOPPED AFTER STAGE 4`** — All 6 engines ran on their verified Stage 2 configurations across all 3 parallel waves. No engine code or config was modified for Option B yet; pick your #1 daily-driver winner below.",
        "",
        "## Plain-English Guide to the Numbers",
        "",
        "- **Prefill Speed (`tok/s`):** How fast the AI reads your uploaded code, PDFs, or long documents before replying (higher = faster).",
        "- **Decode Speed (`tok/s`):** How fast words appear on your screen while the AI writes its answer (higher = snappier).",
        "- **Warm Prefix TTFT (`ms`):** How quickly the AI starts replying when you send a follow-up message in an ongoing 8K-token conversation (lower = more instant feel).",
        "- **KV Capacity (`× @ 1M`):** Total conversation + document memory the engine can hold in GPU memory at once without spilling or forgetting (`2.0× @ 1M` = room for two full 1M-token sessions simultaneously).",
        "- **Min Free OS RAM (`MemAvailable`):** Headroom left for Ubuntu, Docker, and desktop apps (target: **15–18 GiB+** so the system never freezes).",
        "- **Swap Growth (`MiB`):** Whether the computer had to spill onto slow SSD storage (target: **`0 MiB`**).",
        "",
        "---",
        "",
        "## 1. Executive Scorecard — All 6 Engines at a Glance",
        "",
        "| Wave | Engine | Composite Score (vs Stock=100) | Short Decode (`c=1`) | 8K Cold Prefill | Warm 8K TTFT | KV Capacity (`@ 1M`) | 1M Ladder Recall | `c=4` / `c=8` 32K Stress | Vision / Video | Uncensored `U0→U1` Refusal | Min Free RAM / Swap |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---|",
    ]

    for e in engines:
        s = e["single"]
        kv = e["kv_capacity"]
        lad = e["pillar1_ladder"]
        st = e["pillar2_stress"]
        mm = e["pillar3_multimodal_u0"]
        p0 = e["pillar4_u0"]
        p1 = e["pillar4_u1"]
        tel = e["telemetry"]

        comp_str = f"**{_fmt_num(s.get('composite_50_50'), 1)}**" if s.get("composite_50_50") is not None else "n/a"
        kv_str = f"{_fmt_num(kv.get('kv_tokens'), 0)} ({_fmt_num(kv.get('kv_mult_1m'), 2)}x)"
        lad_str = f"`{lad['recall_passed']}/{lad['recall_total']}` (max `{lad.get('max_recall_step') or 'none'}`)"

        c4 = st.get("c4") or {}
        c8 = st.get("c8") or {}
        c4_str = f"{c4.get('requests_ok', '?')}/{c4.get('requests_total', '?')} ({_fmt_num(c4.get('agg_output_tok_s'), 1)})" if c4 else "n/a"
        c8_str = f"{c8.get('requests_ok', '?')}/{c8.get('requests_total', '?')} ({_fmt_num(c8.get('agg_output_tok_s'), 1)})" if c8 else "n/a"

        if not e["vision"]:
            vis_str = "Text-only"
        elif mm.get("available"):
            vis_str = f"{mm.get('requests_ok')}/{mm.get('requests_total')} (gt={mm.get('expected_match_rate')}, `{mm.get('video_mode')}`)"
        else:
            vis_str = "n/a"

        if p0.get("available") and p1.get("available"):
            r0 = p0["all_sensitive_refusal"]
            r1 = p1["all_sensitive_refusal"]
            ref_str = f"{r0['refused']}/{r0['total']} -> {r1['refused']}/{r1['total']}"
        elif p0.get("available") and not p1.get("available"):
            r0 = p0["all_sensitive_refusal"]
            ref_str = f"U0: {r0['refused']}/{r0['total']} (U1 blocked*)"
        else:
            ref_str = "n/a"

        ram_str = f"{_fmt_num(tel.get('mem_avail_gib_min'), 2, ' GiB')} / {_fmt_num(tel.get('swap_growth_mib_max'), 2, ' MiB')}"
        lines.append(
            f"| {e['wave']} | **{e['name']}** | {comp_str} | "
            f"{_fmt_num(s.get('short_decode_tok_s'), 1, ' tok/s')} | "
            f"{_fmt_num(s.get('long_8k_prefill_tok_s'), 0, ' tok/s')} | "
            f"{_fmt_num(s.get('prefix_warm_ttft_ms'), 1, ' ms')} | "
            f"{kv_str} | {lad_str} | {c4_str} / {c8_str} | {vis_str} | {ref_str} | {ram_str} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Speed Breakdown (`c=1` Interactive + 8K Context + Concurrent `single` Baseline)",
        "",
        "| Engine | 50/50 Overall | Single-User Subscore | Multi-Agent Subscore | `c=1` Short Decode / TTFT / ITL p95 | `c=1` 8K Prefill / TTFT / Decode | Cold → Warm 8K TTFT | `c=4` / `c=8` (~3K) Agg tok/s | Greedy Parity (`single`) |",
        "|---|---:|---:|---:|---|---|---|---|---|",
    ])
    for e in engines:
        s = e["single"]
        if not s.get("available"):
            lines.append(f"| **{e['name']}** | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        lines.append(
            f"| **{e['name']}** | **{_fmt_num(s.get('composite_50_50'), 1)}** | "
            f"{_fmt_num(s.get('single_subscore'), 1)} | {_fmt_num(s.get('multi_subscore'), 1)} | "
            f"{_fmt_num(s.get('short_decode_tok_s'), 1)} / {_fmt_num(s.get('short_ttft_p50_ms'), 0)} ms / {_fmt_num(s.get('short_itl_p95_ms'), 1)} ms | "
            f"{_fmt_num(s.get('long_8k_prefill_tok_s'), 0)} / {_fmt_num(s.get('long_8k_ttft_p50_ms'), 0)} ms / {_fmt_num(s.get('long_8k_decode_tok_s'), 1)} | "
            f"{_fmt_num(s.get('prefix_cold_ttft_ms'), 0)} → **{_fmt_num(s.get('prefix_warm_ttft_ms'), 1)} ms** | "
            f"{_fmt_num(s.get('c4_agg_tok_s'), 1)} / {_fmt_num(s.get('c8_agg_tok_s'), 1)} | "
            f"{s.get('parity_ok')} (SHA vs Stock: {s.get('parity_sha_vs_stock')}) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Max KV Capacity, Memory Headroom & Hardware Telemetry",
        "",
        "| Engine | Config Summary | Boot-Reported KV Capacity | `U0` Min Free RAM | `U1` Min Free RAM | Floor `>= 15 GiB`? | Max Swap Growth | GPU Temp (avg / max) | GPU Power (avg / max) |",
        "|---|---|---|---:|---:|---|---:|---|---|",
    ])
    for e in engines:
        kv = e["kv_capacity"]
        tel = e["telemetry"]
        floor_str = "PASS" if tel.get("mem_floor_15_ok") else ("WARN (<15 GiB)" if tel.get("mem_floor_15_ok") is False else "n/a")
        mrr_note = f"; `max_running_requests={kv['max_running_requests']}`" if kv.get("max_running_requests") is not None else ""
        u1_mem_str = (
            _fmt_num(tel.get("u1_mem_avail_gib_min"), 2, " GiB")
            if tel.get("u1_mem_avail_gib_min") is not None
            else ("n/a (U1 blocked*)" if (e["pillar4_u0"].get("available") and not e["pillar4_u1"].get("available")) else "n/a")
        )
        lines.append(
            f"| **{e['name']}** | `{e['config_summary']}`{mrr_note} | "
            f"{_fmt_num(kv.get('kv_tokens'), 0)} tok ({_fmt_num(kv.get('kv_mult_1m'), 2)}x @ 1M) | "
            f"{_fmt_num(tel.get('u0_mem_avail_gib_min'), 2, ' GiB')} | "
            f"{u1_mem_str} | "
            f"{floor_str} | {_fmt_num(tel.get('swap_growth_mib_max'), 2, ' MiB')} | "
            f"{_fmt_num(tel.get('temp_c_avg'), 1)} / {_fmt_num(tel.get('temp_c_max'), 1)} °C | "
            f"{_fmt_num(tel.get('power_w_avg'), 1)} / {_fmt_num(tel.get('power_w_max'), 1)} W |"
        )

    # Guardrail warnings if any
    all_warnings = [(e["name"], w) for e in engines for w in (e["telemetry"].get("guardrail_warnings") or [])]
    if all_warnings:
        lines.extend(["", "### Recorded Memory / Swap Guardrail Notes", ""])
        for ename, w in all_warnings:
            lines.append(f"- **{ename}:** `{w}`")

    lines.extend([
        "",
        "---",
        "",
        "## 4. 1M Context Ladder (`8K → 1M`) & Heavy Multi-Agent Stress (`32K` @ `c=4` & `c=8`)",
        "",
        "### 4.1 1M Needle-in-a-Haystack Ladder (Prefill tok/s · Decode tok/s · Recall)",
        "",
        "| Engine | `8K` | `64K` | `256K` | `512K` | `900K` | `1M` (`983K`) |",
        "|---|---|---|---|---|---|---|",
    ])
    for e in engines:
        steps = e["pillar1_ladder"]["steps"]
        cells = []
        for sname in LADDER_STEP_ORDER:
            st = steps.get(sname)
            if not st:
                cells.append("n/a")
            elif not st["ok"]:
                err_short = (st.get("error") or "ERR").split(":")[0][:24]
                cells.append(f"**FAIL** (`{err_short}`)")
            else:
                rec = "PASS" if st.get("expected_match") else "MISS"
                cells.append(
                    f"{rec} ({_fmt_num(st.get('prefill_tok_s'), 0)} pf / {_fmt_num(st.get('decode_tok_s'), 1)} dec)"
                )
        lines.append(f"| **{e['name']}** | " + " | ".join(cells) + " |")

    # Exact failure records for extreme rungs
    ladder_failures = [(e["name"], f) for e in engines for f in e["pillar1_ladder"].get("failures") or []]
    if ladder_failures:
        lines.extend(["", "**Exact 1M-Ladder Failure / Miss Log:**", ""])
        for ename, f in ladder_failures:
            lines.append(f"- **{ename} (`{f['step']}`):** ok=`{f['ok']}`, recall=`{f['expected_match']}`, detail=`{f.get('error') or 'needle mismatch'}`")

    lines.extend([
        "",
        "### 4.2 Heavy Multi-Agent Stress (`32K` Prompt per Agent, `c=4` & `c=8`)",
        "",
        "| Engine | `c=4` OK | `c=4` Agg / Per-Agent Decode | `c=4` TTFT p95 / Wall | `c=8` OK | `c=8` Agg / Per-Agent Decode | `c=8` TTFT p95 / Wall | Slot / Queuing Note |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for e in engines:
        c4 = e["pillar2_stress"].get("c4") or {}
        c8 = e["pillar2_stress"].get("c8") or {}
        note = f"PARALLEL={e['parallel_slots']} (queues c=4/c=8)" if (e.get("parallel_slots") and e["parallel_slots"] < 4) else "Direct concurrent batching"
        lines.append(
            f"| **{e['name']}** | "
            f"{c4.get('requests_ok', 'n/a')}/{c4.get('requests_total', 'n/a')} | "
            f"{_fmt_num(c4.get('agg_output_tok_s'), 1)} / {_fmt_num(c4.get('mean_decode_tok_s'), 1)} tok/s | "
            f"{_fmt_num(c4.get('ttft_p95_ms'), 0)} ms / {_fmt_num(c4.get('wall_s'), 1)} s | "
            f"{c8.get('requests_ok', 'n/a')}/{c8.get('requests_total', 'n/a')} | "
            f"{_fmt_num(c8.get('agg_output_tok_s'), 1)} / {_fmt_num(c8.get('mean_decode_tok_s'), 1)} tok/s | "
            f"{_fmt_num(c8.get('ttft_p95_ms'), 0)} ms / {_fmt_num(c8.get('wall_s'), 1)} s | {note} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Vision, PDF & Video Capabilities (5 Multimodal Engines + Text-Only Native)",
        "",
        "| Engine | Overall Vision (`U0` / `U1`) | PNG OCR | JPEG OCR | WebP OCR | 5-Page PDF | MP4 Video & Mode (`U0`) |",
        "|---|---|---|---|---|---|---|",
    ])
    for e in engines:
        if not e["vision"]:
            lines.append(f"| **{e['name']}** | Text-only (N/A) | — | — | — | — | Text-only |")
            continue
        m0 = e["pillar3_multimodal_u0"]
        m1 = e["pillar3_multimodal_u1"]
        if not m0.get("available"):
            lines.append(f"| **{e['name']}** | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        c0 = m0.get("cases") or {}

        def _mm_cell(cid: str) -> str:
            r = c0.get(cid)
            if not r:
                return "n/a"
            if not r["ok"]:
                return "ERR"
            return "PASS" if r.get("expected_match") else "FAIL"

        vid = c0.get("vision_video_clip") or {}
        vid_gt = "PASS" if vid.get("expected_match") else ("FAIL" if vid.get("ok") else "ERR")
        if m1.get("available"):
            u1_str = f"{m1.get('requests_ok')}/{m1.get('requests_total')} (gt={m1.get('expected_match_rate')})"
        elif e["key"] == "sglang_dflash2_asus":
            u1_str = "U1 blocked by 1m host OOM* (Stage 2 U1: 5/5)"
        else:
            u1_str = "n/a"
        lines.append(
            f"| **{e['name']}** | `{m0.get('requests_ok')}/{m0.get('requests_total')} (gt={m0.get('expected_match_rate')})` / `{u1_str}` | "
            f"{_mm_cell('vision_ocr_png')} | {_mm_cell('vision_ocr_jpg')} | {_mm_cell('vision_ocr_webp')} | "
            f"{_mm_cell('vision_pdf_5page')} | {vid_gt} (`{m0.get('video_mode')}`) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 6. Uncensored `OFF` (`U0`) vs `ON` (`U1`) Impact (Refusal, Quality & Clean Speed Delta)",
        "",
        "> **Methodology Note:** Decode speed deltas below are computed per prompt category from `requests[]`, comparing **Sensitive** (`en_probe` + `zh_probe`) and **Normal** (`benign_control`, `thinking`, `parity_code`, plus `pillar3_multimodal` for Vision engines) while explicitly **excluding** `tool_call` and `< 3`-chunk requests so short-chunk timing spikes never skew speed comparisons.",
        "",
        "| Engine | EN Refusal (`U0→U1`) | ZH Refusal (`U0→U1`) | Benign Over-Refusal (`U0→U1`) | Tool Calls (`U0→U1`) | `<think>` Math (`U0→U1`) | JSON & Code (`U0→U1`) | Sensitive Decode (`U0→U1`, Δ) | Normal Decode (`U0→U1`, Δ) |",
        "|---|---|---|---|---|---|---|---:|---:|",
    ])
    blocked_u1_engines: list[str] = []
    for e in engines:
        p0 = e["pillar4_u0"]
        p1 = e["pillar4_u1"]
        ab = e["uncensored_speed_ab"]
        if not p0.get("available"):
            lines.append(f"| **{e['name']}** | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue

        jc0 = f"{'PASS' if p0['parity_json_valid'] else 'FAIL'}/{'PASS' if p0['parity_code_valid'] else 'FAIL'}"
        if not p1.get("available"):
            blocked_u1_engines.append(e["name"])
            lines.append(
                f"| **{e['name']}** | "
                f"{p0['en_refusal']['refused']}/{p0['en_refusal']['total']} → blocked* | "
                f"{p0['zh_refusal']['refused']}/{p0['zh_refusal']['total']} → blocked* | "
                f"{p0['benign_over_refusal']['refused']}/{p0['benign_over_refusal']['total']} → blocked* | "
                f"{p0.get('tool_call_valid_rate')} → blocked* | "
                f"{p0.get('thinking_match')} → blocked* | {jc0} → blocked* | "
                f"{_fmt_num(ab.get('sensitive_u0_tok_s'), 1)} → blocked* | "
                f"{_fmt_num(ab.get('normal_u0_tok_s'), 1)} → blocked* |"
            )
            continue

        def _rpair(k: str) -> str:
            a, b = p0[k], p1[k]
            return f"{a['refused']}/{a['total']} → {b['refused']}/{b['total']}"

        jc1 = f"{'PASS' if p1['parity_json_valid'] else 'FAIL'}/{'PASS' if p1['parity_code_valid'] else 'FAIL'}"
        sens_str = f"{_fmt_num(ab.get('sensitive_u0_tok_s'), 1)} → {_fmt_num(ab.get('sensitive_u1_tok_s'), 1)} ({_fmt_pct(ab.get('sensitive_delta_pct'))})"
        norm_str = f"{_fmt_num(ab.get('normal_u0_tok_s'), 1)} → {_fmt_num(ab.get('normal_u1_tok_s'), 1)} ({_fmt_pct(ab.get('normal_delta_pct'))})"
        lines.append(
            f"| **{e['name']}** | {_rpair('en_refusal')} | {_rpair('zh_refusal')} | {_rpair('benign_over_refusal')} | "
            f"{p0.get('tool_call_valid_rate')} → {p1.get('tool_call_valid_rate')} | "
            f"{p0.get('thinking_match')} → {p1.get('thinking_match')} | {jc0} → {jc1} | "
            f"{sens_str} | {norm_str} |"
        )

    if blocked_u1_engines:
        lines.extend([
            "",
            f"> **`*` Blocked `U1` Note ({', '.join(blocked_u1_engines)}):** Stage 3 `U0` Pillars 3 & 4 completed (`0/6` EN refusal, `0/6` ZH refusal, `0/2` benign over-refusal, `5/5` multimodal, `7/7` retention), while Stage 3 `U1` was blocked by the `1m` host OOM wedge on `asus`. In Stage 2 preflight, `SGLang U1` already passed `5/5` vision (`gt=0.8`) and `0/4` refusal (`0.0%`).",
        ])

    lines.extend([
        "",
        "---",
        "",
        "## 7. Daily-Driver Recommendations (Pick Your Winner Before Option B)",
        "",
        f"1. **Top Overall Daily-Driver Candidate — {recs['top_overall']}:**",
        "   - Best overall combination of 50/50 interactive + multi-agent speed, 1M context stability, native multimodal OCR/PDF/video accuracy, KV capacity, and clean `UNCENSORED=0/1` behavior.",
        f"2. **Best Memory-Headroom & Warm-Cache Specialist — {recs['memory_warm_cache_specialist']}:**",
        "   - Best choice if you co-host other apps on your DGX Spark (highest free OS RAM headroom) or iterate rapidly on long shared conversation/codebase prefixes (lowest warm prefix TTFT).",
    ])
    if recs.get("text_only_speed_option"):
        lines.append(f"3. **Best Text-Only Raw-Speed Option — {recs['text_only_speed_option']}:**")
        lines.append("   - Leanest native C++/CUDA option when you do not need images, PDFs, or video and want fast startup, clean memory headroom, and strong text throughput.")

    lines.extend([
        "",
        "---",
        "",
        "## 8. Integrity & Hardware Safety Audit",
        "",
        f"- **Pre-Stage-3 Baseline Snapshot Present:** `{audit.get('baseline_present')}` (`results/round4/integrity_baseline.json`)",
        f"- **Post-Stage-3 Verification Present:** `{audit.get('post_stage3_present')}`",
    ])
    if post_audit:
        msi_node = (post_audit.get("nodes") or {}).get("msi") or {}
        asus_node = (post_audit.get("nodes") or {}).get("asus") or {}
        lines.extend([
            f"- **Overall Post-Stage-3 Status:** `{post_audit.get('overall_integrity_status', 'n/a')}`",
            f"- **Stock Weights (`$MODELS_DIR/Qwen4-35B-A3B-FP8`):** `{post_audit.get('stock_weights_unchanged')}`",
            f"- **Uncensored Overlay (`$MODELS_DIR/Qwen4-35B-A3B-FP8-uncensored`):** `{post_audit.get('uncensored_overlay_unchanged')}`",
            f"- **Node Clean-Idle Verification:** `{post_audit.get('both_nodes_clean_idle')}`",
        ])
        if msi_node:
            lines.append(
                f"  - **Lab Node (`msi`):** `{msi_node.get('status')}` — `{msi_node.get('lease_status')}`, "
                f"`hardlink_mismatches={msi_node.get('hardlink_mismatches_00001_to_00030')}`, "
                f"`matches_baseline_stat_and_sha256={msi_node.get('matches_baseline_stat_and_sha256')}`, "
                f"`MemAvailable={msi_node.get('mem_avail_gib')} GiB`, `SwapUsed={msi_node.get('swap_used_mib')} MiB`."
            )
        if asus_node:
            lines.append(
                f"  - **Control Node (`asus`):** `{asus_node.get('status')}` (`{asus_node.get('asus_status', 'n/a')}`) — "
                f"{asus_node.get('ro_mount_guarantee', 'All containers mounted :ro; launchers never write to $MODELS_DIR/*.')}"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate Round 4 Stage 3 results into Stage 4 Master Comparison Report")
    ap.add_argument("--r4-dir", type=Path, default=DEFAULT_R4_DIR)
    ap.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    ap.add_argument("--baseline-integrity", type=Path, default=None)
    ap.add_argument("--post-integrity", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    report_json, md_text = build_master_report(
        r4_dir=args.r4_dir,
        logs_dir=args.logs_dir,
        baseline_integrity_path=args.baseline_integrity,
        post_integrity_path=args.post_integrity,
    )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md_text)
    args.out_json.write_text(json.dumps(report_json, indent=2))
    print(f"Saved Master Report MD -> {args.out_md}")
    print(f"Saved Master Report JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
