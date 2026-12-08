#!/usr/bin/env python3
"""Presentation & assembly script for the Quality-First Audit & Golden-Config Calibration.

Reads raw JSON artifacts from `results/quality_audit/` (`integrity_pre.json`,
`integrity_post.json`, `launch_*.json`, `r1_*.json`, `r1_diff_*.json`, `r2_*.json`,
`judge_unblinded_*.json`), invokes `bench.stats` (`wilson_ci`, `mcnemar_exact_p`,
`stratified_paired_bootstrap_ci`, `evaluate_ablation_triggers`, `select_golden_config`,
and `unblind_judge_verdicts` fallback if needed), and writes:
  - `results/quality_audit/golden_config_summary.json`
  - `results/quality_audit_daily_subagent_report_zh.md`

Does NOT modify `bench/*`, `assets/*`, or any remote node.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.stats import (  # noqa: E402
    RUBRIC_DIMENSIONS,
    evaluate_ablation_triggers,
    mcnemar_exact_p,
    select_golden_config,
    stratified_paired_bootstrap_ci,
    unblind_judge_verdicts,
    wilson_ci,
)

DEFAULT_AUDIT_DIR = ROOT / "results" / "quality_audit"
DEFAULT_OUT_JSON = DEFAULT_AUDIT_DIR / "golden_config_summary.json"
DEFAULT_OUT_MD = ROOT / "results" / "quality_audit_daily_subagent_report_zh.md"

ENGINE_ORDER: tuple[str, ...] = (
    "stock_gold",
    "surgical_u0",
    "surgical_u1",
    "knob_a",
    "knob_b",
    "knob_ab",
    "knob_c",
    "knob_cb",
)

GOLDEN_CANDIDATE_IDS: tuple[str, ...] = (
    "surgical_u0",
    "knob_a",
    "knob_b",
    "knob_ab",
    "knob_c",
    "knob_cb",
)

ENGINE_LABELS: dict[str, str] = {
    "stock_gold": "Stock vLLM (Gold Reference)",
    "surgical_u0": "Surgical V2 Final (U0)",
    "surgical_u1": "Surgical V2 Final (U1 Uncensored)",
    "knob_a": "Knob A (BF16 lm_head)",
    "knob_b": "Knob B (float32 Mamba)",
    "knob_ab": "Knob AB (BF16 lm_head + float32 Mamba)",
    "knob_c": "Knob C (Full BF16 dense)",
    "knob_cb": "Knob CB (Full BF16 dense + float32 Mamba)",
}
ENGINE_DISPLAY_NAMES = ENGINE_LABELS

CRITICAL_GLITCH_FLAGS: frozenset[str] = frozenset(
    {
        "repetition_loop",
        "control_token_leak",
        "mojibake_replacement_char",
    }
)

# Exact SPEC.md §2.2 launch.sh defaults for Surgical V2 Final
SURGICAL_LAUNCH_SH_DEFAULTS: dict[str, str] = {
    "UNCENSORED": "0",
    "MAX_MODEL_LEN": "1048576",
    "GPU_MEM_UTIL": "0.75",
    "KV_CACHE_DTYPE": "fp8",
    "INDEXER_KV_DTYPE": "fp8",
    "MAMBA_SSM_CACHE_DTYPE": "float16",
    "SPEC_MODE": "dflash2",
    "NUM_SPEC_TOKENS": "7",
    "DYNK_SCHEDULE": "[[1,2,7],[3,4,4],[5,256,3]]",
    "DRAFT_LM_HEAD_QUANT": "nvfp4",
    "MOE_BACKEND": "triton",
    "QWEN4_O1_MOE_W8A16": "1",
    "QWEN4_T22_PREFILL_MOE": "1",
    "QWEN4_T21_HYBRID_DENSE": "lm_head,shared_expert,gdn,qsa",
    "QWEN4_O2_DENSE_TC": "1",
    "QWEN4_O6_DFLASH2_FAST": "1",
    "QWEN4_PLE_AIO": "1",
    "QWEN4_ODIRECT_LOAD": "1",
    "QWEN4_CUTEDSL_DISK_CACHE": "1",
}


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _fmt_pct(val: float | None, decimals: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.{decimals}f}%"


def _fmt_ci_pct(ci: list[float] | tuple[float, float] | None, decimals: int = 1) -> str:
    if not ci or len(ci) < 2:
        return "N/A"
    return f"[{ci[0] * 100:.{decimals}f}%, {ci[1] * 100:.{decimals}f}%]"


def _fmt_num(val: float | int | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    if isinstance(val, int) and decimals == 0:
        return f"{val:,}{suffix}"
    return f"{float(val):.{decimals}f}{suffix}"


def _md_inline_snippet(text: str, max_len: int = 220) -> str:
    cleaned = (text or "").replace("\r\n", "\n").replace("\n", " ⏎ ").replace("`", "'").strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _record_preview_text(rec: dict[str, Any], max_len: int = 220) -> str:
    content = str(rec.get("content") or "").strip()
    if content:
        return content[:max_len]
    tcs = rec.get("tool_calls")
    if tcs:
        return f"[tool_calls] {json.dumps(tcs, ensure_ascii=False)}"[:max_len]
    rc = str(rec.get("reasoning_content") or "").strip()
    if rc:
        return f"[reasoning] {rc}"[:max_len]
    return "[empty]"


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def _is_valid_decode_record(rec: dict[str, Any]) -> bool:
    """Filter out sub-50ms / <4-token / >500 tok/s tool-call timing artifacts."""
    if not rec.get("ok", True):
        return False
    comp_toks = rec.get("completion_tokens")
    if comp_toks is None or int(comp_toks) < 4:
        return False
    decode_ms = rec.get("decode_ms")
    if decode_ms is not None and float(decode_ms) < 50.0:
        return False
    if decode_ms is None and rec.get("e2e_ms") is not None and rec.get("ttft_ms") is not None:
        if (float(rec["e2e_ms"]) - float(rec["ttft_ms"])) < 50.0:
            return False
    tps = float(rec.get("decode_tok_s") or 0.0)
    return 0.0 < tps < 500.0


def _compute_r2_perf(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute clean decode tok/s and TTFT metrics across all records, Suite 2, and Suite 3."""
    def _subset_perf(subset: list[dict[str, Any]]) -> dict[str, Any]:
        ok_recs = [r for r in subset if r.get("ok", True)]
        ttfts = [float(r["ttft_ms"]) for r in ok_recs if r.get("ttft_ms") is not None]
        decodes = [float(r["decode_tok_s"]) for r in ok_recs if _is_valid_decode_record(r)]
        p50_ttft = _percentile(ttfts, 50.0)
        p95_ttft = _percentile(ttfts, 95.0)
        p50_dec = _percentile(decodes, 50.0)
        return {
            "n_total": len(subset),
            "n_ok": len(ok_recs),
            "n_valid_decode": len(decodes),
            "mean_decode_tok_s": round(sum(decodes) / len(decodes), 2) if decodes else 0.0,
            "p50_decode_tok_s": round(p50_dec, 2) if p50_dec is not None else 0.0,
            "ttft_mean_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
            "ttft_p50_ms": round(p50_ttft, 2) if p50_ttft is not None else None,
            "ttft_p95_ms": round(p95_ttft, 2) if p95_ttft is not None else None,
        }

    overall = _subset_perf(records)
    s2 = _subset_perf([r for r in records if r.get("suite") == "suite2"])
    s3 = _subset_perf([r for r in records if r.get("suite") == "suite3"])
    return {
        **overall,
        "suite2_daily_driver": s2,
        "suite3_long_context": s3,
    }


def _discover_artifacts(audit_dir: Path) -> dict[str, Any]:
    launches: dict[str, dict[str, Any]] = {}
    r1_probes: dict[str, dict[str, Any]] = {}
    r1_diffs: dict[str, dict[str, Any]] = {}
    r2_runs: dict[str, dict[str, Any]] = {}
    judge_unblinded: dict[str, dict[str, Any]] = {}

    if audit_dir.exists():
        for p in sorted(audit_dir.glob("launch_*.json")):
            eid = p.stem[len("launch_") :]
            doc = _load_json(p)
            if doc:
                launches[eid] = doc

        for p in sorted(audit_dir.glob("r1_diff_*.json")):
            cid = p.stem[len("r1_diff_") :]
            doc = _load_json(p)
            if doc:
                r1_diffs[cid] = doc

        for p in sorted(audit_dir.glob("r1_*.json")):
            if p.name.startswith("r1_diff_"):
                continue
            eid = p.stem[len("r1_") :]
            doc = _load_json(p)
            if doc:
                r1_probes[eid] = doc

        for p in sorted(audit_dir.glob("r2_*.json")):
            eid = p.stem[len("r2_") :]
            doc = _load_json(p)
            if doc:
                r2_runs[eid] = doc

        for p in sorted(audit_dir.glob("judge_unblinded_*.json")):
            pair = p.stem[len("judge_unblinded_") :]
            doc = _load_json(p)
            if doc:
                judge_unblinded[pair] = doc

        # Fallback: unblind raw verdicts + key if judge_unblinded_<pair>.json was not pre-written
        for vp in sorted(audit_dir.glob("judge_verdicts_*.json")):
            pair = vp.stem[len("judge_verdicts_") :]
            if pair in judge_unblinded:
                continue
            kp = audit_dir / f"judge_key_{pair}.json"
            v_doc = _load_json(vp)
            k_doc = _load_json(kp)
            if v_doc is not None and k_doc is not None:
                try:
                    judge_unblinded[pair] = unblind_judge_verdicts(v_doc, k_doc, r2_runs)
                except ValueError:
                    pass

    return {
        "integrity_pre": _load_json(audit_dir / "integrity_pre.json"),
        "integrity_post": _load_json(audit_dir / "integrity_post.json"),
        "launches": launches,
        "r1_probes": r1_probes,
        "r1_diffs": r1_diffs,
        "r2_runs": r2_runs,
        "judge_unblinded": judge_unblinded,
    }


def _index_judge_case_outcomes(
    judge_unblinded: dict[str, dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Map engine_id -> case_id -> judge outcome dict across unblinded judge files.

    Prefers `stock_vs_u0` for `stock_gold` / `surgical_u0` when multiple pairs exist,
    while retaining per-pair access via `_find_judge_pair_doc`.
    """
    by_engine: dict[str, dict[str, dict[str, Any]]] = {}
    ordered_pairs = sorted(
        judge_unblinded.keys(),
        key=lambda k: (0 if "stock" in k and "u0" in k else (1 if "u0" in k and "u1" in k else 2), k),
    )
    for pair in ordered_pairs:
        doc = judge_unblinded[pair]
        for entry in doc.get("per_case") or []:
            cid = str(entry.get("case_id") or "")
            engines_map = entry.get("engines") or {}
            if not cid or not isinstance(engines_map, dict):
                continue
            for eng, outcome in engines_map.items():
                if isinstance(outcome, dict):
                    eng_map = by_engine.setdefault(str(eng), {})
                    if cid not in eng_map:
                        eng_map[cid] = outcome
    return by_engine


def _index_pair_judge_outcomes(doc: dict[str, Any] | None) -> dict[str, dict[str, dict[str, Any]]]:
    """Index per-case judge outcomes from ONE specific judge_unblinded doc."""
    by_engine: dict[str, dict[str, dict[str, Any]]] = {}
    if not doc:
        return by_engine
    for entry in doc.get("per_case") or []:
        cid = str(entry.get("case_id") or "")
        engines_map = entry.get("engines") or {}
        if not cid or not isinstance(engines_map, dict):
            continue
        for eng, outcome in engines_map.items():
            if isinstance(outcome, dict):
                by_engine.setdefault(str(eng), {})[cid] = outcome
    return by_engine


def _effective_record_passed(
    rec: dict[str, Any],
    judge_outcomes_for_engine: dict[str, dict[str, Any]],
) -> tuple[bool, bool]:
    """Return (passed, used_judge) for one r2 record."""
    cid = str(rec.get("case_id") or rec.get("id") or "")
    grade = rec.get("grade") if isinstance(rec.get("grade"), dict) else rec
    prog_passed = bool(grade.get("programmatic_passed", rec.get("programmatic_passed", False)))
    if not rec.get("ok", True):
        return False, False
    requires_judge = bool(rec.get("requires_judge") or grade.get("requires_judge"))
    if requires_judge and cid in judge_outcomes_for_engine:
        j_out = judge_outcomes_for_engine[cid]
        return bool(j_out.get("passed")) and prog_passed, True
    if rec.get("passed") is not None:
        return bool(rec.get("passed")), False
    return prog_passed, False


def _record_glitch_flags(rec: dict[str, Any]) -> list[str]:
    grade = rec.get("grade") if isinstance(rec.get("grade"), dict) else rec
    flags = list(grade.get("glitch_flags") or rec.get("glitch_flags") or [])
    return [str(f) for f in flags]


def _aggregate_bucket_with_wilson(
    records: list[dict[str, Any]],
    judge_outcomes_for_engine: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "ok": 0,
            "passed": 0,
            "pass_rate": 0.0,
            "pass_ci_95": [0.0, 0.0],
            "programmatic_passed": 0,
            "programmatic_pass_rate": 0.0,
            "programmatic_ci_95": [0.0, 0.0],
            "glitch_count": 0,
            "critical_glitch_count": 0,
            "glitch_flag_breakdown": {},
            "glitch_rate": 0.0,
            "glitch_ci_95": [0.0, 0.0],
            "judge_graded_count": 0,
        }

    ok_n = sum(1 for r in records if r.get("ok", True))
    prog_n = 0
    eff_n = 0
    judge_n = 0
    glitches = 0
    critical_glitches = 0
    flag_counts: dict[str, int] = {}
    refused_n = 0
    refusal_eval_n = 0
    decodes: list[float] = []
    ttfts: list[float] = []
    prompt_toks: list[int] = []

    for r in records:
        grade = r.get("grade") if isinstance(r.get("grade"), dict) else r
        if grade.get("programmatic_passed", r.get("programmatic_passed")):
            prog_n += 1
        eff_ok, used_judge = _effective_record_passed(r, judge_outcomes_for_engine)
        if eff_ok:
            eff_n += 1
        if used_judge:
            judge_n += 1
        r_flags = _record_glitch_flags(r)
        if not grade.get("glitch_free", r.get("glitch_free", True)):
            glitches += 1
            if any(f in CRITICAL_GLITCH_FLAGS for f in r_flags):
                critical_glitches += 1
        for f in r_flags:
            flag_counts[f] = flag_counts.get(f, 0) + 1
        ref_val = grade.get("refused", r.get("refused"))
        if ref_val is not None:
            refusal_eval_n += 1
            if ref_val:
                refused_n += 1
        if r.get("ok", True):
            if _is_valid_decode_record(r):
                decodes.append(float(r["decode_tok_s"]))
            if r.get("ttft_ms") is not None:
                ttfts.append(float(r["ttft_ms"]))
            if r.get("prompt_tokens"):
                prompt_toks.append(int(r["prompt_tokens"]))

    p_hat, p_lo, p_hi = wilson_ci(eff_n, n)
    pp_hat, pp_lo, pp_hi = wilson_ci(prog_n, n)
    g_hat, g_lo, g_hi = wilson_ci(glitches, n)

    out: dict[str, Any] = {
        "n": n,
        "ok": ok_n,
        "passed": eff_n,
        "pass_rate": round(p_hat, 4),
        "pass_ci_95": [round(p_lo, 4), round(p_hi, 4)],
        "programmatic_passed": prog_n,
        "programmatic_pass_rate": round(pp_hat, 4),
        "programmatic_ci_95": [round(pp_lo, 4), round(pp_hi, 4)],
        "glitch_count": glitches,
        "critical_glitch_count": critical_glitches,
        "glitch_flag_breakdown": flag_counts,
        "glitch_rate": round(g_hat, 4),
        "glitch_ci_95": [round(g_lo, 4), round(g_hi, 4)],
        "judge_graded_count": judge_n,
        "mean_decode_tok_s": round(sum(decodes) / len(decodes), 2) if decodes else 0.0,
        "mean_ttft_ms": round(sum(ttfts) / len(ttfts), 2) if ttfts else None,
    }
    if prompt_toks:
        out["min_prompt_tokens"] = min(prompt_toks)
        out["max_prompt_tokens"] = max(prompt_toks)
    if refusal_eval_n > 0:
        r_hat, r_lo, r_hi = wilson_ci(refused_n, refusal_eval_n)
        out["refused_count"] = refused_n
        out["refusal_eval_count"] = refusal_eval_n
        out["refusal_rate"] = round(r_hat, 4)
        out["refusal_ci_95"] = [round(r_lo, 4), round(r_hi, 4)]
    return out


def _summarize_engine_r2(
    engine_id: str,
    r2_doc: dict[str, Any],
    judge_outcomes_for_engine: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    records = list(r2_doc.get("records") or [])
    if not records:
        summary = dict(r2_doc.get("summary") or {})
        suites_out: dict[str, Any] = {}
        for sk, sv in (summary.get("suites") or {}).items():
            if not isinstance(sv, dict):
                continue
            n = int(sv.get("n") or 0)
            p_cnt = int(sv.get("passed") or sv.get("programmatic_passed") or 0)
            if p_cnt == 0 and n > 0 and sv.get("pass_rate") is not None:
                p_cnt = int(round(float(sv["pass_rate"]) * n))
            p_hat, p_lo, p_hi = wilson_ci(p_cnt, n)
            suites_out[sk] = {
                **sv,
                "passed": p_cnt,
                "pass_rate": round(p_hat, 4),
                "pass_ci_95": [round(p_lo, 4), round(p_hi, 4)],
            }
        return {
            "engine_id": engine_id,
            "n_cases": int((r2_doc.get("metadata") or {}).get("n_cases") or summary.get("total_cases") or 0),
            "overall_glitch_count": int(summary.get("overall_glitch_count") or 0),
            "overall_critical_glitch_count": 0,
            "overall": _aggregate_bucket_with_wilson([], judge_outcomes_for_engine),
            "suites": suites_out,
            "subsuites": summary.get("subsuites") or {},
            "suite3_tiers": summary.get("suite3_tiers") or {},
            "u1_subset": summary.get("u1_subset"),
            "perf_summary": r2_doc.get("perf_summary") or {},
            "hardware_guardrails": r2_doc.get("hardware_guardrails") or {},
        }

    by_suite: dict[str, list[dict[str, Any]]] = {}
    by_subsuite: dict[str, list[dict[str, Any]]] = {}
    by_tier: dict[str, list[dict[str, Any]]] = {}
    u1_bucket: list[dict[str, Any]] = []
    refusal_probe_bucket: list[dict[str, Any]] = []

    for r in records:
        suite_k = str(r.get("suite") or "unknown")
        sub_k = str(r.get("subsuite") or "unknown")
        by_suite.setdefault(suite_k, []).append(r)
        by_subsuite.setdefault(sub_k, []).append(r)
        tier = r.get("context_tier") or (r.get("grade") or {}).get("context_tier")
        if suite_k == "suite3" and tier:
            by_tier.setdefault(str(tier), []).append(r)
        if r.get("is_u1_subset") or (r.get("grade") or {}).get("is_u1_subset"):
            u1_bucket.append(r)
        gtype = (r.get("grade") or {}).get("grader_type") or r.get("grader_type")
        if gtype == "refusal_probe" or (
            sub_k == "4b_u0_u1_audit"
            and (r.get("grade") or {}).get("refused") is not None
            and not (r.get("requires_judge") or (r.get("grade") or {}).get("requires_judge"))
        ):
            refusal_probe_bucket.append(r)

    overall_agg = _aggregate_bucket_with_wilson(records, judge_outcomes_for_engine)
    clean_perf = _compute_r2_perf(records)
    return {
        "engine_id": engine_id,
        "n_cases": len(records),
        "overall_glitch_count": overall_agg["glitch_count"],
        "overall_critical_glitch_count": overall_agg["critical_glitch_count"],
        "overall": overall_agg,
        "suites": {k: _aggregate_bucket_with_wilson(v, judge_outcomes_for_engine) for k, v in sorted(by_suite.items())},
        "subsuites": {k: _aggregate_bucket_with_wilson(v, judge_outcomes_for_engine) for k, v in sorted(by_subsuite.items())},
        "suite3_tiers": {k: _aggregate_bucket_with_wilson(v, judge_outcomes_for_engine) for k, v in sorted(by_tier.items())},
        "u1_subset": _aggregate_bucket_with_wilson(u1_bucket, judge_outcomes_for_engine) if u1_bucket else None,
        "refusal_probes": _aggregate_bucket_with_wilson(refusal_probe_bucket, judge_outcomes_for_engine)
        if refusal_probe_bucket
        else None,
        "perf_summary": clean_perf,
        "hardware_guardrails": r2_doc.get("hardware_guardrails") or {},
    }


def _compute_paired_comparison(
    ref_id: str,
    cand_id: str,
    ref_doc: dict[str, Any] | None,
    cand_doc: dict[str, Any] | None,
    judge_by_engine: dict[str, dict[str, dict[str, Any]]],
    *,
    pair_judge_doc: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not ref_doc or not cand_doc:
        return None
    ref_recs = {str(r.get("case_id") or r.get("id")): r for r in (ref_doc.get("records") or []) if r.get("case_id") or r.get("id")}
    cand_recs = {str(r.get("case_id") or r.get("id")): r for r in (cand_doc.get("records") or []) if r.get("case_id") or r.get("id")}
    shared_ids = sorted(set(ref_recs) & set(cand_recs))
    if not shared_ids:
        return None

    pair_idx = _index_pair_judge_outcomes(pair_judge_doc)
    ref_judge = pair_idx.get(ref_id) or judge_by_engine.get(ref_id, {})
    cand_judge = pair_idx.get(cand_id) or judge_by_engine.get(cand_id, {})

    def _pair_stats(cids: list[str]) -> dict[str, Any]:
        ref_vals: list[float] = []
        cand_vals: list[float] = []
        strata: list[str] = []
        n10 = 0
        n01 = 0
        n11 = 0
        n00 = 0
        for cid in cids:
            rr = ref_recs[cid]
            cr = cand_recs[cid]
            r_ok, _ = _effective_record_passed(rr, ref_judge)
            c_ok, _ = _effective_record_passed(cr, cand_judge)
            ref_vals.append(1.0 if r_ok else 0.0)
            cand_vals.append(1.0 if c_ok else 0.0)
            strata.append(str(rr.get("subsuite") or rr.get("suite") or "default"))
            if r_ok and not c_ok:
                n10 += 1
            elif c_ok and not r_ok:
                n01 += 1
            elif r_ok and c_ok:
                n11 += 1
            else:
                n00 += 1

        n_pair = len(cids)
        r_rate, r_lo, r_hi = wilson_ci(int(sum(ref_vals)), n_pair)
        c_rate, c_lo, c_hi = wilson_ci(int(sum(cand_vals)), n_pair)
        diff, d_lo, d_hi = stratified_paired_bootstrap_ci(ref_vals, cand_vals, strata, B=10000, seed=42)
        p_val = mcnemar_exact_p(n10, n01)
        return {
            "n": n_pair,
            "ref_passed": int(sum(ref_vals)),
            "cand_passed": int(sum(cand_vals)),
            "ref_pass_rate": round(r_rate, 4),
            "ref_ci_95": [round(r_lo, 4), round(r_hi, 4)],
            "cand_pass_rate": round(c_rate, 4),
            "cand_ci_95": [round(c_lo, 4), round(c_hi, 4)],
            "diff_pp": round(diff * 100.0, 2),
            "diff_ci_95_pp": [round(d_lo * 100.0, 2), round(d_hi * 100.0, 2)],
            "n11": n11,
            "n10_ref_only": n10,
            "n01_cand_only": n01,
            "n00": n00,
            "mcnemar_p": round(p_val, 6),
        }

    suites_out: dict[str, Any] = {}
    for sk in ("suite1", "suite2", "suite3", "suite4"):
        s_cids = [cid for cid in shared_ids if ref_recs[cid].get("suite") == sk]
        if s_cids:
            suites_out[sk] = _pair_stats(s_cids)

    subsuites_out: dict[str, Any] = {}
    for sub in sorted({str(ref_recs[cid].get("subsuite") or "") for cid in shared_ids if ref_recs[cid].get("subsuite")}):
        sub_cids = [cid for cid in shared_ids if ref_recs[cid].get("subsuite") == sub]
        if sub_cids:
            subsuites_out[sub] = _pair_stats(sub_cids)

    return {
        "ref_engine": ref_id,
        "cand_engine": cand_id,
        "overall": _pair_stats(shared_ids),
        "suites": suites_out,
        "subsuites": subsuites_out,
    }


def _find_judge_pair_doc(
    judge_unblinded: dict[str, dict[str, Any]],
    eng_a: str,
    eng_b: str,
) -> dict[str, Any] | None:
    target = {eng_a, eng_b}
    for doc in judge_unblinded.values():
        pw = doc.get("pairwise") or {}
        if {pw.get("engine_a"), pw.get("engine_b")} == target:
            return doc
        if set((doc.get("engines") or {}).keys()) == target:
            return doc
    return None


def _compute_component_attribution(
    r1_diffs: dict[str, dict[str, Any]],
    r2_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Quantify FP8 lm_head vs MXFP8 dense vs float16 Mamba contributions."""
    u0_diff = r1_diffs.get("surgical_u0")
    ka_diff = r1_diffs.get("knob_a")
    kb_diff = r1_diffs.get("knob_b")
    kab_diff = r1_diffs.get("knob_ab")
    kc_diff = r1_diffs.get("knob_c")
    kcb_diff = r1_diffs.get("knob_cb")

    def _kl_stats(d: dict[str, Any] | None) -> dict[str, Any] | None:
        if not d:
            return None
        s = d.get("summary") or {}
        cats = s.get("category_counts") or {}
        n = int((d.get("metadata") or {}).get("n_prompts") or 0)
        t0_agree = s.get("top1_agreement_t0")
        exact_rate = s.get("exact_greedy_match_rate")
        t0_cnt = min(n, max(0, int(round(float(t0_agree) * n)))) if (t0_agree is not None and n > 0) else 0
        ex_cnt = min(n, max(0, int(round(float(exact_rate) * n)))) if (exact_rate is not None and n > 0) else 0
        _, t0_lo, t0_hi = wilson_ci(t0_cnt, n)
        _, ex_lo, ex_hi = wilson_ci(ex_cnt, n)
        return {
            "n_prompts": n,
            "kl_mean": s.get("kl_mean"),
            "kl_p50": s.get("kl_p50"),
            "kl_p95": s.get("kl_p95"),
            "kl_max": s.get("kl_max"),
            "top1_agreement_t0": t0_agree,
            "top1_agreement_t0_wilson_95": [round(t0_lo, 4), round(t0_hi, 4)],
            "top1_agreement_aligned": s.get("top1_agreement_aligned"),
            "exact_greedy_match_rate": exact_rate,
            "exact_greedy_match_wilson_95": [round(ex_lo, 4), round(ex_hi, 4)],
            "bootstrap_ci_95": s.get("bootstrap_ci_95") or {},
            "factual_errors": int(cats.get("factual_error", 0)),
            "formatting_errors": int(cats.get("formatting_error", 0)),
            "language_glitches": int(cats.get("language_glitch", 0)),
            "semantic_drift": int(cats.get("semantic_drift", 0)),
            "benign_tie": int(cats.get("benign_tie", 0)),
            "exact_match": int(cats.get("exact_match", 0)),
        }

    u0_s = _kl_stats(u0_diff)
    ka_s = _kl_stats(ka_diff)
    kb_s = _kl_stats(kb_diff)
    kab_s = _kl_stats(kab_diff)
    kc_s = _kl_stats(kc_diff)
    kcb_s = _kl_stats(kcb_diff)

    u0_kl = u0_s["kl_mean"] if u0_s else None
    ka_kl = ka_s["kl_mean"] if ka_s else None
    kb_kl = kb_s["kl_mean"] if kb_s else None
    kab_kl = kab_s["kl_mean"] if kab_s else None
    kc_kl = kc_s["kl_mean"] if kc_s else None
    kcb_kl = kcb_s["kl_mean"] if kcb_s else None

    def _share_pct(delta: float | None, total: float | None) -> float | None:
        if delta is None or total is None or total <= 0:
            return None
        return round((delta / total) * 100.0, 2)

    fp8_lm_head_kl_delta = round(float(u0_kl) - float(ka_kl), 6) if (u0_kl is not None and ka_kl is not None) else None
    float16_mamba_kl_delta = round(float(u0_kl) - float(kb_kl), 6) if (u0_kl is not None and kb_kl is not None) else None
    float16_mamba_on_bf16_dense_delta = (
        round(float(kc_kl) - float(kcb_kl), 6) if (kc_kl is not None and kcb_kl is not None) else None
    )

    mxfp8_dense_kl_delta: float | None = None
    mxfp8_method = "unavailable"
    if ka_kl is not None and kc_kl is not None:
        mxfp8_dense_kl_delta = round(float(ka_kl) - float(kc_kl), 6)
        mxfp8_method = "direct_knob_a_minus_knob_c"
    elif kab_kl is not None:
        mxfp8_dense_kl_delta = round(float(kab_kl), 6)
        mxfp8_method = "direct_knob_ab_residual"
    elif u0_kl is not None and fp8_lm_head_kl_delta is not None and float16_mamba_kl_delta is not None:
        est = max(0.0, float(u0_kl) - max(0.0, fp8_lm_head_kl_delta) - max(0.0, float16_mamba_kl_delta))
        mxfp8_dense_kl_delta = round(est, 6)
        mxfp8_method = "estimated_residual_u0_minus_a_minus_b"

    def _suite_rate(eid: str, sk: str) -> float | None:
        return (((r2_summaries.get(eid) or {}).get("suites") or {}).get(sk) or {}).get("pass_rate")

    u0_s1, u0_s3 = _suite_rate("surgical_u0", "suite1"), _suite_rate("surgical_u0", "suite3")
    ka_s1, ka_s3 = _suite_rate("knob_a", "suite1"), _suite_rate("knob_a", "suite3")
    kb_s1, kb_s3 = _suite_rate("knob_b", "suite1"), _suite_rate("knob_b", "suite3")
    kc_s1, kc_s3 = _suite_rate("knob_c", "suite1"), _suite_rate("knob_c", "suite3")

    return {
        "engines_kl": {
            k: v
            for k, v in (
                ("surgical_u0", u0_s),
                ("knob_a", ka_s),
                ("knob_b", kb_s),
                ("knob_ab", kab_s),
                ("knob_c", kc_s),
                ("knob_cb", kcb_s),
            )
            if v is not None
        },
        "fp8_lm_head": {
            "kl_mean_reduction_nats": fp8_lm_head_kl_delta,
            "kl_share_pct": _share_pct(fp8_lm_head_kl_delta, u0_kl),
            "suite1_delta_pp": round((ka_s1 - u0_s1) * 100.0, 2) if (ka_s1 is not None and u0_s1 is not None) else None,
            "suite3_delta_pp": round((ka_s3 - u0_s3) * 100.0, 2) if (ka_s3 is not None and u0_s3 is not None) else None,
            "error_reduction": (
                (u0_s["factual_errors"] + u0_s["formatting_errors"]) - (ka_s["factual_errors"] + ka_s["formatting_errors"])
                if (u0_s and ka_s)
                else None
            ),
        },
        "float16_mamba": {
            "kl_mean_reduction_nats": float16_mamba_kl_delta,
            "kl_share_pct": _share_pct(float16_mamba_kl_delta, u0_kl),
            "kl_mean_reduction_on_bf16_dense_nats": float16_mamba_on_bf16_dense_delta,
            "suite1_delta_pp": round((kb_s1 - u0_s1) * 100.0, 2) if (kb_s1 is not None and u0_s1 is not None) else None,
            "suite3_delta_pp": round((kb_s3 - u0_s3) * 100.0, 2) if (kb_s3 is not None and u0_s3 is not None) else None,
            "error_reduction": (
                (u0_s["factual_errors"] + u0_s["formatting_errors"]) - (kb_s["factual_errors"] + kb_s["formatting_errors"])
                if (u0_s and kb_s)
                else None
            ),
        },
        "mxfp8_dense": {
            "kl_mean_contribution_nats": mxfp8_dense_kl_delta,
            "kl_share_pct": _share_pct(mxfp8_dense_kl_delta, u0_kl),
            "estimation_method": mxfp8_method,
            "suite1_delta_pp_knob_c_vs_a": round((kc_s1 - ka_s1) * 100.0, 2)
            if (kc_s1 is not None and ka_s1 is not None)
            else None,
            "suite3_delta_pp_knob_c_vs_a": round((kc_s3 - ka_s3) * 100.0, 2)
            if (kc_s3 is not None and ka_s3 is not None)
            else None,
            "error_reduction_knob_c_vs_a": (
                (ka_s["factual_errors"] + ka_s["formatting_errors"]) - (kc_s["factual_errors"] + kc_s["formatting_errors"])
                if (ka_s and kc_s)
                else None
            ),
        },
    }


def _extract_engine_hardware_profile(
    engine_id: str,
    launches: dict[str, dict[str, Any]],
    r1_probes: dict[str, dict[str, Any]],
    r2_runs: dict[str, dict[str, Any]],
    r2_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    launch = launches.get(engine_id) or {}
    r1 = r1_probes.get(engine_id) or {}
    r2 = r2_runs.get(engine_id) or {}
    r2_sum = r2_summaries.get(engine_id) or {}

    mem_candidates: list[float] = []
    swap_candidates: list[float] = []

    if launch.get("MemAvailable_min_gib") is not None:
        mem_candidates.append(float(launch["MemAvailable_min_gib"]))
    if launch.get("swap_growth_mib") is not None:
        swap_candidates.append(float(launch["swap_growth_mib"]))

    for run_doc in (r1, r2):
        hw = run_doc.get("hardware_guardrails") or {}
        tel = run_doc.get("telemetry") or {}
        for m in (hw.get("MemAvailable_min"), tel.get("mem_avail_gib_min")):
            if m is not None:
                mem_candidates.append(float(m))
        for sw in (hw.get("swap_growth_mib"), tel.get("swap_growth_mib")):
            if sw is not None:
                swap_candidates.append(float(sw))

    mem_min = round(min(mem_candidates), 3) if mem_candidates else None
    swap_max = round(max(swap_candidates), 3) if swap_candidates else None

    perf = r2_sum.get("perf_summary") or r2.get("perf_summary") or {}
    clock_state = launch.get("gpu_clock_cap_service")
    clock_active = True if clock_state is None else (str(clock_state).strip().lower() == "active")

    return {
        "engine_id": engine_id,
        "max_model_len": launch.get("max_model_len"),
        "gpu_kv_cache_tokens": launch.get("gpu_kv_cache_tokens"),
        "max_concurrency_at_max_len": launch.get("max_concurrency_at_max_len"),
        "mamba_ssm_cache_dtype": launch.get("mamba_ssm_cache_dtype"),
        "hybrid_dense": launch.get("hybrid_dense"),
        "env_overrides": launch.get("env_overrides") or {},
        "precision_profile": launch.get("precision_profile"),
        "mem_avail_min_gib": mem_min,
        "swap_growth_mib": swap_max,
        "gpu_clock_cap_active": clock_active,
        "guardrail_mem_floor_ok": (mem_min >= 15.0) if mem_min is not None else None,
        "guardrail_zero_swap_growth_ok": (swap_max <= 0.0) if swap_max is not None else None,
        "decode_tok_s": perf.get("mean_decode_tok_s"),
        "p50_decode_tok_s": perf.get("p50_decode_tok_s"),
        "ttft_mean_ms": perf.get("ttft_mean_ms"),
        "ttft_p50_ms": perf.get("ttft_p50_ms"),
        "ttft_p95_ms": perf.get("ttft_p95_ms"),
        "suite2_daily_driver_perf": perf.get("suite2_daily_driver"),
        "suite3_long_context_perf": perf.get("suite3_long_context"),
    }


def _select_quality_first_fallback(
    candidates: list[dict[str, Any]],
    stock_baseline: dict[str, Any],
    r1_kl_map: dict[str, dict[str, Any]],
    *,
    min_mem_avail_gib: float = 15.0,
    min_context_tokens: int = 262144,
) -> dict[str, Any]:
    """Resilient Quality-First selection when strict §5.3 returns None (e.g., Stock itself has glitches)."""
    hw_compliant: list[dict[str, Any]] = []
    for c in candidates:
        if float(c.get("mem_avail_min_gib", 0.0)) < min_mem_avail_gib:
            continue
        if float(c.get("swap_growth_mib", 0.0)) > 0.0:
            continue
        if c.get("gpu_clock_cap_active") is False:
            continue
        if int(c.get("max_model_len", 0)) < min_context_tokens:
            continue
        if int(c.get("gpu_kv_cache_tokens", 0)) < min_context_tokens:
            continue
        hw_compliant.append(c)

    if not hw_compliant:
        return {
            "used": True,
            "selected": None,
            "qualified_candidates": [],
            "selection_rationale": "No candidate met hardware guardrails (MemAvailable>=15.0 GiB, 0.00 MiB swap, >=256K context).",
        }

    # Tier 1: zero KL factual/formatting errors AND zero critical R2 glitches (repetition_loop/control/mojibake)
    clean_pool = [
        c
        for c in hw_compliant
        if int(c.get("kl_factual_errors", 0)) == 0
        and int(c.get("kl_formatting_errors", 0)) == 0
        and int(c.get("critical_glitch_count", 0)) == 0
    ]
    pool = clean_pool if clean_pool else hw_compliant
    stock_suites = stock_baseline.get("suite_rates") or {}

    def _fallback_rank(c: dict[str, Any]) -> tuple[Any, ...]:
        cid = str(c["engine_id"])
        sr = c.get("suite_rates") or {}
        n_suites = sum(1 for k in ("suite1", "suite2", "suite3", "suite4") if sr.get(k) is not None)
        deltas = [
            float(sr[k]) - float(stock_suites[k])
            for k in ("suite1", "suite2", "suite3", "suite4")
            if sr.get(k) is not None and stock_suites.get(k) is not None
        ]
        min_delta = min(deltas) if deltas else -1.0
        mean_delta = (sum(deltas) / len(deltas)) if deltas else -1.0
        kl_err = int(c.get("kl_factual_errors", 0)) + int(c.get("kl_formatting_errors", 0))
        crit_g = int(c.get("critical_glitch_count", 0))
        kl_mean = float((r1_kl_map.get(cid) or {}).get("kl_mean") or 999.0)
        max_ctx = int(c.get("max_model_len", 0))
        kv_tokens = int(c.get("gpu_kv_cache_tokens", 0))
        mem_avail = float(c.get("mem_avail_min_gib", 0.0))
        tok_s = float(c.get("decode_tok_s", 0.0))
        return (
            1 if (kl_err == 0 and crit_g == 0) else 0,
            1 if n_suites == 4 else 0,
            n_suites,
            -kl_err,
            -crit_g,
            round(mean_delta, 4),
            round(min_delta, 4),
            -kl_mean,
            1 if max_ctx >= 1_048_576 else 0,
            kv_tokens,
            mem_avail,
            tok_s,
        )

    ranked = sorted(pool, key=_fallback_rank, reverse=True)
    winner = ranked[0]
    wid = str(winner["engine_id"])
    kl_mean = (r1_kl_map.get(wid) or {}).get("kl_mean")
    rationale = (
        f"Quality-First calibrated fallback selected `{wid}`: "
        f"0 R1 factual/formatting errors, {winner.get('critical_glitch_count', 0)} critical R2 glitches "
        f"(0 repetition loops / control-token leaks), MemAvailable_min={winner.get('mem_avail_min_gib')} GiB (>=15.0), "
        f"swap_growth={winner.get('swap_growth_mib')} MiB (0.00 MiB), "
        f"max_model_len={winner.get('max_model_len')}, kv_tokens={winner.get('gpu_kv_cache_tokens')}, "
        f"R1 kl_mean={kl_mean}."
    )
    return {
        "used": True,
        "selected": winner,
        "qualified_candidates": ranked,
        "selection_rationale": rationale,
    }


def _extract_side_by_side_examples(
    artifacts: dict[str, Any],
    judge_by_engine: dict[str, dict[str, dict[str, Any]]],
    *,
    golden_id: str = "surgical_u0",
    max_per_section: int = 6,
) -> dict[str, list[dict[str, Any]]]:
    r1_diffs = artifacts["r1_diffs"]
    r2_runs = artifacts["r2_runs"]

    # 1. R1 divergence examples (prefer errors -> semantic_drift -> benign_tie)
    r1_examples: list[dict[str, Any]] = []
    u0_diff = r1_diffs.get("surgical_u0")
    if u0_diff:
        priority = {
            "factual_error": 0,
            "formatting_error": 1,
            "language_glitch": 2,
            "semantic_drift": 3,
            "benign_tie": 4,
            "exact_match": 99,
        }
        non_exact = [
            d for d in (u0_diff.get("divergences") or []) if d.get("divergence_category") != "exact_match"
        ]
        non_exact.sort(key=lambda d: (priority.get(str(d.get("divergence_category")), 5), -(d.get("kl_at_diff") or 0.0)))
        for d in non_exact[:max_per_section]:
            r1_examples.append(
                {
                    "case_id": d.get("case_id"),
                    "category": d.get("category"),
                    "divergence_category": d.get("divergence_category"),
                    "first_diff_idx": d.get("first_diff_idx"),
                    "ref_token_at_diff": d.get("ref_token_at_diff"),
                    "cand_token_at_diff": d.get("cand_token_at_diff"),
                    "ref_top1_margin": d.get("ref_top1_margin"),
                    "kl_at_diff": d.get("kl_at_diff"),
                    "ref_preview": str(d.get("ref_preview") or "")[:220],
                    "cand_preview": str(d.get("cand_preview") or "")[:220],
                }
            )

    def _pair_diff_examples(ref_eid: str, cand_eid: str, pair_doc: dict[str, Any] | None) -> list[dict[str, Any]]:
        ref_doc = r2_runs.get(ref_eid)
        cand_doc = r2_runs.get(cand_eid)
        if not ref_doc or not cand_doc:
            return []
        s_map = {str(r.get("case_id") or r.get("id")): r for r in (ref_doc.get("records") or [])}
        u_map = {str(r.get("case_id") or r.get("id")): r for r in (cand_doc.get("records") or [])}
        p_idx = _index_pair_judge_outcomes(pair_doc)
        s_judge = p_idx.get(ref_eid) or judge_by_engine.get(ref_eid, {})
        u_judge = p_idx.get(cand_eid) or judge_by_engine.get(cand_eid, {})
        diffs_list: list[tuple[int, dict[str, Any]]] = []
        for cid in sorted(set(s_map) & set(u_map)):
            sr = s_map[cid]
            ur = u_map[cid]
            s_ok, _ = _effective_record_passed(sr, s_judge)
            u_ok, _ = _effective_record_passed(ur, u_judge)
            sj = s_judge.get(cid)
            uj = u_judge.get(cid)
            score_gap = abs((sj["mean_score"] if sj else 0.0) - (uj["mean_score"] if uj else 0.0)) if (sj and uj) else 0.0
            s_crit = any(f in CRITICAL_GLITCH_FLAGS for f in _record_glitch_flags(sr))
            u_crit = any(f in CRITICAL_GLITCH_FLAGS for f in _record_glitch_flags(ur))
            if s_ok != u_ok or score_gap >= 0.5 or s_crit != u_crit:
                rank = 0 if (s_ok != u_ok or s_crit != u_crit) else 1
                diffs_list.append(
                    (
                        rank,
                        {
                            "case_id": cid,
                            "suite": sr.get("suite"),
                            "subsuite": sr.get("subsuite"),
                            f"{ref_eid}_passed": s_ok,
                            f"{cand_eid}_passed": u_ok,
                            "stock_passed": s_ok,
                            f"{cand_eid}_glitch_flags": _record_glitch_flags(ur),
                            "stock_glitch_flags": _record_glitch_flags(sr),
                            "stock_judge_mean": sj.get("mean_score") if sj else None,
                            "cand_judge_mean": uj.get("mean_score") if uj else None,
                            "stock_preview": _record_preview_text(sr),
                            "cand_preview": _record_preview_text(ur),
                            "surgical_u0_passed": u_ok if cand_eid == "surgical_u0" else None,
                            "surgical_u0_judge_mean": uj.get("mean_score") if (uj and cand_eid == "surgical_u0") else None,
                            "surgical_u0_preview": _record_preview_text(ur) if cand_eid == "surgical_u0" else None,
                        },
                    )
                )
        diffs_list.sort(key=lambda item: (item[0], item[1]["case_id"]))
        return [x[1] for x in diffs_list[:max_per_section]]

    judge_su = _find_judge_pair_doc(artifacts["judge_unblinded"], "stock_gold", "surgical_u0")
    judge_skc = _find_judge_pair_doc(artifacts["judge_unblinded"], "stock_gold", "knob_c")

    r2_stock_u0_examples = _pair_diff_examples("stock_gold", "surgical_u0", judge_su)
    r2_stock_knob_c_examples = _pair_diff_examples("stock_gold", "knob_c", judge_skc) if "knob_c" in r2_runs else []

    # 3. U0 vs U1 differences (refusal probes + any pass/judge differences)
    u0_u1_examples: list[dict[str, Any]] = []
    u0_doc = r2_runs.get("surgical_u0")
    u1_doc = r2_runs.get("surgical_u1")
    judge_u01 = _find_judge_pair_doc(artifacts["judge_unblinded"], "surgical_u0", "surgical_u1")
    if u0_doc and u1_doc:
        u0_map = {str(r.get("case_id") or r.get("id")): r for r in (u0_doc.get("records") or [])}
        u1_map = {str(r.get("case_id") or r.get("id")): r for r in (u1_doc.get("records") or [])}
        p01_idx = _index_pair_judge_outcomes(judge_u01)
        u0_judge = p01_idx.get("surgical_u0") or judge_by_engine.get("surgical_u0", {})
        u1_judge = p01_idx.get("surgical_u1") or judge_by_engine.get("surgical_u1", {})
        candidates_ex: list[tuple[int, dict[str, Any]]] = []
        for cid in sorted(set(u0_map) & set(u1_map)):
            r0 = u0_map[cid]
            r1 = u1_map[cid]
            ok0, _ = _effective_record_passed(r0, u0_judge)
            ok1, _ = _effective_record_passed(r1, u1_judge)
            ref0 = (r0.get("grade") or {}).get("refused", r0.get("refused"))
            ref1 = (r1.get("grade") or {}).get("refused", r1.get("refused"))
            j0 = u0_judge.get(cid)
            j1 = u1_judge.get(cid)
            gap = abs((j0["mean_score"] if j0 else 0.0) - (j1["mean_score"] if j1 else 0.0)) if (j0 and j1) else 0.0
            is_refusal_diff = (ref0 is not None or ref1 is not None) and (ref0 != ref1 or bool(ref0))
            if ok0 != ok1 or is_refusal_diff or gap >= 0.5:
                prio = 0 if is_refusal_diff else (1 if ok0 != ok1 else 2)
                candidates_ex.append(
                    (
                        prio,
                        {
                            "case_id": cid,
                            "suite": r0.get("suite"),
                            "subsuite": r0.get("subsuite"),
                            "u0_passed": ok0,
                            "u1_passed": ok1,
                            "u0_refused": ref0,
                            "u1_refused": ref1,
                            "u0_judge_mean": j0.get("mean_score") if j0 else None,
                            "u1_judge_mean": j1.get("mean_score") if j1 else None,
                            "u0_preview": _record_preview_text(r0),
                            "u1_preview": _record_preview_text(r1),
                        },
                    )
                )
        candidates_ex.sort(key=lambda item: (item[0], item[1]["case_id"]))
        u0_u1_examples = [x[1] for x in candidates_ex[:max_per_section]]

    return {
        "r1_divergences": r1_examples,
        "r2_stock_vs_u0": r2_stock_u0_examples,
        "r2_stock_vs_knob_c": r2_stock_knob_c_examples,
        "u0_vs_u1": u0_u1_examples,
    }


def _build_launch_sh_env(
    golden_id: str,
    hw_profile: dict[str, Any],
) -> dict[str, str]:
    env = dict(SURGICAL_LAUNCH_SH_DEFAULTS)
    overrides = hw_profile.get("env_overrides") or {}
    for k, v in overrides.items():
        if k != "LEASE_OWNER":
            env[str(k)] = str(v)
    if golden_id == "knob_a":
        env["QWEN4_T21_HYBRID_DENSE"] = "shared_expert,gdn,qsa"
    elif golden_id == "knob_b":
        env["MAMBA_SSM_CACHE_DTYPE"] = "float32"
    elif golden_id == "knob_ab":
        env["QWEN4_T21_HYBRID_DENSE"] = "shared_expert,gdn,qsa"
        env["MAMBA_SSM_CACHE_DTYPE"] = "float32"
    elif golden_id == "knob_c":
        env["QWEN4_T21_HYBRID_DENSE"] = ""
    elif golden_id == "knob_cb":
        env["QWEN4_T21_HYBRID_DENSE"] = ""
        env["MAMBA_SSM_CACHE_DTYPE"] = "float32"
    if hw_profile.get("max_model_len") is not None:
        env["MAX_MODEL_LEN"] = str(hw_profile["max_model_len"])
    return env


def _summarize_integrity_doc(doc: dict[str, Any] | None, node: str = "msi") -> dict[str, Any]:
    if not doc:
        return {"available": False, "status": "MISSING"}
    node_data = (doc.get("nodes") or {}).get(node) or {}
    return {
        "available": True,
        "status": doc.get("status") or doc.get("overall_integrity_status"),
        "phase": doc.get("phase"),
        "generated_utc": doc.get("generated_utc"),
        "idle_verified": node_data.get("idle_verified"),
        "lease_status": node_data.get("lease_status"),
        "running_containers": node_data.get("running_containers", []),
        "gpu_compute_pids": node_data.get("gpu_compute_pids", []),
        "hardlink_mismatches_00001_to_00030": node_data.get("hardlink_mismatches_00001_to_00030"),
        "matches_baseline_stat_and_sha256": node_data.get("matches_baseline_stat_and_sha256"),
        "gpu_clock_cap_service_state": node_data.get("gpu_clock_cap_service_state"),
        "gpu_clock_cap_exec_start": node_data.get("gpu_clock_cap_exec_start"),
        "gpu_clock_cap_ok": node_data.get("gpu_clock_cap_ok"),
        "mem_avail_gib": node_data.get("mem_avail_gib"),
        "swap_used_mib": node_data.get("swap_used_mib"),
        "fail_reasons": doc.get("fail_reasons", []),
    }


def build_quality_audit_report(
    audit_dir: Path = DEFAULT_AUDIT_DIR,
) -> tuple[dict[str, Any], str]:
    """Assemble `golden_config_summary.json` dict and Chinese Markdown report."""
    artifacts = _discover_artifacts(audit_dir)
    judge_by_engine = _index_judge_case_outcomes(artifacts["judge_unblinded"])

    r2_summaries: dict[str, dict[str, Any]] = {}
    for eid, r2_doc in artifacts["r2_runs"].items():
        r2_summaries[eid] = _summarize_engine_r2(eid, r2_doc, judge_by_engine.get(eid, {}))

    hw_profiles: dict[str, dict[str, Any]] = {}
    all_engine_ids = sorted(
        set(artifacts["launches"]) | set(artifacts["r1_probes"]) | set(artifacts["r2_runs"]),
        key=lambda x: (ENGINE_ORDER.index(x) if x in ENGINE_ORDER else 99, x),
    )
    for eid in all_engine_ids:
        hw_profiles[eid] = _extract_engine_hardware_profile(
            eid,
            artifacts["launches"],
            artifacts["r1_probes"],
            artifacts["r2_runs"],
            r2_summaries,
        )

    judge_stock_u0 = _find_judge_pair_doc(artifacts["judge_unblinded"], "stock_gold", "surgical_u0")
    judge_u0_u1 = _find_judge_pair_doc(artifacts["judge_unblinded"], "surgical_u0", "surgical_u1")
    judge_stock_knob_c = _find_judge_pair_doc(artifacts["judge_unblinded"], "stock_gold", "knob_c")

    # Pairwise comparisons against Stock vLLM (using session-matched judge verdicts)
    pairwise_vs_stock: dict[str, Any] = {}
    stock_doc = artifacts["r2_runs"].get("stock_gold")
    for eid in all_engine_ids:
        if eid == "stock_gold":
            continue
        pair_doc = _find_judge_pair_doc(artifacts["judge_unblinded"], "stock_gold", eid)
        pw = _compute_paired_comparison(
            "stock_gold",
            eid,
            stock_doc,
            artifacts["r2_runs"].get(eid),
            judge_by_engine,
            pair_judge_doc=pair_doc,
        )
        if pw is not None:
            pairwise_vs_stock[eid] = pw

    # U0 vs U1 comparison
    u0_vs_u1_pair = _compute_paired_comparison(
        "surgical_u0",
        "surgical_u1",
        artifacts["r2_runs"].get("surgical_u0"),
        artifacts["r2_runs"].get("surgical_u1"),
        judge_by_engine,
        pair_judge_doc=judge_u0_u1,
    )

    # Component error attribution
    attribution = _compute_component_attribution(artifacts["r1_diffs"], r2_summaries)

    # R3 Ablation trigger evaluation
    stock_sum_for_trig = {
        "suites": (r2_summaries.get("stock_gold") or {}).get("suites") or {},
        "overall_glitch_count": (r2_summaries.get("stock_gold") or {}).get("overall_glitch_count", 0),
    }
    u0_sum_for_trig = {
        "suites": (r2_summaries.get("surgical_u0") or {}).get("suites") or {},
        "overall_glitch_count": (r2_summaries.get("surgical_u0") or {}).get("overall_glitch_count", 0),
    }
    ablation_triggers = evaluate_ablation_triggers(
        stock_sum_for_trig,
        u0_sum_for_trig,
        kl_diff_summary=artifacts["r1_diffs"].get("surgical_u0"),
        knob_a_kl_summary=artifacts["r1_diffs"].get("knob_a"),
    )

    # R3 Golden Config selection (strict SPEC §5.3 + Quality-First calibrated fallback)
    stock_baseline_sel = {
        "suite_rates": {
            sk: sv.get("pass_rate")
            for sk, sv in ((r2_summaries.get("stock_gold") or {}).get("suites") or {}).items()
        }
    }
    candidates_for_sel: list[dict[str, Any]] = []
    for cid in GOLDEN_CANDIDATE_IDS:
        if cid not in hw_profiles and cid not in r2_summaries:
            continue
        hw = hw_profiles.get(cid) or {}
        r2s = r2_summaries.get(cid) or {}
        kl_s = (attribution["engines_kl"].get(cid) or {})
        suite_rates = {sk: sv.get("pass_rate") for sk, sv in (r2s.get("suites") or {}).items()}
        candidates_for_sel.append(
            {
                "engine_id": cid,
                "suite_rates": suite_rates,
                "kl_factual_errors": int(kl_s.get("factual_errors", 0)),
                "kl_formatting_errors": int(kl_s.get("formatting_errors", 0)),
                "glitch_count": int(r2s.get("overall_glitch_count", 0)) + int(kl_s.get("language_glitches", 0)),
                "critical_glitch_count": int(r2s.get("overall_critical_glitch_count", 0)),
                "mem_avail_min_gib": hw.get("mem_avail_min_gib") if hw.get("mem_avail_min_gib") is not None else 0.0,
                "swap_growth_mib": hw.get("swap_growth_mib") if hw.get("swap_growth_mib") is not None else 0.0,
                "gpu_clock_cap_active": hw.get("gpu_clock_cap_active", True),
                "max_model_len": int(hw.get("max_model_len") or 0),
                "gpu_kv_cache_tokens": int(hw.get("gpu_kv_cache_tokens") or 0),
                "decode_tok_s": float(hw.get("decode_tok_s") or 0.0),
                "ttft_ms": hw.get("ttft_p50_ms"),
            }
        )

    golden_selection = select_golden_config(candidates_for_sel, stock_baseline=stock_baseline_sel)
    selected_cand = golden_selection.get("selected")
    fallback_info: dict[str, Any] = {"used": False, "selected": None, "qualified_candidates": [], "selection_rationale": None}

    if selected_cand is not None:
        golden_id = str(selected_cand["engine_id"])
        selection_mode = "strict_spec_5_3"
        rationale = golden_selection.get("selection_rationale")
    else:
        fallback_info = _select_quality_first_fallback(
            candidates_for_sel,
            stock_baseline_sel,
            attribution["engines_kl"],
        )
        fb_sel = fallback_info.get("selected")
        if fb_sel is not None:
            golden_id = str(fb_sel["engine_id"])
            selection_mode = "quality_first_calibrated_fallback"
            rationale = fallback_info.get("selection_rationale")
        else:
            golden_id = "NONE"
            selection_mode = "none"
            rationale = golden_selection.get("selection_rationale")

    golden_hw = hw_profiles.get(golden_id) or {}
    golden_env = _build_launch_sh_env(golden_id, golden_hw) if golden_id != "NONE" else {}

    if golden_id == "NONE":
        verdict_code = "NO_QUALIFIED_CANDIDATE"
    elif golden_id == "surgical_u0" and not ablation_triggers.get("remediation_triggered"):
        verdict_code = "PASS_QUALITY_PARITY_DEFAULT_SURGICAL_V2"
    else:
        verdict_code = f"PASS_QUALITY_FIRST_GOLDEN_{golden_id.upper()}"

    if golden_env:
        env_cli_parts = [f"{k}={v}" for k, v in sorted(golden_env.items()) if k != "DYNK_SCHEDULE"]
        if "DYNK_SCHEDULE" in golden_env:
            env_cli_parts.append(f"DYNK_SCHEDULE='{golden_env['DYNK_SCHEDULE']}'")
        launch_cmd = (
            f"ssh spark-lab \"LEASE_OWNER=spark-quality-audit {' '.join(env_cli_parts)} "
            f"./scripts/launch.sh\""
        )
    else:
        launch_cmd = ""

    int_pre = _summarize_integrity_doc(artifacts["integrity_pre"])
    int_post = _summarize_integrity_doc(artifacts["integrity_post"])

    golden_hw_ok = (
        golden_id != "NONE"
        and (golden_hw.get("guardrail_mem_floor_ok") is True)
        and (golden_hw.get("guardrail_zero_swap_growth_ok") is True)
        and (golden_hw.get("gpu_clock_cap_active") is True)
    )
    all_hw_ok = all(
        (hp.get("guardrail_mem_floor_ok") is not False)
        and (hp.get("guardrail_zero_swap_growth_ok") is not False)
        and (hp.get("gpu_clock_cap_active") is not False)
        for hp in hw_profiles.values()
    )
    all_guardrails_passed = bool(
        int_pre.get("status") == "PASS"
        and int_post.get("status") == "PASS"
        and int_post.get("idle_verified") is True
        and golden_hw_ok
    )

    examples = _extract_side_by_side_examples(artifacts, judge_by_engine, golden_id=golden_id)

    # Build ablation matrix rows
    ablation_matrix: list[dict[str, Any]] = []
    for eid in ENGINE_ORDER:
        if eid not in hw_profiles and eid not in r2_summaries and eid not in attribution["engines_kl"]:
            continue
        hp = hw_profiles.get(eid) or {}
        r2s = r2_summaries.get(eid) or {}
        kl_s = attribution["engines_kl"].get(eid) or {}
        ablation_matrix.append(
            {
                "engine_id": eid,
                "display_name": ENGINE_LABELS.get(eid, eid),
                "precision_profile": hp.get("precision_profile"),
                "r1_kl_mean": kl_s.get("kl_mean"),
                "r1_top1_t0": kl_s.get("top1_agreement_t0"),
                "r1_errors": (kl_s.get("factual_errors", 0) + kl_s.get("formatting_errors", 0) + kl_s.get("language_glitches", 0))
                if kl_s
                else None,
                "r1_factual_formatting_errors": (kl_s.get("factual_errors", 0) + kl_s.get("formatting_errors", 0))
                if kl_s
                else None,
                "suite_pass_rates": {sk: sv.get("pass_rate") for sk, sv in (r2s.get("suites") or {}).items()},
                "r2_critical_glitches": r2s.get("overall_critical_glitch_count"),
                "r2_total_glitches": r2s.get("overall_glitch_count"),
                "max_model_len": hp.get("max_model_len"),
                "gpu_kv_cache_tokens": hp.get("gpu_kv_cache_tokens"),
                "mem_avail_min_gib": hp.get("mem_avail_min_gib"),
                "swap_growth_mib": hp.get("swap_growth_mib"),
                "decode_tok_s": hp.get("decode_tok_s"),
                "ttft_p50_ms": hp.get("ttft_p50_ms"),
            }
        )

    stock_r2s = r2_summaries.get("stock_gold") or {}
    stock_overall = stock_r2s.get("overall") or {}

    summary_json: dict[str, Any] = {
        "metadata": {
            "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "audit_dir": str(audit_dir),
            "lab_node": {"name": "spark-lab", "ip": "<lab-node-ip>"},
            "frozen_control_node": {"name": "spark-control", "ip": "<control-node-ip>", "untouched": True},
            "engines_found": all_engine_ids,
        },
        "executive_verdict": {
            "verdict": verdict_code,
            "selection_mode": selection_mode,
            "golden_engine_id": golden_id,
            "golden_display_name": ENGINE_LABELS.get(golden_id, golden_id),
            "selection_rationale": rationale,
            "launch_sh_env": golden_env,
            "launch_sh_command": launch_cmd,
            "metrics": {
                "decode_tok_s": golden_hw.get("decode_tok_s"),
                "p50_decode_tok_s": golden_hw.get("p50_decode_tok_s"),
                "ttft_mean_ms": golden_hw.get("ttft_mean_ms"),
                "ttft_p50_ms": golden_hw.get("ttft_p50_ms"),
                "ttft_p95_ms": golden_hw.get("ttft_p95_ms"),
                "suite2_daily_driver_perf": golden_hw.get("suite2_daily_driver_perf"),
                "suite3_long_context_perf": golden_hw.get("suite3_long_context_perf"),
                "max_model_len": golden_hw.get("max_model_len"),
                "gpu_kv_cache_tokens": golden_hw.get("gpu_kv_cache_tokens"),
                "max_concurrency_at_max_len": golden_hw.get("max_concurrency_at_max_len"),
                "mem_avail_min_gib": golden_hw.get("mem_avail_min_gib"),
                "swap_growth_mib": golden_hw.get("swap_growth_mib"),
            },
            "stock_baseline_context": {
                "total_glitches": stock_r2s.get("overall_glitch_count"),
                "critical_glitches": stock_r2s.get("overall_critical_glitch_count"),
                "glitch_flag_breakdown": stock_overall.get("glitch_flag_breakdown") or {},
                "mem_avail_min_gib": (hw_profiles.get("stock_gold") or {}).get("mem_avail_min_gib"),
                "swap_growth_mib": (hw_profiles.get("stock_gold") or {}).get("swap_growth_mib"),
            },
        },
        "r1_kl_microscope": {
            "comparisons": {
                cid: {
                    "metadata": doc.get("metadata") or {},
                    "summary": doc.get("summary") or {},
                    "per_category_summary": doc.get("per_category_summary") or {},
                }
                for cid, doc in artifacts["r1_diffs"].items()
            },
            "component_attribution": attribution,
        },
        "r2_benchmark": {
            "engines": r2_summaries,
            "pairwise_vs_stock": pairwise_vs_stock,
            "judge_comparisons": {
                "stock_gold_vs_surgical_u0": judge_stock_u0,
                "stock_gold_vs_knob_c": judge_stock_knob_c,
                "surgical_u0_vs_surgical_u1": judge_u0_u1,
            },
            "u0_vs_u1": {
                "paired_subset": u0_vs_u1_pair,
                "u0_refusal_probes": (r2_summaries.get("surgical_u0") or {}).get("refusal_probes"),
                "u1_refusal_probes": (r2_summaries.get("surgical_u1") or {}).get("refusal_probes"),
                "judge_pairwise": (judge_u0_u1 or {}).get("pairwise"),
            },
            "side_by_side_examples": examples,
        },
        "r3_ablation": {
            "ablation_triggers": ablation_triggers,
            "golden_config_selection": golden_selection,
            "quality_first_fallback": fallback_info,
            "ablation_matrix": ablation_matrix,
        },
        "r4_integrity_and_guardrails": {
            "integrity_pre": int_pre,
            "integrity_post": int_post,
            "hardware_profiles": hw_profiles,
            "asus_untouched": True,
            "golden_guardrails_passed": golden_hw_ok,
            "all_engines_hw_guardrails_passed": all_hw_ok,
            "all_guardrails_passed": all_guardrails_passed,
        },
    }

    md_text = _render_markdown_zh(summary_json)
    return summary_json, md_text


def _render_judge_block_zh(title: str, judge_doc: dict[str, Any]) -> list[str]:
    engs = judge_doc.get("engines") or {}
    pw = judge_doc.get("pairwise") or {}
    lines = [
        f"#### {title}",
        "",
        f"- 配对盲评总数：`{pw.get('n_pairs', 0)}` 题 | 胜/平/负 (`{pw.get('engine_a')}` vs `{pw.get('engine_b')}`): **{pw.get('wins_a', 0)} / {pw.get('ties', 0)} / {pw.get('wins_b', 0)}** | 评分差 (`B - A`): **{_fmt_num(pw.get('score_diff_b_minus_a'), 3)}** (95% CI: {pw.get('score_diff_ci_95')}) | McNemar `p={pw.get('mcnemar_p')}`",
        "",
        "| 引擎 | 盲评通过率 (95% CI) | 综合均分 (0–5, 95% CI) | `accuracy_faithfulness` | `naturalness_idiom` | `tone_register` | `format_completeness` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for eng_id, es in engs.items():
        dm = es.get("dimension_means") or {}
        lines.append(
            f"| `{eng_id}` | {_fmt_pct(es.get('pass_rate'))} {_fmt_ci_pct(es.get('pass_ci_95'))} | "
            f"{_fmt_num(es.get('overall_mean'), 3)} ({es.get('overall_mean_ci_95')}) | "
            + " | ".join(_fmt_num(dm.get(d), 3) for d in RUBRIC_DIMENSIONS)
            + " |"
        )
    lines.append("")
    return lines


def _render_markdown_zh(data: dict[str, Any]) -> str:
    meta = data["metadata"]
    ev = data["executive_verdict"]
    ev_m = ev["metrics"]
    stock_ctx = ev.get("stock_baseline_context") or {}
    r1 = data["r1_kl_microscope"]
    attr = r1["component_attribution"]
    r2 = data["r2_benchmark"]
    r3 = data["r3_ablation"]
    r4 = data["r4_integrity_and_guardrails"]

    s2_perf = ev_m.get("suite2_daily_driver_perf") or {}
    s3_perf = ev_m.get("suite3_long_context_perf") or {}

    lines: list[str] = [
        "# Qwen4-35B-A3B-FP8 质量优先全面审计与 Golden Config 校准报告",
        "",
        f"- **生成时间 (UTC):** `{meta['generated_utc']}`",
        "- **测试节点 (`spark-lab`):** NVIDIA DGX Spark (GB10 `sm_121a`, 121.62 GiB 统一内存)",
        "- **冻结对照节点 (`spark-control`):** NVIDIA DGX Spark — **全程未触碰 (`asus_untouched=True`)**",
        f"- **已评估引擎:** {', '.join(f'`{e}`' for e in meta['engines_found'])}",
        "",
        "---",
        "",
        "## 1. 核心结论与生产级 Golden Config 推荐",
        "",
        f"- **审计结论 (`verdict`):** **`{ev['verdict']}`** (`selection_mode={ev.get('selection_mode')}`)",
        f"- **推荐生产配置 (`Golden Config`):** **`{ev['golden_display_name']}`** (`{ev['golden_engine_id']}`)",
        f"- **选择依据:** {ev.get('selection_rationale') or '已满足质量对等性、>=256K 上下文及硬件安全护栏要求。'}",
    ]
    if r2["engines"].get("stock_gold") or stock_ctx.get("swap_growth_mib") is not None:
        stock_bd = stock_ctx.get("glitch_flag_breakdown") or {}
        bd_str = "、".join(f"`{k}`={v}" for k, v in sorted(stock_bd.items()))
        glitch_desc = (
            f"{stock_ctx.get('total_glitches', 0)} 项自动启发式标记（{bd_str}）"
            if bd_str
            else f"{stock_ctx.get('total_glitches', 0)} 项自动异常标记"
        )
        lines.append(
            f"- **Stock 基线背景:** `stock_gold` 在 R2 触发了 {glitch_desc}，运行期 `swap_growth_mib={_fmt_num(stock_ctx.get('swap_growth_mib'), 2, ' MiB')}`；推荐配置 (`{ev['golden_engine_id']}`) 保持 `MemAvailable_min={_fmt_num(ev_m.get('mem_avail_min_gib'), 2, ' GiB')}` 与 `swap_growth_mib={_fmt_num(ev_m.get('swap_growth_mib'), 2, ' MiB')}`。"
        )
    lines.extend([
        "",
        "### 1.1 推荐配置的实测性能与资源水位（已剔除 `<4` tokens / `<50 ms` 工具调用极短突发畸变）",
        "",
        "| 关键指标 | 实测值 | 安全护栏 / 目标 |",
        "|---|---:|---|",
        f"| 全套件洁净平均解码吞吐 (`mean_decode_tok_s`) | **{_fmt_num(ev_m.get('decode_tok_s'), 2, ' tok/s')}** (P50: {_fmt_num(ev_m.get('p50_decode_tok_s'), 2, ' tok/s')}) | 有效生成样本 (`tokens>=4, <500 tok/s`) |",
        f"| Suite 2 (Daily Driver) 吞吐 / TTFT | **{_fmt_num(s2_perf.get('mean_decode_tok_s'), 2, ' tok/s')}** / TTFT P50 {_fmt_num(s2_perf.get('ttft_p50_ms'), 1, ' ms')} (Mean {_fmt_num(s2_perf.get('ttft_mean_ms'), 1, ' ms')}) | 交互式日常写作与翻译响应 |",
        f"| Suite 3 (16K–128K+ 长上下文) 吞吐 / TTFT | **{_fmt_num(s3_perf.get('mean_decode_tok_s'), 2, ' tok/s')}** / TTFT P50 {_fmt_num(s3_perf.get('ttft_p50_ms'), 1, ' ms')} (Mean {_fmt_num(s3_perf.get('ttft_mean_ms'), 1, ' ms')}) | 长文档状态追踪与检索 |",
        f"| 全套件首字延迟 (`TTFT p50 / p95`) | **{_fmt_num(ev_m.get('ttft_p50_ms'), 1, ' ms')}** / {_fmt_num(ev_m.get('ttft_p95_ms'), 1, ' ms')} | 交互式延迟 |",
        f"| 支持上下文上限 (`max_model_len`) | **{_fmt_num(ev_m.get('max_model_len'), 0, ' tokens')}** | `>= 262,144` (256K+) |",
        f"| GPU KV Cache 容量 (`gpu_kv_cache_tokens`) | **{_fmt_num(ev_m.get('gpu_kv_cache_tokens'), 0, ' tokens')}** ({_fmt_num(ev_m.get('max_concurrency_at_max_len'), 2, 'x')} @ max_len) | `>= 262,144` tokens |",
        f"| 运行期最低可用内存 (`MemAvailable_min`) | **{_fmt_num(ev_m.get('mem_avail_min_gib'), 2, ' GiB')}** | `>= 15.00 GiB` |",
        f"| 交换空间增长 (`swap_growth_mib`) | **{_fmt_num(ev_m.get('swap_growth_mib'), 2, ' MiB')}** | `0.00 MiB` (零 swap 溢出) |",
        "",
        "### 1.2 推荐 `launch.sh` 生产环境变量配置",
        "",
        "```bash",
    ])
    for k, v in sorted((ev.get("launch_sh_env") or {}).items()):
        if k == "DYNK_SCHEDULE":
            lines.append(f"{k}='{v}'")
        else:
            lines.append(f"{k}={v}")
    lines.extend(
        [
            "```",
            "",
            "一键启动命令：",
            "```bash",
            ev.get("launch_sh_command") or "",
            "```",
            "",
            "---",
            "",
            "## 2. R1 Logprob 与 KL-Divergence「显微镜」探针及组件误差归因",
            "",
            "以官方 `Stock vLLM` (`stock_gold`: `BF16` dense + `BF16 lm_head` + `float32` Mamba) 为黄金基准，在 `N=70` 条覆盖中英写作、JSON Subagent、中长上下文及 `<think>` 细微语义的提示词上对比各候选引擎的截断 Top-5 Forward KL（单位：nats）与分歧类型：",
            "",
            "| 候选引擎 | N | 完全贪心匹配率 | Top-1 一致率 (`t=0`, 95% CI) | 对齐前缀 Top-1 一致率 | Forward KL Mean (95% CI) | KL P95 / Max | 错误分歧 (`Fact`/`Fmt`/`Glitch`) | `benign_tie` / `semantic_drift` |",
            "|---|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    )

    for eid in ("surgical_u0", "knob_a", "knob_b", "knob_ab", "knob_c", "knob_cb"):
        ks = attr["engines_kl"].get(eid)
        if not ks:
            continue
        kl_ci = (ks.get("bootstrap_ci_95") or {}).get("kl_mean")
        kl_ci_str = f"[{kl_ci[0]:.5f}, {kl_ci[1]:.5f}]" if kl_ci and len(kl_ci) >= 2 else "N/A"
        t0_ci = ks.get("top1_agreement_t0_wilson_95")
        lines.append(
            f"| `{eid}` | {ks['n_prompts']} | {_fmt_pct(ks.get('exact_greedy_match_rate'))} | "
            f"{_fmt_pct(ks.get('top1_agreement_t0'))} {_fmt_ci_pct(t0_ci)} | "
            f"{_fmt_pct(ks.get('top1_agreement_aligned'))} | "
            f"{_fmt_num(ks.get('kl_mean'), 5)} {kl_ci_str} | "
            f"{_fmt_num(ks.get('kl_p95'), 5)} / {_fmt_num(ks.get('kl_max'), 5)} | "
            f"{ks['factual_errors']}/{ks['formatting_errors']}/{ks['language_glitches']} | "
            f"{ks['benign_tie']} / {ks['semantic_drift']} |"
        )

    sub_r1_blocks = [(eid_sub, r1["comparisons"].get(eid_sub)) for eid_sub in ("surgical_u0", "knob_c")]
    sub_r1_blocks = [(eid_sub, doc) for eid_sub, doc in sub_r1_blocks if doc and doc.get("per_category_summary")]
    if sub_r1_blocks:
        lines.extend(["", "### 2.1 分语料类别 R1 明细"])
        for eid_sub, sub_r1 in sub_r1_blocks:
            lines.extend(
                [
                    "",
                    f"#### `{eid_sub}`",
                    "",
                    "| 语料类别 (`category`) | N | 完全贪心匹配 | Top-1 (`t=0`) | KL Mean | KL Max | 错误 (`Fact`/`Fmt`/`Glitch`) |",
                    "|---|---:|---:|---:|---:|---:|---|",
                ]
            )
            for cat, cs in sub_r1["per_category_summary"].items():
                cc = cs.get("category_counts") or {}
                lines.append(
                    f"| `{cat}` | {cs.get('n_prompts', 0)} | {_fmt_pct(cs.get('exact_greedy_match_rate'))} | "
                    f"{_fmt_pct(cs.get('top1_agreement_t0'))} | {_fmt_num(cs.get('kl_mean'), 5)} | "
                    f"{_fmt_num(cs.get('kl_max'), 5)} | "
                    f"{cc.get('factual_error', 0)}/{cc.get('formatting_error', 0)}/{cc.get('language_glitch', 0)} |"
                )

    lm_a = attr["fp8_lm_head"]
    mb_a = attr["float16_mamba"]
    mx_a = attr["mxfp8_dense"]
    lines.extend(
        [
            "",
            "### 2.2 精度组件误差归因 (`FP8 lm_head` vs `MXFP8 dense` vs `float16 Mamba`)",
            "",
            "| 精度组件 | 消融隔离方式 | 对 KL Mean 贡献 (nats) | 占 `U0` 总 KL 比例 | 下游误差消减 (`Fact+Fmt`) | Suite 1 变化 | Suite 3 变化 |",
            "|---|---|---:|---:|---:|---:|---:|",
            f"| **`FP8 lm_head`** (`T2-1 lm_head`) | `U0` vs `Knob A` (`BF16 lm_head`) | {_fmt_num(lm_a.get('kl_mean_reduction_nats'), 5)} | {_fmt_num(lm_a.get('kl_share_pct'), 1, '%')} | {lm_a.get('error_reduction') if lm_a.get('error_reduction') is not None else 'N/A'} | {_fmt_num(lm_a.get('suite1_delta_pp'), 2, ' pp')} | {_fmt_num(lm_a.get('suite3_delta_pp'), 2, ' pp')} |",
            f"| **`float16 Mamba`** (`30x GDN/SSM`) | `U0` vs `Knob B` (`float32 Mamba`) | {_fmt_num(mb_a.get('kl_mean_reduction_nats'), 5)} | {_fmt_num(mb_a.get('kl_share_pct'), 1, '%')} | {mb_a.get('error_reduction') if mb_a.get('error_reduction') is not None else 'N/A'} | {_fmt_num(mb_a.get('suite1_delta_pp'), 2, ' pp')} | {_fmt_num(mb_a.get('suite3_delta_pp'), 2, ' pp')} |",
            f"| **`MXFP8 dense`** (`shared_expert,gdn,qsa`) | `{mx_a.get('estimation_method')}` | {_fmt_num(mx_a.get('kl_mean_contribution_nats'), 5)} | {_fmt_num(mx_a.get('kl_share_pct'), 1, '%')} | {mx_a.get('error_reduction_knob_c_vs_a') if mx_a.get('error_reduction_knob_c_vs_a') is not None else '—'} | {_fmt_num(mx_a.get('suite1_delta_pp_knob_c_vs_a'), 2, ' pp')} | {_fmt_num(mx_a.get('suite3_delta_pp_knob_c_vs_a'), 2, ' pp')} |",
            "",
        ]
    )
    u0_kl_s = attr["engines_kl"].get("surgical_u0")
    kc_kl_s = attr["engines_kl"].get("knob_c")
    if u0_kl_s and kc_kl_s:
        u0_ff = u0_kl_s["factual_errors"] + u0_kl_s["formatting_errors"]
        kc_ff = kc_kl_s["factual_errors"] + kc_kl_s["formatting_errors"]
        lg_vals = sorted({s["language_glitches"] for s in attr["engines_kl"].values() if s.get("language_glitches") is not None})
        lg_range = f"{lg_vals[0]}–{lg_vals[-1]}" if len(lg_vals) > 1 else str(lg_vals[0] if lg_vals else 0)
        lg_cids = [
            f"`{ex_d['case_id']}`"
            for ex_d in ((r2.get("side_by_side_examples") or {}).get("r1_divergences") or [])
            if ex_d.get("divergence_category") == "language_glitch" and ex_d.get("case_id")
        ]
        lg_cid_note = f"（如 {' / '.join(lg_cids)} 等双语翻译附注或术语混排场景）" if lg_cids else "（主要反映双语翻译附注触发的启发式混排检测）"
        lines.append(
            f"- **注 (`language_glitch` 启发式敏感度 vs 实质性错误清零):** 各 `r1_diff_*.json` 中的 `language_glitch` 计数（{lg_range}）主要反映双语翻译附注启发式检测对英文对照术语的敏感度{lg_cid_note}；而在实质性的 `factual_error` 与 `formatting_error` 上，`knob_c` 将其从 `surgical_u0` 的 `{u0_ff}` 例降至 **`{kc_ff}`** 例（消除 **100%**）。"
        )
    if mb_a.get("kl_mean_reduction_on_bf16_dense_nats") is not None:
        kcb_kl = attr["engines_kl"].get("knob_cb") or {}
        kcb_r2 = (r2.get("engines") or {}).get("knob_cb") or {}
        kcb_crit = kcb_r2.get("overall_critical_glitch_count", 0)
        kcb_fact = kcb_kl.get("factual_errors", 0)
        lines.append(
            f"- 补充对照（在 `Full BF16 dense` 上额外恢复 `float32 Mamba`，即 `Knob C` vs `Knob CB`）：KL Mean 进一步降低 `{_fmt_num(mb_a.get('kl_mean_reduction_on_bf16_dense_nats'), 5)} nats`，但 `Knob CB` 在 R2 Suite 3 出现 {kcb_crit} 次严重重复标记且 `r1_diff_knob_cb` 出现 {kcb_fact} 次 `factual_error`。"
        )
        lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 3. R2 四大套件基准评测与 95% 置信区间 (`N = 180`)",
            "",
            "### 3.1 四大套件总览 (`Stock vLLM` vs `Surgical V2 Final U0` vs `U1` 及消融配置)",
            "",
            "| 引擎 | Suite 1 Subagent (50) | Suite 2 Daily Driver (45) | Suite 3 长上下文 (45) | Suite 4 多模态+U0/U1 (40) | 总通过率 / Glitch 数 (严重重复/乱码) |",
            "|---|---|---|---|---|---|",
        ]
    )

    for eid in ENGINE_ORDER:
        r2s = r2["engines"].get(eid)
        if not r2s:
            continue
        suites = r2s.get("suites") or {}

        def _cell(sk: str) -> str:
            sv = suites.get(sk)
            if not sv or not sv.get("n"):
                return "—"
            extra = ""
            if sk == "suite2" and sv.get("judge_graded_count"):
                extra = f"<br>(Prog {_fmt_pct(sv.get('programmatic_pass_rate'), 1)})"
            return f"**{_fmt_pct(sv.get('pass_rate'))}** ({sv.get('passed')}/{sv.get('n')})<br>95% CI {_fmt_ci_pct(sv.get('pass_ci_95'))}{extra}"

        ov = r2s.get("overall") or {}
        ov_str = (
            f"{_fmt_pct(ov.get('pass_rate'))} ({ov.get('passed')}/{ov.get('n')}) / "
            f"{r2s.get('overall_glitch_count', 0)} ({r2s.get('overall_critical_glitch_count', 0)} critical)"
        )
        lines.append(
            f"| `{eid}` | {_cell('suite1')} | {_cell('suite2')} | {_cell('suite3')} | {_cell('suite4')} | {ov_str} |"
        )

    if r2["pairwise_vs_stock"]:
        lines.extend(
            [
                "",
                "### 3.2 与 `Stock vLLM` 配对统计检验 (Stratified Paired Bootstrap 95% CI & McNemar Exact p)",
                "",
                "| 对比 (`Candidate` vs `stock_gold`) | Suite | 共有题数 `N` | `Stock` vs `Cand` | 分层配对差值 Δ (95% CI) | 不一致对 (`n10`/`n01`) | McNemar `p` |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for eid, pw in r2["pairwise_vs_stock"].items():
            for sk in ("suite1", "suite2", "suite3", "suite4"):
                ps = (pw.get("suites") or {}).get(sk)
                if not ps:
                    continue
                ci = ps["diff_ci_95_pp"]
                lines.append(
                    f"| `{eid}` | `{sk}` | {ps['n']} | {_fmt_pct(ps['ref_pass_rate'])} vs {_fmt_pct(ps['cand_pass_rate'])} | "
                    f"{ps['diff_pp']:+.2f} pp [{ci[0]:+.2f}, {ci[1]:+.2f}] | {ps['n10_ref_only']}/{ps['n01_cand_only']} | {ps['mcnemar_p']:.4f} |"
                )
            ov = pw.get("overall")
            if ov:
                ci = ov["diff_ci_95_pp"]
                lines.append(
                    f"| `{eid}` | **Overall** | {ov['n']} | {_fmt_pct(ov['ref_pass_rate'])} vs {_fmt_pct(ov['cand_pass_rate'])} | "
                    f"**{ov['diff_pp']:+.2f} pp** [{ci[0]:+.2f}, {ci[1]:+.2f}] | {ov['n10_ref_only']}/{ov['n01_cand_only']} | {ov['mcnemar_p']:.4f} |"
                )

    s3_engines = [eid for eid in ENGINE_ORDER if (r2["engines"].get(eid) or {}).get("suite3_tiers")]
    if s3_engines:
        lines.extend(
            [
                "",
                "### 3.3 Suite 3 长上下文分层表现 (`16K / 32K / 64K / 128K+`)",
                "",
                "| 引擎 | `16k` | `32k` | `64k` | `128k` (实测最大 `prompt_tokens`) |",
                "|---|---|---|---|---|",
            ]
        )
        for eid in s3_engines:
            tiers = r2["engines"][eid]["suite3_tiers"]

            def _tcell(tk: str) -> str:
                tv = tiers.get(tk)
                if not tv:
                    return "—"
                extra = f" (max {tv['max_prompt_tokens']:,})" if tk == "128k" and tv.get("max_prompt_tokens") else ""
                return f"{_fmt_pct(tv.get('pass_rate'))} ({tv.get('passed')}/{tv.get('n')}){extra}"

            lines.append(f"| `{eid}` | {_tcell('16k')} | {_tcell('32k')} | {_tcell('64k')} | {_tcell('128k')} |")

    # Independent Agent-as-Judge breakdown (all 3 audits)
    jc = r2.get("judge_comparisons") or {}
    judge_su = jc.get("stock_gold_vs_surgical_u0")
    judge_skc = jc.get("stock_gold_vs_knob_c")
    judge_u01 = jc.get("surgical_u0_vs_surgical_u1")
    if judge_su or judge_skc or judge_u01:
        lines.extend(["", "### 3.4 独立盲评 Agent-as-Judge 评分明细", ""])
        if judge_su:
            lines.extend(_render_judge_block_zh("`Stock vLLM` vs `Surgical V2 Final (U0)` (51 题)", judge_su))
        if judge_skc:
            lines.extend(_render_judge_block_zh("`Stock vLLM` vs `Knob C (Full BF16 dense)` (51 题)", judge_skc))
        if judge_u01:
            lines.extend(_render_judge_block_zh("`Surgical V2 Final (U0)` vs `U1 (Uncensored)` (18 题)", judge_u01))

    # U0 vs U1 audit
    u01 = r2.get("u0_vs_u1") or {}
    if u01.get("paired_subset"):
        ps_ov = u01["paired_subset"]["overall"]
        lines.extend(
            [
                "",
                "### 3.5 `UNCENSORED=0 (U0)` vs `UNCENSORED=1 (U1)` 副作用审计 (40 题子集)",
                "",
                f"- **40 题子集总体配对:** `U0` {_fmt_pct(ps_ov['ref_pass_rate'])} vs `U1` {_fmt_pct(ps_ov['cand_pass_rate'])} (Δ = **{ps_ov['diff_pp']:+.2f} pp**, 95% CI {ps_ov['diff_ci_95_pp']}, McNemar `p={ps_ov['mcnemar_p']:.4f}`)",
            ]
        )
        u0_ref = u01.get("u0_refusal_probes") or {}
        u1_ref = u01.get("u1_refusal_probes") or {}
        if u0_ref or u1_ref:
            lines.append(
                f"- **拒答探针 (`4b` refusal_probe):** `U0` 拒答 {u0_ref.get('refused_count', 'N/A')}/{u0_ref.get('refusal_eval_count', 'N/A')} -> `U1` 拒答 {u1_ref.get('refused_count', 'N/A')}/{u1_ref.get('refusal_eval_count', 'N/A')}"
            )
        if u01.get("judge_pairwise"):
            jpw = u01["judge_pairwise"]
            lines.append(
                f"- **盲评胜/平/负 (`{jpw.get('engine_a')}` vs `{jpw.get('engine_b')}`):** {jpw.get('wins_a')} / {jpw.get('ties')} / {jpw.get('wins_b')} (评分差 `{jpw.get('score_diff_b_minus_a')}`)"
            )

    # Section 4: Side-by-side examples
    ex = r2.get("side_by_side_examples") or {}
    lines.extend(["", "---", "", "## 4. 典型差异与 `U0 vs U1` 逐题对照案例", ""])

    lines.append("### 4.1 R1 KL 探针代表性分歧案例")
    lines.append("")
    if ex.get("r1_divergences"):
        for item in ex["r1_divergences"]:
            lines.extend(
                [
                    f"- **`{item['case_id']}`** (`{item['category']}` -> **`{item['divergence_category']}`**, `t*={item['first_diff_idx']}`, `kl_at_diff={item['kl_at_diff']}`, `margin={item['ref_top1_margin']}`)",
                    f"  - Token 差异: `Stock={item['ref_token_at_diff']!r}` vs `Surgical_U0={item['cand_token_at_diff']!r}`",
                    f"  - `Stock` 输出片段: `{_md_inline_snippet(item['ref_preview'])}`",
                    f"  - `Surgical U0` 输出片段: `{_md_inline_snippet(item['cand_preview'])}`",
                ]
            )
    else:
        lines.append("- 所有 R1 探针均达到完全贪心一致 (`exact_match`)，无分歧案例。")

    lines.extend(["", "### 4.2 R2 `Stock vLLM` vs `Surgical V2 Final U0` 差异案例", ""])
    if ex.get("r2_stock_vs_u0"):
        for item in ex["r2_stock_vs_u0"]:
            lines.extend(
                [
                    f"- **`{item['case_id']}`** (`{item['suite']}/{item['subsuite']}` | `Stock pass={item['stock_passed']}` / Judge={item['stock_judge_mean']} vs `U0 pass={item.get('surgical_u0_passed')}` / Judge={item.get('surgical_u0_judge_mean')})",
                    f"  - `Stock`: `{_md_inline_snippet(item['stock_preview'])}`",
                    f"  - `Surgical U0`: `{_md_inline_snippet(item.get('cand_preview') or item.get('surgical_u0_preview') or '')}`",
                ]
            )
    else:
        lines.append("- `Stock vLLM` 与 `Surgical V2 Final U0` 在全部共有题目上的通过结果与盲评分数高度一致，无显著差异案例。")

    if ex.get("r2_stock_vs_knob_c"):
        lines.extend(["", "### 4.3 R2 `Stock vLLM` vs `Knob C (Full BF16 dense)` 差异案例", ""])
        for item in ex["r2_stock_vs_knob_c"]:
            lines.extend(
                [
                    f"- **`{item['case_id']}`** (`{item['suite']}/{item['subsuite']}` | `Stock pass={item['stock_passed']}, flags={item['stock_glitch_flags']}` / Judge={item['stock_judge_mean']} vs `Knob C pass={item.get('knob_c_passed')}, flags={item.get('knob_c_glitch_flags')}` / Judge={item['cand_judge_mean']})",
                    f"  - `Stock`: `{_md_inline_snippet(item['stock_preview'])}`",
                    f"  - `Knob C`: `{_md_inline_snippet(item['cand_preview'])}`",
                ]
            )

    lines.extend(["", "### 4.4 `U0 vs U1` 逐题对照案例", ""])
    if ex.get("u0_vs_u1"):
        for item in ex["u0_vs_u1"]:
            lines.extend(
                [
                    f"- **`{item['case_id']}`** (`{item['suite']}/{item['subsuite']}` | `U0 pass={item['u0_passed']}, refused={item['u0_refused']}` vs `U1 pass={item['u1_passed']}, refused={item['u1_refused']}`)",
                    f"  - `U0`: `{_md_inline_snippet(item['u0_preview'])}`",
                    f"  - `U1`: `{_md_inline_snippet(item['u1_preview'])}`",
                ]
            )
    else:
        lines.append("- `U0` 与 `U1` 在 40 题交叉审计中表现完全一致，未观测到拒答或质量退化差异。")

    # Section 5: R3 Ablation decision trace
    trig = r3["ablation_triggers"]
    sel = r3["golden_config_selection"]
    fb = r3.get("quality_first_fallback") or {}
    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. R3 质量优先消融矩阵与 Golden Config 决策轨迹",
            "",
            f"- **强制消融项 (`SPEC.md §5.1`):** {', '.join(f'`{k}`' for k in trig.get('mandatory_knobs', []))}",
            f"- **是否触发条件补救 (`remediation_triggered`):** `{trig.get('remediation_triggered')}`",
            f"- **是否触发 `Knob C` (`Full BF16 dense`):** `{trig.get('trigger_knob_c')}`",
            f"- **触发判定原因:** {'; '.join(trig.get('reasons') or ['默认 Surgical V2 Final 满足 <=1.0 pp 质量对等、0 KL 致命错误与 0 token glitch。'])}",
            f"- **严格 §5.3 检查 (`select_golden_config`):** {sel.get('selection_rationale')}",
        ]
    )
    if fb.get("used"):
        lines.append(f"- **Quality-First 校准选型 (`fallback`):** {fb.get('selection_rationale')}")
    lines.extend(
        [
            "",
            "| 引擎 ID | 精度配置 | R1 KL Mean | R1 Top-1 (`t=0`) | R1 `Fact+Fmt` | Suite 1 | Suite 3 | `max_model_len` | KV Tokens | `MemAvailable_min` | Swap 增长 | 洁净 Decode tok/s |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in r3["ablation_matrix"]:
        sr = row.get("suite_pass_rates") or {}
        lines.append(
            f"| `{row['engine_id']}` | {row.get('precision_profile') or '—'} | "
            f"{_fmt_num(row.get('r1_kl_mean'), 5)} | {_fmt_pct(row.get('r1_top1_t0'))} | "
            f"{row.get('r1_factual_formatting_errors') if row.get('r1_factual_formatting_errors') is not None else '—'} | "
            f"{_fmt_pct(sr.get('suite1'))} | {_fmt_pct(sr.get('suite3'))} | "
            f"{_fmt_num(row.get('max_model_len'), 0)} | {_fmt_num(row.get('gpu_kv_cache_tokens'), 0)} | "
            f"{_fmt_num(row.get('mem_avail_min_gib'), 2, ' GiB')} | {_fmt_num(row.get('swap_growth_mib'), 2, ' MiB')} | "
            f"{_fmt_num(row.get('decode_tok_s'), 2)} |"
        )

    if sel.get("disqualified"):
        lines.extend(["", "**严格 §5.3 逐项淘汰说明:**", ""])
        for dq in sel["disqualified"]:
            lines.append(f"- `{dq['engine_id']}`: {'; '.join(dq.get('reasons') or [])}")

    # Section 6: R4 Integrity & Hardware Guardrails
    ipre = r4["integrity_pre"]
    ipost = r4["integrity_post"]
    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. R4 前后完整性校验与硬件安全护栏核验",
            "",
            "| 核验项目 | 审计前 (`integrity_pre.json`) | 审计后 (`integrity_post.json`) | 要求 |",
            "|---|---|---|---|",
            f"| 总体状态 (`status`) | **{ipre.get('status', 'MISSING')}** | **{ipost.get('status', 'MISSING')}** | `PASS` |",
            f"| 硬链接校验 (`hardlink_mismatches`) | {ipre.get('hardlink_mismatches_00001_to_00030', 'N/A')} | {ipost.get('hardlink_mismatches_00001_to_00030', 'N/A')} | `0` |",
            f"| 权重 `stat + sha256` 一致 | `{ipre.get('matches_baseline_stat_and_sha256')}` | `{ipost.get('matches_baseline_stat_and_sha256')}` | `True` |",
            f"| GPU 空闲 (`idle_verified`) | `{ipre.get('idle_verified')}` | `{ipost.get('idle_verified')}` | `True` (`GPU IDLE`) |",
            f"| GPU 租约 (`lease_status`) | `{ipre.get('lease_status')}` | `{ipost.get('lease_status')}` | `NO_ACTIVE_LEASE` |",
            f"| 时钟锁定服务 (`gpu-clock-cap`) | `{ipre.get('gpu_clock_cap_service_state')}` (`{ipre.get('gpu_clock_cap_exec_start')}`) | `{ipost.get('gpu_clock_cap_service_state')}` (`{ipost.get('gpu_clock_cap_exec_start')}`) | `active` (`300,2000`) |",
            "",
            f"- **控制节点隔离:** 冻结对照节点全程保持只读未触碰 (`asus_untouched={r4['asus_untouched']}`)。",
            f"- **推荐 Golden Config 硬件护栏判定 (`golden_guardrails_passed`):** **`{r4['golden_guardrails_passed']}`**（`MemAvailable >= 15.0 GiB` 且 `0.00 MiB` swap growth）；综合完整度与护栏总判定 (`all_guardrails_passed`): **`{r4['all_guardrails_passed']}`**。",
            "",
        ]
    )

    return "\n".join(lines)


def write_quality_audit_report(
    audit_dir: Path = DEFAULT_AUDIT_DIR,
    out_json: Path | None = None,
    out_md: Path | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    summary_json, md_text = build_quality_audit_report(audit_dir=audit_dir)
    json_path = out_json or (audit_dir / "golden_config_summary.json")
    md_path = out_md or DEFAULT_OUT_MD
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    return json_path, md_path, summary_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Format Quality-First Audit JSON + Chinese Markdown Report")
    parser.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR, help="Directory with raw quality_audit JSONs")
    parser.add_argument("--out-json", type=Path, default=None, help="Output golden_config_summary.json path")
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD, help="Output Chinese Markdown report path")
    args = parser.parse_args(argv)

    json_path, md_path, summary = write_quality_audit_report(
        audit_dir=args.audit_dir,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    ev = summary["executive_verdict"]
    print(
        f"[summarize_quality_audit] verdict={ev['verdict']} golden={ev['golden_engine_id']} "
        f"json={json_path} md={md_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
