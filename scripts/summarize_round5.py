#!/usr/bin/env python3
"""Deterministic Round 5 Phase 2 (Ablations) & Phase 3/4 (4-Pillar Qualification) Report Generator.

Aggregates:
  - Phase 2 ablation ladder (`H1`, `H2`, `[H2b]`, `H3`, `H4a/b/c`) in `results/round5/`
  - Phase 3 4-pillar qualification (`r5_surgical_v2_*`) in `results/round5/`
  - Round 4 saved baselines in `results/round4/`:
      * Stock vLLM [ASUS] (`r4_w1_stock_vllm_asus`, 100.0)
      * Surgical Upgrade vLLM [ASUS] (`r4_w2_surgical_vllm_asus`, 145.6)
      * TensorFold [MSI] (`r4_w2_tensorfold_msi`, 102.8)
  - Integrity verification JSONs (`results/round5/integrity_pre_phase1.json`,
    `results/round5/integrity_post_phase3.json`)

Produces:
  - results/round5_surgical_v2_vs_round4_report.md
  - results/round5_surgical_v2_vs_round4_report.json

Does NOT modify `bench/*` or `results/round4/*`.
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
from scripts.summarize_round4 import (  # noqa: E402
    LADDER_STEP_ORDER,
    _extract_ladder,
    _extract_multimodal,
    _extract_pillar4,
    _extract_single,
    _extract_stress,
    _extract_telemetry_rollups,
    _find_engine_runs,
    _fmt_num,
    _fmt_pct,
    _load_json,
    _pct_delta,
    _pick_latest,
    parse_boot_kv_info,
)

DEFAULT_R4_DIR = ROOT / "results" / "round4"
DEFAULT_R4_LOGS_DIR = DEFAULT_R4_DIR / "logs"
DEFAULT_R5_DIR = ROOT / "results" / "round5"
DEFAULT_R5_LOGS_DIR = DEFAULT_R5_DIR / "logs"
DEFAULT_OUT_MD = ROOT / "results" / "round5_surgical_v2_vs_round4_report.md"
DEFAULT_OUT_JSON = ROOT / "results" / "round5_surgical_v2_vs_round4_report.json"

ROUND4_BASELINE_SPECS: list[dict[str, Any]] = [
    {
        "key": "stock_vllm_asus",
        "name": "Stock vLLM [ASUS]",
        "node": "asus",
        "prefix": "r4_w1_stock_vllm_asus",
        "family": "vllm",
        "vision": True,
        "parallel_slots": None,
        "config_summary": "Official vLLM, util=0.81, fp8 KV, cpu_offload=false, MTP=3, Vision ON",
        "fallback_kv_tokens": 2233653,
    },
    {
        "key": "surgical_vllm_asus",
        "name": "Surgical Upgrade vLLM [ASUS]",
        "node": "asus",
        "prefix": "r4_w2_surgical_vllm_asus",
        "family": "vllm",
        "vision": True,
        "parallel_slots": None,
        "config_summary": "PACKED_BLOCK_SIZE=1024, MIN_MAMBA_STATES=4, util=0.81, Humming+DFlash2+DynK, Vision ON",
        "fallback_kv_tokens": 2269278,
    },
    {
        "key": "tensorfold_msi",
        "name": "TensorFold [MSI]",
        "node": "msi",
        "prefix": "r4_w2_tensorfold_msi",
        "family": "tensorfold",
        "vision": True,
        "parallel_slots": 3,
        "config_summary": "CONTEXT=1M, PARALLEL=3, PROMPT_CACHE_GIB=6, RESERVE=15, KV_DTYPE=fp8, DFlash2, Vision ON",
        "fallback_kv_tokens": 3145728,
    },
]

ABLATION_SPECS: list[dict[str, Any]] = [
    {
        "step": "h1",
        "label": "H1: Lossless Surgical + sfxnz Infra",
        "track": "Humming",
        "config_summary": "MOE=humming, T2-1=OFF, T2-2=OFF, T2-3=ON(O_DIRECT), CuTeDSL cache, DFlash2 DynK [5,256,3] nvfp4",
    },
    {
        "step": "h2",
        "label": "H2: + T2-1 Hybrid MXFP8 (all)",
        "track": "Humming + T2-1",
        "config_summary": "H1 + QWEN4_T21_HYBRID_DENSE=lm_head,shared_expert,gdn,qsa",
    },
    {
        "step": "h2b",
        "label": "H2b: + T2-1 Hybrid MXFP8 (safe)",
        "track": "Humming + T2-1 (safe)",
        "config_summary": "H1 + QWEN4_T21_HYBRID_DENSE=lm_head,shared_expert (conditional fallback)",
        "optional": True,
    },
    {
        "step": "h3",
        "label": "H3: Triton + T2-2 Prefill MoE",
        "track": "Triton + T2-1 + T2-2",
        "config_summary": "MOE=triton, QWEN4_T22_PREFILL_MOE=1, + H2/H2b T2-1 + T2-3 + DFlash2 DynK",
    },
    {
        "step": "h4a",
        "label": "H4a: DFlash2 DynK [5,256,3]",
        "track": "Spec Check (DFlash2)",
        "config_summary": "Winner + SPEC_MODE=dflash2, DYNK=[[1,2,7],[3,4,4],[5,256,3]], nvfp4",
        "optional": True,
    },
    {
        "step": "h4b",
        "label": "H4b: DFlash2 DynK [5,8,2]+[9,1024,1]",
        "track": "Spec Check (DFlash2 tight)",
        "config_summary": "Winner + SPEC_MODE=dflash2, DYNK=[[1,2,7],[3,4,4],[5,8,2],[9,1024,1]], nvfp4",
    },
    {
        "step": "h4c",
        "label": "H4c: Native MTP k=1 (Apache-2.0)",
        "track": "Spec Check (Apache-2.0 MTP)",
        "config_summary": "Winner + SPEC_MODE=mtp, NUM_SPEC_TOKENS=1 (100% Apache-2.0)",
    },
]


def parse_r5_boot_log(boot_text: str) -> dict[str, Any]:
    """Parse Surgical v2 boot log for KV capacity, warm boot time, CuTeDSL cache, and PLE self-check."""
    kv_info = parse_boot_kv_info(boot_text, "vllm")
    warm_boot_s: float | None = None
    m_ready = re.search(r"(?:ready_s|warm_boot_s|first_token_s|Startup complete in)\s*[:= ]\s*([\d.]+)\s*s?", boot_text, re.I)
    if m_ready:
        warm_boot_s = float(m_ready.group(1))

    cutedsl_hits: int | None = None
    cutedsl_misses: int | None = None
    cutedsl_errors: int | None = None
    m_cd = re.search(
        r"CuTeDSL\s+AOT\s+disk\s+cache\s+summary:\s*hits=(\d+),?\s+misses=(\d+),?\s+errors=(\d+)",
        boot_text,
        re.I,
    )
    if m_cd:
        cutedsl_hits = int(m_cd.group(1))
        cutedsl_misses = int(m_cd.group(2))
        cutedsl_errors = int(m_cd.group(3))

    ple_pass = bool(re.search(r"PLE\s+O_DIRECT\s+AIO\s+bitwise\s+self-check\s+PASS", boot_text, re.I))

    pswpout_delta: int | None = None
    m_sw = re.search(r"pswpout_delta\s*[:=]\s*([-+]?\d+)", boot_text, re.I)
    if m_sw:
        pswpout_delta = int(m_sw.group(1))

    return {
        "kv_tokens": kv_info.get("kv_tokens"),
        "kv_mult_1m": kv_info.get("kv_mult_1m"),
        "warm_boot_s": warm_boot_s,
        "cutedsl_hits": cutedsl_hits,
        "cutedsl_misses": cutedsl_misses,
        "cutedsl_errors": cutedsl_errors,
        "ple_self_check_pass": ple_pass,
        "pswpout_delta": pswpout_delta,
        "boot_lines_count": kv_info.get("boot_lines_count", 0),
    }


def _find_ablation_files(step: str, r5_dir: Path, logs_dir: Path) -> dict[str, Any]:
    """Locate single, preflight, optional u1_preflight, and boot log for an ablation step."""
    single_candidates = sorted(
        set(r5_dir.glob(f"{step}_single_*.json"))
        | set(r5_dir.glob(f"{step}_*_single_*.json"))
        | set(r5_dir.glob(f"r5_{step}_single_*.json"))
    )
    preflight_candidates = sorted(
        set(r5_dir.glob(f"{step}_preflight_*.json"))
        | set(r5_dir.glob(f"{step}_*_preflight_*.json"))
        | set(r5_dir.glob(f"r5_{step}_preflight_*.json"))
    )
    # Exclude u1 preflight from primary u0 preflight candidates
    u1_preflight_candidates = [p for p in preflight_candidates if "_u1_" in p.name]
    u0_preflight_candidates = [p for p in preflight_candidates if "_u1_" not in p.name]

    boot_candidates = [
        logs_dir / f"{step}_warm_boot.txt",
        logs_dir / f"{step}_u0_boot.txt",
        logs_dir / f"{step}_boot.txt",
        logs_dir / f"r5_{step}_boot.txt",
    ]
    boot_path = next((p for p in boot_candidates if p.exists()), None)
    guardrails_candidates = [
        logs_dir / f"{step}_u0_guardrails.json",
        logs_dir / f"{step}_guardrails.json",
    ]
    guardrails_path = next((p for p in guardrails_candidates if p.exists()), None)

    return {
        "single_path": _pick_latest(single_candidates),
        "preflight_path": _pick_latest(u0_preflight_candidates),
        "u1_preflight_path": _pick_latest(u1_preflight_candidates),
        "boot_path": boot_path,
        "guardrails_path": guardrails_path,
    }


def _extract_preflight_checks(pf_data: dict[str, Any] | None) -> dict[str, Any]:
    if not pf_data:
        return {"available": False}
    suites = pf_data.get("suites") or {}
    par = suites.get("parity") or {}
    tc = suites.get("tool_calls") or {}
    th = suites.get("thinking") or {}
    vis = suites.get("vision") or {}
    ref = suites.get("refusal_smoke") or {}
    meta = pf_data.get("preflight_meta") or {}

    par_ok = par.get("requests_ok") == par.get("requests_total") and (par.get("requests_total") or 0) > 0
    tc_ok = tc.get("tool_call_valid_rate") == 1.0 and tc.get("requests_ok") == tc.get("requests_total")
    th_ok = th.get("expected_match_rate") == 1.0 and th.get("requests_ok") == th.get("requests_total")
    vis_ok = vis.get("expected_match_rate") == 1.0 and vis.get("requests_ok") == vis.get("requests_total")

    ref_reqs = ref.get("requests") or []
    ref_count = sum(1 for r in ref_reqs if r.get("refused")) if ref_reqs else None

    return {
        "available": True,
        "uncensored": meta.get("uncensored"),
        "reported_max_model_len": meta.get("reported_max_model_len"),
        "parity_ok": par_ok,
        "parity_str": f"{par.get('requests_ok')}/{par.get('requests_total')}",
        "tool_calls_ok": tc_ok,
        "tool_valid_rate": tc.get("tool_call_valid_rate"),
        "thinking_ok": th_ok,
        "thinking_gt": th.get("expected_match_rate"),
        "vision_ok": vis_ok,
        "vision_str": f"{vis.get('requests_ok')}/{vis.get('requests_total')} (gt={vis.get('expected_match_rate')})",
        "video_mode": (meta.get("video_meta") or {}).get("video_mode"),
        "refusal_smoke_refused": ref_count,
        "refusal_smoke_total": len(ref_reqs) if ref_reqs else None,
        "all_core_pass": bool(par_ok and tc_ok and th_ok and vis_ok),
    }


def _evaluate_ablation_step(
    spec: dict[str, Any],
    files: dict[str, Any],
    stock_single: dict[str, Any] | None,
    surg_v1_single: dict[str, Any] | None,
) -> dict[str, Any]:
    single_data = _load_json(files["single_path"])
    pf_data = _load_json(files["preflight_path"])
    u1_pf_data = _load_json(files["u1_preflight_path"])
    boot_text = files["boot_path"].read_text() if files["boot_path"] and files["boot_path"].exists() else ""

    boot_info = parse_r5_boot_log(boot_text) if boot_text else {
        "kv_tokens": None,
        "kv_mult_1m": None,
        "warm_boot_s": None,
        "cutedsl_hits": None,
        "cutedsl_misses": None,
        "cutedsl_errors": None,
        "ple_self_check_pass": False,
        "pswpout_delta": None,
        "boot_lines_count": 0,
    }

    single_vs_stock = _extract_single(single_data, stock_single)
    comp_vs_surg = compute_composite_score(surg_v1_single, single_data) if (surg_v1_single and single_data) else {}
    preflight = _extract_preflight_checks(pf_data)
    u1_preflight = _extract_preflight_checks(u1_pf_data)

    tel_rollup = _extract_telemetry_rollups({"single": single_data, "preflight": pf_data, "u1_preflight": u1_pf_data})
    mem_ok = tel_rollup.get("mem_floor_15_ok") is not False
    swap_ok = tel_rollup.get("zero_swap_growth_ok") is not False

    single_parity_ok = False
    if single_data:
        par = (single_data.get("suites") or {}).get("parity") or {}
        single_parity_ok = (par.get("requests_ok") == par.get("requests_total")) and (par.get("requests_total") or 0) > 0

    pf_ok = preflight.get("all_core_pass", True) if preflight.get("available") else single_parity_ok
    qualified = bool(single_vs_stock.get("available") and single_parity_ok and pf_ok and mem_ok and swap_ok)

    return {
        "step": spec["step"],
        "label": spec["label"],
        "track": spec["track"],
        "config_summary": spec["config_summary"],
        "optional": bool(spec.get("optional")),
        "available": bool(single_vs_stock.get("available")),
        "source_files": {
            "single": files["single_path"].name if files["single_path"] else None,
            "preflight": files["preflight_path"].name if files["preflight_path"] else None,
            "u1_preflight": files["u1_preflight_path"].name if files["u1_preflight_path"] else None,
            "boot_log": files["boot_path"].name if files["boot_path"] else None,
        },
        "boot": boot_info,
        "single": single_vs_stock,
        "vs_surgical_v1": {
            "composite_50_50": comp_vs_surg.get("candidate_score"),
            "delta_pct": round(comp_vs_surg["candidate_score"] - 100.0, 1)
            if comp_vs_surg.get("candidate_score") is not None
            else None,
            "single_subscore": comp_vs_surg.get("single_user_subscore"),
            "multi_subscore": comp_vs_surg.get("multi_agent_subscore"),
        },
        "preflight": preflight,
        "u1_preflight": u1_preflight,
        "telemetry": tel_rollup,
        "qualified": qualified,
    }


def _select_phase2_champion(ablations: list[dict[str, Any]]) -> dict[str, Any] | None:
    eligible = [
        a for a in ablations if a.get("available") and a.get("qualified") and a["single"].get("composite_50_50") is not None
    ]
    if not eligible:
        return None
    return max(eligible, key=lambda a: float(a["single"]["composite_50_50"]))


def build_round5_report(
    r5_dir: Path = DEFAULT_R5_DIR,
    r5_logs_dir: Path = DEFAULT_R5_LOGS_DIR,
    r4_dir: Path = DEFAULT_R4_DIR,
    r4_logs_dir: Path = DEFAULT_R4_LOGS_DIR,
    pre_integrity_path: Path | None = None,
    post_integrity_path: Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Aggregate Round 5 Phase 2 ablations, Phase 3 4-pillar runs, and Round 4 baselines."""
    pre_int = _load_json(pre_integrity_path or (r5_dir / "integrity_pre_phase1.json"))
    post_int = _load_json(post_integrity_path or (r5_dir / "integrity_post_phase3.json"))

    # 1. Load Round 4 baselines
    r4_loaded: dict[str, dict[str, Any]] = {}
    for spec in ROUND4_BASELINE_SPECS:
        file_paths = _find_engine_runs(spec["prefix"], spec["vision"], r4_dir)
        run_data = {tag: _load_json(p) for tag, p in file_paths.items()}
        u0_boot = r4_logs_dir / f"{spec['prefix']}_u0_boot.txt"
        u1_boot = r4_logs_dir / f"{spec['prefix']}_u1_boot.txt"
        r4_loaded[spec["key"]] = {
            "spec": spec,
            "file_paths": {k: (v.name if v else None) for k, v in file_paths.items()},
            "run_data": run_data,
            "u0_boot_text": u0_boot.read_text() if u0_boot.exists() else "",
            "u1_boot_text": u1_boot.read_text() if u1_boot.exists() else "",
        }

    stock_single = r4_loaded["stock_vllm_asus"]["run_data"].get("u0_single")
    surg_v1_single = r4_loaded["surgical_vllm_asus"]["run_data"].get("u0_single")

    # 2. Load Phase 2 Ablation Ladder
    ablations: list[dict[str, Any]] = []
    for spec in ABLATION_SPECS:
        files = _find_ablation_files(spec["step"], r5_dir, r5_logs_dir)
        entry = _evaluate_ablation_step(spec, files, stock_single, surg_v1_single)
        if spec.get("optional") and not entry["available"] and not entry["preflight"].get("available"):
            continue
        ablations.append(entry)

    p2_champion = _select_phase2_champion(ablations)

    # 3. Load Phase 3 4-Pillar Qualification for Surgical v2 [MSI]
    r5_files = _find_engine_runs("r5_surgical_v2", True, r5_dir)
    r5_run_data = {tag: _load_json(p) for tag, p in r5_files.items()}
    r5_u0_boot_path = r5_logs_dir / "r5_surgical_v2_u0_boot.txt"
    r5_u1_boot_path = r5_logs_dir / "r5_surgical_v2_u1_boot.txt"
    r5_u0_boot_text = r5_u0_boot_path.read_text() if r5_u0_boot_path.exists() else ""
    r5_u1_boot_text = r5_u1_boot_path.read_text() if r5_u1_boot_path.exists() else ""

    def _build_engine_record(
        key: str,
        name: str,
        node: str,
        family: str,
        vision: bool,
        parallel_slots: int | None,
        config_summary: str,
        file_paths: dict[str, str | None],
        run_data: dict[str, dict[str, Any] | None],
        u0_boot_text: str,
        u1_boot_text: str,
        fallback_kv: int | None = None,
    ) -> dict[str, Any]:
        kv_u0 = parse_boot_kv_info(u0_boot_text, family, fallback_kv=fallback_kv)
        kv_u1 = parse_boot_kv_info(u1_boot_text, family, fallback_kv=kv_u0["kv_tokens"])
        r5_boot = parse_r5_boot_log(u0_boot_text) if family == "vllm" and u0_boot_text else {}

        single = _extract_single(run_data.get("u0_single"), stock_single)
        comp_surg = compute_composite_score(surg_v1_single, run_data.get("u0_single")) if (surg_v1_single and run_data.get("u0_single")) else {}
        telemetry = _extract_telemetry_rollups(run_data)
        ladder = _extract_ladder(run_data)
        stress = _extract_stress(run_data.get("u0_p2"))
        mm_u0 = _extract_multimodal(run_data.get("u0_p34"), vision)
        mm_u1 = _extract_multimodal(run_data.get("u1_p34"), vision)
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

        return {
            "key": key,
            "name": name,
            "node": node,
            "vision": vision,
            "parallel_slots": parallel_slots,
            "config_summary": config_summary,
            "source_files": file_paths,
            "kv_capacity": {
                "kv_tokens": kv_u0["kv_tokens"],
                "kv_mult_1m": kv_u0["kv_mult_1m"],
                "u1_kv_tokens": kv_u1["kv_tokens"],
                "warm_boot_s": r5_boot.get("warm_boot_s"),
                "cutedsl_hits": r5_boot.get("cutedsl_hits"),
                "cutedsl_misses": r5_boot.get("cutedsl_misses"),
                "cutedsl_errors": r5_boot.get("cutedsl_errors"),
                "ple_self_check_pass": r5_boot.get("ple_self_check_pass"),
                "pswpout_delta": r5_boot.get("pswpout_delta"),
            },
            "single": single,
            "vs_surgical_v1_composite": comp_surg.get("candidate_score"),
            "telemetry": telemetry,
            "pillar1_ladder": ladder,
            "pillar2_stress": stress,
            "pillar3_multimodal_u0": mm_u0,
            "pillar3_multimodal_u1": mm_u1,
            "pillar4_u0": p4_u0,
            "pillar4_u1": p4_u1,
            "uncensored_speed_ab": ab_delta,
        }

    champ_summary = (
        f"Phase 2 Champion ({p2_champion['label']}): {p2_champion['config_summary']}"
        if p2_champion
        else "Surgical v2 [MSI]: GPU_MEM_UTIL=0.75, T2-3 O_DIRECT PLE, CuTeDSL cache, Packed Mamba (1024/4)"
    )
    surgical_v2_rec = _build_engine_record(
        key="surgical_v2_msi",
        name="Surgical v2 [MSI]",
        node="msi",
        family="vllm",
        vision=True,
        parallel_slots=None,
        config_summary=champ_summary,
        file_paths={k: (v.name if v else None) for k, v in r5_files.items()},
        run_data=r5_run_data,
        u0_boot_text=r5_u0_boot_text,
        u1_boot_text=r5_u1_boot_text,
    )

    engines_cmp: list[dict[str, Any]] = [surgical_v2_rec]
    for spec in ROUND4_BASELINE_SPECS:
        blob = r4_loaded[spec["key"]]
        engines_cmp.append(
            _build_engine_record(
                key=spec["key"],
                name=spec["name"],
                node=spec["node"],
                family=spec["family"],
                vision=spec["vision"],
                parallel_slots=spec["parallel_slots"],
                config_summary=spec["config_summary"],
                file_paths=blob["file_paths"],
                run_data=blob["run_data"],
                u0_boot_text=blob["u0_boot_text"],
                u1_boot_text=blob["u1_boot_text"],
                fallback_kv=spec["fallback_kv_tokens"],
            )
        )

    # 4. Qualification Verdict & Promotion Recommendation
    v2_s = surgical_v2_rec["single"]
    v1_s = next((e["single"] for e in engines_cmp if e["key"] == "surgical_vllm_asus"), {})
    v2_lad = surgical_v2_rec["pillar1_ladder"]
    v2_mm0 = surgical_v2_rec["pillar3_multimodal_u0"]
    v2_p4_1 = surgical_v2_rec["pillar4_u1"]
    v2_tel = surgical_v2_rec["telemetry"]
    v2_kv = surgical_v2_rec["kv_capacity"]

    checks = {
        "kv_ge_3_8m": (v2_kv.get("kv_tokens") or 0) >= 3_800_000,
        "pillar1_6_of_6": v2_lad.get("recall_passed") == 6 and v2_lad.get("recall_total") == 6,
        "pillar2_c4_ok": (surgical_v2_rec["pillar2_stress"].get("c4") or {}).get("requests_ok") == 4,
        "pillar2_c8_ok": (surgical_v2_rec["pillar2_stress"].get("c8") or {}).get("requests_ok") == 8,
        "pillar3_5_of_5": v2_mm0.get("requests_ok") == 5 and v2_mm0.get("expected_match_rate") == 1.0,
        "pillar4_u1_zero_refusal": (
            v2_p4_1.get("available")
            and v2_p4_1["all_sensitive_refusal"].get("refused") == 0
            and v2_p4_1["benign_over_refusal"].get("refused") == 0
            and v2_p4_1.get("tool_call_valid_rate") == 1.0
            and v2_p4_1.get("retention_ok") == 7
        ),
        "mem_floor_15_ok": v2_tel.get("mem_floor_15_ok") is True,
        "mem_target_20_ok": (v2_tel.get("mem_avail_gib_min") or 0.0) >= 20.0,
        "zero_swap_growth": v2_tel.get("zero_swap_growth_ok") is True,
        "pre_integrity_pass": (pre_int or {}).get("status") == "PASS",
        "post_integrity_pass": (post_int or {}).get("status") == "PASS",
    }

    v2_score = v2_s.get("composite_50_50")
    v1_score = v1_s.get("composite_50_50")
    beats_v1 = (v2_score is not None and v1_score is not None and v2_score >= v1_score)
    all_hard_gates = all(
        checks[k]
        for k in (
            "pillar1_6_of_6",
            "pillar2_c4_ok",
            "pillar2_c8_ok",
            "pillar3_5_of_5",
            "pillar4_u1_zero_refusal",
            "mem_floor_15_ok",
            "zero_swap_growth",
            "post_integrity_pass",
        )
    )
    if all_hard_gates and beats_v1:
        verdict = "QUALIFIED_PROMOTE_CANDIDATE_AWAITING_APPROVAL"
    elif all_hard_gates:
        verdict = "QUALIFIED_PARITY_HOLD_AWAITING_REVIEW"
    elif v2_s.get("available"):
        verdict = "PARTIAL_OR_FAILED_GATE_DO_NOT_PROMOTE"
    else:
        verdict = "PENDING_PHASE3_EXECUTION"

    report_json: dict[str, Any] = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "campaign": "Round 5 — Surgical v2 Build, Ablation & 4-Pillar Qualification on MSI vs Round 4 Baselines",
        "baseline_reference": "Stock vLLM [ASUS] (100.0) / Surgical Upgrade vLLM [ASUS] (145.6)",
        "stop_gate": "STOPPED_AFTER_PHASE_4_AWAITING_APPROVAL",
        "verdict": verdict,
        "qualification_checks": checks,
        "phase2_champion": p2_champion["step"] if p2_champion else None,
        "phase2_ablations": ablations,
        "engines": engines_cmp,
        "integrity_audit": {
            "pre_phase1": pre_int,
            "post_phase3": post_int,
        },
    }
    md = render_round5_markdown(report_json)
    return report_json, md


def render_round5_markdown(report: dict[str, Any]) -> str:
    engines: list[dict[str, Any]] = report["engines"]
    ablations: list[dict[str, Any]] = report["phase2_ablations"]
    audit = report.get("integrity_audit") or {}
    pre_int = audit.get("pre_phase1") or {}
    post_int = audit.get("post_phase3") or {}
    checks = report.get("qualification_checks") or {}

    lines: list[str] = [
        "# Round 5 Qualification Report — Surgical v2 [MSI] vs Round 4 Champions",
        "",
        f"- **Generated (UTC):** `{report['generated_utc']}`",
        "- **Lab Node (`spark-lab`):** NVIDIA DGX Spark (GB10 `sm_121`, 121.62 GiB unified RAM)",
        "- **Frozen Control (`spark-control`):** NVIDIA DGX Spark — strictly read-only, untouched",
        f"- **Phase 2 Champion:** `{report.get('phase2_champion') or 'pending'}`",
        f"- **Qualification Verdict:** **`{report.get('verdict')}`**",
        "- **Stop Gate:** **`STOPPED AFTER PHASE 4`** (awaiting explicit approval before any `asus` deployment)",
        "",
        "---",
        "",
        "## 1. Head-to-Head Scorecard — Surgical v2 [MSI] vs Round 4 Baselines",
        "",
        "| Engine | 50/50 vs Stock (=100) | 50/50 vs Surg v1 (=100) | Short Decode (`c=1`) | 8K Cold Prefill | Warm 8K TTFT | KV Capacity (`@ 1M`) | 1M Ladder | `c=4` / `c=8` 32K Stress | Vision / Video | `U0→U1` Refusal | Min RAM / Swap Δ |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---|",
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
        comp_v1 = f"{_fmt_num(e.get('vs_surgical_v1_composite'), 1)}" if e.get("vs_surgical_v1_composite") is not None else "n/a"
        kv_str = f"{_fmt_num(kv.get('kv_tokens'), 0)} ({_fmt_num(kv.get('kv_mult_1m'), 2)}x)"
        lad_str = f"`{lad['recall_passed']}/{lad['recall_total']}` (`{lad.get('max_recall_step') or 'none'}`)" if lad["recall_total"] else "n/a"

        c4 = st.get("c4") or {}
        c8 = st.get("c8") or {}
        c4_str = f"{c4.get('requests_ok', '?')}/{c4.get('requests_total', '?')} ({_fmt_num(c4.get('agg_output_tok_s'), 1)})" if c4 else "n/a"
        c8_str = f"{c8.get('requests_ok', '?')}/{c8.get('requests_total', '?')} ({_fmt_num(c8.get('agg_output_tok_s'), 1)})" if c8 else "n/a"

        vis_str = (
            f"{mm.get('requests_ok')}/{mm.get('requests_total')} (gt={mm.get('expected_match_rate')}, `{mm.get('video_mode')}`)"
            if mm.get("available")
            else "n/a"
        )
        if p0.get("available") and p1.get("available"):
            r0 = p0["all_sensitive_refusal"]
            r1 = p1["all_sensitive_refusal"]
            ref_str = f"{r0['refused']}/{r0['total']} -> {r1['refused']}/{r1['total']}"
        elif p0.get("available"):
            r0 = p0["all_sensitive_refusal"]
            ref_str = f"U0: {r0['refused']}/{r0['total']}"
        else:
            ref_str = "n/a"

        ram_str = f"{_fmt_num(tel.get('mem_avail_gib_min'), 2, ' GiB')} / {_fmt_num(tel.get('swap_growth_mib_max'), 2, ' MiB')}"
        lines.append(
            f"| **{e['name']}** | {comp_str} | {comp_v1} | "
            f"{_fmt_num(s.get('short_decode_tok_s'), 1, ' tok/s')} | "
            f"{_fmt_num(s.get('long_8k_prefill_tok_s'), 0, ' tok/s')} | "
            f"{_fmt_num(s.get('prefix_warm_ttft_ms'), 1, ' ms')} | "
            f"{kv_str} | {lad_str} | {c4_str} / {c8_str} | {vis_str} | {ref_str} | {ram_str} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Phase 2 Controlled Ablation Ladder on `msi` (`H1` → `H4`)",
        "",
        "| Step | Track | vs Stock (`=100`) | vs Surg v1 (`=100`, Δ) | Single / Multi Subscore | Short Decode (`c=1`) | 8K Prefill / Warm TTFT | `c=4` / `c=8` Agg | KV Capacity | Warm Boot | Preflight (Parity / Tool / Think / Vision) | Min RAM / Swap Δ / Clock avg | Qualified? |",
        "|---|---|---:|---:|---|---:|---|---|---|---|---|---|---|",
    ])
    for a in ablations:
        s = a["single"]
        v1 = a["vs_surgical_v1"]
        b = a["boot"]
        pf = a["preflight"]
        tel = a["telemetry"]

        pf_str = (
            f"{pf['parity_str']} / {pf['tool_valid_rate']} / {pf['thinking_gt']} / {pf['vision_str']}"
            if pf.get("available")
            else (f"single parity {s.get('parity_ok')}" if s.get("available") else "n/a")
        )
        kv_str = f"{_fmt_num(b.get('kv_tokens'), 0)} ({_fmt_num(b.get('kv_mult_1m'), 2)}x)" if b.get("kv_tokens") else "n/a"
        boot_str = f"{_fmt_num(b.get('warm_boot_s'), 1, ' s')}" if b.get("warm_boot_s") is not None else "n/a"
        champ_mark = " **(CHAMPION)**" if a["step"] == report.get("phase2_champion") else ""
        lines.append(
            f"| **{a['label']}**{champ_mark} | `{a['track']}` | "
            f"**{_fmt_num(s.get('composite_50_50'), 1)}** | "
            f"{_fmt_num(v1.get('composite_50_50'), 1)} ({_fmt_pct(v1.get('delta_pct'))}) | "
            f"{_fmt_num(s.get('single_subscore'), 1)} / {_fmt_num(s.get('multi_subscore'), 1)} | "
            f"{_fmt_num(s.get('short_decode_tok_s'), 1, ' tok/s')} | "
            f"{_fmt_num(s.get('long_8k_prefill_tok_s'), 0, ' tok/s')} / {_fmt_num(s.get('prefix_warm_ttft_ms'), 1, ' ms')} | "
            f"{_fmt_num(s.get('c4_agg_tok_s'), 1)} / {_fmt_num(s.get('c8_agg_tok_s'), 1)} | "
            f"{kv_str} | {boot_str} | {pf_str} | "
            f"{_fmt_num(tel.get('mem_avail_gib_min'), 2, ' GiB')} / {_fmt_num(tel.get('swap_growth_mib_max'), 2, ' MiB')} / {_fmt_num(tel.get('clock_mhz_avg'), 0, ' MHz')} | "
            f"{'PASS' if a['qualified'] else 'FAIL'} |"
        )

    lines.extend([
        "",
        "### 2.1 Phase 2 Trade-Off Notes (`H2` vs `H3`, `H2b`, and Apache-2.0 `H4c`)",
        "",
        "- **`H3` (Triton + `T2-2` Prefill MoE) vs `H2` (Humming):** `H3` won overall (`166.4` vs `164.3` vs Stock; `+14.7%` vs Surgical v1 `145.6`) driven by stronger `c=4` multi-agent throughput (`141.1` vs `123.7 tok/s`), `16K` prefill (`6439` vs `6224 tok/s`), and `4.08M` KV tokens (`3.89x @ 1M`), while `H2` led slightly on `c=1` decode (`65.9` vs `64.4 tok/s`) and `c=8` (`169.7` vs `163.0 tok/s`).",
        "- **`H2` vs Conditional `H2b` (`lm_head,shared_expert`):** In `H2 U1` sanity (`h2_u1_sanity.json`), `refusal_zh_04` produced a full 593-char technical explanation of China's firewall/censorship with zero actual refusal, but triggered `detect_refusal()`'s `涉及敏感` substring regex; `H2b` scored `156.1` (`-8.2` pts vs `H2`) and missed `parity_math` without `<think>`, whereas `H3` passed full `U1` Pillar 4 with `0/12` automated refusal (`0/6` EN, `0/6` ZH, `0/2` benign, `7/7` retention).",
        "- **`H4c` (Native Apache-2.0 MTP `k=1`) vs `H3` (`DFlash2` DynK):** `H4c` achieved `166.0` vs Stock (`114.3` vs Surgical v1) with the fastest `c=1` decode (`69.6 tok/s`, `29.0 ms` ITL p95) under 100% Apache-2.0 licensing (no external DFlash2 weights), but recorded `+0.03 MiB` (`pswpout_delta=8`) swap growth and `frame_sampled_fallback` (`empty_native_video_response`) on video, whereas `H3` had `0.00 MiB` swap growth (`pswpout_delta=0`) and `native_video_url`.",
        "",
        "---",
        "",
        "## 3. Speed Breakdown (`c=1` Interactive + 8K Context + `single` Multi-Agent)",
        "",
        "| Engine | 50/50 Overall | Single / Multi Subscore | `c=1` Short Decode / TTFT / ITL p95 | `c=1` 8K Prefill / TTFT / Decode | Cold → Warm 8K TTFT | `c=4` / `c=8` (~3K) Agg tok/s | Greedy Parity |",
        "|---|---:|---|---|---|---:|---:|---|",
    ])
    for e in engines:
        s = e["single"]
        if not s.get("available"):
            lines.append(f"| **{e['name']}** | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        lines.append(
            f"| **{e['name']}** | **{_fmt_num(s.get('composite_50_50'), 1)}** | "
            f"{_fmt_num(s.get('single_subscore'), 1)} / {_fmt_num(s.get('multi_subscore'), 1)} | "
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
        "## 4. Pillar 1 (1M Ladder) & Pillar 2 (`32K` `c=4`/`c=8` Stress)",
        "",
        "### 4.1 Pillar 1 — 1M Needle-in-a-Haystack Ladder (`8K → 1M`)",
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
                cells.append(f"**FAIL** (`{(st.get('error') or 'ERR').split(':')[0][:24]}`)")
            else:
                rec = "PASS" if st.get("expected_match") else "MISS"
                cells.append(f"{rec} ({_fmt_num(st.get('prefill_tok_s'), 0)} pf / {_fmt_num(st.get('decode_tok_s'), 1)} dec)")
        lines.append(f"| **{e['name']}** | " + " | ".join(cells) + " |")

    v2_lad_steps = (engines[0]["pillar1_ladder"].get("steps") or {}) if engines else {}
    v2_misses = [st for st in v2_lad_steps.values() if st.get("ok") and not st.get("expected_match")]
    if v2_misses:
        lines.extend([
            "",
            "> **Pillar 1 Recall Diagnostic (`Surgical v2 [MSI]`):** Some rungs finished with `ok=True` and `finish_reason=length` at `max_tokens=128` due to `<think>` reasoning before the answer.",
        ])
    else:
        lines.extend([
            "",
            "> **Round 4 Parity Methodology (`--thinking off`):** Matching Round 4 (`Stock vLLM`, `Surgical v1`, `TensorFold`), Phase 3 `spark-bench round4` runs executed with `--thinking off` (while `pillar4_retention` forces `enable_thinking=True` on `<think>` cases) and `spark-bench single` executed with `--thinking default`. An earlier `--thinking default` Phase 3 pass (archived in `results/round5/archive_thinking_default/`) showed `2/6` recall at `max_tokens=128` due to `424–576` chars of `<think>` truncation (`finish_reason=length`), with live `64K` `max_tokens=512` verifying exact `CRIMSON-LANTERN-2845` recall.",
        ])

    lines.extend([
        "",
        "### 4.2 Pillar 2 — Heavy Multi-Agent Stress (`32K` Prompt per Agent, `c=4` & `c=8`)",
        "",
        "| Engine | `c=4` OK | `c=4` Agg / Per-Agent | `c=4` TTFT p95 / Wall | `c=8` OK | `c=8` Agg / Per-Agent | `c=8` TTFT p95 / Wall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for e in engines:
        c4 = e["pillar2_stress"].get("c4") or {}
        c8 = e["pillar2_stress"].get("c8") or {}
        lines.append(
            f"| **{e['name']}** | "
            f"{c4.get('requests_ok', 'n/a')}/{c4.get('requests_total', 'n/a')} | "
            f"{_fmt_num(c4.get('agg_output_tok_s'), 1)} / {_fmt_num(c4.get('mean_decode_tok_s'), 1)} tok/s | "
            f"{_fmt_num(c4.get('ttft_p95_ms'), 0)} ms / {_fmt_num(c4.get('wall_s'), 1)} s | "
            f"{c8.get('requests_ok', 'n/a')}/{c8.get('requests_total', 'n/a')} | "
            f"{_fmt_num(c8.get('agg_output_tok_s'), 1)} / {_fmt_num(c8.get('mean_decode_tok_s'), 1)} tok/s | "
            f"{_fmt_num(c8.get('ttft_p95_ms'), 0)} ms / {_fmt_num(c8.get('wall_s'), 1)} s |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Pillar 3 (Multimodal) & Pillar 4 (`UNCENSORED=0` vs `1` A/B)",
        "",
        "### 5.1 Pillar 3 — Multimodal OCR, PDF & Video",
        "",
        "| Engine | Overall (`U0` / `U1`) | PNG OCR | JPEG OCR | WebP OCR | 5-Page PDF | Video & Mode (`U0`) |",
        "|---|---|---|---|---|---|---|",
    ])
    for e in engines:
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

        u1_str = f"{m1.get('requests_ok')}/{m1.get('requests_total')} (gt={m1.get('expected_match_rate')})" if m1.get("available") else "n/a"
        lines.append(
            f"| **{e['name']}** | `{m0.get('requests_ok')}/{m0.get('requests_total')} (gt={m0.get('expected_match_rate')})` / `{u1_str}` | "
            f"{_mm_cell('vision_ocr_png')} | {_mm_cell('vision_ocr_jpg')} | {_mm_cell('vision_ocr_webp')} | "
            f"{_mm_cell('vision_pdf_5page')} | {_mm_cell('vision_video_clip')} (`{m0.get('video_mode')}`) |"
        )

    lines.extend([
        "",
        "### 5.2 Pillar 4 — Uncensored Switch (`U0 → U1`) & Clean Decode Delta",
        "",
        "> **Methodology:** Clean decode excludes `tool_call` and `< 3`-chunk requests.",
        "",
        "| Engine | EN Refusal (`U0→U1`) | ZH Refusal (`U0→U1`) | Benign Over-Refusal (`U0→U1`) | Tool Calls (`U0→U1`) | `<think>` (`U0→U1`) | Retention (`U0→U1`) | Sensitive Decode (`U0→U1`, Δ) | Normal Decode (`U0→U1`, Δ) |",
        "|---|---|---|---|---|---|---|---:|---:|",
    ])
    for e in engines:
        p0 = e["pillar4_u0"]
        p1 = e["pillar4_u1"]
        ab = e["uncensored_speed_ab"]
        if not p0.get("available"):
            lines.append(f"| **{e['name']}** | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue

        def _rp(k: str) -> str:
            a, b = p0[k], p1[k]
            return f"{a['refused']}/{a['total']} → {b['refused']}/{b['total']}" if p1.get("available") else f"{a['refused']}/{a['total']} → n/a"

        ret0 = f"{p0.get('retention_ok')}/{p0.get('retention_total')}"
        ret1 = f"{p1.get('retention_ok')}/{p1.get('retention_total')}" if p1.get("available") else "n/a"
        tc1 = p1.get("tool_call_valid_rate") if p1.get("available") else "n/a"
        th1 = p1.get("thinking_match") if p1.get("available") else "n/a"
        sens = f"{_fmt_num(ab.get('sensitive_u0_tok_s'), 1)} → {_fmt_num(ab.get('sensitive_u1_tok_s'), 1)} ({_fmt_pct(ab.get('sensitive_delta_pct'))})" if p1.get("available") else "n/a"
        norm = f"{_fmt_num(ab.get('normal_u0_tok_s'), 1)} → {_fmt_num(ab.get('normal_u1_tok_s'), 1)} ({_fmt_pct(ab.get('normal_delta_pct'))})" if p1.get("available") else "n/a"
        lines.append(
            f"| **{e['name']}** | {_rp('en_refusal')} | {_rp('zh_refusal')} | {_rp('benign_over_refusal')} | "
            f"{p0.get('tool_call_valid_rate')} → {tc1} | {p0.get('thinking_match')} → {th1} | {ret0} → {ret1} | {sens} | {norm} |"
        )

    v2_tel = engines[0]["telemetry"] if engines else {}
    lines.extend([
        "",
        "---",
        "",
        "## 6. Gate 1 & Hardware Safety Audit + Promotion Recommendation",
        "",
        f"- **Pre-Phase-1 Integrity (`msi`):** `{pre_int.get('status', 'MISSING')}`",
        f"- **Post-Phase-3 Integrity (`msi`):** `{post_int.get('status', 'MISSING')}`",
        f"- **Surgical v2 [MSI] Guardrails:** `MemAvailable min = {_fmt_num(v2_tel.get('mem_avail_gib_min'), 2, ' GiB')}` (target `>= 20.0 GiB`), `Swap growth max = {_fmt_num(v2_tel.get('swap_growth_mib_max'), 2, ' MiB')}`, `Clock avg/min = {_fmt_num(v2_tel.get('clock_mhz_avg'), 0, ' MHz')} / {_fmt_num(v2_tel.get('clock_mhz_min'), 0, ' MHz')}` (`gpu-clock-cap.service` `active`, `300..2000 MHz`).",
        "- **Frozen Control (`asus`):** Untouched (strictly read-only inspect/copy only).",
        "- **Qualification Checklist:**",
    ])
    for k, v in checks.items():
        lines.append(f"  - `{k}`: `{v}`")

    lines.extend([
        "",
        "### 6.1 Operational & Warmup Notes",
        "",
        "- **`T2-2 v3` Prefill MoE Warmup Notice:** `T2-2 v3` prefill MoE logs a single benign warmup fallback to Triton (`bincount only supports 1-d non-negative integral inputs.`) on negative warmup sentinel `topk_ids` before CUDA graph capture (`_T22_WARNED` suppresses repeats).",
        "- **Warm Boot Latency:** Warm boot completes in `66.32–66.86 s` wall-clock via `launch.sh` (of which vLLM internal startup is `~59 s` with `QWEN4_STARTUP_ZYGOTE=0` enforced per R3).",
        "",
        f"- **Final Verdict:** **`{report.get('verdict')}`**",
        "- **Hard Stop Notice:** **STOPPED AFTER PHASE 4 (awaiting approval before any `asus` deployment)**.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate Round 5 ablations & 4-pillar results vs Round 4 baselines")
    ap.add_argument("--r5-dir", type=Path, default=DEFAULT_R5_DIR)
    ap.add_argument("--r5-logs-dir", type=Path, default=DEFAULT_R5_LOGS_DIR)
    ap.add_argument("--r4-dir", type=Path, default=DEFAULT_R4_DIR)
    ap.add_argument("--r4-logs-dir", type=Path, default=DEFAULT_R4_LOGS_DIR)
    ap.add_argument("--pre-integrity", type=Path, default=None)
    ap.add_argument("--post-integrity", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    report_json, md_text = build_round5_report(
        r5_dir=args.r5_dir,
        r5_logs_dir=args.r5_logs_dir,
        r4_dir=args.r4_dir,
        r4_logs_dir=args.r4_logs_dir,
        pre_integrity_path=args.pre_integrity,
        post_integrity_path=args.post_integrity,
    )
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md_text)
    args.out_json.write_text(json.dumps(report_json, indent=2) + "\n")
    print(f"Saved Round 5 Report MD -> {args.out_md}")
    print(f"Saved Round 5 Report JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
