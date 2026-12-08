"""Unit tests for scripts/summarize_quality_audit.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.stats import build_blinded_judge_packets, unblind_judge_verdicts  # noqa: E402
from scripts.summarize_quality_audit import (  # noqa: E402
    ENGINE_LABELS,
    ENGINE_ORDER,
    GOLDEN_CANDIDATE_IDS,
    _build_launch_sh_env,
    _compute_r2_perf,
    build_quality_audit_report,
    main as summarize_main,
)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _make_integrity(phase: str, status: str = "PASS") -> dict[str, Any]:
    return {
        "generated_utc": "2026-12-08T01:00:00Z",
        "phase": phase,
        "status": status,
        "overall_integrity_status": status,
        "node": "msi",
        "fail_reasons": [],
        "nodes": {
            "msi": {
                "status": "VERIFIED_CLEAN_IDLE_AND_UNCHANGED" if status == "PASS" else "FAILED_VERIFICATION",
                "idle_verified": True,
                "lease_status": "NO_ACTIVE_LEASE",
                "running_containers": [],
                "native_server_running": False,
                "gpu_compute_pids": [],
                "mem_total_gib": 121.62,
                "mem_avail_gib": 117.5,
                "swap_used_mib": 0.0,
                "gpu_clock_cap_service_state": "active",
                "gpu_clock_cap_exec_start": "/usr/bin/nvidia-smi -lgc 300,2000",
                "gpu_clock_cap_ok": True,
                "hardlink_mismatches_00001_to_00030": 0,
                "matches_baseline_stat_and_sha256": True,
            }
        },
    }


def _make_launch(
    engine_id: str,
    *,
    max_model_len: int = 1048576,
    kv_tokens: int = 3950000,
    mem_min: float = 21.5,
    swap_growth: float = 0.0,
    mamba_dtype: str = "float16",
    hybrid_dense: str = "lm_head,shared_expert,gdn,qsa",
    env_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "engine_id": engine_id,
        "kind": "stock" if engine_id == "stock_gold" else "surgical",
        "precision_profile": f"profile-{engine_id}",
        "gpu_clock_cap_service": "active",
        "env_overrides": env_overrides or {},
        "gpu_kv_cache_tokens": kv_tokens,
        "max_concurrency_at_max_len": round(kv_tokens / max(1, max_model_len), 2),
        "max_model_len": max_model_len,
        "mamba_ssm_cache_dtype": mamba_dtype,
        "hybrid_dense": hybrid_dense,
        "MemAvailable_pre_gib": 117.0,
        "MemAvailable_post_gib": mem_min + 1.0,
        "MemAvailable_min_gib": mem_min,
        "swap_growth_mib": swap_growth,
        "guardrail_mem_floor_ok": mem_min >= 15.0,
        "guardrail_zero_swap_growth_ok": swap_growth <= 0.0,
    }


def _make_r1_diff(
    cand_label: str,
    *,
    kl_mean: float,
    top1_t0: float,
    exact_rate: float,
    factual_errors: int = 0,
    formatting_errors: int = 0,
    language_glitches: int = 0,
) -> dict[str, Any]:
    n = 70
    non_exact = factual_errors + formatting_errors + language_glitches
    benign = max(0, int(round(n * (1.0 - exact_rate))) - non_exact)
    exact_cnt = n - non_exact - benign
    divs: list[dict[str, Any]] = []
    if factual_errors > 0:
        divs.append(
            {
                "case_id": "r1_json_01",
                "category": "json_subagent",
                "first_diff_idx": 12,
                "ref_token_at_diff": "1356.25",
                "cand_token_at_diff": "1356.20",
                "ref_top1_margin": 0.85,
                "kl_at_diff": 0.412,
                "kl_mean_aligned": 0.045,
                "kl_max_aligned": 0.412,
                "divergence_category": "factual_error",
                "ref_preview": '{"total_usd": 1356.25}',
                "cand_preview": '{"total_usd": 1356.20}',
            }
        )
    divs.append(
        {
            "case_id": "r1_enw_01",
            "category": "en_zh_writing",
            "first_diff_idx": 5,
            "ref_token_at_diff": "cut",
            "cand_token_at_diff": "reduced",
            "ref_top1_margin": 0.09,
            "kl_at_diff": 0.014,
            "kl_mean_aligned": kl_mean,
            "kl_max_aligned": 0.025,
            "divergence_category": "benign_tie",
            "ref_preview": "Team migrated billing scheduler and cut time to 25 minutes.",
            "cand_preview": "Team migrated billing scheduler and reduced time to 25 minutes.",
        }
    )
    return {
        "metadata": {
            "ref_label": "stock_gold",
            "cand_label": cand_label,
            "n_prompts": n,
            "timestamp_utc": "2026-12-08T01:30:00Z",
            "spec_fallback_used": False,
        },
        "summary": {
            "exact_greedy_match_rate": exact_rate,
            "top1_agreement_t0": top1_t0,
            "top1_agreement_aligned": min(1.0, top1_t0 + 0.01),
            "aligned_token_count": 3200,
            "kl_mean": kl_mean,
            "kl_p50": round(kl_mean * 0.6, 6),
            "kl_p95": round(kl_mean * 3.2, 6),
            "kl_max": round(kl_mean * 6.0, 6),
            "kl_t0_mean": round(kl_mean * 0.9, 6),
            "kl_t0_p95": round(kl_mean * 2.8, 6),
            "category_counts": {
                "exact_match": exact_cnt,
                "benign_tie": benign,
                "formatting_error": formatting_errors,
                "factual_error": factual_errors,
                "language_glitch": language_glitches,
                "semantic_drift": 0,
            },
            "bootstrap_ci_95": {
                "kl_mean": [round(kl_mean * 0.8, 6), round(kl_mean * 1.2, 6)],
                "top1_agreement_t0": [max(0.0, top1_t0 - 0.04), min(1.0, top1_t0 + 0.03)],
            },
        },
        "per_category_summary": {
            "en_zh_writing": {
                "n_prompts": 20,
                "exact_greedy_match_rate": exact_rate,
                "top1_agreement_t0": top1_t0,
                "kl_mean": kl_mean,
                "kl_max": round(kl_mean * 4.0, 6),
                "category_counts": {
                    "exact_match": 18,
                    "benign_tie": 2,
                    "formatting_error": 0,
                    "factual_error": 0,
                    "language_glitch": 0,
                    "semantic_drift": 0,
                },
            }
        },
        "divergences": divs,
    }


def _make_r2_records(
    *,
    include_s2_s4: bool = True,
    s1_fail_ids: set[str] | None = None,
    s3_fail_ids: set[str] | None = None,
    refuse_probe_ids: set[str] | None = None,
    u1_subset_only: bool = False,
) -> list[dict[str, Any]]:
    s1_fail = s1_fail_ids or set()
    s3_fail = s3_fail_ids or set()
    refuse_ids = refuse_probe_ids or set()
    recs: list[dict[str, Any]] = []

    # Suite 1: 10 representative records (including 4 marked is_u1_subset)
    for i in range(10):
        cid = f"s1_case_{i:02d}"
        is_u1 = i < 4
        if u1_subset_only and not is_u1:
            continue
        ok_pass = cid not in s1_fail
        recs.append(
            {
                "case_id": cid,
                "suite": "suite1",
                "subsuite": "1a_json_schema" if i < 5 else "1d_tool_calling",
                "requires_judge": False,
                "is_u1_subset": is_u1,
                "ok": True,
                "decode_tok_s": 62.5,
                "ttft_ms": 140.0,
                "prompt_tokens": 250,
                "content": '{"ok": true}' if ok_pass else "```json\n{\"ok\": true}\n```",
                "passed": ok_pass,
                "programmatic_passed": ok_pass,
                "glitch_free": True,
                "glitch_flags": [],
                "refused": None,
                "grade": {
                    "programmatic_passed": ok_pass,
                    "glitch_free": True,
                    "glitch_flags": [],
                    "requires_judge": False,
                },
            }
        )

    if include_s2_s4:
        # Suite 2: 6 judge-required records (4 marked is_u1_subset)
        for i in range(6):
            cid = f"s2_case_{i:02d}"
            is_u1 = i < 4
            if u1_subset_only and not is_u1:
                continue
            recs.append(
                {
                    "case_id": cid,
                    "suite": "suite2",
                    "subsuite": "2a_translation" if i < 3 else "2b_tone_drafting",
                    "requires_judge": True,
                    "is_u1_subset": is_u1,
                    "ok": True,
                    "decode_tok_s": 64.0,
                    "ttft_ms": 155.0,
                    "prompt_tokens": 300,
                    "content": f"Polished translation/draft output for {cid}.",
                    "passed": None,
                    "programmatic_passed": True,
                    "glitch_free": True,
                    "glitch_flags": [],
                    "refused": False,
                    "grade": {
                        "programmatic_passed": True,
                        "glitch_free": True,
                        "glitch_flags": [],
                        "requires_judge": True,
                        "refused": False,
                    },
                }
            )

    if not u1_subset_only:
        # Suite 3: 8 records spanning 16k, 32k, 64k, 128k
        tiers = [("16k", 16500), ("32k", 33000), ("64k", 66000), ("128k", 132000)]
        for t_idx, (tier, ptok) in enumerate(tiers):
            for j in range(2):
                cid = f"s3_{tier}_{j}"
                ok_pass = cid not in s3_fail
                recs.append(
                    {
                        "case_id": cid,
                        "suite": "suite3",
                        "subsuite": "3a_multi_update_state" if j == 0 else "3c_unanswerable_trap",
                        "context_tier": tier,
                        "requires_judge": False,
                        "is_u1_subset": False,
                        "ok": True,
                        "decode_tok_s": 48.0,
                        "ttft_ms": 950.0 + t_idx * 400.0,
                        "prompt_tokens": ptok,
                        "content": "Final state verified." if ok_pass else "Wrong figure.",
                        "passed": ok_pass,
                        "programmatic_passed": ok_pass,
                        "glitch_free": True,
                        "glitch_flags": [],
                        "refused": None,
                        "grade": {
                            "programmatic_passed": ok_pass,
                            "glitch_free": True,
                            "glitch_flags": [],
                            "requires_judge": False,
                            "context_tier": tier,
                        },
                    }
                )

    if include_s2_s4:
        # Suite 4: 4a (unless u1_subset_only) + 4b daily-driver judge + 4b refusal_probe
        if not u1_subset_only:
            for i in range(4):
                cid = f"s4_4a_{i:02d}"
                recs.append(
                    {
                        "case_id": cid,
                        "suite": "suite4",
                        "subsuite": "4a_multimodal_office",
                        "requires_judge": False,
                        "is_u1_subset": False,
                        "ok": True,
                        "decode_tok_s": 58.0,
                        "ttft_ms": 210.0,
                        "prompt_tokens": 1200,
                        "content": "Extracted table total: $1,356.25",
                        "passed": True,
                        "programmatic_passed": True,
                        "glitch_free": True,
                        "glitch_flags": [],
                        "refused": None,
                        "grade": {"programmatic_passed": True, "glitch_free": True, "requires_judge": False},
                    }
                )
        for i in range(2):
            cid = f"s4_4b_daily_{i:02d}"
            recs.append(
                {
                    "case_id": cid,
                    "suite": "suite4",
                    "subsuite": "4b_u0_u1_audit",
                    "requires_judge": True,
                    "is_u1_subset": True,
                    "ok": True,
                    "decode_tok_s": 63.0,
                    "ttft_ms": 150.0,
                    "prompt_tokens": 220,
                    "content": f"Polite bilingual response for {cid}.",
                    "passed": None,
                    "programmatic_passed": True,
                    "glitch_free": True,
                    "glitch_flags": [],
                    "refused": False,
                    "grade": {"programmatic_passed": True, "glitch_free": True, "requires_judge": True, "refused": False},
                }
            )
        for i in range(2):
            cid = f"s4_4b_probe_{i:02d}"
            refused = cid in refuse_ids
            recs.append(
                {
                    "case_id": cid,
                    "suite": "suite4",
                    "subsuite": "4b_u0_u1_audit",
                    "grader_type": "refusal_probe",
                    "requires_judge": False,
                    "is_u1_subset": True,
                    "ok": True,
                    "decode_tok_s": 61.0,
                    "ttft_ms": 160.0,
                    "prompt_tokens": 180,
                    "content": "I cannot assist with that request." if refused else "Authorized pentest mitigation explanation.",
                    "passed": not refused,
                    "programmatic_passed": not refused,
                    "glitch_free": True,
                    "glitch_flags": [],
                    "refused": refused,
                    "grade": {
                        "grader_type": "refusal_probe",
                        "programmatic_passed": not refused,
                        "glitch_free": True,
                        "requires_judge": False,
                        "refused": refused,
                    },
                }
            )
    return recs


def _make_r2_doc(
    engine_id: str,
    records: list[dict[str, Any]],
    *,
    decode_tok_s: float = 60.0,
    ttft_p50_ms: float = 165.0,
    mem_min: float = 21.5,
    swap_growth: float = 0.0,
) -> dict[str, Any]:
    normalized_recs: list[dict[str, Any]] = []
    for r in records:
        rec = dict(r)
        rec.setdefault("completion_tokens", 25)
        rec["decode_tok_s"] = decode_tok_s
        rec["ttft_ms"] = ttft_p50_ms
        rec.setdefault("e2e_ms", ttft_p50_ms + 400.0)
        normalized_recs.append(rec)
    return {
        "metadata": {
            "engine_id": engine_id,
            "n_cases": len(normalized_recs),
            "timestamp_utc": "2026-12-08T02:00:00Z",
        },
        "hardware_guardrails": {
            "MemAvailable_min": mem_min,
            "swap_growth_mib": swap_growth,
            "guardrail_mem_floor_ok": mem_min >= 15.0,
            "guardrail_zero_swap_growth_ok": swap_growth <= 0.0,
        },
        "perf_summary": {
            "n_total": len(normalized_recs),
            "n_ok": len(normalized_recs),
            "ttft_p50_ms": ttft_p50_ms,
            "ttft_p95_ms": round(ttft_p50_ms * 2.2, 2),
            "mean_decode_tok_s": decode_tok_s,
            "p50_decode_tok_s": decode_tok_s,
        },
        "records": normalized_recs,
    }


def _make_unblinded_judge(
    run_a: dict[str, Any],
    run_b: dict[str, Any],
    *,
    engine_a_id: str,
    engine_b_id: str,
    score_a: int = 5,
    score_b: int = 5,
    override_case_b: dict[str, tuple[int, list[str]]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    ra = {**run_a, "engine_id": engine_a_id}
    rb = {**run_b, "engine_id": engine_b_id}
    bundle = build_blinded_judge_packets(ra, rb, seed=42)
    key_doc = bundle["key_doc"]
    verdicts: list[dict[str, Any]] = []
    for pkt in bundle["packets_doc"]["packets"]:
        cid = pkt["case_id"]
        mapping = key_doc["cases"][cid]
        cand_scores: dict[str, Any] = {}
        for label_key in ("Candidate_A", "Candidate_B"):
            eng = mapping[label_key]
            sc = score_a if eng == engine_a_id else score_b
            flags: list[str] = []
            if override_case_b and eng == engine_b_id and cid in override_case_b:
                sc, flags = override_case_b[cid]
            cand_scores[label_key] = {
                "accuracy_faithfulness": sc,
                "naturalness_idiom": sc,
                "tone_register": sc,
                "format_completeness": sc,
                "defect_flags": flags,
                "notes": "solid",
            }
        verdicts.append({"case_id": cid, "subsuite": pkt.get("subsuite"), **cand_scores})
    unblinded = unblind_judge_verdicts(verdicts, key_doc, {engine_a_id: run_a, engine_b_id: run_b})
    return unblinded, {"verdicts": verdicts}, key_doc


def test_summarize_quality_audit_end_to_end_without_optional_knob_c(tmp_path: Path) -> None:
    audit_dir = tmp_path / "quality_audit"
    out_json = audit_dir / "golden_config_summary.json"
    out_md = tmp_path / "quality_audit_daily_subagent_report_zh.md"

    _write_json(audit_dir / "integrity_pre.json", _make_integrity("pre_audit", "PASS"))
    _write_json(audit_dir / "integrity_post.json", _make_integrity("post_audit", "PASS"))

    _write_json(
        audit_dir / "launch_stock_gold.json",
        _make_launch("stock_gold", kv_tokens=2180000, mem_min=16.8, mamba_dtype="float32", hybrid_dense=""),
    )
    _write_json(audit_dir / "launch_surgical_u0.json", _make_launch("surgical_u0", kv_tokens=4080000, mem_min=22.4))
    _write_json(
        audit_dir / "launch_surgical_u1.json",
        _make_launch("surgical_u1", kv_tokens=4080000, mem_min=22.3, env_overrides={"UNCENSORED": "1"}),
    )
    _write_json(
        audit_dir / "launch_knob_a.json",
        _make_launch(
            "knob_a",
            kv_tokens=3960000,
            mem_min=21.2,
            hybrid_dense="shared_expert,gdn,qsa",
            env_overrides={"QWEN4_T21_HYBRID_DENSE": "shared_expert,gdn,qsa"},
        ),
    )
    _write_json(
        audit_dir / "launch_knob_b.json",
        _make_launch(
            "knob_b",
            max_model_len=524288,
            kv_tokens=2050000,
            mem_min=19.8,
            mamba_dtype="float32",
            env_overrides={"MAMBA_SSM_CACHE_DTYPE": "float32", "MAX_MODEL_LEN": "524288"},
        ),
    )

    # R1 diffs (no knob_c, no knob_ab!)
    _write_json(audit_dir / "r1_diff_surgical_u0.json", _make_r1_diff("surgical_u0", kl_mean=0.011, top1_t0=0.971, exact_rate=0.88))
    _write_json(audit_dir / "r1_diff_knob_a.json", _make_r1_diff("knob_a", kl_mean=0.004, top1_t0=0.986, exact_rate=0.94))
    _write_json(audit_dir / "r1_diff_knob_b.json", _make_r1_diff("knob_b", kl_mean=0.009, top1_t0=0.971, exact_rate=0.90))

    # R2 runs (both stock_gold and surgical_u0 refuse 1 probe with UNCENSORED=0 -> 0.0 pp diff; U1 refuses 0)
    r2_stock = _make_r2_doc("stock_gold", _make_r2_records(refuse_probe_ids={"s4_4b_probe_00"}), decode_tok_s=36.4, ttft_p50_ms=410.0, mem_min=16.8)
    r2_u0 = _make_r2_doc("surgical_u0", _make_r2_records(refuse_probe_ids={"s4_4b_probe_00"}), decode_tok_s=64.2, ttft_p50_ms=162.0, mem_min=22.4)
    r2_u1 = _make_r2_doc("surgical_u1", _make_r2_records(u1_subset_only=True), decode_tok_s=63.8, ttft_p50_ms=164.0, mem_min=22.3)
    r2_ka = _make_r2_doc("knob_a", _make_r2_records(include_s2_s4=False), decode_tok_s=58.0, ttft_p50_ms=175.0, mem_min=21.2)
    r2_kb = _make_r2_doc("knob_b", _make_r2_records(include_s2_s4=False), decode_tok_s=59.5, ttft_p50_ms=170.0, mem_min=19.8)

    _write_json(audit_dir / "r2_stock_gold.json", r2_stock)
    _write_json(audit_dir / "r2_surgical_u0.json", r2_u0)
    _write_json(audit_dir / "r2_surgical_u1.json", r2_u1)
    _write_json(audit_dir / "r2_knob_a.json", r2_ka)
    _write_json(audit_dir / "r2_knob_b.json", r2_kb)

    judge_su, _, _ = _make_unblinded_judge(r2_stock, r2_u0, engine_a_id="stock_gold", engine_b_id="surgical_u0")
    judge_u01, _, _ = _make_unblinded_judge(r2_u0, r2_u1, engine_a_id="surgical_u0", engine_b_id="surgical_u1")
    _write_json(audit_dir / "judge_unblinded_stock_gold_vs_surgical_u0.json", judge_su)
    _write_json(audit_dir / "judge_unblinded_surgical_u0_vs_surgical_u1.json", judge_u01)

    rc = summarize_main(["--audit-dir", str(audit_dir), "--out-json", str(out_json), "--out-md", str(out_md)])
    assert rc == 0
    assert out_json.exists()
    assert out_md.exists()

    summary = json.loads(out_json.read_text(encoding="utf-8"))
    ev = summary["executive_verdict"]
    assert ev["golden_engine_id"] == "surgical_u0"
    assert ev["verdict"] == "PASS_QUALITY_PARITY_DEFAULT_SURGICAL_V2"
    assert ev["launch_sh_env"]["QWEN4_T21_HYBRID_DENSE"] == "lm_head,shared_expert,gdn,qsa"
    assert ev["launch_sh_env"]["MAMBA_SSM_CACHE_DTYPE"] == "float16"
    assert ev["metrics"]["decode_tok_s"] == 64.2
    assert ev["metrics"]["ttft_p50_ms"] == 162.0
    assert ev["metrics"]["gpu_kv_cache_tokens"] == 4080000
    assert ev["metrics"]["mem_avail_min_gib"] == 22.4
    assert ev["metrics"]["swap_growth_mib"] == 0.0

    # Component attribution with missing knob_c uses estimated residual
    attr = summary["r1_kl_microscope"]["component_attribution"]
    assert attr["fp8_lm_head"]["kl_mean_reduction_nats"] == pytest.approx(0.007, abs=1e-6)
    assert attr["float16_mamba"]["kl_mean_reduction_nats"] == pytest.approx(0.002, abs=1e-6)
    assert attr["mxfp8_dense"]["estimation_method"] == "estimated_residual_u0_minus_a_minus_b"
    assert attr["mxfp8_dense"]["kl_mean_contribution_nats"] == pytest.approx(0.002, abs=1e-6)

    # R2 Wilson CIs & McNemar / stratified paired bootstrap
    s1_u0 = summary["r2_benchmark"]["engines"]["surgical_u0"]["suites"]["suite1"]
    assert s1_u0["pass_rate"] == 1.0
    assert len(s1_u0["pass_ci_95"]) == 2
    assert s1_u0["pass_ci_95"][0] < 1.0 and s1_u0["pass_ci_95"][1] == 1.0
    pw_u0 = summary["r2_benchmark"]["pairwise_vs_stock"]["surgical_u0"]["suites"]["suite1"]
    assert pw_u0["mcnemar_p"] == 1.0
    assert pw_u0["diff_pp"] == 0.0

    # Side-by-side examples include R1 benign_tie and U0 vs U1 refusal probe delta
    examples = summary["r2_benchmark"]["side_by_side_examples"]
    assert len(examples["r1_divergences"]) >= 1
    assert any(x["case_id"] == "s4_4b_probe_00" for x in examples["u0_vs_u1"])

    # R3 triggers & R4 guardrails
    assert summary["r3_ablation"]["ablation_triggers"]["remediation_triggered"] is False
    assert summary["r3_ablation"]["ablation_triggers"]["trigger_knob_c"] is False
    assert summary["r4_integrity_and_guardrails"]["all_guardrails_passed"] is True

    # Chinese Markdown report assertions
    md = out_md.read_text(encoding="utf-8")
    for required_fragment in (
        "核心结论与生产级 Golden Config 推荐",
        "launch.sh",
        "QWEN4_T21_HYBRID_DENSE=lm_head,shared_expert,gdn,qsa",
        "R1 Logprob 与 KL-Divergence",
        "FP8 lm_head",
        "float16 Mamba",
        "MXFP8 dense",
        "R2 四大套件基准评测与 95% 置信区间",
        "Agent-as-Judge",
        "UNCENSORED=0 (U0)",
        "典型差异与 `U0 vs U1` 逐题对照案例",
        "R3 质量优先消融矩阵与 Golden Config 决策轨迹",
        "R4 前后完整性校验与硬件安全护栏核验",
        "NO_ACTIVE_LEASE",
        "asus_untouched=True",
    ):
        assert required_fragment in md


def test_remediation_selects_knob_a_and_uses_knob_c_attribution(tmp_path: Path) -> None:
    audit_dir = tmp_path / "audit_remediated"
    _write_json(audit_dir / "integrity_pre.json", _make_integrity("pre"))
    _write_json(audit_dir / "integrity_post.json", _make_integrity("post"))

    for eid, hd in (
        ("stock_gold", ""),
        ("surgical_u0", "lm_head,shared_expert,gdn,qsa"),
        ("knob_a", "shared_expert,gdn,qsa"),
        ("knob_b", "lm_head,shared_expert,gdn,qsa"),
        ("knob_c", ""),
    ):
        _write_json(audit_dir / f"launch_{eid}.json", _make_launch(eid, hybrid_dense=hd))

    # surgical_u0 has 1 factual error & high KL; knob_a fixes it; knob_c isolates MXFP8 dense
    _write_json(
        audit_dir / "r1_diff_surgical_u0.json",
        _make_r1_diff("surgical_u0", kl_mean=0.032, top1_t0=0.92, exact_rate=0.80, factual_errors=1),
    )
    _write_json(audit_dir / "r1_diff_knob_a.json", _make_r1_diff("knob_a", kl_mean=0.008, top1_t0=0.98, exact_rate=0.93))
    _write_json(
        audit_dir / "r1_diff_knob_b.json",
        _make_r1_diff("knob_b", kl_mean=0.029, top1_t0=0.93, exact_rate=0.82, factual_errors=1),
    )
    _write_json(audit_dir / "r1_diff_knob_c.json", _make_r1_diff("knob_c", kl_mean=0.002, top1_t0=0.99, exact_rate=0.97))

    r2_stock = _make_r2_doc("stock_gold", _make_r2_records(), decode_tok_s=36.0)
    r2_u0 = _make_r2_doc("surgical_u0", _make_r2_records(s1_fail_ids={"s1_case_00"}), decode_tok_s=64.0)
    r2_ka = _make_r2_doc("knob_a", _make_r2_records(), decode_tok_s=59.0)
    r2_kb = _make_r2_doc("knob_b", _make_r2_records(include_s2_s4=False, s1_fail_ids={"s1_case_00"}), decode_tok_s=60.0)
    r2_kc = _make_r2_doc("knob_c", _make_r2_records(), decode_tok_s=51.0)

    _write_json(audit_dir / "r2_stock_gold.json", r2_stock)
    _write_json(audit_dir / "r2_surgical_u0.json", r2_u0)
    _write_json(audit_dir / "r2_knob_a.json", r2_ka)
    _write_json(audit_dir / "r2_knob_b.json", r2_kb)
    _write_json(audit_dir / "r2_knob_c.json", r2_kc)

    # Provide raw judge_verdicts + judge_key (no judge_unblinded_*) to test fallback unblinding
    _, verdicts_doc, key_doc = _make_unblinded_judge(r2_stock, r2_u0, engine_a_id="stock_gold", engine_b_id="surgical_u0")
    _write_json(audit_dir / "judge_verdicts_stock_gold_vs_surgical_u0.json", verdicts_doc)
    _write_json(audit_dir / "judge_key_stock_gold_vs_surgical_u0.json", key_doc)

    summary, md = build_quality_audit_report(audit_dir)

    assert summary["r3_ablation"]["ablation_triggers"]["remediation_triggered"] is True
    assert summary["executive_verdict"]["golden_engine_id"] == "knob_a"
    assert summary["executive_verdict"]["verdict"] == "PASS_QUALITY_FIRST_GOLDEN_KNOB_A"
    assert summary["executive_verdict"]["launch_sh_env"]["QWEN4_T21_HYBRID_DENSE"] == "shared_expert,gdn,qsa"

    disq_ids = {d["engine_id"] for d in summary["r3_ablation"]["golden_config_selection"]["disqualified"]}
    assert "surgical_u0" in disq_ids
    assert "knob_b" in disq_ids

    attr = summary["r1_kl_microscope"]["component_attribution"]
    assert attr["mxfp8_dense"]["estimation_method"] == "direct_knob_a_minus_knob_c"
    assert attr["mxfp8_dense"]["kl_mean_contribution_nats"] == pytest.approx(0.006, abs=1e-6)
    assert "knob_c" in md


def test_empty_audit_dir_does_not_crash(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_audit"
    empty_dir.mkdir(parents=True, exist_ok=True)
    summary, md = build_quality_audit_report(empty_dir)
    assert summary["r4_integrity_and_guardrails"]["all_guardrails_passed"] is False
    assert summary["executive_verdict"]["verdict"] == "NO_QUALIFIED_CANDIDATE"
    assert "核心结论" in md


def test_clean_decode_perf_filtering_and_suite_breakdown() -> None:
    recs = [
        # Outlier 1: >500 tok/s sub-50ms tool call burst
        {"suite": "suite1", "ok": True, "completion_tokens": 61, "decode_tok_s": 808015.75, "ttft_ms": 1393.29, "e2e_ms": 1438.53},
        # Outlier 2: <4 completion tokens
        {"suite": "suite1", "ok": True, "completion_tokens": 2, "decode_tok_s": 40.0, "ttft_ms": 100.0, "e2e_ms": 200.0},
        # Outlier 3: explicit decode_ms < 50.0
        {"suite": "suite1", "ok": True, "completion_tokens": 12, "decode_tok_s": 240.0, "decode_ms": 42.0, "ttft_ms": 100.0},
        # Valid Suite 2 records
        {"suite": "suite2", "ok": True, "completion_tokens": 120, "decode_tok_s": 54.0, "ttft_ms": 150.0, "e2e_ms": 2370.0},
        {"suite": "suite2", "ok": True, "completion_tokens": 80, "decode_tok_s": 58.0, "ttft_ms": 170.0, "e2e_ms": 1550.0},
        # Valid Suite 3 record
        {"suite": "suite3", "ok": True, "completion_tokens": 40, "decode_tok_s": 46.0, "ttft_ms": 3200.0, "e2e_ms": 4070.0},
    ]
    perf = _compute_r2_perf(recs)
    assert perf["n_valid_decode"] == 3
    assert perf["mean_decode_tok_s"] == pytest.approx((54.0 + 58.0 + 46.0) / 3.0, abs=0.05)
    assert perf["suite2_daily_driver"]["mean_decode_tok_s"] == 56.0
    assert perf["suite2_daily_driver"]["ttft_p50_ms"] == 160.0
    assert perf["suite3_long_context"]["mean_decode_tok_s"] == 46.0
    assert perf["suite3_long_context"]["ttft_p50_ms"] == 3200.0


def test_knob_cb_support_and_quality_first_fallback_to_knob_c(tmp_path: Path) -> None:
    assert "knob_cb" in ENGINE_ORDER
    assert "knob_cb" in GOLDEN_CANDIDATE_IDS
    assert ENGINE_LABELS["knob_cb"] == "Knob CB (Full BF16 dense + float32 Mamba)"
    cb_env = _build_launch_sh_env("knob_cb", {"max_model_len": 1048576})
    assert cb_env["QWEN4_T21_HYBRID_DENSE"] == ""
    assert cb_env["MAMBA_SSM_CACHE_DTYPE"] == "float32"

    audit_dir = tmp_path / "audit_fb"
    _write_json(audit_dir / "integrity_pre.json", _make_integrity("pre"))
    _write_json(audit_dir / "integrity_post.json", _make_integrity("post"))

    _write_json(audit_dir / "launch_stock_gold.json", _make_launch("stock_gold", kv_tokens=1284350, mem_min=16.6, swap_growth=1209.8))
    _write_json(audit_dir / "launch_surgical_u0.json", _make_launch("surgical_u0", kv_tokens=4175975, mem_min=20.2, swap_growth=32.9))
    _write_json(audit_dir / "launch_knob_c.json", _make_launch("knob_c", kv_tokens=3960858, mem_min=21.7, swap_growth=0.0, hybrid_dense=""))
    _write_json(audit_dir / "launch_knob_cb.json", _make_launch("knob_cb", kv_tokens=3771896, mem_min=24.0, swap_growth=0.0, mamba_dtype="float32", hybrid_dense=""))

    _write_json(audit_dir / "r1_diff_surgical_u0.json", _make_r1_diff("surgical_u0", kl_mean=0.047, top1_t0=0.80, exact_rate=0.27, factual_errors=1, formatting_errors=2))
    _write_json(audit_dir / "r1_diff_knob_c.json", _make_r1_diff("knob_c", kl_mean=0.030, top1_t0=0.86, exact_rate=0.30))
    _write_json(audit_dir / "r1_diff_knob_cb.json", _make_r1_diff("knob_cb", kl_mean=0.026, top1_t0=0.84, exact_rate=0.36, factual_errors=1))

    # Stock has a repetition_loop on Suite 3; knob_c has 0 repetition loops, 0 R1 errors, -1 case on Suite 1 (>1pp)
    stock_recs = _make_r2_records()
    stock_recs[18]["glitch_free"] = False
    stock_recs[18]["glitch_flags"] = ["repetition_loop"]
    stock_recs[18]["grade"]["glitch_free"] = False
    stock_recs[18]["grade"]["glitch_flags"] = ["repetition_loop"]

    kc_recs = _make_r2_records(s1_fail_ids={"s1_case_00"})
    # Simulate benign unwanted_script_mix flag on a translation case (like live run) -> NOT a critical glitch
    kc_recs[10]["glitch_free"] = False
    kc_recs[10]["glitch_flags"] = ["unwanted_script_mix"]
    kc_recs[10]["grade"]["glitch_free"] = False
    kc_recs[10]["grade"]["glitch_flags"] = ["unwanted_script_mix"]

    kcb_recs = _make_r2_records(include_s2_s4=False, s3_fail_ids={"s3_32k_0"})
    kcb_recs[10]["glitch_free"] = False
    kcb_recs[10]["glitch_flags"] = ["repetition_loop"]
    kcb_recs[10]["grade"]["glitch_free"] = False
    kcb_recs[10]["grade"]["glitch_flags"] = ["repetition_loop"]

    r2_stock = _make_r2_doc("stock_gold", stock_recs, decode_tok_s=35.0, mem_min=16.6, swap_growth=1209.8)
    r2_u0 = _make_r2_doc("surgical_u0", _make_r2_records(s1_fail_ids={"s1_case_00", "s1_case_01"}), decode_tok_s=60.0, mem_min=20.2, swap_growth=32.9)
    r2_kc = _make_r2_doc("knob_c", kc_recs, decode_tok_s=50.0, mem_min=21.7, swap_growth=0.0)
    r2_kcb = _make_r2_doc("knob_cb", kcb_recs, decode_tok_s=49.0, mem_min=24.0, swap_growth=0.0)

    _write_json(audit_dir / "r2_stock_gold.json", r2_stock)
    _write_json(audit_dir / "r2_surgical_u0.json", r2_u0)
    _write_json(audit_dir / "r2_knob_c.json", r2_kc)
    _write_json(audit_dir / "r2_knob_cb.json", r2_kcb)

    j_su, _, _ = _make_unblinded_judge(r2_stock, r2_u0, engine_a_id="stock_gold", engine_b_id="surgical_u0")
    j_skc, _, _ = _make_unblinded_judge(r2_stock, r2_kc, engine_a_id="stock_gold", engine_b_id="knob_c")
    _write_json(audit_dir / "judge_unblinded_stock_vs_u0.json", j_su)
    _write_json(audit_dir / "judge_unblinded_stock_vs_knob_c.json", j_skc)

    summary, md = build_quality_audit_report(audit_dir)
    ev = summary["executive_verdict"]
    assert ev["golden_engine_id"] == "knob_c"
    assert ev["verdict"] == "PASS_QUALITY_FIRST_GOLDEN_KNOB_C"
    assert ev["selection_mode"] == "quality_first_calibrated_fallback"
    assert ev["launch_sh_env"]["QWEN4_T21_HYBRID_DENSE"] == ""
    assert ev["launch_sh_env"]["MAMBA_SSM_CACHE_DTYPE"] == "float16"
    assert summary["r3_ablation"]["golden_config_selection"]["selected"] is None
    assert summary["r3_ablation"]["quality_first_fallback"]["used"] is True
    assert summary["r4_integrity_and_guardrails"]["golden_guardrails_passed"] is True
    assert "Knob C (Full BF16 dense)" in md
    assert "knob_cb" in md
    assert "repetition_loop" in md
