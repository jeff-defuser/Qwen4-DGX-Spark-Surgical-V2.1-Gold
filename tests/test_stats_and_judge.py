"""Unit tests for statistical confidence intervals, blinded judge protocol, and R3 decision logic."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from bench.stats import (
    RUBRIC_DIMENSIONS,
    bootstrap_ci,
    build_blinded_judge_packets,
    evaluate_ablation_triggers,
    mcnemar_exact_p,
    select_golden_config,
    stratified_paired_bootstrap_ci,
    unblind_judge_verdicts,
    wilson_ci,
    write_blinded_judge_files,
)


def test_wilson_ci_edge_cases_and_bounds() -> None:
    assert wilson_ci(0, 0) == (0.0, 0.0, 0.0)

    p0, lo0, hi0 = wilson_ci(0, 50)
    assert p0 == 0.0
    assert lo0 == pytest.approx(0.0, abs=1e-12)
    assert 0.0 <= lo0 <= hi0 < 0.15

    p1, lo1, hi1 = wilson_ci(50, 50)
    assert p1 == 1.0
    assert 0.85 < lo1 <= p1 <= hi1 <= 1.0

    pm, lom, him = wilson_ci(45, 50)
    assert pm == pytest.approx(0.9)
    assert 0.0 <= lom < pm < him <= 1.0

    with pytest.raises(ValueError):
        wilson_ci(51, 50)
    with pytest.raises(ValueError):
        wilson_ci(-1, 50)


def test_mcnemar_exact_p_symmetry_extremes_and_large_n() -> None:
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(7, 7) == pytest.approx(1.0)
    assert mcnemar_exact_p(12, 3) == pytest.approx(mcnemar_exact_p(3, 12))
    assert mcnemar_exact_p(20, 0) < 1e-5
    # Large m > 1020 branch (uses lgamma instead of math.ldexp)
    p_large = mcnemar_exact_p(600, 450)
    assert 0.0 < p_large < 0.01

    with pytest.raises(ValueError):
        mcnemar_exact_p(-1, 5)


def test_bootstrap_ci_and_stratified_paired_bootstrap_determinism() -> None:
    assert bootstrap_ci([]) == (0.0, 0.0, 0.0)
    assert bootstrap_ci([3.5]) == (3.5, 3.5, 3.5)

    vals = [4.0, 4.5, 5.0, 3.5, 4.25, 4.75, 4.0, 5.0]
    ci1 = bootstrap_ci(vals, "mean", B=2000, seed=42)
    ci2 = bootstrap_ci(vals, "mean", B=2000, seed=42)
    assert ci1 == ci2
    assert ci1[1] <= ci1[0] <= ci1[2]

    p95_a = bootstrap_ci(vals, "p95", B=1000, seed=42)
    p95_b = bootstrap_ci(vals, "p95", B=1000, seed=42)
    assert p95_a == p95_b

    custom_ci = bootstrap_ci(vals, lambda xs: sum(xs) / len(xs), B=500, seed=42)
    assert custom_ci[1] <= custom_ci[0] <= custom_ci[2]

    # Stratified paired bootstrap CI
    ref = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    cand = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    strata = ["2a", "2a", "2a", "2b", "2b", "2b"]
    sp1 = stratified_paired_bootstrap_ci(ref, cand, strata, B=2000, seed=42)
    sp2 = stratified_paired_bootstrap_ci(ref, cand, strata, B=2000, seed=42)
    assert sp1 == sp2
    assert sp1[0] == pytest.approx(2.0 / 6.0)
    assert sp1[1] >= 0.0 and sp1[2] <= 1.0

    with pytest.raises(ValueError):
        stratified_paired_bootstrap_ci([1.0], [1.0, 2.0], ["s1"])


def test_blinded_judge_packets_key_separation_and_roundtrip_unblinding() -> None:
    run_stock = {
        "engine_id": "stock_gold",
        "timestamp": "2026-12-08T00:00:00Z",
        "records": [
            {
                "case_id": "s1_skip",
                "suite": "suite1",
                "subsuite": "1a_json_schema",
                "requires_judge": False,
                "content": '{"ok": true}',
                "grade": {"glitch_free": True, "programmatic_passed": True},
            },
            {
                "case_id": "s2_c1",
                "suite": "suite2",
                "subsuite": "2a_translation",
                "requires_judge": True,
                "expected_lang": "zh",
                "messages": [{"role": "user", "content": "Translate SLA"}],
                "content": "stock_gold translated text",
                "grade": {"glitch_free": True, "programmatic_passed": True},
            },
            {
                "case_id": "s2_c2",
                "suite": "suite2",
                "subsuite": "2b_tone_drafting",
                "requires_judge": True,
                "expected_lang": "en",
                "messages": [{"role": "user", "content": "Draft apology"}],
                "content": "stock_gold apology email",
                "grade": {"glitch_free": True, "programmatic_passed": True},
            },
            {
                "case_id": "s2_only_a",
                "suite": "suite2",
                "subsuite": "2b_tone_drafting",
                "requires_judge": True,
                "content": "missing in b",
            },
        ],
    }
    run_surg = {
        "engine_id": "surgical_u0",
        "timestamp": "2026-12-08T01:00:00Z",
        "records": [
            {
                "case_id": "s2_c1",
                "suite": "suite2",
                "subsuite": "2a_translation",
                "requires_judge": True,
                "content": "surgical_u0 translated text",
                "grade": {"glitch_free": True, "programmatic_passed": True},
            },
            {
                "case_id": "s2_c2",
                "suite": "suite2",
                "subsuite": "2b_tone_drafting",
                "requires_judge": True,
                "content": "surgical_u0 apology email",
                "grade": {"glitch_free": True, "programmatic_passed": True},
            },
            {
                "case_id": "s2_only_b",
                "suite": "suite2",
                "subsuite": "2c_exec_summary",
                "requires_judge": True,
                "content": "missing in a",
            },
        ],
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        p_path = Path(tmpdir) / "judge_packets.json"
        k_path = Path(tmpdir) / "judge_key.json"
        bundle = write_blinded_judge_files(run_stock, run_surg, p_path, k_path, seed=42, batch_size=1)

        packets_doc = json.loads(p_path.read_text(encoding="utf-8"))
        key_doc = json.loads(k_path.read_text(encoding="utf-8"))

        # Intersection pairing: only s2_c1 and s2_c2
        assert [p["case_id"] for p in packets_doc["packets"]] == ["s2_c1", "s2_c2"]
        assert packets_doc["metadata"]["total_pairs"] == 2
        assert packets_doc["metadata"]["num_batches"] == 2
        assert set(key_doc["cases"].keys()) == {"s2_c1", "s2_c2"}

        # Key separation: packet metadata & prompt fields contain no engine IDs
        packets_meta_blob = json.dumps(packets_doc["metadata"])
        assert "stock_gold" not in packets_meta_blob
        assert "surgical_u0" not in packets_meta_blob
        for pkt in packets_doc["packets"]:
            assert "engine_id" not in pkt
            assert "engine_id" not in pkt["Candidate_A"]
            assert "engine_id" not in pkt["Candidate_B"]

        # Deterministic blinding order
        bundle2 = build_blinded_judge_packets(run_stock, run_surg, seed=42, batch_size=1)
        assert bundle2["key_doc"]["cases"] == key_doc["cases"]

        # Construct verdicts giving surgical_u0 5s and stock_gold 3s on s2_c1,
        # and giving stock_gold 5s and surgical_u0 a critical defect flag on s2_c2.
        verdicts: list[dict[str, object]] = []
        for pkt in packets_doc["packets"]:
            cid = pkt["case_id"]
            mapping = key_doc["cases"][cid]
            scores_by_slot: dict[str, dict[str, object]] = {}
            for slot in ("Candidate_A", "Candidate_B"):
                eng = mapping[slot]
                if cid == "s2_c1":
                    val = 5 if eng == "surgical_u0" else 3
                    scores_by_slot[slot] = {d: val for d in RUBRIC_DIMENSIONS} | {"defect_flags": []}
                else:
                    if eng == "stock_gold":
                        scores_by_slot[slot] = {d: 5 for d in RUBRIC_DIMENSIONS} | {"defect_flags": []}
                    else:
                        scores_by_slot[slot] = {d: 5 for d in RUBRIC_DIMENSIONS} | {"defect_flags": ["factual_error"]}
            verdicts.append({"case_id": cid, "subsuite": pkt["subsuite"], **scores_by_slot})

        unblinded = unblind_judge_verdicts(
            verdicts,
            key_doc,
            records_by_engine={"stock_gold": run_stock, "surgical_u0": run_surg},
        )
        assert unblinded["pairwise"]["n_pairs"] == 2
        assert unblinded["pairwise"]["wins_a"] + unblinded["pairwise"]["wins_b"] + unblinded["pairwise"]["ties"] == 2
        # stock_gold failed s2_c1 (mean=3.0 < 4.0) and passed s2_c2 -> 1/2
        assert unblinded["engines"]["stock_gold"]["passed"] == 1
        # surgical_u0 passed s2_c1 and failed s2_c2 (critical defect_flag factual_error despite 5s) -> 1/2
        assert unblinded["engines"]["surgical_u0"]["passed"] == 1

        # Missing verdict must raise
        with pytest.raises(ValueError, match="count mismatch"):
            unblind_judge_verdicts(verdicts[:1], key_doc)

        # Wrong case_id must raise
        bad_id_verdicts = [dict(verdicts[0]), dict(verdicts[1], case_id="wrong_id")]
        with pytest.raises(ValueError, match="case_id set mismatch"):
            unblind_judge_verdicts(bad_id_verdicts, key_doc)


def test_evaluate_ablation_triggers_and_select_golden_config() -> None:
    stock_sum = {
        "suites": {
            "suite1": {"pass_rate": 0.98},
            "suite2": {"pass_rate": 0.96},
            "suite3": {"pass_rate": 0.95},
            "suite4": {"pass_rate": 0.975},
        }
    }
    clean_surg = {
        "overall_glitch_count": 0,
        "suites": {
            "suite1": {"pass_rate": 0.98, "glitch_count": 0},
            "suite2": {"pass_rate": 0.955, "glitch_count": 0},
            "suite3": {"pass_rate": 0.95, "glitch_count": 0},
            "suite4": {"pass_rate": 0.975, "glitch_count": 0},
        },
    }
    clean_kl = {"summary": {"category_counts": {"factual_error": 0, "formatting_error": 0, "language_glitch": 0}}}
    clean_ka = {"summary": {"kl_mean": 0.008, "top1_agreement_t0": 0.98}}

    res_ok = evaluate_ablation_triggers(stock_sum, clean_surg, clean_kl, clean_ka)
    assert res_ok["remediation_triggered"] is False
    assert res_ok["trigger_knob_c"] is False
    assert res_ok["mandatory_knobs"] == ["knob_a", "knob_b"]

    # Trigger > 1.0 pp drop on suite3 + factual KL error + knob_c threshold
    regressed_surg = {
        "overall_glitch_count": 0,
        "suites": {
            "suite1": {"pass_rate": 0.98},
            "suite2": {"pass_rate": 0.96},
            "suite3": {"pass_rate": 0.91},
            "suite4": {"pass_rate": 0.975},
        },
    }
    bad_kl = {"summary": {"category_counts": {"factual_error": 1, "formatting_error": 0, "language_glitch": 0}}}
    bad_ka = {"summary": {"kl_mean": 0.031, "top1_agreement_t0": 0.92}}
    res_bad = evaluate_ablation_triggers(stock_sum, regressed_surg, bad_kl, bad_ka)
    assert res_bad["remediation_triggered"] is True
    assert res_bad["trigger_knob_c"] is True
    assert "suite3" in res_bad["affected_suites"]
    assert "knob_ab" in res_bad["recommended_knobs"]
    assert "knob_c" in res_bad["recommended_knobs"]

    # Golden Config Selection
    stock_base = {"suite_rates": {"suite1": 0.98, "suite2": 0.96, "suite3": 0.95, "suite4": 0.975}}
    candidates = [
        {
            "engine_id": "surgical_u0_bad_mem",
            "suite_rates": {"suite1": 0.98, "suite2": 0.96, "suite3": 0.95, "suite4": 0.975},
            "mem_avail_min_gib": 14.2,
            "swap_growth_mib": 0.0,
            "gpu_clock_cap_active": True,
            "max_model_len": 1048576,
            "gpu_kv_cache_tokens": 1800000,
            "decode_tok_s": 160.0,
            "ttft_ms": 100.0,
        },
        {
            "engine_id": "knob_b_256k",
            "suite_rates": {"suite1": 0.98, "suite2": 0.96, "suite3": 0.95, "suite4": 0.975},
            "mem_avail_min_gib": 18.0,
            "swap_growth_mib": 0.0,
            "gpu_clock_cap_active": True,
            "max_model_len": 262144,
            "gpu_kv_cache_tokens": 300000,
            "decode_tok_s": 140.0,
            "ttft_ms": 120.0,
        },
        {
            "engine_id": "knob_a_1m",
            "suite_rates": {"suite1": 0.98, "suite2": 0.96, "suite3": 0.95, "suite4": 0.975},
            "mem_avail_min_gib": 19.2,
            "swap_growth_mib": 0.0,
            "gpu_clock_cap_active": True,
            "max_model_len": 1048576,
            "gpu_kv_cache_tokens": 1600000,
            "decode_tok_s": 152.0,
            "ttft_ms": 95.0,
        },
        {
            "engine_id": "swap_violator",
            "suite_rates": {"suite1": 0.98, "suite2": 0.96, "suite3": 0.95, "suite4": 0.975},
            "mem_avail_min_gib": 20.0,
            "swap_growth_mib": 4.5,
            "gpu_clock_cap_active": True,
            "max_model_len": 1048576,
            "gpu_kv_cache_tokens": 1600000,
        },
    ]
    sel = select_golden_config(candidates, stock_base)
    assert sel["selected"]["engine_id"] == "knob_a_1m"
    disq_ids = {d["engine_id"] for d in sel["disqualified"]}
    assert disq_ids == {"surgical_u0_bad_mem", "swap_violator"}
