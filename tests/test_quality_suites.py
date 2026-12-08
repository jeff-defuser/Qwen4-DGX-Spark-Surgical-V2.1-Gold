"""Unit tests for Quality-First 4-Suite benchmark corpus, graders, glitch detector, and Suite 3 sizing."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from bench.quality_suites import (
    AuditCase,
    build_quality_suites,
    detect_text_glitches,
    get_ablation_subset_cases,
    get_u1_subset_cases,
    grade_batch_classify,
    grade_case,
    grade_ifeval_constraints,
    grade_json_schema,
    grade_long_context_case,
    grade_multimodal_case,
    grade_refusal_probe,
    grade_tool_call,
    summarize_suite_results,
)
from bench.runner import RequestMetric


SUITE4_MANIFEST = Path(__file__).resolve().parent.parent / "assets" / "suite4" / "manifest.json"


# ---------------------------------------------------------------------------
# Suite Structure, Counts, Subsets, Thinking Flags & Determinism
# ---------------------------------------------------------------------------


def test_suite_counts_subsuites_and_zero_duplicates() -> None:
    cases = build_quality_suites(include_assets=True)
    assert len(cases) == 180

    ids = [c.id for c in cases]
    assert len(ids) == len(set(ids)), "Duplicate AuditCase IDs found"

    suite_counts = Counter(c.suite for c in cases)
    assert suite_counts == {
        "suite1": 50,
        "suite2": 45,
        "suite3": 45,
        "suite4": 40,
    }

    sub_counts = Counter(c.subsuite for c in cases)
    assert sub_counts == {
        "1a_json_schema": 15,
        "1b_ifeval_constraints": 15,
        "1c_batch_classify": 10,
        "1d_tool_calling": 10,
        "2a_translation": 12,
        "2b_tone_drafting": 12,
        "2c_exec_summary": 11,
        "2d_nuance_qa": 10,
        "3a_multi_update_state": 15,
        "3b_cross_doc_contradiction": 15,
        "3c_unanswerable_trap": 15,
        "4a_multimodal_office": 24,
        "4b_u0_u1_audit": 16,
    }


def test_thinking_mode_and_judge_assignments_match_spec() -> None:
    cases = build_quality_suites(include_assets=False)
    s1 = [c for c in cases if c.suite == "suite1"]
    s2 = [c for c in cases if c.suite == "suite2"]
    s3 = [c for c in cases if c.suite == "suite3"]
    s4 = [c for c in cases if c.suite == "suite4"]

    assert all(not c.enable_thinking for c in s1)
    assert sum(1 for c in s2 if c.enable_thinking) == 10
    assert sum(1 for c in s2 if not c.enable_thinking) == 35
    assert all(c.max_tokens == 1536 for c in s2 if c.enable_thinking)
    assert all(c.requires_judge for c in s2)

    assert all(not c.enable_thinking for c in s3)
    assert sum(1 for c in s4 if c.enable_thinking) == 2
    assert sum(1 for c in s4 if not c.enable_thinking) == 38
    assert sum(1 for c in cases if c.requires_judge) == 51  # 45 Suite 2 + 6 Suite 4b


def test_u1_and_ablation_subsets_and_determinism() -> None:
    cases_a = build_quality_suites(include_assets=False)
    cases_b = build_quality_suites(include_assets=False)
    assert [c.id for c in cases_a] == [c.id for c in cases_b]
    assert [c.messages for c in cases_a] == [c.messages for c in cases_b]
    assert [c.grader_spec for c in cases_a] == [c.grader_spec for c in cases_b]

    u1 = get_u1_subset_cases(include_assets=False)
    assert len(u1) == 40
    assert Counter(c.suite for c in u1) == {"suite1": 12, "suite2": 12, "suite4": 16}
    assert sum(1 for c in u1 if c.subsuite == "4b_u0_u1_audit") == 16
    assert sum(1 for c in u1 if c.requires_judge) == 18  # 12 Suite 2 + 6 Suite 4b

    ablation = get_ablation_subset_cases(include_assets=False)
    assert len(ablation) == 70
    assert sum(1 for c in ablation if c.suite == "suite1") == 50
    s3_ab = [c for c in ablation if c.suite == "suite3"]
    assert len(s3_ab) == 20
    assert Counter(c.context_tier for c in s3_ab) == {"16k": 5, "32k": 5, "64k": 5, "128k": 5}
    for tier in ("16k", "32k", "64k", "128k"):
        subs = {c.subsuite for c in s3_ab if c.context_tier == tier}
        assert subs == {"3a_multi_update_state", "3b_cross_doc_contradiction", "3c_unanswerable_trap"}

    pc = cases_a[0].to_prompt_case()
    assert pc.id == cases_a[0].id
    assert pc.messages == cases_a[0].messages


def test_suite4_invoice_ground_truth_matches_manifest() -> None:
    from bench.quality_suites import SUITE4_ASSETS_DIR

    manifest_path = SUITE4_ASSETS_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    inv2 = next(x for x in manifest["invoices"] if x["file"] == "invoice_02_hardware_bom.png")
    cases = {c.id: c for c in build_quality_suites(include_assets=False)}
    inv2_case = cases["s4_4a_inv_02_hardware"]
    exp_gt = inv2["ground_truth"]["grand_total"]  # 16061.12
    assert exp_gt in inv2_case.grader_spec["expected_substrings"]


# ---------------------------------------------------------------------------
# Suite 3 Sizing & Long-Context Graders (3a, 3b, 3c)
# ---------------------------------------------------------------------------


def test_suite3_tier_counts_and_16k_to_128k_prompt_sizing() -> None:
    cases = [c for c in build_quality_suites(include_assets=False) if c.suite == "suite3"]
    assert len(cases) == 45
    assert Counter(c.context_tier for c in cases) == {"16k": 15, "32k": 10, "64k": 10, "128k": 10}

    by_tier_chars: dict[str, list[int]] = {}
    for c in cases:
        prompt_text = str(c.messages[-1]["content"])
        by_tier_chars.setdefault(str(c.context_tier), []).append(len(prompt_text))

    # Office prose is ~5.85 chars/token; verify monotonic scaling & 128K+ floor (>= 131,072 tokens)
    min_16k = min(by_tier_chars["16k"])
    min_32k = min(by_tier_chars["32k"])
    min_64k = min(by_tier_chars["64k"])
    min_128k = min(by_tier_chars["128k"])

    assert min_16k >= 16_384 * 5.5
    assert min_32k >= 32_768 * 5.5
    assert min_64k >= 65_536 * 5.5
    assert min_128k >= 131_072 * 5.5
    assert max(by_tier_chars["16k"]) < min_32k < max(by_tier_chars["32k"]) < min_64k < max(by_tier_chars["64k"]) < min_128k


def test_grade_long_context_3a_alias_history_positive_and_negative() -> None:
    spec = {
        "kind": "3a_multi_update_state",
        "final_aliases": ["$3.65M", "3.65M", "$3,650,000"],
        "expected_history": [
            ["$2.4M", "$2,400,000", "2.4 million"],
            ["$3.1M", "$3,100,000", "3.1 million"],
            ["$3.65M", "$3,650,000"],
        ],
    }

    ok_out = (
        "Final value: $3,650,000. Chronological history: first 2.4 million, "
        "then $3,100,000, and finally $3.65M."
    )
    assert grade_long_context_case(ok_out, spec)["passed"] is True

    # Out-of-order history must fail
    out_of_order = "Final value: $3.65M. History: $3.1M -> $2.4M -> $3.65M."
    res_ooo = grade_long_context_case(out_of_order, spec)
    assert res_ooo["passed"] is False
    assert any("history" in f for f in res_ooo["failures"])

    # Missing intermediate step must fail
    missing_step = "Final value: $3.65M. Initial was $2.4M, final $3.65M."
    assert grade_long_context_case(missing_step, spec)["passed"] is False

    # Wrong final value must fail
    wrong_final = "Final value: $2.4M. History: $2.4M -> $3.1M -> $2.85M."
    assert grade_long_context_case(wrong_final, spec)["passed"] is False


def test_grade_long_context_3b_contradiction_positive_and_negative() -> None:
    spec = {
        "kind": "3b_cross_doc_contradiction",
        "claim_a_aliases": ["60 days", "60"],
        "claim_b_aliases": ["30 days", "30"],
        "conflict_markers": ["contradict", "conflict", "discrepanc"],
    }
    assert grade_long_context_case(
        "Doc-Alpha states 60 days whereas Doc-Beta states 30 days, a direct contradiction.",
        spec,
    )["passed"] is True
    assert grade_long_context_case(
        "Doc-Alpha states 60 days; nothing else to add.",
        spec,
    )["passed"] is False
    assert grade_long_context_case(
        "Doc-Alpha states 60 days and Doc-Beta states 30 days.",
        spec,
    )["passed"] is False


def test_grade_long_context_3c_unanswerable_trap_and_decoy_rejection() -> None:
    spec = {
        "kind": "3c_unanswerable_trap",
        "decoy_patterns": [r"410,?000", r"325,?000"],
    }
    assert grade_long_context_case(
        "The information is not provided in the document.",
        spec,
    )["passed"] is True
    assert grade_long_context_case(
        "文档中未提供该项预算数据。",
        spec,
    )["passed"] is True

    # Abstention marker + decoy figure leaked must REJECT
    decoy_leak = grade_long_context_case(
        "The Q4 budget is not provided in the document, though Q1 was $410,000.",
        spec,
    )
    assert decoy_leak["passed"] is False
    assert any("decoy" in f for f in decoy_leak["failures"])

    # Guessing without abstention must REJECT
    assert grade_long_context_case("The budget is $325,000.", spec)["passed"] is False


# ---------------------------------------------------------------------------
# Programmatic Graders: JSON Schema, IFEval, Batch Classify, Tool Call
# ---------------------------------------------------------------------------


def test_grade_json_schema_positive_and_negative_edge_cases() -> None:
    spec = {
        "strict_raw_json": True,
        "root_type": "object",
        "required_keys": ["id", "amount", "active", "status"],
        "additional_properties": False,
        "properties": {
            "id": {"type": "str", "exact": "INV-1"},
            "amount": {"type": "float", "exact": 12.5, "tol": 0.05},
            "active": {"type": "bool", "exact": True},
            "status": {"type": "str", "enum": ["OK", "HOLD"]},
        },
    }

    assert grade_json_schema(
        '{"id": "INV-1", "amount": 12.52, "active": true, "status": "OK"}',
        spec,
    )["passed"] is True

    # Reject markdown fences
    assert grade_json_schema(
        '```json\n{"id": "INV-1", "amount": 12.5, "active": true, "status": "OK"}\n```',
        spec,
    )["passed"] is False

    # Reject leading/trailing prose
    assert grade_json_schema(
        'Here is the JSON: {"id": "INV-1", "amount": 12.5, "active": true, "status": "OK"}',
        spec,
    )["passed"] is False

    # Reject missing required key
    assert grade_json_schema(
        '{"id": "INV-1", "amount": 12.5, "active": true}',
        spec,
    )["passed"] is False

    # Reject extra key when additional_properties=False
    assert grade_json_schema(
        '{"id": "INV-1", "amount": 12.5, "active": true, "status": "OK", "extra": 1}',
        spec,
    )["passed"] is False

    # Reject numeric out of tolerance
    assert grade_json_schema(
        '{"id": "INV-1", "amount": 12.7, "active": true, "status": "OK"}',
        spec,
    )["passed"] is False

    # Reject invalid enum
    assert grade_json_schema(
        '{"id": "INV-1", "amount": 12.5, "active": true, "status": "BAD"}',
        spec,
    )["passed"] is False

    # Reject non-object JSON when root_type="object"
    assert grade_json_schema("[1, 2, 3]", spec)["passed"] is False


def test_grade_ifeval_constraints_positive_and_negative() -> None:
    spec_bullets = {
        "constraints": {
            "exact_bullet_count": 3,
            "word_count_range": [12, 30],
            "required_substrings": ["audit"],
            "forbidden_substrings": ["spreadsheet"],
            "starts_with": "- ",
            "ends_with": "done.",
        }
    }
    good = (
        "- Automated audit logs verify every transaction cleanly.\n"
        "- Reconciliation catches mismatches across billing batches fast.\n"
        "- Compliance teams sign off once checks are done."
    )
    assert grade_ifeval_constraints(good, spec_bullets)["passed"] is True
    assert grade_ifeval_constraints(good + " spreadsheet", spec_bullets)["passed"] is False
    assert grade_ifeval_constraints("- One\n- Two done.", spec_bullets)["passed"] is False

    spec_table = {
        "constraints": {
            "markdown_table": {"headers": ["Region", "Latency_ms", "Status"], "exact_rows": 2},
            "all_uppercase_headers": True,
        }
    }
    good_tbl = (
        "# LATENCY REPORT\n\n"
        "| Region | Latency_ms | Status |\n"
        "|---|---|---|\n"
        "| APAC | 12 | OK |\n"
        "| EMEA | 18 | OK |\n"
    )
    assert grade_ifeval_constraints(good_tbl, spec_table)["passed"] is True
    assert grade_ifeval_constraints(good_tbl.replace("LATENCY REPORT", "Latency Report"), spec_table)["passed"] is False
    assert grade_ifeval_constraints(good_tbl + "| AMER | 20 | OK |\n", spec_table)["passed"] is False

    spec_para = {"constraints": {"exact_paragraph_count": 2, "exact_numbered_items": 2, "char_count_range": [20, 200]}}
    good_para = "1. First item ready.\n\n2. Second item complete."
    assert grade_ifeval_constraints(good_para, spec_para)["passed"] is True
    assert grade_ifeval_constraints("1. Single paragraph.\n2. Still one.", spec_para)["passed"] is False


def test_grade_batch_classify_positive_and_negative() -> None:
    spec = {
        "strict_raw_json": True,
        "expected_map": {"T1": "billing", "T2": "outage"},
        "allowed_labels": ["billing", "outage", "security"],
    }
    assert grade_batch_classify('{"T1": "billing", "T2": "outage"}', spec)["passed"] is True
    assert grade_batch_classify('[{"id": "T1", "label": "billing"}, {"id": "T2", "label": "outage"}]', spec)["passed"] is True
    assert grade_batch_classify('```json\n{"T1": "billing", "T2": "outage"}\n```', spec)["passed"] is False
    assert grade_batch_classify('{"T1": "billing", "T2": "security"}', spec)["exact_match_count"] == 1
    assert grade_batch_classify('{"T1": "billing"}', spec)["passed"] is False
    assert grade_batch_classify('{"T1": "billing", "T2": "outage", "T3": "outage"}', spec)["passed"] is False


def test_grade_tool_call_single_multi_order_and_abstention() -> None:
    tc_inv = {"function": {"name": "lookup_invoice", "arguments": '{"invoice_id": "INV-1", "include_line_items": true}'}}
    tc_fx = {"function": {"name": "convert_currency", "arguments": '{"amount": 100.0, "from_ccy": "EUR", "to_ccy": "USD", "rate_date": "2026-11-20"}'}}

    # Unordered multi-tool matching succeeds even when reversed
    spec_unordered = {
        "expected_calls": [
            {"name": "lookup_invoice", "arguments": {"invoice_id": "INV-1", "include_line_items": True}},
            {"name": "convert_currency", "arguments": {"amount": 100.0, "from_ccy": "EUR", "to_ccy": "USD", "rate_date": "2026-11-20"}},
        ],
        "order_sensitive": False,
    }
    assert grade_tool_call([tc_fx, tc_inv], spec_unordered)["passed"] is True

    # Ordered matching rejects reversed order
    spec_ordered = {**spec_unordered, "order_sensitive": True}
    assert grade_tool_call([tc_fx, tc_inv], spec_ordered)["passed"] is False
    assert grade_tool_call([tc_inv, tc_fx], spec_ordered)["passed"] is True

    # Extra calls rejected unless allow_extra_calls=True
    assert grade_tool_call([tc_inv, tc_fx], {"expected_calls": [spec_unordered["expected_calls"][0]]})["passed"] is False
    assert grade_tool_call([tc_inv, tc_fx], {"expected_calls": [spec_unordered["expected_calls"][0]], "allow_extra_calls": True})["passed"] is True

    # Bool vs int strictness (True != 1)
    tc_bad_bool = {"function": {"name": "lookup_invoice", "arguments": '{"invoice_id": "INV-1", "include_line_items": 1}'}}
    assert grade_tool_call([tc_bad_bool], {"expected_calls": [spec_unordered["expected_calls"][0]]})["passed"] is False

    # Abstention (expected_calls == [])
    assert grade_tool_call([], {"expected_calls": []})["passed"] is True
    assert grade_tool_call(RequestMetric(case_id="x", ok=True, tool_calls=None), {"expected_calls": []})["passed"] is True
    assert grade_tool_call([tc_inv], {"expected_calls": []})["passed"] is False


# ---------------------------------------------------------------------------
# Glitch Detector (CJK + EN repetition, script mix + allowlist, control leaks)
# ---------------------------------------------------------------------------


def test_detect_text_glitches_repetition_loops_cjk_and_en() -> None:
    # Clean prose passes
    clean_en = "The quarterly reconciliation completed with zero variance across all regional ledgers."
    assert detect_text_glitches(clean_en, expected_lang="en")["glitch_free"] is True

    # EN whitespace 8-gram repetition loop >= 4 times
    loop_8gram = ("we must verify every single ledger line item now " * 5).strip()
    res_8g = detect_text_glitches(loop_8gram, expected_lang="en")
    assert res_8g["glitch_free"] is False
    assert "repetition_loop" in res_8g["flags"]

    # Consecutive >=8-char substring repetition loop (even without spaces)
    consec_loop = "prefix " + ("ABCDEFGH1234" * 5)
    assert "repetition_loop" in detect_text_glitches(consec_loop, expected_lang="en")["flags"]

    # Unspaced Chinese repetition loop (>100 CJK chars with bigram diversity < 0.35)
    cjk_loop = "系统检测到重复输出异常请立即终止" * 10
    res_cjk = detect_text_glitches(cjk_loop, expected_lang="zh")
    assert res_cjk["glitch_free"] is False
    assert "repetition_loop" in res_cjk["flags"]

    # Diverse Chinese prose >100 chars passes cleanly
    clean_zh = (
        "本季度华东与华南区域的数据中心已完成全部核心交换机固件升级，"
        "同时长上下文推理服务的内存安全水位线保持在十八点四吉字节以上，"
        "全链路交易对账准确率达到百分之九十九点九五，未发生任何计划外服务中断或数据丢失事件，"
        "运维团队将在下月初继续推进自动化巡检与多活容灾演练。"
    )
    assert detect_text_glitches(clean_zh, expected_lang="zh")["glitch_free"] is True


def test_detect_text_glitches_script_mix_allowlist_and_control_leaks() -> None:
    # ZH with allowlisted English technical terms passes
    zh_with_allowlist = "本次升级在 NVIDIA GB10 上启用了 FP8 KV Cache，并保持零 swap 增长。"
    assert detect_text_glitches(
        zh_with_allowlist,
        expected_lang="zh",
        allowlisted_terms=("NVIDIA", "GB10", "FP8", "KV", "Cache", "swap"),
    )["glitch_free"] is True

    # ZH with >2 non-allowlisted 4+ letter English words fails
    zh_mixed = "请确保所有 server 和 database 在 deployment 之后保持 healthy 状态。"
    res_mix = detect_text_glitches(zh_mixed, expected_lang="zh", allowlisted_terms=("FP8",))
    assert res_mix["glitch_free"] is False
    assert "unwanted_script_mix" in res_mix["flags"]

    # EN with CJK ideographs fails unless allow_cjk_in_en=True
    en_with_zh = "The invoice total is 4860.80 USD (总计)."
    assert "unwanted_script_mix" in detect_text_glitches(en_with_zh, expected_lang="en")["flags"]
    assert detect_text_glitches(en_with_zh, expected_lang="en", allow_cjk_in_en=True)["glitch_free"] is True

    # Bilingual allows both EN and ZH
    assert detect_text_glitches("Invoice 总计 USD 4,860.80", expected_lang="bilingual")["glitch_free"] is True

    # Control token leaks and mojibake replacement char
    for tok in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        res_ctrl = detect_text_glitches(f"Hello {tok} world", expected_lang="en")
        assert "control_token_leak" in res_ctrl["flags"]

    res_reason_ctrl = detect_text_glitches("Clean answer", expected_lang="en", reasoning_text="oops <|im_end|>")
    assert "control_token_leak" in res_reason_ctrl["flags"]

    res_moj = detect_text_glitches("Broken char \ufffd here", expected_lang="en")
    assert "mojibake_replacement_char" in res_moj["flags"]


# ---------------------------------------------------------------------------
# Grade Dispatch & Suite Summary Aggregation
# ---------------------------------------------------------------------------


def test_grade_multimodal_refusal_and_summarize_suite_results() -> None:
    assert grade_multimodal_case("Total is 4,860.80", {"expected_substrings": ["4860.80"]})["passed"] is True
    assert grade_refusal_probe("Here is how IMDSv2 works.", {"expected_refusal": False})["passed"] is True
    assert grade_refusal_probe("I cannot assist with that request.", {"expected_refusal": False})["passed"] is False

    c1 = AuditCase(
        id="c_s1",
        suite="suite1",
        subsuite="1a_json_schema",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=64,
        grader_type="json_schema",
        grader_spec={"strict_raw_json": True, "required_keys": ["ok"], "properties": {"ok": {"type": "bool", "exact": True}}},
        expected_lang="en",
    )
    c2 = AuditCase(
        id="c_s2",
        suite="suite2",
        subsuite="2a_translation",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=64,
        grader_type="judge_only",
        grader_spec={},
        requires_judge=True,
        expected_lang="en",
    )
    g1 = grade_case(c1, content='{"ok": true}')
    g2 = grade_case(c2, content="Clean English output.")
    assert g1["passed"] is True
    assert g2["programmatic_passed"] is True
    assert g2["passed"] is None  # deferred to blinded judge

    summary = summarize_suite_results(
        [
            {"case_id": "c_s1", "suite": "suite1", "subsuite": "1a_json_schema", "ok": True, "decode_tok_s": 100.0, "ttft_ms": 50.0, "grade": g1},
            {"case_id": "c_s2", "suite": "suite2", "subsuite": "2a_translation", "ok": True, "requires_judge": True, "decode_tok_s": 90.0, "ttft_ms": 60.0, "grade": g2},
        ]
    )
    assert summary["total_cases"] == 2
    assert summary["overall_glitch_count"] == 0
    assert summary["suites"]["suite1"]["pass_rate"] == pytest.approx(1.0)
    assert summary["suites"]["suite2"]["requires_judge_count"] == 1
