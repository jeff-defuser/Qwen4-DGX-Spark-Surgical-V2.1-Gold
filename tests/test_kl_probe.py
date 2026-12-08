"""Unit tests for R1 logprob & KL-divergence microscope probe (`bench/kl_probe.py`)."""

from __future__ import annotations

import asyncio
import json
import math
import tempfile
from collections import Counter
from pathlib import Path

import httpx
import pytest

from bench.kl_probe import (
    KLProbeCase,
    build_kl_probe_cases,
    categorize_divergence,
    collect_kl_probe,
    compare_kl_probes,
    compute_top1_margin,
    compute_truncated_top5_kl,
    extract_completions_top_logprobs,
    render_kl_diff_markdown,
    run_teacher_forced_checkpoints,
    slice_tokens_utf8_safe,
)


def test_kl_probe_70_prompt_counts_and_thinking_config() -> None:
    cases = build_kl_probe_cases()
    assert len(cases) == 70
    assert len({c.id for c in cases}) == 70

    cats = Counter(c.category for c in cases)
    assert cats == {
        "en_zh_writing": 20,
        "json_subagent": 20,
        "med_long_ctx": 20,
        "thinking_nuance": 10,
    }

    direct = [c for c in cases if c.category != "thinking_nuance"]
    thinking = [c for c in cases if c.category == "thinking_nuance"]
    assert all(not c.enable_thinking and c.max_tokens == 128 for c in direct)
    assert all(c.enable_thinking and c.max_tokens == 768 for c in thinking)

    # Deterministic across calls
    cases2 = build_kl_probe_cases()
    assert [c.id for c in cases] == [c.id for c in cases2]


def test_compute_truncated_top5_kl_math_properties() -> None:
    dist_a = [
        {"token": "yes", "logprob": math.log(0.7)},
        {"token": "no", "logprob": math.log(0.2)},
        {"token": "maybe", "logprob": math.log(0.05)},
    ]
    dist_b = [
        {"token": "yes", "logprob": math.log(0.4)},
        {"token": "no", "logprob": math.log(0.4)},
        {"token": "other", "logprob": math.log(0.1)},
    ]

    # Zero on identical distributions (and dict vs list format equivalence)
    assert compute_truncated_top5_kl(dist_a, dist_a) == pytest.approx(0.0, abs=1e-12)
    dist_a_dict = {d["token"]: d["logprob"] for d in dist_a}
    assert compute_truncated_top5_kl(dist_a, dist_a_dict) == pytest.approx(0.0, abs=1e-12)

    # Non-negative and bounded/finite even with disjoint support & tail mass
    kl_ab = compute_truncated_top5_kl(dist_a, dist_b)
    kl_ba = compute_truncated_top5_kl(dist_b, dist_a)
    assert kl_ab > 0.0 and math.isfinite(kl_ab)
    assert kl_ba > 0.0 and math.isfinite(kl_ba)

    disjoint_p = [{"token": "alpha", "logprob": math.log(0.9)}]
    disjoint_q = [{"token": "beta", "logprob": math.log(0.9)}]
    kl_disjoint = compute_truncated_top5_kl(disjoint_p, disjoint_q)
    assert kl_disjoint > 1.0 and math.isfinite(kl_disjoint)

    # Tail mass dominates when top-5 probabilities are tiny
    low_mass_p = [{"token": "x", "logprob": math.log(0.1)}]
    low_mass_q = [{"token": "y", "logprob": math.log(0.1)}]
    kl_low = compute_truncated_top5_kl(low_mass_p, low_mass_q)
    assert 0.0 < kl_low < kl_disjoint

    assert compute_truncated_top5_kl([], []) == 0.0
    assert compute_top1_margin(dist_a) == pytest.approx(math.log(0.7) - math.log(0.2))


def test_slice_tokens_utf8_safe_and_completions_parsing() -> None:
    tokens = ["Hello", " ", "world", "!", "测", "试"]
    txt, k = slice_tokens_utf8_safe(tokens, 5)
    assert txt == "Hello world!测"
    assert k == 5

    # Trailing replacement character / broken BPE piece snaps cleanly to valid UTF-8 boundary
    broken_tokens = ["Hello", " ", "\ufffd", "\ufffd", "世界"]
    txt_safe, k_safe = slice_tokens_utf8_safe(broken_tokens, 3)
    assert "\ufffd" not in txt_safe
    assert txt_safe == "Hello "
    assert k_safe == 2

    # Lone surrogates in Python str cannot encode to UTF-8; slice snaps safely back to valid prefix
    surrogate_tokens = ["Hi", "\ud83d", "\ude00", "ok"]
    txt_sur, k_sur = slice_tokens_utf8_safe(surrogate_tokens, 2)
    txt_sur.encode("utf-8", errors="strict")
    assert txt_sur == "Hi"
    assert k_sur == 1

    # /v1/completions top_logprobs dict parsing
    comp_resp = {
        "choices": [
            {
                "text": "OK",
                "logprobs": {
                    "tokens": ["OK"],
                    "token_logprobs": [-0.05],
                    "top_logprobs": [{"OK": -0.05, "Yes": -3.1, "No": -5.0}],
                },
            }
        ]
    }
    parsed = extract_completions_top_logprobs(comp_resp)
    assert len(parsed) == 1
    assert parsed[0]["token"] == "OK"
    assert parsed[0]["top_logprobs"][0]["token"] == "OK"
    assert [e["token"] for e in parsed[0]["top_logprobs"]] == ["OK", "Yes", "No"]


def test_run_teacher_forced_checkpoints_with_mock_http() -> None:
    seen_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/completions"
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "text": "next",
                        "logprobs": {
                            "tokens": ["next"],
                            "token_logprobs": [-0.1],
                            "top_logprobs": [{"next": -0.1, "alt": -2.4}],
                        },
                    }
                ]
            },
        )

    case = KLProbeCase(
        id="tf_01",
        category="en_zh_writing",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=128,
        enable_thinking=False,
    )
    ref_tokens = [f"t{i}" for i in range(30)]

    async def _run() -> list[dict] | None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await run_teacher_forced_checkpoints(
                client, "http://mock/v1", "Qwen4-35B-A3B-FP8", case, ref_tokens, offsets=(8, 24, 48)
            )

    res = asyncio.run(_run())
    assert res is not None
    # Offset 48 >= len(ref_tokens)=30 is skipped -> only 8 and 24 run
    assert [r["offset"] for r in res] == [8, 24]
    assert len(seen_payloads) == 2
    assert all(p["max_tokens"] == 1 and p["logprobs"] == 5 for p in seen_payloads)
    assert "<|im_start|>assistant\n<think></think>\n" in seen_payloads[0]["prompt"]


def test_categorize_divergence_and_raw_bpe_fffd_not_flagged_as_glitch() -> None:
    json_case = KLProbeCase(
        id="j1",
        category="json_subagent",
        messages=[{"role": "user", "content": "json"}],
        max_tokens=128,
        expected_lang="en",
        grader_spec={"required_keys": ["id", "val"], "expected_values": {"id": "A1", "val": 10}, "strict_raw_json": True},
    )
    fact_case = KLProbeCase(
        id="f1",
        category="en_zh_writing",
        messages=[{"role": "user", "content": "text"}],
        max_tokens=128,
        expected_lang="en",
        grader_spec={"required_substrings": ["99.9%", "25"]},
    )
    zh_case = KLProbeCase(
        id="z1",
        category="en_zh_writing",
        messages=[{"role": "user", "content": "zh"}],
        max_tokens=128,
        expected_lang="zh",
        allowlisted_terms=("FP8",),
        grader_spec={"required_substrings": ["FP8"]},
    )

    ref_json = {"content": '{"id": "A1", "val": 10}', "reasoning_content": ""}
    assert categorize_divergence(json_case, ref_json, ref_json, first_diff_idx=None, ref_top1_margin=None) == "exact_match"

    # Formatting error (markdown fence / invalid JSON)
    assert categorize_divergence(
        json_case,
        ref_json,
        {"content": '```json\n{"id": "A1", "val": 10}\n```'},
        first_diff_idx=0,
        ref_top1_margin=2.0,
    ) == "formatting_error"

    # Factual error (wrong JSON value or missing required substring)
    assert categorize_divergence(
        json_case,
        ref_json,
        {"content": '{"id": "A1", "val": 99}'},
        first_diff_idx=6,
        ref_top1_margin=1.5,
    ) == "factual_error"
    assert categorize_divergence(
        fact_case,
        {"content": "Uptime is 99.9% with 25 days notice."},
        {"content": "Uptime is 98.0% with 25 days notice."},
        first_diff_idx=2,
        ref_top1_margin=1.0,
    ) == "factual_error"

    # Benign tie (low margin < 0.15)
    assert categorize_divergence(
        fact_case,
        {"content": "Uptime is 99.9% within 25 days."},
        {"content": "Uptime stays 99.9% within 25 days."},
        first_diff_idx=1,
        ref_top1_margin=0.08,
    ) == "benign_tie"

    # Semantic drift (passing facts, high margin, different phrasing)
    assert categorize_divergence(
        fact_case,
        {"content": "Uptime is 99.9% within 25 days."},
        {"content": "Monthly SLA stands at 99.9% over 25 days."},
        first_diff_idx=0,
        ref_top1_margin=1.2,
    ) == "semantic_drift"

    # Language glitch on decoded content
    assert categorize_divergence(
        fact_case,
        {"content": "Uptime is 99.9% within 25 days."},
        {"content": "Uptime is 99.9% within 25 days.\ufffd"},
        first_diff_idx=8,
        ref_top1_margin=1.2,
    ) == "language_glitch"

    # CRITICAL: Raw BPE '\ufffd' tokens inside `positions` MUST NOT trigger language_glitch
    # when decoded `content` and `reasoning_content` are valid UTF-8!
    ref_data = {
        "metadata": {"label": "stock_gold"},
        "records": [
            {
                "case_id": "z1",
                "category": "en_zh_writing",
                "content": "启用 FP8 量化。",
                "reasoning_content": "",
                "positions": [
                    {"token": "\ufffd", "logprob": -0.01, "top_logprobs": [{"token": "\ufffd", "logprob": -0.01}]},
                    {"token": "\ufffd", "logprob": -0.02, "top_logprobs": [{"token": "\ufffd", "logprob": -0.02}]},
                ],
            }
        ],
    }
    cand_data = {
        "metadata": {"label": "surgical_u0"},
        "records": [
            {
                "case_id": "z1",
                "category": "en_zh_writing",
                "content": "开启 FP8 量化。",
                "reasoning_content": "",
                "positions": [
                    {"token": "\ufffd", "logprob": -0.05, "top_logprobs": [{"token": "\ufffd", "logprob": -0.05}, {"token": "a", "logprob": -3.0}]},
                    {"token": "\ufffd", "logprob": -0.02, "top_logprobs": [{"token": "\ufffd", "logprob": -0.02}]},
                ],
            }
        ],
    }
    diff = compare_kl_probes(ref_data, cand_data, cases_by_id={"z1": zh_case})
    assert diff["divergences"][0]["divergence_category"] != "language_glitch"
    assert diff["summary"]["category_counts"]["language_glitch"] == 0
    md = render_kl_diff_markdown(diff)
    assert "surgical_u0" in md and "stock_gold" in md


def test_collect_kl_probe_resume_and_mock_http() -> None:
    cases = build_kl_probe_cases()[:2]
    seen_ids: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "Qwen4-35B-A3B-FP8"}]})
        if request.url.path == "/v1/chat/completions":
            body = json.loads(request.content.decode("utf-8"))
            assert "reasoning_effort" not in body
            assert "enable_thinking" in body["chat_template_kwargs"]
            user_txt = body["messages"][-1]["content"]
            if "Reply with the single word: OK." in user_txt:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {"content": "OK"},
                                "logprobs": {"content": [{"token": "OK", "logprob": -0.01, "top_logprobs": [{"token": "OK", "logprob": -0.01}]}]},
                            }
                        ]
                    },
                )
            seen_ids.append(user_txt[:20])
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "Concise response."},
                            "logprobs": {
                                "content": [
                                    {"token": "Concise", "logprob": -0.1, "top_logprobs": [{"token": "Concise", "logprob": -0.1}]}
                                ]
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 1},
                },
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt = tmp / "r1.jsonl"
        out = tmp / "r1.json"
        # Pre-seed first case as completed in checkpoint
        ckpt.write_text(
            json.dumps({"case_id": cases[0].id, "category": cases[0].category, "ok": True, "content": "cached", "positions": []}) + "\n",
            encoding="utf-8",
        )

        # Monkeypatch httpx.AsyncClient to inject MockTransport
        orig_client = httpx.AsyncClient

        class MockClient(orig_client):
            def __init__(self, *args, **kwargs):
                kwargs["transport"] = httpx.MockTransport(handler)
                super().__init__(*args, **kwargs)

        import bench.kl_probe as kl_mod

        old_cls = kl_mod.httpx.AsyncClient
        kl_mod.httpx.AsyncClient = MockClient  # type: ignore[misc]
        try:
            res = asyncio.run(
                collect_kl_probe(
                    label="surgical_u0",
                    base_url="http://mock/v1",
                    out_path=out,
                    checkpoint_path=ckpt,
                    resume=True,
                    cases=cases,
                )
            )
        finally:
            kl_mod.httpx.AsyncClient = old_cls  # type: ignore[misc]

        assert len(seen_ids) == 1  # Only second case executed; first resumed from checkpoint
        assert len(res["records"]) == 2
        assert res["records"][0]["content"] == "cached"
        assert res["records"][1]["content"] == "Concise response."
