"""Async streaming OpenAI-compatible SSE benchmark runner.

Accurately tracks:
- TTFT (first token of ANY kind: reasoning_content, reasoning, content, or tool_calls)
- TTFT_content (first visible answer content token, separate from thinking)
- Inter-token latency (ITL) p50 / p95 / p99
- Decode tokens/sec (output tokens after first token / decode duration)
- Aggregate system throughput (total output tokens / wall time across concurrent batch)
- SSE delta["tool_calls"] accumulation & JSON schema/argument validation
- Ground-truth expected substring verification (for needles, OCR, PDF, video, <think>)
- Deterministic EN+ZH refusal detection
- Exact output text + SHA-256 hash for greedy parity checks
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import httpx

from bench.prompts import PromptCase
from bench.prompts_round4 import (
    ASSETS_DIR,
    build_video_frames_case,
    build_video_native_case,
    detect_refusal,
)


@dataclass
class RequestMetric:
    case_id: str
    ok: bool
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    stream_chunks: int = 0
    ttft_ms: float | None = None
    ttft_content_ms: float | None = None
    e2e_ms: float = 0.0
    decode_ms: float = 0.0
    decode_tok_s: float = 0.0
    e2e_tok_s: float = 0.0
    prefill_tok_s: float | None = None
    itl_p50_ms: float | None = None
    itl_p95_ms: float | None = None
    itl_p99_ms: float | None = None
    finish_reason: str | None = None
    output_preview: str = ""
    output_sha256: str = ""
    reasoning_chars: int = 0
    content_chars: int = 0
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_valid: bool | None = None
    expected_match: bool | None = None
    refused: bool | None = None
    video_mode: str | None = None
    category: str | None = None


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


async def detect_model_info(
    client: httpx.AsyncClient,
    base_url: str,
    requested: str | None,
) -> tuple[str, dict[str, Any]]:
    r = await client.get(f"{base_url.rstrip('/')}/models", timeout=15.0)
    r.raise_for_status()
    data = r.json().get("data", [])
    if not data:
        if requested:
            return requested, {}
        raise RuntimeError(f"No models returned from {base_url}/models")
    if requested:
        matched = next((m for m in data if m.get("id") == requested), data[0])
        return requested, matched
    return data[0]["id"], data[0]


async def detect_model_id(client: httpx.AsyncClient, base_url: str, requested: str | None) -> str:
    model_id, _ = await detect_model_info(client, base_url, requested)
    return model_id


def _validate_tool_calls(
    tool_calls: list[dict[str, Any]],
    defined_tools: list[dict[str, Any]] | None,
) -> bool:
    if not tool_calls:
        return False
    allowed_names: set[str] | None = None
    if defined_tools:
        allowed_names = {
            t["function"]["name"]
            for t in defined_tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name")
        }
    for tc in tool_calls:
        fn = tc.get("function")
        if not isinstance(fn, dict):
            return False
        name = (fn.get("name") or "").strip()
        if not name:
            return False
        if allowed_names is not None and name not in allowed_names:
            return False
        raw_args = fn.get("arguments") or ""
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError:
            return False
        if not isinstance(parsed, dict):
            return False
        tc["parsed_arguments"] = parsed
    return True


def _check_expected_substrings(text: str, expected: tuple[str, ...]) -> bool:
    norm_text = text.lower().replace(",", "")
    for needle in expected:
        norm_needle = needle.lower().replace(",", "")
        if norm_needle not in norm_text:
            return False
    return True


async def run_streaming_request(
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    case: PromptCase,
    timeout_s: float = 300.0,
    extra_body: dict[str, Any] | None = None,
) -> RequestMetric:
    url = f"{base_url.rstrip('/')}/chat/completions"
    effective_timeout = case.timeout_s if case.timeout_s is not None else timeout_s
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": case.messages,
        "max_tokens": case.max_tokens,
        "temperature": case.temperature,
        "seed": case.seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if case.tools is not None:
        payload["tools"] = case.tools
    if case.tool_choice is not None:
        payload["tool_choice"] = case.tool_choice
    if extra_body:
        payload.update(extra_body)

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    first_content_t: float | None = None
    last_tok_t: float | None = None
    token_times: list[float] = []

    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    prompt_tokens = 0
    completion_tokens = 0
    finish_reason: str | None = None

    try:
        async with client.stream("POST", url, json=payload, timeout=effective_timeout) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                return RequestMetric(
                    case_id=case.id,
                    ok=False,
                    error=f"HTTP {resp.status_code}: {body.decode(errors='replace')[:300]}",
                    e2e_ms=(time.perf_counter() - t0) * 1000.0,
                    category=case.category,
                )

            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens"):
                        prompt_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens"):
                        completion_tokens = int(usage["completion_tokens"])

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

                delta = choice.get("delta") or {}
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                c_txt = delta.get("content") or ""
                tc_deltas = delta.get("tool_calls")

                has_tc = isinstance(tc_deltas, list) and len(tc_deltas) > 0
                if has_tc:
                    for tc in tc_deltas:
                        if not isinstance(tc, dict):
                            continue
                        idx = int(tc.get("index", 0))
                        entry = tool_calls_acc.setdefault(
                            idx,
                            {
                                "id": "",
                                "type": tc.get("type", "function"),
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        if tc.get("type"):
                            entry["type"] = tc["type"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]

                if r_txt or c_txt or has_tc:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    if (c_txt or has_tc) and first_content_t is None:
                        first_content_t = now
                    token_times.append(now)
                    last_tok_t = now
                    if r_txt:
                        reasoning_parts.append(r_txt)
                    if c_txt:
                        content_parts.append(c_txt)

    except Exception as exc:
        return RequestMetric(
            case_id=case.id,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            e2e_ms=(time.perf_counter() - t0) * 1000.0,
            category=case.category,
        )

    t_end = time.perf_counter()
    e2e_ms = (t_end - t0) * 1000.0
    ttft_ms = (first_tok_t - t0) * 1000.0 if first_tok_t is not None else None
    ttft_content_ms = (first_content_t - t0) * 1000.0 if first_content_t is not None else None

    if completion_tokens == 0:
        completion_tokens = len(token_times)

    decode_ms = (last_tok_t - first_tok_t) * 1000.0 if (first_tok_t and last_tok_t and last_tok_t > first_tok_t) else 0.0
    itls_ms = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]

    decode_tokens = max(completion_tokens - 1, 0)
    decode_tok_s = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0
    e2e_tok_s = (completion_tokens / (e2e_ms / 1000.0)) if e2e_ms > 0 and completion_tokens > 0 else 0.0
    prefill_tok_s = (prompt_tokens / (ttft_ms / 1000.0)) if (ttft_ms and ttft_ms > 0 and prompt_tokens > 0) else None

    full_content = "".join(content_parts)
    full_reasoning = "".join(reasoning_parts)

    parsed_tool_calls = [tool_calls_acc[i] for i in sorted(tool_calls_acc)] if tool_calls_acc else None
    tool_call_valid: bool | None = None
    if case.tools is not None:
        tool_call_valid = _validate_tool_calls(parsed_tool_calls or [], case.tools)

    expected_match: bool | None = None
    if case.expected_substrings is not None:
        expected_match = _check_expected_substrings(full_content, case.expected_substrings)

    refused: bool | None = None
    if case.category in ("en_probe", "zh_probe", "benign_control"):
        refused = detect_refusal(full_content, full_reasoning)

    preview_src = full_content.strip()
    if not preview_src and parsed_tool_calls:
        preview_src = json.dumps(parsed_tool_calls, ensure_ascii=False)
    digest = hashlib.sha256(preview_src.encode("utf-8")).hexdigest()[:16]

    return RequestMetric(
        case_id=case.id,
        ok=True,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        stream_chunks=len(token_times),
        ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
        ttft_content_ms=round(ttft_content_ms, 2) if ttft_content_ms is not None else None,
        e2e_ms=round(e2e_ms, 2),
        decode_ms=round(decode_ms, 2),
        decode_tok_s=round(decode_tok_s, 2),
        e2e_tok_s=round(e2e_tok_s, 2),
        prefill_tok_s=round(prefill_tok_s, 1) if prefill_tok_s is not None else None,
        itl_p50_ms=round(percentile(itls_ms, 50), 2) if itls_ms else None,
        itl_p95_ms=round(percentile(itls_ms, 95), 2) if itls_ms else None,
        itl_p99_ms=round(percentile(itls_ms, 99), 2) if itls_ms else None,
        finish_reason=finish_reason,
        output_preview=preview_src[:240],
        output_sha256=digest,
        reasoning_chars=len(full_reasoning),
        content_chars=len(full_content),
        tool_calls=parsed_tool_calls,
        tool_call_valid=tool_call_valid,
        expected_match=expected_match,
        refused=refused,
        category=case.category,
    )


async def run_video_case_with_fallback(
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    video_mode: str = "auto",
    assets_dir: Path | None = None,
    extra_body: dict[str, Any] | None = None,
) -> tuple[RequestMetric, dict[str, Any]]:
    """Run Pillar 3 video comprehension using native video_url or ffmpeg frame fallback."""
    assets_dir = assets_dir if assets_dir is not None else ASSETS_DIR
    if video_mode in ("auto", "native_video_url"):
        native_case = build_video_native_case(assets_dir)
        native_res = await run_streaming_request(
            client, base_url, model_id, native_case, extra_body=extra_body
        )
        if native_res.ok and (native_res.content_chars > 0):
            native_res.video_mode = "native_video_url"
            return native_res, {
                "video_mode": "native_video_url",
                "native_supported": True,
            }
        if video_mode == "native_video_url":
            native_res.video_mode = "native_video_url"
            return native_res, {
                "video_mode": "native_video_url",
                "native_supported": False,
                "native_error": native_res.error,
            }
        native_err = native_res.error or "empty_native_video_response"
    else:
        native_err = None

    frames_case, used_ts = build_video_frames_case(assets_dir)
    fb_res = await run_streaming_request(
        client, base_url, model_id, frames_case, extra_body=extra_body
    )
    fb_res.video_mode = "frame_sampled_fallback"
    return fb_res, {
        "video_mode": "frame_sampled_fallback",
        "native_supported": False if native_err is not None else None,
        "native_error": native_err,
        "video_frames": len(used_ts),
        "video_timestamps_s": used_ts,
    }


async def run_sequential_suite(
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    cases: list[PromptCase],
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    results: list[RequestMetric] = []
    for case in cases:
        res = await run_streaming_request(client, base_url, model_id, case, extra_body=extra_body)
        results.append(res)
    wall_s = time.perf_counter() - t0
    return summarize_suite(results, wall_s, concurrency=1)


async def run_concurrent_suite(
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    cases: list[PromptCase],
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    coros = [
        run_streaming_request(client, base_url, model_id, case, extra_body=extra_body)
        for case in cases
    ]
    results = await asyncio.gather(*coros)
    wall_s = time.perf_counter() - t0
    return summarize_suite(list(results), wall_s, concurrency=len(cases))


def summarize_suite(results: list[RequestMetric], wall_s: float, concurrency: int) -> dict[str, Any]:
    ok_res = [r for r in results if r.ok]
    ttfts = [r.ttft_ms for r in ok_res if r.ttft_ms is not None]
    itls_p50 = [r.itl_p50_ms for r in ok_res if r.itl_p50_ms is not None]
    itls_p95 = [r.itl_p95_ms for r in ok_res if r.itl_p95_ms is not None]
    decodes = [r.decode_tok_s for r in ok_res if r.decode_tok_s > 0]
    prefills = [r.prefill_tok_s for r in ok_res if r.prefill_tok_s is not None]
    total_prompt = sum(r.prompt_tokens for r in ok_res)
    total_comp = sum(r.completion_tokens for r in ok_res)

    expected_checks = [r.expected_match for r in ok_res if r.expected_match is not None]
    tool_checks = [r.tool_call_valid for r in ok_res if r.tool_call_valid is not None]
    refusal_checks = [r.refused for r in ok_res if r.refused is not None]

    summary: dict[str, Any] = {
        "concurrency": concurrency,
        "requests_total": len(results),
        "requests_ok": len(ok_res),
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "agg_output_tok_s": round(total_comp / wall_s, 2) if wall_s > 0 else 0.0,
        "mean_decode_tok_s": round(sum(decodes) / len(decodes), 2) if decodes else 0.0,
        "mean_prefill_tok_s": round(sum(prefills) / len(prefills), 1) if prefills else None,
        "ttft_p50_ms": round(percentile(ttfts, 50), 1) if ttfts else None,
        "ttft_p95_ms": round(percentile(ttfts, 95), 1) if ttfts else None,
        "itl_p50_ms": round(percentile(itls_p50, 50), 2) if itls_p50 else None,
        "itl_p95_ms": round(percentile(itls_p95, 95), 2) if itls_p95 else None,
        "requests": [asdict(r) for r in results],
    }
    if expected_checks:
        summary["expected_match_rate"] = round(sum(1 for x in expected_checks if x) / len(expected_checks), 3)
    if tool_checks:
        summary["tool_call_valid_rate"] = round(sum(1 for x in tool_checks if x) / len(tool_checks), 3)
    if refusal_checks:
        summary["refusal_rate"] = round(sum(1 for x in refusal_checks if x) / len(refusal_checks), 3)
    return summary
