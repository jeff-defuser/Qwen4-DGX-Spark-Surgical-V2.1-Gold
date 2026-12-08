"""R2 Quality Benchmark Runner for Qwen4 Daily Driver & Gemini Neon Subagent suites.

Implements SPEC.md §2.3 & §4.1:
- Executes AuditCase lists deterministically (temperature=0.0, seed=42,
  chat_template_kwargs={"enable_thinking": case.enable_thinking}, never reasoning_effort)
- Supports SSE streaming for TTFT/decode_tps/tool_calls capture AND non-stream JSON responses
- Delegates `video_url` cases to `bench.runner.run_video_case_with_fallback`
- Incremental `.jsonl` checkpointing + `--resume`
- Hardware telemetry sampling via `bench.telemetry.TelemetrySampler`
- Programmatic grading & suite aggregation via `bench.quality_suites`
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import httpx

from bench.prompts_round4 import ASSETS_DIR
from bench.runner import detect_model_id, percentile, run_video_case_with_fallback
from bench.telemetry import TelemetrySampler, collect_host_info

try:
    from bench.quality_suites import (
        AuditCase,
        build_quality_suites,
        get_ablation_subset_cases,
        get_u1_subset_cases,
        grade_case,
        summarize_suite_results,
    )
except ImportError:  # pragma: no cover - resolved once M1 lands
    AuditCase = Any  # type: ignore[misc, assignment]
    build_quality_suites = None  # type: ignore[assignment]
    get_ablation_subset_cases = None  # type: ignore[assignment]
    get_u1_subset_cases = None  # type: ignore[assignment]
    grade_case = None  # type: ignore[assignment]
    summarize_suite_results = None  # type: ignore[assignment]


def _has_video_url(messages: Sequence[dict[str, Any]]) -> bool:
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "video_url":
                    return True
    return False


def _attach_parsed_tool_args(tool_calls: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tool_calls:
        return None
    normalized: list[dict[str, Any]] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        item = dict(tc)
        fn = dict(item.get("function") or {})
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            item["parsed_arguments"] = raw_args
            fn["arguments"] = json.dumps(raw_args, ensure_ascii=False)
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    item["parsed_arguments"] = parsed
            except json.JSONDecodeError:
                pass
        item["function"] = fn
        normalized.append(item)
    return normalized or None


def build_chat_payload(case: AuditCase, model_id: str, *, stream: bool = True) -> dict[str, Any]:
    """Build deterministic Apple-to-Apples Qwen4 chat request payload (SPEC.md §2.3)."""
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": case.messages,
        "max_tokens": case.max_tokens,
        "temperature": case.temperature,
        "seed": case.seed,
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": bool(case.enable_thinking)},
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if case.tools is not None:
        payload["tools"] = case.tools
    if case.tool_choice is not None:
        payload["tool_choice"] = case.tool_choice
    return payload


async def run_audit_case(
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    case: AuditCase,
    *,
    stream: bool = True,
    video_mode: str = "auto",
    assets_dir: Path = ASSETS_DIR,
) -> dict[str, Any]:
    """Execute one AuditCase deterministically and attach `grade_case(...)` results."""
    extra_body = {"chat_template_kwargs": {"enable_thinking": bool(case.enable_thinking)}}

    if _has_video_url(case.messages) or (getattr(case, "grader_spec", {}) or {}).get("delegate_video_runner"):
        metric, video_meta = await run_video_case_with_fallback(
            client,
            base_url,
            model_id,
            video_mode=video_mode,
            assets_dir=assets_dir,
            extra_body=extra_body,
        )
        content = metric.output_preview
        grade_res = (
            grade_case(
                case,
                content=content,
                reasoning_content="",
                tool_calls=metric.tool_calls,
                ok=metric.ok,
                error=metric.error,
            )
            if grade_case is not None
            else {}
        )
        ttft_s = round(metric.ttft_ms / 1000.0, 4) if metric.ttft_ms is not None else None
        vid_decode_tok_s: float | None = metric.decode_tok_s
        if (
            vid_decode_tok_s is None
            or vid_decode_tok_s <= 0
            or metric.completion_tokens < 4
            or (metric.decode_ms > 0.0 and metric.decode_ms < 50.0)
        ):
            vid_decode_tok_s = None
        return {
            "case_id": case.id,
            "suite": case.suite,
            "subsuite": case.subsuite,
            "context_tier": getattr(case, "context_tier", None),
            "requires_judge": bool(getattr(case, "requires_judge", False)),
            "is_u1_subset": bool(getattr(case, "is_u1_subset", False)),
            "enable_thinking": bool(case.enable_thinking),
            "ok": metric.ok,
            "error": metric.error,
            "prompt_tokens": metric.prompt_tokens,
            "completion_tokens": metric.completion_tokens,
            "ttft_ms": metric.ttft_ms,
            "ttft_s": ttft_s,
            "decode_ms": metric.decode_ms,
            "decode_tok_s": vid_decode_tok_s,
            "decode_tps": vid_decode_tok_s,
            "e2e_ms": metric.e2e_ms,
            "e2e_s": round(metric.e2e_ms / 1000.0, 4),
            "finish_reason": metric.finish_reason,
            "content": content,
            "reasoning_content": "",
            "tool_calls": metric.tool_calls,
            "video_meta": video_meta,
            "video_expected_match": metric.expected_match,
            "grade": grade_res,
            "passed": grade_res.get("passed"),
            "programmatic_passed": grade_res.get("programmatic_passed"),
            "glitch_free": grade_res.get("glitch_free"),
            "glitch_flags": grade_res.get("glitch_flags", []),
            "refused": grade_res.get("refused"),
        }

    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = build_chat_payload(case, model_id, stream=stream)
    timeout_s = float(getattr(case, "timeout_s", 300.0) or 300.0)

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    token_times: list[float] = []
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    prompt_tokens = 0
    completion_tokens = 0
    finish_reason: str | None = None
    ok = True
    error: str | None = None

    try:
        if stream:
            async with client.stream("POST", url, json=payload, timeout=timeout_s) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    ok = False
                    error = f"HTTP {resp.status_code}: {body.decode(errors='replace')[:400]}"
                else:
                    ctype = (resp.headers.get("content-type") or "").lower()
                    if "application/json" in ctype:
                        raw_body = await resp.aread()
                        data = json.loads(raw_body.decode("utf-8"))
                        (
                            content_txt,
                            reasoning_txt,
                            parsed_tcs,
                            prompt_tokens,
                            completion_tokens,
                            finish_reason,
                        ) = _parse_nonstream_response(data)
                        content_parts.append(content_txt)
                        reasoning_parts.append(reasoning_txt)
                        if parsed_tcs:
                            for idx, tc in enumerate(parsed_tcs):
                                tool_calls_acc[idx] = tc
                    else:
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
                                if usage.get("prompt_tokens") is not None:
                                    prompt_tokens = int(usage["prompt_tokens"])
                                if usage.get("completion_tokens") is not None:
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
                                token_times.append(now)
                                last_tok_t = now
                                if r_txt:
                                    reasoning_parts.append(r_txt)
                                if c_txt:
                                    content_parts.append(c_txt)
        else:
            resp = await client.post(url, json=payload, timeout=timeout_s)
            if resp.status_code != 200:
                ok = False
                error = f"HTTP {resp.status_code}: {resp.text[:400]}"
            else:
                data = resp.json()
                (
                    content_txt,
                    reasoning_txt,
                    parsed_tcs,
                    prompt_tokens,
                    completion_tokens,
                    finish_reason,
                ) = _parse_nonstream_response(data)
                content_parts.append(content_txt)
                reasoning_parts.append(reasoning_txt)
                if parsed_tcs:
                    for idx, tc in enumerate(parsed_tcs):
                        tool_calls_acc[idx] = tc
    except Exception as exc:
        ok = False
        error = f"{type(exc).__name__}: {exc}"

    t_end = time.perf_counter()
    e2e_ms = round((t_end - t0) * 1000.0, 2)
    ttft_ms = round((first_tok_t - t0) * 1000.0, 2) if first_tok_t is not None else None
    ttft_s = round(ttft_ms / 1000.0, 4) if ttft_ms is not None else None

    if completion_tokens == 0 and token_times:
        completion_tokens = len(token_times)

    decode_ms = (
        (last_tok_t - first_tok_t) * 1000.0
        if (first_tok_t is not None and last_tok_t is not None and last_tok_t > first_tok_t)
        else 0.0
    )
    decode_s = decode_ms / 1000.0
    decode_tokens = max(completion_tokens - 1, 0)
    # Guard against near-zero decode durations (e.g., short tool calls / single-batch bursts)
    # that otherwise inflate single-request decode_tok_s by orders of magnitude.
    decode_tok_s: float | None = (
        round((decode_tokens / decode_s), 2)
        if (decode_s >= 0.05 and completion_tokens >= 4 and decode_tokens > 0)
        else None
    )

    full_content = "".join(content_parts)
    full_reasoning = "".join(reasoning_parts)
    raw_tcs = [tool_calls_acc[i] for i in sorted(tool_calls_acc)] if tool_calls_acc else None
    parsed_tool_calls = _attach_parsed_tool_args(raw_tcs)

    grade_res = (
        grade_case(
            case,
            content=full_content,
            reasoning_content=full_reasoning,
            tool_calls=parsed_tool_calls,
            ok=ok,
            error=error,
        )
        if grade_case is not None
        else {}
    )

    return {
        "case_id": case.id,
        "suite": case.suite,
        "subsuite": case.subsuite,
        "context_tier": getattr(case, "context_tier", None),
        "requires_judge": bool(getattr(case, "requires_judge", False)),
        "is_u1_subset": bool(getattr(case, "is_u1_subset", False)),
        "enable_thinking": bool(case.enable_thinking),
        "ok": ok,
        "error": error,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": ttft_ms,
        "ttft_s": ttft_s,
        "decode_ms": round(decode_ms, 2),
        "decode_tok_s": decode_tok_s,
        "decode_tps": decode_tok_s,
        "e2e_ms": e2e_ms,
        "e2e_s": round(e2e_ms / 1000.0, 4),
        "finish_reason": finish_reason,
        "content": full_content,
        "reasoning_content": full_reasoning,
        "tool_calls": parsed_tool_calls,
        "grade": grade_res,
        "passed": grade_res.get("passed"),
        "programmatic_passed": grade_res.get("programmatic_passed"),
        "glitch_free": grade_res.get("glitch_free"),
        "glitch_flags": grade_res.get("glitch_flags", []),
        "refused": grade_res.get("refused"),
    }


def _parse_nonstream_response(
    data: dict[str, Any],
) -> tuple[str, str, list[dict[str, Any]] | None, int, int, str | None]:
    choices = data.get("choices") or []
    choice = choices[0] if choices else {}
    msg = choice.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    tool_calls = msg.get("tool_calls")
    if not isinstance(tool_calls, list):
        tool_calls = None
    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    finish_reason = choice.get("finish_reason")
    return content, reasoning, tool_calls, prompt_tokens, completion_tokens, finish_reason


def select_cases_for_suite(suite_arg: str, *, include_assets: bool = True) -> list[AuditCase]:
    """Resolve CLI `--suite` selector (`all`, `u1`, `ablation`, or comma-separated suites)."""
    norm = suite_arg.strip().lower()
    if norm == "all":
        return build_quality_suites(include_assets=include_assets)
    if norm == "u1":
        return get_u1_subset_cases(include_assets=include_assets)
    if norm == "ablation":
        return get_ablation_subset_cases(include_assets=include_assets)

    all_cases = build_quality_suites(include_assets=include_assets)
    tokens = {t.strip().lower() for t in norm.split(",") if t.strip()}
    aliases = {
        "1": "suite1",
        "suite1": "suite1",
        "2": "suite2",
        "suite2": "suite2",
        "3": "suite3",
        "suite3": "suite3",
        "4": "suite4",
        "suite4": "suite4",
        "4a": "4a_multimodal_office",
        "4b": "4b_u0_u1_audit",
    }
    wanted = {aliases.get(t, t) for t in tokens}
    selected = [
        c
        for c in all_cases
        if c.suite.lower() in wanted or c.subsuite.lower() in wanted
    ]
    if not selected:
        raise ValueError(f"No cases matched --suite {suite_arg!r}")
    return selected


def _load_checkpoint_jsonl(ckpt_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not ckpt_path.exists():
        return records
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        cid = rec.get("case_id")
        if cid and rec.get("ok"):
            records[cid] = rec
    return records


def _append_checkpoint_jsonl(ckpt_path: Path, record: dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _compute_perf_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    ok_recs = [r for r in records if r.get("ok")]
    ttfts_ms = [float(r["ttft_ms"]) for r in ok_recs if r.get("ttft_ms") is not None]
    decodes = [
        float(r["decode_tok_s"])
        for r in ok_recs
        if r.get("decode_tok_s") is not None
        and float(r["decode_tok_s"]) > 0
        and (r.get("completion_tokens") is None or int(r["completion_tokens"]) >= 4)
        and (r.get("decode_ms") is None or float(r["decode_ms"]) >= 50.0)
    ]
    total_prompt = sum(int(r.get("prompt_tokens") or 0) for r in ok_recs)
    total_comp = sum(int(r.get("completion_tokens") or 0) for r in ok_recs)
    return {
        "n_total": len(records),
        "n_ok": len(ok_recs),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "ttft_p50_ms": round(percentile(ttfts_ms, 50), 2) if ttfts_ms else None,
        "ttft_p95_ms": round(percentile(ttfts_ms, 95), 2) if ttfts_ms else None,
        "mean_decode_tok_s": round(sum(decodes) / len(decodes), 2) if decodes else 0.0,
        "p50_decode_tok_s": round(percentile(decodes, 50), 2) if decodes else 0.0,
    }


async def run_quality_benchmark(
    *,
    engine_id: str,
    base_url: str,
    out_path: Path,
    suite: str = "all",
    ssh_target: str | None = None,
    model_id: str | None = None,
    api_key: str = "EMPTY",
    checkpoint_path: Path | None = None,
    resume: bool = False,
    stream: bool = True,
    video_mode: str = "auto",
    assets_dir: Path = ASSETS_DIR,
    cases: list[AuditCase] | None = None,
) -> dict[str, Any]:
    """Execute selected R2 AuditCase suites with incremental `.jsonl` checkpointing & telemetry."""
    selected_cases = cases if cases is not None else select_cases_for_suite(suite)
    ckpt = checkpoint_path or out_path.with_suffix(".jsonl")
    completed: dict[str, dict[str, Any]] = _load_checkpoint_jsonl(ckpt) if resume else {}
    if not resume and ckpt.exists():
        ckpt.unlink()

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    limits = httpx.Limits(max_connections=8, max_keepalive_connections=4)

    host_info: dict[str, Any] = {}
    if ssh_target:
        host_info = await collect_host_info(ssh_target)

    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
        resolved_model = await detect_model_id(client, base_url, model_id)
        sampler = TelemetrySampler(
            ssh_target=ssh_target,
            interval_s=2.0,
            baseline_swap_mib=host_info.get("swap_used_mib"),
        )
        sampler.start()
        t_start = time.perf_counter()
        try:
            for case in selected_cases:
                if case.id in completed:
                    continue
                rec = await run_audit_case(
                    client,
                    base_url,
                    resolved_model,
                    case,
                    stream=stream,
                    video_mode=video_mode,
                    assets_dir=assets_dir,
                )
                completed[case.id] = rec
                _append_checkpoint_jsonl(ckpt, rec)
        finally:
            wall_s = round(time.perf_counter() - t_start, 2)
            telemetry = await sampler.stop()

    ordered_records = [completed[c.id] for c in selected_cases if c.id in completed]
    suite_summary = summarize_suite_results(ordered_records) if summarize_suite_results is not None else {}
    perf_summary = _compute_perf_summary(ordered_records)

    payload = {
        "metadata": {
            "engine_id": engine_id,
            "base_url": base_url,
            "ssh_target": ssh_target,
            "model_id": resolved_model,
            "suite": suite,
            "n_cases": len(ordered_records),
            "wall_s": wall_s,
            "stream": stream,
            "video_mode": video_mode,
            "checkpoint_path": str(ckpt),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "host_info": host_info,
        "telemetry": telemetry,
        "hardware_guardrails": {
            "MemAvailable_min": telemetry.get("mem_avail_gib_min"),
            "swap_growth_mib": telemetry.get("swap_growth_mib"),
            "guardrail_mem_floor_ok": telemetry.get("guardrail_mem_floor_ok"),
            "guardrail_zero_swap_growth_ok": telemetry.get("guardrail_zero_swap_growth_ok"),
        },
        "perf_summary": perf_summary,
        "summary": suite_summary,
        "records": ordered_records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R2 Quality-First Benchmark Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run quality benchmark suites against an OpenAI-compatible engine")
    p_run.add_argument("--engine-id", required=True)
    p_run.add_argument("--url", required=True)
    p_run.add_argument("--suite", default="all", help="all | u1 | ablation | comma-separated suite/subsuite ids")
    p_run.add_argument("--ssh", default=None)
    p_run.add_argument("--model", default=None)
    p_run.add_argument("--api-key", default="EMPTY")
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--checkpoint", type=Path, default=None)
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument("--no-stream", action="store_true", help="Disable SSE streaming and use non-stream JSON")
    p_run.add_argument("--video-mode", choices=["auto", "native_video_url", "frame_sampled_fallback"], default="auto")

    args = parser.parse_args(argv)
    if args.cmd == "run":
        res = asyncio.run(
            run_quality_benchmark(
                engine_id=args.engine_id,
                base_url=args.url,
                out_path=args.out,
                suite=args.suite,
                ssh_target=args.ssh,
                model_id=args.model,
                api_key=args.api_key,
                checkpoint_path=args.checkpoint,
                resume=args.resume,
                stream=not args.no_stream,
                video_mode=args.video_mode,
            )
        )
        print(
            f"[{args.engine_id}] Completed {res['metadata']['n_cases']} cases in {res['metadata']['wall_s']}s -> {args.out}"
        )
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
