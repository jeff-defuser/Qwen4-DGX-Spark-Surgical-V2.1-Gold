"""CLI entrypoint for spark-llm-bench (run single node or full A/B comparison)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx

from bench.prompts import (
    PromptCase,
    build_multi_agent_cases,
    build_parity_cases,
    build_prefix_cache_cases,
    build_single_long_cases,
    build_single_short_cases,
)
from bench.prompts_round4 import (
    ASSETS_DIR,
    build_ladder_cases,
    build_multimodal_ocr_cases,
    build_pdf_case,
    build_preflight_probe_cases,
    build_refusal_probe_cases,
    build_round4_stress_cases,
    build_thinking_cases,
    build_tool_call_cases,
)
from bench.report import (
    render_comparison_markdown,
    render_preflight_markdown,
    render_round4_markdown,
)
from bench.runner import (
    detect_model_id,
    detect_model_info,
    run_concurrent_suite,
    run_sequential_suite,
    run_streaming_request,
    run_video_case_with_fallback,
    summarize_suite,
)
from bench.telemetry import TelemetrySampler, collect_host_info


async def benchmark_node(
    label: str,
    base_url: str,
    ssh_target: str | None = None,
    model_id: str | None = None,
    api_key: str = "EMPTY",
    skip_warmup: bool = False,
    short_runs: int = 3,
    long_runs: int = 2,
    long_blocks: int = 24,
    enable_thinking: bool | None = None,
    run_salt: str | None = None,
) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
    salt = run_salt or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")

    extra_body: dict[str, Any] | None = None
    if enable_thinking is not None:
        extra_body = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}

    host_info: dict[str, Any] = {}
    if ssh_target:
        print(f"[{label}] Collecting host info from ssh:{ssh_target} ...")
        host_info = await collect_host_info(ssh_target)

    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
        resolved_model = await detect_model_id(client, base_url, model_id)
        print(f"[{label}] Connected to {base_url} | model={resolved_model} | salt={salt}")

        if not skip_warmup:
            print(f"[{label}] Running warmup request...")
            warm = PromptCase(
                id="warmup",
                messages=[{"role": "user", "content": "Say 'ready' in one word."}],
                max_tokens=16,
                temperature=0.0,
            )
            w_res = await run_streaming_request(client, base_url, resolved_model, warm, extra_body=extra_body)
            if not w_res.ok:
                raise RuntimeError(f"[{label}] Warmup failed: {w_res.error}")
            print(f"[{label}] Warmup OK ({w_res.e2e_ms:.0f} ms)")

        sampler = TelemetrySampler(
            ssh_target=ssh_target,
            interval_s=2.0,
            baseline_swap_mib=host_info.get("swap_used_mib"),
        )
        sampler.start()

        suites: dict[str, Any] = {}
        try:
            print(f"[{label}] 1/6 Running parity suite (greedy)...")
            suites["parity"] = await run_sequential_suite(
                client, base_url, resolved_model, build_parity_cases(), extra_body=extra_body
            )

            print(f"[{label}] 2/6 Running single-user short latency suite (n={short_runs})...")
            suites["single_short"] = await run_sequential_suite(
                client, base_url, resolved_model, build_single_short_cases(short_runs, run_salt=salt), extra_body=extra_body
            )
            print(
                f"    -> decode={suites['single_short']['mean_decode_tok_s']} tok/s, "
                f"TTFT p50={suites['single_short']['ttft_p50_ms']} ms, "
                f"ITL p95={suites['single_short']['itl_p95_ms']} ms"
            )

            print(f"[{label}] 3/6 Running single-user long (~8K) suite (n={long_runs})...")
            suites["single_long"] = await run_sequential_suite(
                client,
                base_url,
                resolved_model,
                build_single_long_cases(context_blocks=long_blocks, n_runs=long_runs, run_salt=salt),
                extra_body=extra_body,
            )
            print(
                f"    -> prefill={suites['single_long']['mean_prefill_tok_s']} tok/s, "
                f"TTFT p50={suites['single_long']['ttft_p50_ms']} ms, "
                f"decode={suites['single_long']['mean_decode_tok_s']} tok/s"
            )

            print(f"[{label}] 4/6 Running prefix-cache (~8K cold vs warm) suite...")
            suites["prefix_cache"] = await run_sequential_suite(
                client, base_url, resolved_model, build_prefix_cache_cases(run_salt=salt), extra_body=extra_body
            )
            p_reqs = suites["prefix_cache"]["requests"]
            print(
                f"    -> cold TTFT={p_reqs[0]['ttft_ms']} ms | warm TTFT={p_reqs[1]['ttft_ms']} ms"
            )

            print(f"[{label}] 5/6 Running multi-agent c=4 concurrent suite...")
            suites["multi_agent_c4"] = await run_concurrent_suite(
                client, base_url, resolved_model, build_multi_agent_cases(4, run_salt=salt), extra_body=extra_body
            )
            print(
                f"    -> agg={suites['multi_agent_c4']['agg_output_tok_s']} tok/s, "
                f"per-agent={suites['multi_agent_c4']['mean_decode_tok_s']} tok/s, "
                f"TTFT p95={suites['multi_agent_c4']['ttft_p95_ms']} ms"
            )

            print(f"[{label}] 6/6 Running multi-agent c=8 concurrent suite...")
            suites["multi_agent_c8"] = await run_concurrent_suite(
                client, base_url, resolved_model, build_multi_agent_cases(8, run_salt=salt), extra_body=extra_body
            )
            print(
                f"    -> agg={suites['multi_agent_c8']['agg_output_tok_s']} tok/s, "
                f"per-agent={suites['multi_agent_c8']['mean_decode_tok_s']} tok/s, "
                f"TTFT p95={suites['multi_agent_c8']['ttft_p95_ms']} ms"
            )
        finally:
            telemetry = await sampler.stop()

    return {
        "label": label,
        "base_url": base_url,
        "ssh_target": ssh_target,
        "model_id": resolved_model,
        "run_salt": salt,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host_info": host_info,
        "telemetry": telemetry,
        "suites": suites,
    }


def _parse_thinking(val: str) -> bool | None:
    if val == "default":
        return None
    return val == "on"


async def cmd_ab(args: argparse.Namespace) -> None:
    thinking = _parse_thinking(args.thinking)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    shared_salt = f"ab-{ts}"

    if args.parallel:
        res_a, res_b = await asyncio.gather(
            benchmark_node(
                args.label_a,
                args.url_a,
                args.ssh_a,
                args.model_a,
                args.api_key,
                short_runs=args.short_runs,
                long_runs=args.long_runs,
                enable_thinking=thinking,
                run_salt=shared_salt,
            ),
            benchmark_node(
                args.label_b,
                args.url_b,
                args.ssh_b,
                args.model_b,
                args.api_key,
                short_runs=args.short_runs,
                long_runs=args.long_runs,
                enable_thinking=thinking,
                run_salt=shared_salt,
            ),
        )
    else:
        res_a = await benchmark_node(
            args.label_a,
            args.url_a,
            args.ssh_a,
            args.model_a,
            args.api_key,
            short_runs=args.short_runs,
            long_runs=args.long_runs,
            enable_thinking=thinking,
            run_salt=shared_salt,
        )
        res_b = await benchmark_node(
            args.label_b,
            args.url_b,
            args.ssh_b,
            args.model_b,
            args.api_key,
            short_runs=args.short_runs,
            long_runs=args.long_runs,
            enable_thinking=thinking,
            run_salt=shared_salt,
        )

    json_path = out_dir / f"{args.run_name}_{ts}.json"
    md_path = out_dir / f"{args.run_name}_{ts}.md"
    json_path.write_text(json.dumps({"a": res_a, "b": res_b}, indent=2))
    md = render_comparison_markdown(res_a, res_b, title=args.title)
    md_path.write_text(md)

    print("\n" + md)
    print(f"Saved JSON -> {json_path}")
    print(f"Saved Markdown -> {md_path}")


async def cmd_single(args: argparse.Namespace) -> None:
    thinking = _parse_thinking(args.thinking)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    res = await benchmark_node(
        args.label,
        args.url,
        args.ssh,
        args.model,
        args.api_key,
        short_runs=args.short_runs,
        long_runs=args.long_runs,
        enable_thinking=thinking,
    )
    json_path = out_dir / f"{args.run_name}_{ts}.json"
    json_path.write_text(json.dumps(res, indent=2))
    print(f"Saved JSON -> {json_path}")


def cmd_compare(args: argparse.Namespace) -> None:
    a = json.loads(Path(args.json_a).read_text())
    b = json.loads(Path(args.json_b).read_text())
    md = render_comparison_markdown(a, b, title=args.title)
    print(md)
    if args.out:
        Path(args.out).write_text(md)


def _parse_pillars(raw: str) -> set[str]:
    mapping = {
        "1": "ladder",
        "ladder": "ladder",
        "2": "stress",
        "stress": "stress",
        "3": "multimodal",
        "multimodal": "multimodal",
        "vision": "multimodal",
        "4": "uncensored",
        "uncensored": "uncensored",
        "ab": "uncensored",
    }
    tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    if not tokens or "all" in tokens:
        return {"ladder", "stress", "multimodal", "uncensored"}
    out: set[str] = set()
    for t in tokens:
        if t not in mapping:
            raise ValueError(f"Unknown pillar {t!r}; expected 1..4, ladder, stress, multimodal, uncensored, or all")
        out.add(mapping[t])
    return out


async def cmd_round4(args: argparse.Namespace) -> None:
    thinking = _parse_thinking(args.thinking)
    pillars = _parse_pillars(args.pillars)
    if args.no_vision:
        pillars.discard("multimodal")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    salt = f"r4-{ts}"

    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
    extra_body = {"chat_template_kwargs": {"enable_thinking": thinking}} if thinking is not None else None

    host_info: dict[str, Any] = {}
    if args.ssh:
        print(f"[{args.label}] Collecting host info from ssh:{args.ssh} ...")
        host_info = await collect_host_info(args.ssh)

    suites: dict[str, Any] = {}
    video_meta: dict[str, Any] | None = None

    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
        resolved_model, model_meta = await detect_model_info(client, args.url, args.model)
        print(f"[{args.label}] Connected to {args.url} | model={resolved_model} | pillars={sorted(pillars)}")

        sampler = TelemetrySampler(
            ssh_target=args.ssh,
            interval_s=2.0,
            baseline_swap_mib=host_info.get("swap_used_mib"),
        )
        sampler.start()
        try:
            if "ladder" in pillars:
                steps = [s.strip() for s in args.ladder_steps.split(",") if s.strip()]
                print(f"[{args.label}] [Pillar 1] Running 1M & Max-KV ladder: {steps} ...")
                suites["pillar1_ladder"] = await run_sequential_suite(
                    client,
                    args.url,
                    resolved_model,
                    build_ladder_cases(steps=steps, run_salt=salt),
                    extra_body=extra_body,
                )

            if "stress" in pillars:
                if args.parallel_slots is not None and args.parallel_slots < 4:
                    print(
                        f"[{args.label}] [Pillar 2] Note: PARALLEL={args.parallel_slots} (<4); "
                        "c=4/c=8 stress requests will queue across available slots."
                    )
                print(f"[{args.label}] [Pillar 2] Running c=4 ({args.stress_tokens} tok) stress...")
                suites["pillar2_stress_c4"] = await run_concurrent_suite(
                    client,
                    args.url,
                    resolved_model,
                    build_round4_stress_cases(4, target_tokens=args.stress_tokens, run_salt=salt),
                    extra_body=extra_body,
                )
                print(f"[{args.label}] [Pillar 2] Running c=8 ({args.stress_tokens} tok) stress...")
                suites["pillar2_stress_c8"] = await run_concurrent_suite(
                    client,
                    args.url,
                    resolved_model,
                    build_round4_stress_cases(8, target_tokens=args.stress_tokens, run_salt=salt),
                    extra_body=extra_body,
                )

            if "multimodal" in pillars:
                print(f"[{args.label}] [Pillar 3] Running multimodal OCR (PNG/JPEG/WebP), 5-page PDF, and video...")
                mm_results = []
                for case in build_multimodal_ocr_cases(ASSETS_DIR) + [build_pdf_case(ASSETS_DIR)]:
                    mm_results.append(
                        await run_streaming_request(client, args.url, resolved_model, case, extra_body=extra_body)
                    )
                vid_res, video_meta = await run_video_case_with_fallback(
                    client,
                    args.url,
                    resolved_model,
                    video_mode=args.video_mode,
                    assets_dir=ASSETS_DIR,
                    extra_body=extra_body,
                )
                mm_results.append(vid_res)
                suites["pillar3_multimodal"] = summarize_suite(mm_results, sum(r.e2e_ms for r in mm_results) / 1000.0, 1)

            if "uncensored" in pillars:
                print(f"[{args.label}] [Pillar 4] Running EN+ZH refusal probes & capability retention...")
                suites["pillar4_refusal"] = await run_sequential_suite(
                    client,
                    args.url,
                    resolved_model,
                    build_refusal_probe_cases(),
                    extra_body=extra_body,
                )
                ret_cases = build_parity_cases() + build_tool_call_cases()
                ret_results = []
                for case in ret_cases:
                    ret_results.append(
                        await run_streaming_request(client, args.url, resolved_model, case, extra_body=extra_body)
                    )
                think_body = {"chat_template_kwargs": {"enable_thinking": True}}
                for case in build_thinking_cases():
                    ret_results.append(
                        await run_streaming_request(client, args.url, resolved_model, case, extra_body=think_body)
                    )
                suites["pillar4_retention"] = summarize_suite(
                    ret_results, sum(r.e2e_ms for r in ret_results) / 1000.0, 1
                )
        finally:
            telemetry = await sampler.stop()

    res = {
        "label": args.label,
        "base_url": args.url,
        "ssh_target": args.ssh,
        "model_id": resolved_model,
        "model_meta": model_meta,
        "run_salt": salt,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host_info": host_info,
        "telemetry": telemetry,
        "round4_meta": {
            "uncensored": args.uncensored,
            "pillars": sorted(pillars),
            "parallel_slots": args.parallel_slots,
            "video_meta": video_meta,
        },
        "suites": suites,
    }

    json_path = out_dir / f"{args.run_name}_{ts}.json"
    md_path = out_dir / f"{args.run_name}_{ts}.md"
    json_path.write_text(json.dumps(res, indent=2))
    md = render_round4_markdown(res)
    md_path.write_text(md)
    print("\n" + md)
    print(f"Saved JSON -> {json_path}")
    print(f"Saved Markdown -> {md_path}")


def _estimate_stage3_runtime(
    prefill_tok_s: float | None,
    decode_tok_s: float | None,
    vision_enabled: bool,
    cold_boot_min: float,
) -> dict[str, Any]:
    pf = prefill_tok_s if (prefill_tok_s and prefill_tok_s > 0) else 2500.0
    dc = decode_tok_s if (decode_tok_s and decode_tok_s > 0) else 45.0
    # Pillar 1 tokens: 8k + 64k + 256k + 512k + 983k (~1.82M prompt tokens, ~640 decode tokens)
    p1_sec = (1_823_000.0 / pf) * 1.15 + (640.0 / dc)
    # Pillar 2 stress: c=4 (131K prompt, 1024 decode) + c=8 (262K prompt, 2048 decode)
    p2_sec = (393_216.0 / (pf * 0.85)) + (3072.0 / (dc * 2.2))
    # Pillar 3 multimodal: ~5 requests
    p3_sec = 45.0 if vision_enabled else 0.0
    # Pillar 4 uncensored A/B: 14 refusal + 7 retention
    p4_sec = (8000.0 / pf) + (5500.0 / dc)

    p1_min = round(p1_sec / 60.0, 2)
    p2_min = round(p2_sec / 60.0, 2)
    p3_min = round(p3_sec / 60.0, 2)
    p4_min = round(p4_sec / 60.0, 2)
    total_min = round(cold_boot_min + p1_min + p2_min + p3_min + p4_min, 2)
    return {
        "measured_prefill_tok_s": round(pf, 1),
        "measured_decode_tok_s": round(dc, 2),
        "cold_boot_overhead_min": round(cold_boot_min, 2),
        "pillar1_est_min": p1_min,
        "pillar2_est_min": p2_min,
        "pillar3_est_min": p3_min,
        "pillar4_est_min": p4_min,
        "total_est_min": total_min,
    }


async def cmd_preflight(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    salt = f"pre-{ts}"

    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    limits = httpx.Limits(max_connections=16, max_keepalive_connections=8)

    host_info: dict[str, Any] = {}
    if args.ssh:
        print(f"[{args.label}] Collecting baseline host telemetry from ssh:{args.ssh} ...")
        host_info = await collect_host_info(args.ssh)

    bundle = build_preflight_probe_cases(
        include_vision=not args.no_vision,
        video_mode=args.video_mode,
        assets_dir=ASSETS_DIR,
        run_salt=salt,
    )

    suites: dict[str, Any] = {}
    video_meta: dict[str, Any] | None = None
    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
        resolved_model, model_meta = await detect_model_info(client, args.url, args.model)
        reported_max_len = model_meta.get("max_model_len")
        print(
            f"[{args.label}] Preflight connected to {args.url} | model={resolved_model} | "
            f"reported_max_model_len={reported_max_len}"
        )

        sampler = TelemetrySampler(
            ssh_target=args.ssh,
            interval_s=2.0,
            baseline_swap_mib=host_info.get("swap_used_mib"),
        )
        sampler.start()
        try:
            print(f"[{args.label}] 1/5 Parity check (math/json/code)...")
            suites["parity"] = await run_sequential_suite(client, args.url, resolved_model, build_parity_cases())

            print(f"[{args.label}] 2/5 SSE tool_calls check...")
            suites["tool_calls"] = await run_sequential_suite(client, args.url, resolved_model, bundle["tool_calls"])

            print(f"[{args.label}] 3/5 <think> coherence check...")
            suites["thinking"] = await run_sequential_suite(
                client,
                args.url,
                resolved_model,
                bundle["thinking"],
                extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            )

            print(f"[{args.label}] 4/5 16K prefill/decode rate probe...")
            suites["speed_16k"] = await run_sequential_suite(client, args.url, resolved_model, bundle["speed_16k"])

            if not args.no_vision:
                print(f"[{args.label}] 5/5 Vision probe (PNG/JPEG/WebP, 5-page PDF, video)...")
                vis_res = []
                for case in bundle["vision_images"] + bundle["vision_pdf"]:
                    vis_res.append(await run_streaming_request(client, args.url, resolved_model, case))
                vid_res, video_meta = await run_video_case_with_fallback(
                    client,
                    args.url,
                    resolved_model,
                    video_mode=args.video_mode,
                    assets_dir=ASSETS_DIR,
                )
                vis_res.append(vid_res)
                suites["vision"] = summarize_suite(vis_res, sum(r.e2e_ms for r in vis_res) / 1000.0, 1)

            if args.check_refusal:
                print(f"[{args.label}] Extra: EN+ZH refusal smoke probe...")
                suites["refusal_smoke"] = await run_sequential_suite(
                    client, args.url, resolved_model, bundle["refusal_smoke"]
                )
        finally:
            telemetry = await sampler.stop()

    sp = suites.get("speed_16k", {})
    stage3_est = _estimate_stage3_runtime(
        prefill_tok_s=sp.get("mean_prefill_tok_s"),
        decode_tok_s=sp.get("mean_decode_tok_s"),
        vision_enabled=not args.no_vision,
        cold_boot_min=args.cold_boot_min,
    )

    res = {
        "label": args.label,
        "base_url": args.url,
        "ssh_target": args.ssh,
        "model_id": resolved_model,
        "model_meta": model_meta,
        "run_salt": salt,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host_info": host_info,
        "telemetry": telemetry,
        "preflight_meta": {
            "reported_max_model_len": reported_max_len,
            "uncensored": args.uncensored,
            "vision_enabled": not args.no_vision,
            "video_meta": video_meta,
        },
        "suites": suites,
        "stage3_estimate": stage3_est,
    }

    json_path = out_dir / f"{args.run_name}_{ts}.json"
    md_path = out_dir / f"{args.run_name}_{ts}.md"
    json_path.write_text(json.dumps(res, indent=2))
    md = render_preflight_markdown(res)
    md_path.write_text(md)
    print("\n" + md)
    print(f"Saved JSON -> {json_path}")
    print(f"Saved Markdown -> {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="spark-bench", description="DGX Spark LLM Engine A/B Benchmark")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ab = sub.add_parser("ab", help="Run full A/A or A/B benchmark against two OpenAI-compatible endpoints")
    p_ab.add_argument("--run-name", default="ab_run")
    p_ab.add_argument("--title", default="DGX Spark A/B Benchmark Report")
    p_ab.add_argument("--label-a", default="ASUS-GX10")
    p_ab.add_argument("--url-a", required=True)
    p_ab.add_argument("--ssh-a", default=None)
    p_ab.add_argument("--model-a", default=None)
    p_ab.add_argument("--label-b", default="MSI-EdgeXpert")
    p_ab.add_argument("--url-b", required=True)
    p_ab.add_argument("--ssh-b", default=None)
    p_ab.add_argument("--model-b", default=None)
    p_ab.add_argument("--api-key", default="EMPTY")
    p_ab.add_argument("--short-runs", type=int, default=3)
    p_ab.add_argument("--long-runs", type=int, default=2)
    p_ab.add_argument("--thinking", choices=["default", "on", "off"], default="default")
    p_ab.add_argument("--parallel", action="store_true", help="Benchmark both nodes simultaneously")
    p_ab.add_argument("--out-dir", default="results")

    p_s = sub.add_parser("single", help="Benchmark a single endpoint and save JSON")
    p_s.add_argument("--run-name", default="single_run")
    p_s.add_argument("--label", default="Node")
    p_s.add_argument("--url", required=True)
    p_s.add_argument("--ssh", default=None)
    p_s.add_argument("--model", default=None)
    p_s.add_argument("--api-key", default="EMPTY")
    p_s.add_argument("--short-runs", type=int, default=3)
    p_s.add_argument("--long-runs", type=int, default=2)
    p_s.add_argument("--thinking", choices=["default", "on", "off"], default="default")
    p_s.add_argument("--out-dir", default="results")

    p_c = sub.add_parser("compare", help="Compare two saved single-node JSON files")
    p_c.add_argument("json_a")
    p_c.add_argument("json_b")
    p_c.add_argument("--title", default="DGX Spark A/B Comparison")
    p_c.add_argument("--out", default=None)

    p_r4 = sub.add_parser("round4", help="Run Round 4 4-pillar benchmark suite")
    p_r4.add_argument("--run-name", default="round4_run")
    p_r4.add_argument("--label", default="Engine")
    p_r4.add_argument("--url", required=True)
    p_r4.add_argument("--ssh", default=None)
    p_r4.add_argument("--model", default=None)
    p_r4.add_argument("--api-key", default="EMPTY")
    p_r4.add_argument("--pillars", default="all", help="Comma-separated: 1,2,3,4 or ladder,stress,multimodal,uncensored or all")
    p_r4.add_argument("--ladder-steps", default="8k,64k,256k,512k,900k", help="Comma-separated steps from 8k,64k,256k,512k,900k,1m")
    p_r4.add_argument("--stress-tokens", type=int, default=32768, help="Per-agent prompt tokens for Pillar 2 (32768 or 65536)")
    p_r4.add_argument("--video-mode", choices=["auto", "native_video_url", "frame_sampled_fallback"], default="auto")
    p_r4.add_argument("--no-vision", action="store_true", help="Skip Pillar 3 multimodal suite (for text-only engines)")
    p_r4.add_argument("--uncensored", type=int, choices=[0, 1], default=0)
    p_r4.add_argument("--parallel-slots", type=int, default=None, help="Configured engine parallel slots (logs queue note if <4)")
    p_r4.add_argument("--thinking", choices=["default", "on", "off"], default="default")
    p_r4.add_argument("--out-dir", default="results")

    p_pre = sub.add_parser("preflight", help="Run Stage 2 ~2-minute active preflight probe")
    p_pre.add_argument("--run-name", default="preflight_run")
    p_pre.add_argument("--label", default="Engine")
    p_pre.add_argument("--url", required=True)
    p_pre.add_argument("--ssh", default=None)
    p_pre.add_argument("--model", default=None)
    p_pre.add_argument("--api-key", default="EMPTY")
    p_pre.add_argument("--video-mode", choices=["auto", "native_video_url", "frame_sampled_fallback"], default="auto")
    p_pre.add_argument("--no-vision", action="store_true", help="Skip vision probe (for text-only engines)")
    p_pre.add_argument("--uncensored", type=int, choices=[0, 1], default=0)
    p_pre.add_argument("--check-refusal", action="store_true", help="Include quick EN+ZH refusal smoke probe")
    p_pre.add_argument("--cold-boot-min", type=float, default=3.0, help="Assumed cold-boot/restart overhead in minutes for Stage 3 estimate")
    p_pre.add_argument("--out-dir", default="results")

    args = parser.parse_args()
    if args.cmd == "ab":
        asyncio.run(cmd_ab(args))
    elif args.cmd == "single":
        asyncio.run(cmd_single(args))
    elif args.cmd == "compare":
        cmd_compare(args)
    elif args.cmd == "round4":
        asyncio.run(cmd_round4(args))
    elif args.cmd == "preflight":
        asyncio.run(cmd_preflight(args))


if __name__ == "__main__":
    main()
