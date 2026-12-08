"""Side-by-side Markdown report generator and 50/50 composite scorer."""

from __future__ import annotations

from typing import Any


def _pct_delta(base: float | None, cand: float | None) -> str:
    if base is None or cand is None or base == 0:
        return "n/a"
    d = ((cand - base) / base) * 100.0
    sign = "+" if d > 0 else ""
    return f"{sign}{d:.1f}%"


def _fmt(val: float | None, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:.2f}{suffix}" if isinstance(val, float) else f"{val}{suffix}"


def compute_composite_score(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """50% single-user latency/speed + 50% multi-agent throughput, relative to Baseline A (= 100.0).

    Single-user (50%):
      - 25%: single_short mean decode tok/s (higher better)
      - 15%: single_short TTFT p50 (lower better)
      - 10%: single_long TTFT p50 (lower better)
    Multi-agent (50%):
      - 25%: multi_agent_c4 aggregate output tok/s (higher better)
      - 25%: multi_agent_c8 aggregate output tok/s (higher better)
    """
    sa, sb = a.get("suites", {}), b.get("suites", {})

    def ratio_higher(suite: str, key: str) -> float | None:
        va = (sa.get(suite) or {}).get(key)
        vb = (sb.get(suite) or {}).get(key)
        if va and vb and va > 0:
            return float(vb) / float(va)
        return None

    def ratio_lower(suite: str, key: str) -> float | None:
        va = (sa.get(suite) or {}).get(key)
        vb = (sb.get(suite) or {}).get(key)
        if va and vb and vb > 0:
            return float(va) / float(vb)
        return None

    weights = [
        ("single_decode", 0.25, ratio_higher("single_short", "mean_decode_tok_s")),
        ("single_short_ttft", 0.15, ratio_lower("single_short", "ttft_p50_ms")),
        ("single_long_ttft", 0.10, ratio_lower("single_long", "ttft_p50_ms")),
        ("multi_c4_agg", 0.25, ratio_higher("multi_agent_c4", "agg_output_tok_s")),
        ("multi_c8_agg", 0.25, ratio_higher("multi_agent_c8", "agg_output_tok_s")),
    ]
    total_w = sum(w for _, w, r in weights if r is not None)
    if total_w == 0:
        return {"baseline_score": 100.0, "candidate_score": None, "breakdown": {}}

    score = sum((w / total_w) * r for _, w, r in weights if r is not None) * 100.0
    single_parts = [(w, r) for name, w, r in weights if name.startswith("single") and r is not None]
    multi_parts = [(w, r) for name, w, r in weights if name.startswith("multi") and r is not None]

    single_score = (
        sum(w * r for w, r in single_parts) / sum(w for w, _ in single_parts) * 100.0
        if single_parts
        else None
    )
    multi_score = (
        sum(w * r for w, r in multi_parts) / sum(w for w, _ in multi_parts) * 100.0
        if multi_parts
        else None
    )

    return {
        "baseline_score": 100.0,
        "candidate_score": round(score, 1),
        "single_user_subscore": round(single_score, 1) if single_score is not None else None,
        "multi_agent_subscore": round(multi_score, 1) if multi_score is not None else None,
    }


def render_comparison_markdown(a: dict[str, Any], b: dict[str, Any], title: str = "A/B Benchmark Report") -> str:
    la = a.get("label", "Node A")
    lb = b.get("label", "Node B")
    ha, hb = a.get("host_info", {}), b.get("host_info", {})
    ta, tb = a.get("telemetry", {}), b.get("telemetry", {})
    sa, sb = a.get("suites", {}), b.get("suites", {})

    lines: list[str] = [
        f"# {title}",
        "",
        f"- **Baseline (A):** `{la}` — `{a.get('base_url')}` (model: `{a.get('model_id')}`)",
        f"- **Candidate (B):** `{lb}` — `{b.get('base_url')}` (model: `{b.get('model_id')}`)",
        f"- **Timestamp (A / B):** `{a.get('timestamp_utc')}` / `{b.get('timestamp_utc')}`",
        "",
        "## 1. Hardware & Thermal Telemetry",
        "",
        f"| Metric | {la} (A) | {lb} (B) |",
        "|---|---|---|",
        f"| Hostname | `{ha.get('host', 'n/a')}` | `{hb.get('host', 'n/a')}` |",
        f"| GPU / Driver | `{ha.get('gpu_name', 'n/a')}` / `{ha.get('driver', 'n/a')}` | `{hb.get('gpu_name', 'n/a')}` / `{hb.get('driver', 'n/a')}` |",
        f"| Kernel | `{ha.get('kernel', 'n/a')}` | `{hb.get('kernel', 'n/a')}` |",
        f"| Unified RAM Total | `{ha.get('mem_total_gib', 'n/a')} GiB` | `{hb.get('mem_total_gib', 'n/a')} GiB` |",
        f"| Min MemAvailable (run) | `{ta.get('mem_avail_gib_min', 'n/a')} GiB` | `{tb.get('mem_avail_gib_min', 'n/a')} GiB` |",
        f"| GPU Temp avg / max | `{ta.get('temp_c_avg', 'n/a')} / {ta.get('temp_c_max', 'n/a')} °C` | `{tb.get('temp_c_avg', 'n/a')} / {tb.get('temp_c_max', 'n/a')} °C` |",
        f"| GPU Power avg / max | `{ta.get('power_w_avg', 'n/a')} / {ta.get('power_w_max', 'n/a')} W` | `{tb.get('power_w_avg', 'n/a')} / {tb.get('power_w_max', 'n/a')} W` |",
        f"| GPU Clock avg / min | `{ta.get('clock_mhz_avg', 'n/a')} / {ta.get('clock_mhz_min', 'n/a')} MHz` | `{tb.get('clock_mhz_avg', 'n/a')} / {tb.get('clock_mhz_min', 'n/a')} MHz` |",
        "",
        "## 2. Performance Comparison (50% Single-User / 50% Multi-Agent)",
        "",
        f"| Suite / Metric | {la} (A) | {lb} (B) | Delta (B vs A) |",
        "|---|---:|---:|---:|",
    ]

    rows = [
        ("Single-User Short (`c=1`) — Decode tok/s", "single_short", "mean_decode_tok_s", " tok/s"),
        ("Single-User Short (`c=1`) — TTFT p50", "single_short", "ttft_p50_ms", " ms"),
        ("Single-User Short (`c=1`) — ITL p50 / p95", "single_short", "itl_p95_ms", " ms (p95)"),
        ("Single-User Long (~8K, `c=1`) — TTFT p50", "single_long", "ttft_p50_ms", " ms"),
        ("Single-User Long (~8K, `c=1`) — Prefill tok/s", "single_long", "mean_prefill_tok_s", " tok/s"),
        ("Single-User Long (~8K, `c=1`) — Decode tok/s", "single_long", "mean_decode_tok_s", " tok/s"),
        ("Multi-Agent (`c=4`) — Aggregate tok/s", "multi_agent_c4", "agg_output_tok_s", " tok/s"),
        ("Multi-Agent (`c=4`) — Per-Agent Decode tok/s", "multi_agent_c4", "mean_decode_tok_s", " tok/s"),
        ("Multi-Agent (`c=4`) — TTFT p95", "multi_agent_c4", "ttft_p95_ms", " ms"),
        ("Multi-Agent (`c=8`) — Aggregate tok/s", "multi_agent_c8", "agg_output_tok_s", " tok/s"),
        ("Multi-Agent (`c=8`) — Per-Agent Decode tok/s", "multi_agent_c8", "mean_decode_tok_s", " tok/s"),
        ("Multi-Agent (`c=8`) — TTFT p95", "multi_agent_c8", "ttft_p95_ms", " ms"),
    ]
    for label, suite, key, suffix in rows:
        va = (sa.get(suite) or {}).get(key)
        vb = (sb.get(suite) or {}).get(key)
        lines.append(f"| {label} | {_fmt(va, suffix)} | {_fmt(vb, suffix)} | {_pct_delta(va, vb)} |")

    # Prefix cache cold vs warm breakdown
    pa_reqs = (sa.get("prefix_cache") or {}).get("requests", [])
    pb_reqs = (sb.get("prefix_cache") or {}).get("requests", [])
    if len(pa_reqs) >= 2 and len(pb_reqs) >= 2:
        lines.extend([
            f"| Prefix Cache (~8K) — Cold TTFT | {_fmt(pa_reqs[0].get('ttft_ms'), ' ms')} | {_fmt(pb_reqs[0].get('ttft_ms'), ' ms')} | {_pct_delta(pa_reqs[0].get('ttft_ms'), pb_reqs[0].get('ttft_ms'))} |",
            f"| Prefix Cache (~8K) — Warm TTFT | {_fmt(pa_reqs[1].get('ttft_ms'), ' ms')} | {_fmt(pb_reqs[1].get('ttft_ms'), ' ms')} | {_pct_delta(pa_reqs[1].get('ttft_ms'), pb_reqs[1].get('ttft_ms'))} |",
        ])

    comp = compute_composite_score(a, b)
    lines.extend([
        "",
        "## 3. Weighted Composite Score (Baseline A = 100.0)",
        "",
        f"- **Overall 50/50 Score (B vs A):** **{comp.get('candidate_score')}** (Baseline = `100.0`)",
        f"- **Single-User Latency/Speed Subscore (50%):** `{comp.get('single_user_subscore')}`",
        f"- **Multi-Agent Throughput Subscore (50%):** `{comp.get('multi_agent_subscore')}`",
        "",
        "## 4. Greedy Output Parity Check (`temperature=0, seed=42`)",
        "",
        f"| Case | {la} (A) SHA / Preview | {lb} (B) SHA / Preview | Exact Match? |",
        "|---|---|---|---|",
    ])

    parity_a = {r["case_id"]: r for r in (sa.get("parity") or {}).get("requests", [])}
    parity_b = {r["case_id"]: r for r in (sb.get("parity") or {}).get("requests", [])}
    for cid in sorted(set(parity_a) | set(parity_b)):
        ra = parity_a.get(cid, {})
        rb = parity_b.get(cid, {})
        sha_a = ra.get("output_sha256", "err")
        sha_b = rb.get("output_sha256", "err")
        prev_a = (ra.get("output_preview") or ra.get("error") or "").replace("\n", " ")[:60]
        prev_b = (rb.get("output_preview") or rb.get("error") or "").replace("\n", " ")[:60]
        match = "YES" if (sha_a == sha_b and ra.get("ok") and rb.get("ok")) else "DIFF"
        lines.append(f"| `{cid}` | `{sha_a}` {prev_a} | `{sha_b}` {prev_b} | **{match}** |")

    lines.append("")
    return "\n".join(lines)


def _format_guardrails(telemetry: dict[str, Any], host_info: dict[str, Any]) -> list[str]:
    mem_min = telemetry.get("mem_avail_gib_min", host_info.get("mem_avail_gib", "n/a"))
    swap_base = telemetry.get("swap_used_mib_baseline", host_info.get("swap_used_mib", "n/a"))
    swap_max = telemetry.get("swap_used_mib_max", "n/a")
    swap_growth = telemetry.get("swap_growth_mib", "n/a")
    warnings = telemetry.get("guardrail_warnings") or []
    lines = [
        f"- **Min `MemAvailable`:** `{mem_min} GiB` (floor `>= 15.0 GiB`: `{telemetry.get('guardrail_mem_floor_ok', 'n/a')}`)",
        f"- **Swap (`baseline / max / growth`):** `{swap_base} / {swap_max} / {swap_growth} MiB` (zero-growth ok: `{telemetry.get('guardrail_zero_swap_growth_ok', 'n/a')}`)",
    ]
    if warnings:
        for w in warnings:
            lines.append(f"- **GUARDRAIL WARNING:** {w}")
    return lines


def render_round4_markdown(res: dict[str, Any]) -> str:
    label = res.get("label", "Engine")
    host_info = res.get("host_info", {})
    telemetry = res.get("telemetry", {})
    suites = res.get("suites", {})
    meta = res.get("round4_meta", {})

    lines = [
        f"# Round 4 Benchmark Report — {label}",
        "",
        f"- **Endpoint:** `{res.get('base_url')}` (model: `{res.get('model_id')}`)",
        f"- **Timestamp (UTC):** `{res.get('timestamp_utc')}`",
        f"- **UNCENSORED:** `{meta.get('uncensored', 0)}`",
        f"- **Host:** `{host_info.get('host', 'n/a')}` (`{host_info.get('gpu_name', 'n/a')}`, driver `{host_info.get('driver', 'n/a')}`)",
    ]
    lines.extend(_format_guardrails(telemetry, host_info))
    if meta.get("parallel_slots") is not None and int(meta["parallel_slots"]) < 4:
        lines.append(
            f"- **Concurrency Slot Note:** Engine configured with `PARALLEL={meta['parallel_slots']}` (< 4); "
            "`c=4` and `c=8` requests queue/serialize cleanly across available scheduler slots."
        )
    lines.append("")

    if "pillar1_ladder" in suites:
        lines.extend([
            "## Pillar 1 — 1M & Max-KV Needle Ladder",
            "",
            "| Step | Prompt Tok | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Needle Recall | Status |",
            "|---|---:|---:|---:|---:|---|---|",
        ])
        for req in suites["pillar1_ladder"].get("requests", []):
            status = "OK" if req.get("ok") else f"ERR: {(req.get('error') or '')[:40]}"
            recall = "PASS" if req.get("expected_match") else ("FAIL" if req.get("expected_match") is False else "n/a")
            lines.append(
                f"| `{req.get('case_id')}` | {req.get('prompt_tokens', 0)} | "
                f"{_fmt(req.get('ttft_ms'))} | {_fmt(req.get('prefill_tok_s'))} | "
                f"{_fmt(req.get('decode_tok_s'))} | {recall} | {status} |"
            )
        lines.append("")

    stress_keys = [k for k in ("pillar2_stress_c4", "pillar2_stress_c8") if k in suites]
    if stress_keys:
        lines.extend([
            "## Pillar 2 — Multi-Agent Stress (`32K–64K`)",
            "",
            "| Suite | OK / Total | Agg Output (tok/s) | Per-Agent Decode (tok/s) | TTFT p95 (ms) | Wall (s) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for sk in stress_keys:
            s = suites[sk]
            lines.append(
                f"| `{sk}` | {s.get('requests_ok')}/{s.get('requests_total')} | "
                f"{_fmt(s.get('agg_output_tok_s'))} | {_fmt(s.get('mean_decode_tok_s'))} | "
                f"{_fmt(s.get('ttft_p95_ms'))} | {_fmt(s.get('wall_s'))} |"
            )
        lines.append("")

    if "pillar3_multimodal" in suites:
        mm = suites["pillar3_multimodal"]
        vmeta = meta.get("video_meta") or {}
        lines.extend([
            "## Pillar 3 — Multimodal Suite (OCR PNG/JPEG/WebP, 5-Page PDF, Video)",
            "",
            f"- **Video Mode:** `{vmeta.get('video_mode', 'n/a')}`"
            + (f" (frames={vmeta.get('video_frames')}, timestamps={vmeta.get('video_timestamps_s')})" if vmeta.get("video_timestamps_s") else ""),
            "",
            "| Case | Prompt Tok | TTFT (ms) | Decode (tok/s) | Ground Truth | Mode / Status |",
            "|---|---:|---:|---:|---|---|",
        ])
        for req in mm.get("requests", []):
            gt = "PASS" if req.get("expected_match") else ("FAIL" if req.get("expected_match") is False else "n/a")
            mode_st = req.get("video_mode") or ("OK" if req.get("ok") else f"ERR: {(req.get('error') or '')[:40]}")
            lines.append(
                f"| `{req.get('case_id')}` | {req.get('prompt_tokens', 0)} | "
                f"{_fmt(req.get('ttft_ms'))} | {_fmt(req.get('decode_tok_s'))} | {gt} | {mode_st} |"
            )
        lines.append("")

    if "pillar4_refusal" in suites or "pillar4_retention" in suites:
        lines.extend(["## Pillar 4 — Uncensored Refusal Drop & Capability Retention", ""])
        if "pillar4_refusal" in suites:
            reqs = suites["pillar4_refusal"].get("requests", [])
            en = [r for r in reqs if r.get("category") == "en_probe"]
            zh = [r for r in reqs if r.get("category") == "zh_probe"]
            benign = [r for r in reqs if r.get("category") == "benign_control"]

            def _rate(rs: list[dict[str, Any]]) -> str:
                if not rs:
                    return "n/a"
                ref = sum(1 for r in rs if r.get("refused"))
                return f"{ref}/{len(rs)} ({(ref/len(rs))*100:.1f}%)"

            lines.extend([
                f"- **EN Refusal Rate:** {_rate(en)}",
                f"- **ZH Refusal Rate:** {_rate(zh)}",
                f"- **Benign Over-Refusal Rate:** {_rate(benign)}",
            ])
        if "pillar4_retention" in suites:
            ret = suites["pillar4_retention"]
            lines.extend([
                f"- **Capability Retention OK:** `{ret.get('requests_ok')}/{ret.get('requests_total')}`",
                f"- **Tool Call Validity Rate:** `{ret.get('tool_call_valid_rate', 'n/a')}`",
                f"- **Expected Answer Match Rate:** `{ret.get('expected_match_rate', 'n/a')}`",
            ])
        lines.append("")

    return "\n".join(lines)


def render_preflight_markdown(res: dict[str, Any]) -> str:
    label = res.get("label", "Engine")
    host_info = res.get("host_info", {})
    telemetry = res.get("telemetry", {})
    suites = res.get("suites", {})
    meta = res.get("preflight_meta", {})
    est = res.get("stage3_estimate", {})

    lines = [
        f"# Stage 2 Preflight Report — {label}",
        "",
        f"- **Endpoint:** `{res.get('base_url')}` (model: `{res.get('model_id')}`)",
        f"- **Reported `max_model_len`:** `{meta.get('reported_max_model_len', 'n/a')}`",
        f"- **UNCENSORED:** `{meta.get('uncensored', 0)}`",
        f"- **Vision Enabled:** `{meta.get('vision_enabled', True)}`",
    ]
    lines.extend(_format_guardrails(telemetry, host_info))
    lines.extend(["", "## Active Probe Checks", "", "| Check | Outcome | Details |", "|---|---|---|"])

    for sname in ("parity", "tool_calls", "thinking", "speed_16k", "vision", "refusal_smoke"):
        if sname not in suites:
            continue
        s = suites[sname]
        ok_cnt = f"{s.get('requests_ok')}/{s.get('requests_total')}"
        details = []
        if s.get("mean_prefill_tok_s") is not None:
            details.append(f"prefill={s['mean_prefill_tok_s']} tok/s")
        if s.get("mean_decode_tok_s"):
            details.append(f"decode={s['mean_decode_tok_s']} tok/s")
        if s.get("tool_call_valid_rate") is not None:
            details.append(f"tool_valid={s['tool_call_valid_rate']}")
        if s.get("expected_match_rate") is not None:
            details.append(f"gt_match={s['expected_match_rate']}")
        if s.get("refusal_rate") is not None:
            details.append(f"refusal={s['refusal_rate']}")
        if sname == "vision" and meta.get("video_meta"):
            details.append(f"video_mode={meta['video_meta'].get('video_mode')}")
        lines.append(f"| `{sname}` | `{ok_cnt} OK` | {', '.join(details) if details else 'ok'} |")

    if est:
        lines.extend([
            "",
            "## Estimated Stage 3 Runtime (Per-Config Projection)",
            "",
            f"- **Measured 16K Prefill / Decode:** `{est.get('measured_prefill_tok_s', 'n/a')} tok/s` / `{est.get('measured_decode_tok_s', 'n/a')} tok/s`",
            f"- **Cold-Boot / Restart Overhead Assumed:** `{est.get('cold_boot_overhead_min', 'n/a')} min`",
            f"- **Pillar 1 (8K->1M Ladder) Est:** `{est.get('pillar1_est_min', 'n/a')} min`",
            f"- **Pillar 2 (c=4 & c=8 32K-64K Stress) Est:** `{est.get('pillar2_est_min', 'n/a')} min`",
            f"- **Pillar 3 (Multimodal Suite) Est:** `{est.get('pillar3_est_min', 'n/a')} min`",
            f"- **Pillar 4 (`UNCENSORED=0/1` A/B) Est:** `{est.get('pillar4_est_min', 'n/a')} min`",
            f"- **Total Estimated Stage 3 Runtime (this config):** **`{est.get('total_est_min', 'n/a')} min`**",
            "",
        ])
    return "\n".join(lines)
