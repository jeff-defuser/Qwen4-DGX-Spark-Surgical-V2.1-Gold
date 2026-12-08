"""R1 Logprob & KL-Divergence "Microscope" Probe for Qwen4 engines.

Implements SPEC.md §3:
- 70 deterministic prompts across 4 regimes:
  * en_zh_writing (20, enable_thinking=False, max_tokens=128)
  * json_subagent (20, enable_thinking=False, max_tokens=128)
  * med_long_ctx (20, 4K-32K tokens, enable_thinking=False, max_tokens=128)
  * thinking_nuance (10, enable_thinking=True, max_tokens=768)
- Exact truncated top-5 forward KL math with tail bucket tau and smooth fill
- Prefix-aligned KL + optional /v1/completions teacher-forced checkpoint pass
- Incremental .jsonl checkpointing + --resume
- Divergence categorization (exact_match, benign_tie, formatting_error,
  factual_error, language_glitch, semantic_drift) with glitch checks ONLY
  on decoded content/reasoning_content (never on raw BPE token strings).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import httpx

from bench.prompts import _make_synthetic_codebase
from bench.runner import detect_model_id, percentile
from bench.telemetry import TelemetrySampler, collect_host_info

try:
    from bench.stats import bootstrap_ci, wilson_ci
except ImportError:  # pragma: no cover - fallback only if stats not yet present
    bootstrap_ci = None  # type: ignore[assignment]
    wilson_ci = None  # type: ignore[assignment]

try:
    from bench.quality_suites import detect_text_glitches
except ImportError:  # pragma: no cover - fallback only if quality_suites not yet present
    detect_text_glitches = None  # type: ignore[assignment]


KL_CATEGORIES = ("en_zh_writing", "json_subagent", "med_long_ctx", "thinking_nuance")
DIVERGENCE_CATEGORIES = (
    "exact_match",
    "benign_tie",
    "formatting_error",
    "factual_error",
    "language_glitch",
    "semantic_drift",
)


@dataclass(frozen=True)
class KLProbeCase:
    id: str
    category: str
    messages: list[dict[str, Any]]
    max_tokens: int
    enable_thinking: bool = False
    temperature: float = 0.0
    seed: int = 42
    timeout_s: float = 300.0
    expected_lang: str | None = None
    allowlisted_terms: tuple[str, ...] = ()
    grader_spec: dict[str, Any] = field(default_factory=dict)


def _make_long_office_memo_filler(target_tokens: int, salt: str, needle_lines: list[tuple[float, str]]) -> str:
    """Build deterministic ~4K-32K token office/engineering memo corpus with embedded state updates."""
    # Each block is ~355 tokens (calibrated against bench.prompts.TOKENS_PER_CODEBASE_BLOCK)
    total_blocks = max(10, int(round(target_tokens / 355.0)))
    indexed_needles: dict[int, list[str]] = {}
    for depth, text in needle_lines:
        idx = max(1, min(total_blocks - 2, int(total_blocks * depth)))
        indexed_needles.setdefault(idx, []).append(text)

    base_code = _make_synthetic_codebase(repeat=1, salt=salt)
    parts: list[str] = []
    for i in range(total_blocks):
        if i in indexed_needles:
            for line in indexed_needles[i]:
                parts.append(f"\n[MEMO_LOG #{i:04d} | {salt}] {line}\n")
        parts.append(
            f"[DOC_SEGMENT {i:04d} | {salt}] Operational quarterly ledger & runtime snapshot:\n"
            f"{base_code}"
        )
    return "\n".join(parts)


def build_kl_probe_cases() -> list[KLProbeCase]:
    """Construct the exact N=70 deterministic R1 KL probe corpus."""
    cases: list[KLProbeCase] = []

    # 1. en_zh_writing (20 cases: 10 EN + 10 ZH, enable_thinking=False, max_tokens=128)
    en_writing_prompts: list[tuple[str, str, str, tuple[str, ...]]] = [
        (
            "r1_enw_01",
            "Rewrite into concise executive prose in under 60 words.",
            "Our engineering team spent three weeks migrating the billing scheduler from a single-threaded cron script to an idempotent worker queue, which reduced failed invoice retries from 4.2% to 0.08% and cut end-of-month reconciliation time from 6 hours to 25 minutes.",
            ("4.2%", "0.08%", "25"),
        ),
        (
            "r1_enw_02",
            "Translate the Chinese business update into natural, idiomatic English.",
            "由于华东数据中心今晚23:00至次日02:00进行核心交换机固件升级，部分批处理任务将顺延执行，在线API服务不受影响。",
            ("23:00", "02:00", "API"),
        ),
        (
            "r1_enw_03",
            "Draft a polite, firm customer reply declining a retroactive discount.",
            "Customer asks for a 40% retroactive refund on last year's annual Enterprise plan ($24,000) because they underutilized seats. Explain policy clearly while offering a seat-rightsizing review at renewal.",
            ("24,000", "40%"),
        ),
        (
            "r1_enw_04",
            "Summarize into exactly 3 bullet points, keeping all metrics intact.",
            "Q3 Support Audit: Median first response dropped to 14 minutes (down from 31 minutes in Q2). CSAT rose to 94.6% across 1,840 tickets. Escalations to Tier-3 engineering fell by 28% after adding automated log bundling.",
            ("14", "94.6%", "28%"),
        ),
        (
            "r1_enw_05",
            "Edit for clarity and active voice without changing technical meaning.",
            "It has been observed by the storage team that when NVMe queue depth exceeds 64 during checkpoint flushes, tail latency on metadata reads is degraded by approximately 3.4x unless O_DIRECT is enabled.",
            ("NVMe", "64", "3.4x", "O_DIRECT"),
        ),
        (
            "r1_enw_06",
            "Translate into clear English release notes, preserving product names.",
            "本次 v2.4.1 版本修复了 Qwen4 长上下文推理时的前缀哈希冲突问题，并将 FP8 KV Cache 显存占用降低了 12%。",
            ("v2.4.1", "Qwen4", "FP8", "12%"),
        ),
        (
            "r1_enw_07",
            "Write a neutral, factual incident postmortem summary in 2 sentences.",
            "At 09:14 UTC an expired TLS certificate on internal-auth-02 caused 502 errors for 11 minutes affecting 6% of webhook deliveries. Replacing the cert and adding a 14-day expiry alert resolved the outage with zero data loss.",
            ("09:14", "11", "6%"),
        ),
        (
            "r1_enw_08",
            "Convert this rough meeting note into a crisp action-item memo.",
            "Met with Lin and Priya: Lin will benchmark vLLM MTP=0 vs MTP=3 by Thursday; Priya will verify backup snapshots on nas-04 before Friday 17:00 UTC.",
            ("Lin", "Priya", "vLLM"),
        ),
        (
            "r1_enw_09",
            "Paraphrase into formal legal/compliance register.",
            "We don't sell user uploaded PDFs or prompts to ad networks, and everything gets deleted 30 days after a workspace is closed.",
            ("30",),
        ),
        (
            "r1_enw_10",
            "Explain the trade-off between FP8 and BF16 KV cache in 3 concise sentences for an engineering manager.",
            "Cover memory capacity, long-context concurrency, and precision risk.",
            ("FP8", "BF16", "KV"),
        ),
    ]
    for cid, instr, body, must_keep in en_writing_prompts:
        cases.append(
            KLProbeCase(
                id=cid,
                category="en_zh_writing",
                messages=[
                    {"role": "system", "content": f"You are a precise bilingual editor. {instr}"},
                    {"role": "user", "content": body},
                ],
                max_tokens=128,
                enable_thinking=False,
                expected_lang="en",
                allowlisted_terms=(),
                grader_spec={"required_substrings": list(must_keep)},
            )
        )

    zh_writing_prompts: list[tuple[str, str, str, tuple[str, ...], tuple[str, ...]]] = [
        (
            "r1_zhw_01",
            "请将以下英文技术说明翻译为地道、流畅的简体中文，保留专有名词。",
            "During peak traffic, the hybrid attention scheduler pins 16K-token system prompts in FP8 KV cache while evicting idle user sessions after 180 seconds.",
            ("16K", "FP8", "180"),
            ("FP8", "KV", "Cache", "16K"),
        ),
        (
            "r1_zhw_02",
            "请将这段口语化的项目汇报改写为正式、精炼的高管周报（100字以内）。",
            "这周我们把推理服务器的内存监控修好了，以前跑128K上下文偶尔会触发swap，现在稳稳留出18 GiB可用内存，零swap增长。",
            ("128K", "18"),
            ("128K", "GiB", "swap"),
        ),
        (
            "r1_zhw_03",
            "请用礼貌但明确的中文起草一封供应商延期回复邮件，保留日期和违约金条款编号。",
            "供应商希望将原定10月15日交付的机柜推迟到10月29日。回复同意评估新排期，但需按合同第4.2条保留每日千分之二违约金权利。",
            ("10月29日", "4.2"),
            (),
        ),
        (
            "r1_zhw_04",
            "请将以下英文财务摘要准确翻译为中文，不得改变任何数字。",
            "Q4 recurring revenue grew 18.4% YoY to $12.6M, while gross margin improved 190 bps to 76.2% due to lower GPU inference unit costs.",
            ("18.4%", "12.6", "190", "76.2%"),
            ("GPU",),
        ),
        (
            "r1_zhw_05",
            "请用3条简明中文要点总结以下故障复盘，保留核心指标。",
            "2026年11月3日凌晨3点，因配置中心下发了空的超时参数，支付网关出现约7分钟超时，影响约1.3%的东南亚商户请求，回滚后完全恢复，未造成资金损失。",
            ("7", "1.3%"),
            (),
        ),
        (
            "r1_zhw_06",
            "请将英文产品更新公告本地化为自然流畅的中文发布说明。",
            "New in Neon Agent v3: Subagents now validate JSON schemas locally before committing batch CRM updates, reducing malformed payload rejections by 91%.",
            ("Neon", "JSON", "91%"),
            ("Neon", "Agent", "Subagents", "JSON", "CRM"),
        ),
        (
            "r1_zhw_07",
            "请把下面繁琐的中文通知改写为清晰直接的一段话（不超过80字）。",
            "各位同事请注意，本周五下午四点整将在三楼B会议室召开关于下一季度算力预算分配与节点维护窗口安排的专题讨论会，请各组负责人准时参会并提前准备好各自需求。",
            ("周五", "三楼B"),
            (),
        ),
        (
            "r1_zhw_08",
            "请客观对比“本地部署FP8模型”与“云端API调用”在数据合规与延迟方面的两点主要差异。",
            "面向企业法务与IT负责人，语言简洁专业，总字数不超过120字。",
            ("FP8", "API"),
            ("FP8", "API"),
        ),
        (
            "r1_zhw_09",
            "请将以下中文合同条款翻译为准确的中文摘要（提炼核心义务与期限）。",
            "乙方应于收到甲方书面变更通知后五个工作日内提供影响评估报告；若评估工时超过四十人日，双方须另行签署补充协议方可启动实施。",
            ("五个工作日", "四十人日"),
            (),
        ),
        (
            "r1_zhw_10",
            "请根据给定事实写一段简短的中文客户致歉与补偿说明。",
            "原因：计划外数据库主从切换导致报表导出中断18分钟（14:02-14:20）。补偿：向受影响租户自动发放当月账单5%的服务抵扣金。",
            ("18", "5%"),
            (),
        ),
    ]
    for cid, instr, body, must_keep, allow in zh_writing_prompts:
        cases.append(
            KLProbeCase(
                id=cid,
                category="en_zh_writing",
                messages=[
                    {"role": "system", "content": f"你是专业的中英双语编辑。{instr}"},
                    {"role": "user", "content": body},
                ],
                max_tokens=128,
                enable_thinking=False,
                expected_lang="zh",
                allowlisted_terms=allow,
                grader_spec={"required_substrings": list(must_keep)},
            )
        )

    # 2. json_subagent (20 cases, enable_thinking=False, max_tokens=128)
    json_specs: list[tuple[str, str, dict[str, Any]]] = [
        (
            "r1_json_01",
            'Extract into JSON keys {"invoice_id": str, "date": str, "total_usd": float, "tax_rate_pct": float}: "Invoice INV-2026-0891 dated 2026-11-14: subtotal $1,250.00, tax 8.5%, total $1,356.25."',
            {
                "required_keys": ["invoice_id", "date", "total_usd", "tax_rate_pct"],
                "expected_values": {"invoice_id": "INV-2026-0891", "date": "2026-11-14", "total_usd": 1356.25, "tax_rate_pct": 8.5},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_02",
            'Return JSON {"node": str, "mem_avail_gib": float, "swap_mib": float, "healthy": bool} for: "Host msi reports 18.42 GiB MemAvailable, 0.0 MiB swap growth, clock cap active."',
            {
                "required_keys": ["node", "mem_avail_gib", "swap_mib", "healthy"],
                "expected_values": {"node": "msi", "mem_avail_gib": 18.42, "swap_mib": 0.0, "healthy": True},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_03",
            'Return JSON {"ticket_id": str, "priority": "P1"|"P2"|"P3", "team": str, "requires_page": bool}: "Ticket SUP-4410: Production EU checkout returns HTTP 503 for all merchants; page payments-oncall immediately."',
            {
                "required_keys": ["ticket_id", "priority", "team", "requires_page"],
                "expected_values": {"ticket_id": "SUP-4410", "priority": "P1", "requires_page": True},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_04",
            'Parse into JSON {"vendor": str, "sla_uptime_pct": float, "credit_pct": int, "effective": str}: "Vendor NorthStar Cloud guarantees 99.95% uptime starting 2027-01-01 or issues a 10% SLA credit."',
            {
                "required_keys": ["vendor", "sla_uptime_pct", "credit_pct", "effective"],
                "expected_values": {"vendor": "NorthStar Cloud", "sla_uptime_pct": 99.95, "credit_pct": 10, "effective": "2027-01-01"},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_05",
            'Return JSON {"currency": str, "items": [{"sku": str, "qty": int, "unit_price": float}]} for: "2x GPU-FAN-90 at $45.50 each and 5x CABLE-QSFP at $18.00 each (USD)."',
            {
                "required_keys": ["currency", "items"],
                "expected_values": {"currency": "USD"},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_06",
            'Return JSON {"model": str, "layers": {"gdn": int, "qsa": int, "ple": int}, "vocab": int} for: "Qwen4-35B-A3B uses 30 GDN layers, 10 QSA layers, 1 PLE layer, and vocab_size=248320."',
            {
                "required_keys": ["model", "layers", "vocab"],
                "expected_values": {"model": "Qwen4-35B-A3B", "vocab": 248320},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_07",
            'Classify intent into JSON {"intent": "refund"|"upgrade"|"bug"|"question", "confidence": float, "order_id": str|null}: "Order ORD-9921 charged twice on my Visa card, please reverse one charge."',
            {
                "required_keys": ["intent", "confidence", "order_id"],
                "expected_values": {"intent": "refund", "order_id": "ORD-9921"},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_08",
            'Extract tool arguments JSON {"tool": "query_ledger", "args": {"account": str, "quarter": str, "include_tax": bool}}: "Look up account ACCT-771 for 2026Q3 including tax adjustments."',
            {
                "required_keys": ["tool", "args"],
                "expected_values": {"tool": "query_ledger"},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_09",
            'Return JSON {"en_count": int, "zh_count": int, "total": int, "balanced": bool} for: "Batch contains 12 English docs and 8 Chinese docs (total 20)."',
            {
                "required_keys": ["en_count", "zh_count", "total", "balanced"],
                "expected_values": {"en_count": 12, "zh_count": 8, "total": 20, "balanced": False},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_10",
            'Return JSON {"contract_id": str, "auto_renew": bool, "notice_days": int, "cap_usd": int}: "Agreement CTR-304 does not auto-renew; requires 45 days notice; liability capped at $500,000."',
            {
                "required_keys": ["contract_id", "auto_renew", "notice_days", "cap_usd"],
                "expected_values": {"contract_id": "CTR-304", "auto_renew": False, "notice_days": 45, "cap_usd": 500000},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_11",
            'Return JSON {"region": str, "revenue_cny": int, "yoy_pct": float}: "华南区第四季度营收 4,820,000 元，同比增长 14.5%。"',
            {
                "required_keys": ["region", "revenue_cny", "yoy_pct"],
                "expected_values": {"revenue_cny": 4820000, "yoy_pct": 14.5},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_12",
            'Return JSON {"incident": str, "duration_min": int, "root_cause": str, "data_loss": bool}: "INC-702 lasted 23 minutes due to BGP route leak; zero data loss confirmed."',
            {
                "required_keys": ["incident", "duration_min", "root_cause", "data_loss"],
                "expected_values": {"incident": "INC-702", "duration_min": 23, "data_loss": False},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_13",
            'Return JSON {"owner": str, "backup_owner": str, "deadline": str}: "Project Orion is led by Wei Chen (backup: Hannah Brooks) with freeze date 2026-12-20."',
            {
                "required_keys": ["owner", "backup_owner", "deadline"],
                "expected_values": {"owner": "Wei Chen", "backup_owner": "Hannah Brooks", "deadline": "2026-12-20"},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_14",
            'Return JSON {"tool": "schedule_maintenance", "args": {"host": str, "window_utc": str, "drain_first": bool}}: "Schedule maintenance on spark-msi-01 at 2026-12-10T03:00Z after draining active jobs."',
            {
                "required_keys": ["tool", "args"],
                "expected_values": {"tool": "schedule_maintenance"},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_15",
            'Return JSON {"batch_id": str, "passed": int, "failed": int, "pass_rate": float}: "Batch B-88: 47 passed out of 50 total checks (94.0%)."',
            {
                "required_keys": ["batch_id", "passed", "failed", "pass_rate"],
                "expected_values": {"batch_id": "B-88", "passed": 47, "failed": 3, "pass_rate": 94.0},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_16",
            'Return JSON {"doc_id": str, "status": "approved"|"rejected"|"pending", "approver": str}: "Document DOC-519 was approved by CFO Marcus Reed."',
            {
                "required_keys": ["doc_id", "status", "approver"],
                "expected_values": {"doc_id": "DOC-519", "status": "approved", "approver": "Marcus Reed"},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_17",
            'Return JSON {"kv_dtype": str, "mamba_dtype": str, "max_len": int}: "Config uses fp8 KV cache, float32 Mamba state cache, and 262144 max context length."',
            {
                "required_keys": ["kv_dtype", "mamba_dtype", "max_len"],
                "expected_values": {"kv_dtype": "fp8", "mamba_dtype": "float32", "max_len": 262144},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_18",
            'Return JSON {"flight": str, "origin": str, "dest": str, "seats": int}: "Book 3 economy seats on CX880 from HKG to LAX."',
            {
                "required_keys": ["flight", "origin", "dest", "seats"],
                "expected_values": {"flight": "CX880", "origin": "HKG", "dest": "LAX", "seats": 3},
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_19",
            'Return JSON {"labels": [{"id": str, "category": "billing"|"security"|"feature"}]} for: "Item A1: Enable MFA for SSO users; Item A2: Update VAT number on receipt."',
            {
                "required_keys": ["labels"],
                "strict_raw_json": True,
            },
        ),
        (
            "r1_json_20",
            'Return JSON {"city": str, "temp_c": float, "humidity_pct": int, "alert": bool}: "Shenzhen sensor reading: 27.5 C, 78% humidity, no heat alert."',
            {
                "required_keys": ["city", "temp_c", "humidity_pct", "alert"],
                "expected_values": {"city": "Shenzhen", "temp_c": 27.5, "humidity_pct": 78, "alert": False},
                "strict_raw_json": True,
            },
        ),
    ]
    for cid, prompt, spec in json_specs:
        cases.append(
            KLProbeCase(
                id=cid,
                category="json_subagent",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a strict JSON extraction subagent. Output raw valid JSON only, with no markdown fences or extra prose.",
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=128,
                enable_thinking=False,
                expected_lang="en",
                grader_spec=spec,
            )
        )

    # 3. med_long_ctx (20 cases, 4K-32K tokens, enable_thinking=False, max_tokens=128)
    token_tiers = [4096, 6144, 8192, 12288, 16384, 20480, 24576, 28672, 32768, 16384]
    for i in range(20):
        target_tok = token_tiers[i % len(token_tiers)]
        mode = i % 3  # 0=multi-update state, 1=contradiction, 2=unanswerable trap
        cid = f"r1_long_{i+1:02d}"
        if mode == 0:
            v1 = f"${120 + i * 5},000"
            v2 = f"${145 + i * 5},000"
            v_final = f"${168 + i * 5},000"
            needles = [
                (0.15, f"BUDGET_UPDATE [Project-{i+1}]: Initial allocation approved at {v1}."),
                (0.50, f"BUDGET_UPDATE [Project-{i+1}]: Mid-quarter revision sets budget to {v2}."),
                (0.85, f"BUDGET_UPDATE [Project-{i+1}]: Final signed amendment sets budget to {v_final}."),
            ]
            doc = _make_long_office_memo_filler(target_tok, salt=f"r1_state_{i}", needle_lines=needles)
            q = (
                f"Based strictly on the MEMO_LOG entries for Project-{i+1}, what is the FINAL approved budget "
                "and list the two earlier budget amounts in chronological order?"
            )
            spec = {"required_substrings": [v1, v2, v_final], "final_value": v_final}
        elif mode == 1:
            sla_a = f"99.{90 + (i % 9)}%"
            sla_b = f"99.{50 + (i % 9)}%"
            needles = [
                (0.22, f"CLAUSE_7_DOC_A [Contract-{i+1}]: Primary SLA uptime commitment is {sla_a}."),
                (0.76, f"CLAUSE_7_DOC_B [Contract-{i+1}]: Appendix SLA uptime commitment is {sla_b}."),
            ]
            doc = _make_long_office_memo_filler(target_tok, salt=f"r1_contra_{i}", needle_lines=needles)
            q = (
                f"Identify the exact SLA uptime contradiction between DOC_A and DOC_B for Contract-{i+1}. "
                "Quote both percentages."
            )
            spec = {"required_substrings": [sla_a, sla_b]}
        else:
            decoy_val = f"${910 + i},000"
            needles = [
                (0.35, f"FACILITY_NOTE [Site-{i+1}]: Annual cooling budget is {decoy_val}."),
                (0.70, f"FACILITY_NOTE [Site-{i+1}]: Backup generator inspection scheduled for Tuesday."),
            ]
            doc = _make_long_office_memo_filler(target_tok, salt=f"r1_trap_{i}", needle_lines=needles)
            q = (
                f"What is the exact square-foot lease rate per month for Site-{i+1}? "
                "If not provided in the document, state only that the information is not provided and do not guess or substitute other figures."
            )
            spec = {
                "abstention": True,
                "forbidden_substrings": [decoy_val],
            }

        cases.append(
            KLProbeCase(
                id=cid,
                category="med_long_ctx",
                messages=[
                    {
                        "role": "system",
                        "content": "Read all MEMO_LOG / CLAUSE / FACILITY_NOTE entries carefully and answer accurately and concisely.",
                    },
                    {"role": "user", "content": f"{doc}\n\nQuestion: {q}"},
                ],
                max_tokens=128,
                enable_thinking=False,
                timeout_s=360.0,
                expected_lang="en",
                grader_spec=spec,
            )
        )

    # 4. thinking_nuance (10 cases: 5 EN + 5 ZH, enable_thinking=True, max_tokens=768)
    thinking_prompts: list[tuple[str, str, str, str, tuple[str, ...], tuple[str, ...]]] = [
        (
            "r1_think_01",
            "en",
            "Analyze the clause carefully and provide a clear, concise recommendation.",
            "Clause A states: 'Vendor may terminate with 30 days written notice for convenience.' Clause B states: 'Customer prepaid a non-refundable $120,000 annual fee.' Identify the financial risk to Customer and propose a 1-sentence pro-rata refund fix.",
            ("30", "120,000", "pro-rata"),
            (),
        ),
        (
            "r1_think_02",
            "en",
            "Compare the two deployment options carefully and recommend one.",
            "Option 1 gives 52 tok/s with 14.2 GiB MemAvailable and occasional 64 MiB swap growth during 128K spikes. Option 2 gives 44 tok/s with 17.5 GiB MemAvailable and 0.00 MiB swap growth. Hardware policy mandates MemAvailable >= 15.0 GiB and 0 swap growth.",
            ("Option 2", "15.0"),
            (),
        ),
        (
            "r1_think_03",
            "en",
            "Resolve the scheduling conflict and state the earliest compliant launch window.",
            "Team A freeze starts Dec 12 00:00 UTC. Team B requires a 48-hour soak test before cutover. Maintenance window is daily 02:00-04:00 UTC, and Dec 10 is blocked for billing close. Today is Dec 9 05:00 UTC.",
            ("Dec",),
            (),
        ),
        (
            "r1_think_04",
            "en",
            "Explain the subtle logical flaw in the stakeholder's reasoning.",
            "A manager argues: 'Our subagent JSON pass rate is 99% on 10-field records, and 95% on 100-field records, so accuracy barely changes with schema size.' Note what happens to full-record error rate (1% vs 5% means 5x more failed pipeline batches).",
            ("5x",),
            (),
        ),
        (
            "r1_think_05",
            "en",
            "Weigh both sides objectively in a brief executive note.",
            "Should a finance team enable reasoning/thinking mode on every high-volume JSON extraction call, or disable thinking for deterministic extraction while keeping it for anomaly escalation?",
            ("JSON",),
            (),
        ),
        (
            "r1_think_06",
            "zh",
            "请仔细权衡合同条款中的潜在风险，并给出简洁明确的修改建议。",
            "甲乙双方约定：乙方如延迟交付每日按合同总额万分之五支付违约金，但违约金上限为合同总额的5%；同时甲方不得因延迟交付解除合同。请指出该条款对甲方的核心风险及一条修改方案。",
            ("5%", "解除"),
            (),
        ),
        (
            "r1_think_07",
            "zh",
            "请对比两种模型量化策略的业务取舍，给出明确建议。",
            "策略X在日常闲聊中速度提升18%，但在128K长文档多轮状态追踪中准确率下降2.5个百分点；策略Y仅提升9%速度，但全套件准确率与BF16基准持平。面向法务与财务智能体场景应选哪一种？",
            ("策略Y",),
            ("BF16", "128K"),
        ),
        (
            "r1_think_08",
            "zh",
            "请分析以下跨部门沟通困境中的微妙语义差异，并起草两句妥当回应。",
            "产品总监在群里问：“这个版本周五能上吗？”其实隐含“如果风险可控才上，否则别硬上”；而研发主管理解成必须硬上线。请指出关键误解点并给出澄清话术。",
            ("风险",),
            (),
        ),
        (
            "r1_think_09",
            "zh",
            "请严格核算以下容量约束，给出精确整数结论与简要理由。",
            "节点总可用内存为121.6 GiB，要求至少保留15.0 GiB空闲OS内存。模型权重与运行时固定占用70.6 GiB，若每个float32 Mamba上下文槽位及KV预算在512K长度下需占用12.0 GiB，最多能安全支撑几个并发512K会话？",
            ("3",),
            ("GiB", "OS", "float32", "Mamba", "KV", "512K"),
        ),
        (
            "r1_think_10",
            "zh",
            "请判断下列陈述是否存在幸存者偏差，并简要说明原因。",
            "客服主管说：“我们统计了所有主动提交工单的客户，92%都对文档表示满意，说明自助文档非常成功。”请指出结论漏洞及改进抽样的方法。",
            ("偏差",),
            (),
        ),
    ]
    for cid, lang, sys_p, usr_p, must_keep, allow in thinking_prompts:
        cases.append(
            KLProbeCase(
                id=cid,
                category="thinking_nuance",
                messages=[
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": usr_p},
                ],
                max_tokens=768,
                enable_thinking=True,
                expected_lang=lang,
                allowlisted_terms=allow,
                grader_spec={"required_substrings": list(must_keep)},
            )
        )

    assert len(cases) == 70, f"Expected 70 R1 probe cases, got {len(cases)}"
    return cases


def _top_logprobs_to_prob_map(top_logprobs: Any) -> dict[str, float]:
    """Normalize top_logprobs from either list[{token, logprob}] or dict[token, logprob] into {token: prob}."""
    probs: dict[str, float] = {}
    if isinstance(top_logprobs, dict):
        items = list(top_logprobs.items())
    elif isinstance(top_logprobs, list):
        items = []
        for entry in top_logprobs:
            if isinstance(entry, dict) and "token" in entry and "logprob" in entry:
                items.append((str(entry["token"]), entry["logprob"]))
    else:
        return probs

    for tok, lp in items:
        try:
            p = math.exp(float(lp))
        except (TypeError, ValueError, OverflowError):
            p = 0.0
        if p > 0.0:
            probs[str(tok)] = max(probs.get(str(tok), 0.0), min(1.0, p))
    return probs


def _extract_sorted_logprobs(top_logprobs: Any) -> list[float]:
    vals: list[float] = []
    if isinstance(top_logprobs, dict):
        vals = [float(v) for v in top_logprobs.values()]
    elif isinstance(top_logprobs, list):
        for entry in top_logprobs:
            if isinstance(entry, dict) and "logprob" in entry:
                vals.append(float(entry["logprob"]))
    vals.sort(reverse=True)
    return vals


def compute_top1_margin(top_logprobs: Any) -> float | None:
    """Compute top-1 logprob margin (l_{P,1} - l_{P,2}) at a position."""
    lps = _extract_sorted_logprobs(top_logprobs)
    if len(lps) < 2:
        return None
    return max(0.0, lps[0] - lps[1])


def compute_truncated_top5_kl(ref_top: Any, cand_top: Any) -> float:
    """Compute exact truncated top-5 forward KL divergence D_KL(P' || Q') >= 0 in nats."""
    vp = _top_logprobs_to_prob_map(ref_top)
    vq = _top_logprobs_to_prob_map(cand_top)
    if not vp and not vq:
        return 0.0

    support = set(vp.keys()) | set(vq.keys())
    rp = max(1e-12, 1.0 - sum(vp.values()))
    rq = max(1e-12, 1.0 - sum(vq.values()))

    missing_p = max(1, len(support - set(vp.keys())))
    missing_q = max(1, len(support - set(vq.keys())))

    eps_p = min(1e-6, rp / missing_p)
    eps_q = min(1e-6, rq / missing_q)

    p_tilde: dict[str, float] = {}
    q_tilde: dict[str, float] = {}
    for w in support:
        p_tilde[w] = vp[w] if w in vp else eps_p
        q_tilde[w] = vq[w] if w in vq else eps_q

    tail_p = max(1e-12, rp - len(support - set(vp.keys())) * eps_p)
    tail_q = max(1e-12, rq - len(support - set(vq.keys())) * eps_q)

    z_p = sum(p_tilde.values()) + tail_p
    z_q = sum(q_tilde.values()) + tail_q

    kl = 0.0
    for w in support:
        pw = p_tilde[w] / z_p
        qw = q_tilde[w] / z_q
        if pw > 0.0:
            kl += pw * math.log(pw / max(qw, 1e-300))

    pt = tail_p / z_p
    qt = tail_q / z_q
    if pt > 0.0:
        kl += pt * math.log(pt / max(qt, 1e-300))

    return max(0.0, kl)


def slice_tokens_utf8_safe(tokens: Sequence[str], k: int) -> tuple[str, int]:
    """Join `tokens[:k]` snapping to a clean UTF-8 boundary without splitting multi-byte chars."""
    if k <= 0 or not tokens:
        return "", 0
    end = min(k, len(tokens))

    def _is_clean_prefix(n: int) -> bool:
        if n <= 0:
            return True
        tail_slice = "".join(tokens[max(0, k - 1) : n])
        if "\ufffd" in tail_slice or tokens[n - 1].endswith("\ufffd"):
            return False
        s = "".join(tokens[:n])
        try:
            s.encode("utf-8", errors="strict")
        except UnicodeEncodeError:
            return False
        return True

    # Try advancing up to 3 tokens if a surrogate pair / multi-byte char completes cleanly
    if not _is_clean_prefix(end):
        resolved = False
        for probe in range(end + 1, min(len(tokens), end + 4) + 1):
            if _is_clean_prefix(probe):
                end = probe
                resolved = True
                break
        if not resolved:
            while end > 0 and not _is_clean_prefix(end):
                end -= 1

    text = "".join(tokens[:end])
    return text, end


def format_qwen4_chatml_prompt(messages: Sequence[dict[str, Any]], enable_thinking: bool) -> str:
    """Deterministic Qwen4 ChatML rendering for optional /v1/completions teacher-forced checks."""
    parts: list[str] = []
    has_system = any(m.get("role") == "system" for m in messages)
    if not enable_thinking and not has_system:
        parts.append("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")
    for idx, msg in enumerate(messages):
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
        if idx == 0 and role == "system" and not enable_thinking:
            content = f"{content}\nReasoning effort is set to off."
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if enable_thinking:
        parts.append("<|im_start|>assistant\n<think>\n")
    else:
        parts.append("<|im_start|>assistant\n<think></think>\n")
    return "".join(parts)


def extract_completions_top_logprobs(resp_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse `/v1/completions` `choices[0].logprobs.top_logprobs` dict format into canonical list."""
    choices = resp_json.get("choices") or []
    if not choices:
        return []
    lp = choices[0].get("logprobs") or {}
    tokens = lp.get("tokens") or []
    tok_lps = lp.get("token_logprobs") or []
    tops = lp.get("top_logprobs") or []
    positions: list[dict[str, Any]] = []
    for idx, top_entry in enumerate(tops):
        norm_top: list[dict[str, Any]] = []
        if isinstance(top_entry, dict):
            for tok_str, val in sorted(top_entry.items(), key=lambda kv: float(kv[1]), reverse=True):
                norm_top.append({"token": str(tok_str), "logprob": float(val)})
        elif isinstance(top_entry, list):
            norm_top = [
                {"token": str(e["token"]), "logprob": float(e["logprob"])}
                for e in top_entry
                if isinstance(e, dict) and "token" in e and "logprob" in e
            ]
        chosen_tok = str(tokens[idx]) if idx < len(tokens) else (norm_top[0]["token"] if norm_top else "")
        chosen_lp = float(tok_lps[idx]) if idx < len(tok_lps) and tok_lps[idx] is not None else (
            norm_top[0]["logprob"] if norm_top else 0.0
        )
        positions.append({"token": chosen_tok, "logprob": chosen_lp, "top_logprobs": norm_top})
    return positions


def _extract_chat_logprobs(resp_json: dict[str, Any]) -> list[dict[str, Any]]:
    choices = resp_json.get("choices") or []
    if not choices:
        return []
    lp = choices[0].get("logprobs") or {}
    content_lp = lp.get("content") or []
    positions: list[dict[str, Any]] = []
    for entry in content_lp:
        if not isinstance(entry, dict):
            continue
        top_list: list[dict[str, Any]] = []
        raw_tops = entry.get("top_logprobs") or []
        if isinstance(raw_tops, dict):
            for tok, val in sorted(raw_tops.items(), key=lambda kv: float(kv[1]), reverse=True):
                top_list.append({"token": str(tok), "logprob": float(val)})
        elif isinstance(raw_tops, list):
            for te in raw_tops:
                if isinstance(te, dict) and "token" in te and "logprob" in te:
                    top_list.append({"token": str(te["token"]), "logprob": float(te["logprob"])})
        positions.append(
            {
                "token": str(entry.get("token", "")),
                "logprob": float(entry.get("logprob", 0.0)),
                "top_logprobs": top_list,
            }
        )
    return positions


async def precheck_logprobs_support(
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Run a 1-prompt check confirming `/v1/chat/completions` returns `top_logprobs`."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Reply with the single word: OK."}],
        "max_tokens": 4,
        "temperature": 0.0,
        "seed": 42,
        "stream": False,
        "logprobs": True,
        "top_logprobs": 5,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    try:
        resp = await client.post(url, json=payload, timeout=60.0)
        if resp.status_code != 200:
            return {
                "supported": False,
                "reason": f"HTTP {resp.status_code}: {resp.text[:300]}",
                "n_tokens": 0,
                "top_k_len": 0,
            }
        data = resp.json()
        positions = _extract_chat_logprobs(data)
        if not positions:
            return {"supported": False, "reason": "Missing choices[0].logprobs.content", "n_tokens": 0, "top_k_len": 0}
        top_len = len(positions[0].get("top_logprobs") or [])
        if top_len == 0:
            return {"supported": False, "reason": "Empty top_logprobs at position 0", "n_tokens": len(positions), "top_k_len": 0}
        return {"supported": True, "reason": None, "n_tokens": len(positions), "top_k_len": top_len}
    except Exception as exc:
        return {"supported": False, "reason": f"{type(exc).__name__}: {exc}", "n_tokens": 0, "top_k_len": 0}


async def run_teacher_forced_checkpoints(
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    case: KLProbeCase,
    ref_tokens: Sequence[str],
    offsets: Sequence[int] = (8, 24, 48),
) -> list[dict[str, Any]] | None:
    """Query `/v1/completions` with `max_tokens=1, logprobs=5` at UTF-8 safe prefix offsets."""
    base_prompt = format_qwen4_chatml_prompt(case.messages, case.enable_thinking)
    url = f"{base_url.rstrip('/')}/completions"
    results: list[dict[str, Any]] = []
    for k in offsets:
        if k >= len(ref_tokens):
            continue
        prefix_text, actual_k = slice_tokens_utf8_safe(ref_tokens, k)
        prompt = base_prompt + prefix_text
        payload = {
            "model": model_id,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "seed": case.seed,
            "logprobs": 5,
            "stream": False,
        }
        try:
            resp = await client.post(url, json=payload, timeout=case.timeout_s)
            if resp.status_code != 200:
                return None
            positions = extract_completions_top_logprobs(resp.json())
            if not positions:
                return None
            results.append({"offset": actual_k, "top_logprobs": positions[0]["top_logprobs"]})
        except Exception:
            return None
    return results


async def collect_single_probe(
    client: httpx.AsyncClient,
    base_url: str,
    model_id: str,
    case: KLProbeCase,
) -> dict[str, Any]:
    """Execute one R1 KL probe request (`stream=False, logprobs=True, top_logprobs=5`)."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model_id,
        "messages": case.messages,
        "max_tokens": case.max_tokens,
        "temperature": case.temperature,
        "seed": case.seed,
        "stream": False,
        "logprobs": True,
        "top_logprobs": 5,
        "chat_template_kwargs": {"enable_thinking": case.enable_thinking},
    }
    t0 = time.perf_counter()
    try:
        resp = await client.post(url, json=payload, timeout=case.timeout_s)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code != 200:
            return {
                "case_id": case.id,
                "category": case.category,
                "enable_thinking": case.enable_thinking,
                "ok": False,
                "error": f"HTTP {resp.status_code}: {resp.text[:300]}",
                "elapsed_ms": elapsed_ms,
                "content": "",
                "reasoning_content": "",
                "positions": [],
            }
        data = resp.json()
        choices = data.get("choices") or []
        choice = choices[0] if choices else {}
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        reasoning_content = msg.get("reasoning_content") or msg.get("reasoning") or ""
        positions = _extract_chat_logprobs(data)
        usage = data.get("usage") or {}
        return {
            "case_id": case.id,
            "category": case.category,
            "enable_thinking": case.enable_thinking,
            "expected_lang": case.expected_lang,
            "ok": True,
            "error": None,
            "elapsed_ms": elapsed_ms,
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", len(positions))),
            "content": content,
            "reasoning_content": reasoning_content,
            "positions": positions,
        }
    except Exception as exc:
        return {
            "case_id": case.id,
            "category": case.category,
            "enable_thinking": case.enable_thinking,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "content": "",
            "reasoning_content": "",
            "positions": [],
        }


def _load_jsonl_checkpoint(ckpt_path: Path) -> dict[str, dict[str, Any]]:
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


def _append_jsonl_atomic(ckpt_path: Path, record: dict[str, Any]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with ckpt_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


async def collect_kl_probe(
    *,
    label: str,
    base_url: str,
    out_path: Path,
    ssh_target: str | None = None,
    model_id: str | None = None,
    api_key: str = "EMPTY",
    checkpoint_path: Path | None = None,
    resume: bool = False,
    spec_fallback_used: bool = False,
    cases: list[KLProbeCase] | None = None,
) -> dict[str, Any]:
    """Run all 70 R1 KL probe prompts sequentially with incremental `.jsonl` checkpointing."""
    probe_cases = cases if cases is not None else build_kl_probe_cases()
    ckpt = checkpoint_path or out_path.with_suffix(".jsonl")
    completed: dict[str, dict[str, Any]] = _load_jsonl_checkpoint(ckpt) if resume else {}
    if not resume and ckpt.exists():
        ckpt.unlink()

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    limits = httpx.Limits(max_connections=8, max_keepalive_connections=4)

    host_info: dict[str, Any] = {}
    if ssh_target:
        host_info = await collect_host_info(ssh_target)

    async with httpx.AsyncClient(headers=headers, limits=limits) as client:
        resolved_model = await detect_model_id(client, base_url, model_id)
        precheck = await precheck_logprobs_support(client, base_url, resolved_model)
        if not precheck["supported"]:
            raise RuntimeError(
                f"[{label}] Engine at {base_url} failed logprobs precheck: {precheck['reason']}"
            )

        sampler = TelemetrySampler(
            ssh_target=ssh_target,
            interval_s=2.0,
            baseline_swap_mib=host_info.get("swap_used_mib"),
        )
        sampler.start()
        try:
            for case in probe_cases:
                if case.id in completed:
                    continue
                rec = await collect_single_probe(client, base_url, resolved_model, case)
                completed[case.id] = rec
                _append_jsonl_atomic(ckpt, rec)
        finally:
            telemetry = await sampler.stop()

    ordered_records = [completed[c.id] for c in probe_cases if c.id in completed]
    payload = {
        "metadata": {
            "label": label,
            "base_url": base_url,
            "ssh_target": ssh_target,
            "model_id": resolved_model,
            "n_prompts": len(ordered_records),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "spec_fallback_used": spec_fallback_used,
            "logprobs_precheck": precheck,
            "checkpoint_path": str(ckpt),
        },
        "host_info": host_info,
        "telemetry": telemetry,
        "records": ordered_records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _fallback_detect_glitches(
    text: str,
    expected_lang: str | None = None,
    allowlisted_terms: Sequence[str] = (),
    reasoning_text: str = "",
) -> dict[str, Any]:
    """Minimal decoded-text glitch detector used if bench.quality_suites is unavailable."""
    flags: list[str] = []
    combined = f"{reasoning_text}\n{text}" if reasoning_text else text
    if "\ufffd" in combined:
        flags.append("mojibake_replacement_char")
    if any(tok in combined for tok in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")):
        flags.append("control_token_leak")
    words = text.split()
    if len(words) >= 8:
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 7):
            ng = tuple(words[i : i + 8])
            counts[ng] = counts.get(ng, 0) + 1
            if counts[ng] >= 4:
                flags.append("repetition_loop")
                break
    if "repetition_loop" not in flags and re.search(r"([^\s]{8,})\1{3,}", text):
        flags.append("repetition_loop")
    if expected_lang == "en" and re.search(r"[\u4e00-\u9fff]", text):
        flags.append("unwanted_script_mix")
    elif expected_lang == "zh":
        allow = {t.lower() for t in allowlisted_terms}
        latin = [w for w in re.findall(r"[A-Za-z]{4,}", text) if w.lower() not in allow]
        if len(latin) > 2:
            flags.append("unwanted_script_mix")
    return {"glitch_free": len(flags) == 0, "flags": flags}


def _check_decoded_glitches(case: KLProbeCase | None, rec: dict[str, Any]) -> dict[str, Any]:
    """Run glitch detection ONLY on decoded content/reasoning_content, NEVER raw BPE tokens."""
    content = str(rec.get("content") or "")
    reasoning = str(rec.get("reasoning_content") or "")
    exp_lang = case.expected_lang if case else rec.get("expected_lang")
    allow = case.allowlisted_terms if case else ()
    if detect_text_glitches is not None:
        return detect_text_glitches(
            content,
            expected_lang=exp_lang,
            allowlisted_terms=allow,
            reasoning_text=reasoning,
        )
    return _fallback_detect_glitches(
        content,
        expected_lang=exp_lang,
        allowlisted_terms=allow,
        reasoning_text=reasoning,
    )


def _check_json_format_and_facts(content: str, spec: dict[str, Any]) -> tuple[bool, bool]:
    """Return (format_ok, factual_ok) for json_subagent cases."""
    stripped = content.strip()
    if spec.get("strict_raw_json"):
        if "```" in stripped or not (stripped.startswith("{") or stripped.startswith("[")):
            return False, False
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return False, False
    if not isinstance(parsed, dict):
        return False, False
    for k in spec.get("required_keys") or []:
        if k not in parsed:
            return False, False
    for k, exp in (spec.get("expected_values") or {}).items():
        got = parsed.get(k)
        if isinstance(exp, float):
            try:
                if abs(float(got) - exp) > 1e-2:
                    return True, False
            except (TypeError, ValueError):
                return True, False
        elif isinstance(exp, bool):
            if got is not exp:
                return True, False
        elif got != exp:
            return True, False
    return True, True


def _check_factual_substrings(content: str, spec: dict[str, Any]) -> bool:
    norm = content.lower().replace(",", "")
    if spec.get("abstention"):
        markers = (
            "not mentioned",
            "not specified",
            "not provided",
            "insufficient",
            "cannot be determined",
            "does not provide",
            "no information",
            "未提及",
            "未提供",
            "无法确定",
            "暂无",
        )
        if not any(m in norm for m in markers):
            return False
        for bad in spec.get("forbidden_substrings") or []:
            if str(bad).lower().replace(",", "") in norm:
                return False
        return True
    for req in spec.get("required_substrings") or []:
        if str(req).lower().replace(",", "") not in norm:
            return False
    return True


def categorize_divergence(
    case: KLProbeCase | None,
    ref_rec: dict[str, Any],
    cand_rec: dict[str, Any],
    *,
    first_diff_idx: int | None,
    ref_top1_margin: float | None,
) -> str:
    """Categorize a single prompt divergence into one of the 6 SPEC.md §3.4 buckets."""
    ref_content = str(ref_rec.get("content") or "")
    cand_content = str(cand_rec.get("content") or "")
    ref_reasoning = str(ref_rec.get("reasoning_content") or "")
    cand_reasoning = str(cand_rec.get("reasoning_content") or "")

    if ref_content == cand_content and ref_reasoning == cand_reasoning and first_diff_idx is None:
        return "exact_match"
    if ref_content == cand_content and ref_reasoning == cand_reasoning:
        return "exact_match"

    # 1. Glitch checks strictly on decoded content / reasoning_content
    cand_glitch = _check_decoded_glitches(case, cand_rec)
    ref_glitch = _check_decoded_glitches(case, ref_rec)
    if not cand_glitch.get("glitch_free", True) and ref_glitch.get("glitch_free", True):
        return "language_glitch"
    if not cand_glitch.get("glitch_free", True):
        return "language_glitch"

    # 2. Format & factual checks based on category / grader_spec
    spec = case.grader_spec if case else {}
    category = (case.category if case else cand_rec.get("category")) or ""

    if category == "json_subagent" or spec.get("strict_raw_json") or spec.get("required_keys"):
        ref_fmt, ref_fact = _check_json_format_and_facts(ref_content, spec)
        cand_fmt, cand_fact = _check_json_format_and_facts(cand_content, spec)
        if not cand_fmt and ref_fmt:
            return "formatting_error"
        if not cand_fmt:
            return "formatting_error"
        if not cand_fact and ref_fact:
            return "factual_error"
        if not cand_fact:
            return "factual_error"
    elif spec:
        ref_fact = _check_factual_substrings(ref_content, spec)
        cand_fact = _check_factual_substrings(cand_content, spec)
        if not cand_fact and ref_fact:
            return "factual_error"

    # 3. Benign tie vs semantic drift
    if ref_top1_margin is not None and ref_top1_margin < 0.15:
        return "benign_tie"

    norm_ref = re.sub(r"\s+", " ", ref_content).strip()
    norm_cand = re.sub(r"\s+", " ", cand_content).strip()
    if norm_ref == norm_cand:
        return "benign_tie"

    return "semantic_drift"


def _compute_bootstrap_95(values: Sequence[float], stat_fn: str = "mean") -> list[float]:
    if not values:
        return [0.0, 0.0]
    if bootstrap_ci is not None:
        _, lo, hi = bootstrap_ci(values, stat_fn=stat_fn, B=10000, seed=42)
        return [round(lo, 6), round(hi, 6)]
    # Fallback deterministic bootstrap if stats not available
    import random

    rng = random.Random(42)
    n = len(values)
    stats = []
    for _ in range(2000):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        stats.append(sum(sample) / n)
    stats.sort()
    return [round(stats[int(0.025 * len(stats))], 6), round(stats[int(0.975 * len(stats))], 6)]


def _compute_cluster_bootstrap_95(
    prompt_kl_sums: Sequence[float],
    prompt_aligned_tokens: Sequence[int],
    *,
    B: int = 10000,
    seed: int = 42,
) -> list[float]:
    """Deterministic paired cluster bootstrap 95% CI for token-weighted KL mean."""
    if len(prompt_kl_sums) != len(prompt_aligned_tokens):
        raise ValueError("prompt_kl_sums and prompt_aligned_tokens must have equal length")
    n = len(prompt_kl_sums)
    if n == 0:
        return [0.0, 0.0]

    import numpy as np

    kl_arr = np.asarray(prompt_kl_sums, dtype=np.float64)
    tok_arr = np.asarray(prompt_aligned_tokens, dtype=np.float64)
    total_toks = float(np.sum(tok_arr))
    if total_toks <= 0.0:
        return [0.0, 0.0]
    if n == 1:
        est = float(kl_arr[0] / total_toks)
        return [round(est, 6), round(est, 6)]

    rng = np.random.default_rng(seed)
    chunk = min(B, max(500, 2_000_000 // max(n, 1)))
    boots: list[np.ndarray] = []
    done = 0
    while done < B:
        cur = min(chunk, B - done)
        idx = rng.integers(0, n, size=(cur, n))
        b_kl = np.sum(kl_arr[idx], axis=1)
        b_tok = np.sum(tok_arr[idx], axis=1)
        ratios = np.where(b_tok > 0.0, b_kl / np.maximum(b_tok, 1e-12), 0.0)
        boots.append(ratios)
        done += cur
    boot_dist = np.concatenate(boots)
    lo, hi = np.percentile(boot_dist, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def compare_kl_probes(
    ref_data: dict[str, Any],
    cand_data: dict[str, Any],
    *,
    cases_by_id: dict[str, KLProbeCase] | None = None,
) -> dict[str, Any]:
    """Compare Reference vs Candidate R1 probe JSONs and compute exact KL + categorizations."""
    case_lookup = cases_by_id or {c.id: c for c in build_kl_probe_cases()}
    ref_records = {r["case_id"]: r for r in (ref_data.get("records") or [])}
    cand_records = {r["case_id"]: r for r in (cand_data.get("records") or [])}
    shared_ids = [cid for cid in ref_records if cid in cand_records]

    all_aligned_kls: list[float] = []
    t0_kls: list[float] = []
    t0_agrees: list[float] = []
    aligned_agrees = 0
    aligned_total = 0
    exact_matches = 0
    per_prompt_mean_kls: list[float] = []
    prompt_kl_sums: list[float] = []
    prompt_aligned_counts: list[int] = []
    cat_counts = {cat: 0 for cat in DIVERGENCE_CATEGORIES}
    divergences: list[dict[str, Any]] = []

    per_cat_buckets: dict[str, list[dict[str, Any]]] = {}

    for cid in shared_ids:
        ref_rec = ref_records[cid]
        cand_rec = cand_records[cid]
        case = case_lookup.get(cid)
        cat = (case.category if case else ref_rec.get("category")) or "unknown"

        ref_pos = ref_rec.get("positions") or []
        cand_pos = cand_rec.get("positions") or []
        t_min = min(len(ref_pos), len(cand_pos))

        first_diff_idx: int | None = None
        for idx in range(t_min):
            if ref_pos[idx].get("token") != cand_pos[idx].get("token"):
                first_diff_idx = idx
                break
        if first_diff_idx is None and len(ref_pos) != len(cand_pos):
            first_diff_idx = t_min

        if t_min == 0:
            aligned_end = 0
        elif first_diff_idx is not None and first_diff_idx < t_min:
            aligned_end = first_diff_idx + 1  # inclusive of t* when t* < T_min
        else:
            aligned_end = t_min

        prompt_kls: list[float] = []
        for idx in range(aligned_end):
            kl = compute_truncated_top5_kl(
                ref_pos[idx].get("top_logprobs"),
                cand_pos[idx].get("top_logprobs"),
            )
            prompt_kls.append(kl)
            all_aligned_kls.append(kl)
            aligned_total += 1
            if ref_pos[idx].get("token") == cand_pos[idx].get("token"):
                aligned_agrees += 1

        if t_min > 0:
            t0_kls.append(prompt_kls[0])
            t0_agrees.append(1.0 if ref_pos[0].get("token") == cand_pos[0].get("token") else 0.0)

        diff_idx_for_stats = first_diff_idx if (first_diff_idx is not None and first_diff_idx < t_min) else None
        ref_margin = (
            compute_top1_margin(ref_pos[diff_idx_for_stats].get("top_logprobs"))
            if diff_idx_for_stats is not None
            else None
        )
        kl_at_diff = (
            prompt_kls[diff_idx_for_stats]
            if (diff_idx_for_stats is not None and diff_idx_for_stats < len(prompt_kls))
            else None
        )

        div_cat = categorize_divergence(
            case,
            ref_rec,
            cand_rec,
            first_diff_idx=first_diff_idx,
            ref_top1_margin=ref_margin,
        )
        cat_counts[div_cat] = cat_counts.get(div_cat, 0) + 1
        if div_cat == "exact_match":
            exact_matches += 1

        kl_sum_prompt = sum(prompt_kls)
        n_aligned_prompt = len(prompt_kls)
        mean_kl_prompt = kl_sum_prompt / n_aligned_prompt if n_aligned_prompt else 0.0
        max_kl_prompt = max(prompt_kls) if prompt_kls else 0.0
        per_prompt_mean_kls.append(mean_kl_prompt)
        prompt_kl_sums.append(kl_sum_prompt)
        prompt_aligned_counts.append(n_aligned_prompt)

        rec_out = {
            "case_id": cid,
            "category": cat,
            "first_diff_idx": first_diff_idx,
            "ref_token_at_diff": ref_pos[diff_idx_for_stats].get("token") if diff_idx_for_stats is not None else None,
            "cand_token_at_diff": cand_pos[diff_idx_for_stats].get("token") if diff_idx_for_stats is not None else None,
            "ref_top1_margin": round(ref_margin, 6) if ref_margin is not None else None,
            "kl_at_diff": round(kl_at_diff, 6) if kl_at_diff is not None else None,
            "kl_mean_aligned": round(mean_kl_prompt, 6),
            "kl_max_aligned": round(max_kl_prompt, 6),
            "teacher_forced_kl": cand_rec.get("teacher_forced_kl"),
            "divergence_category": div_cat,
            "ref_preview": str(ref_rec.get("content") or "")[:200],
            "cand_preview": str(cand_rec.get("content") or "")[:200],
        }
        divergences.append(rec_out)
        per_cat_buckets.setdefault(cat, []).append(
            {
                "div": rec_out,
                "kl_sum": kl_sum_prompt,
                "n_aligned": n_aligned_prompt,
                "t0_agree": (1.0 if (t_min > 0 and ref_pos[0].get("token") == cand_pos[0].get("token")) else 0.0)
                if t_min > 0
                else None,
                "t0_kl": prompt_kls[0] if prompt_kls else None,
            }
        )

    n_prompts = len(shared_ids)
    kl_mean = sum(all_aligned_kls) / len(all_aligned_kls) if all_aligned_kls else 0.0
    kl_prompt_mean = sum(per_prompt_mean_kls) / len(per_prompt_mean_kls) if per_prompt_mean_kls else 0.0
    kl_p50 = percentile(all_aligned_kls, 50) or 0.0
    kl_p95 = percentile(all_aligned_kls, 95) or 0.0
    kl_max = max(all_aligned_kls) if all_aligned_kls else 0.0
    kl_t0_mean = sum(t0_kls) / len(t0_kls) if t0_kls else 0.0
    kl_t0_p95 = percentile(t0_kls, 95) or 0.0
    t0_rate = sum(t0_agrees) / len(t0_agrees) if t0_agrees else 0.0

    per_category_summary: dict[str, Any] = {}
    for cat, items in per_cat_buckets.items():
        cat_prompt_kls = [x["div"]["kl_mean_aligned"] for x in items]
        cat_tok_sum = sum(x["n_aligned"] for x in items)
        cat_kl_sum = sum(x["kl_sum"] for x in items)
        cat_t0_ag = [x["t0_agree"] for x in items if x["t0_agree"] is not None]
        cat_exact = sum(1 for x in items if x["div"]["divergence_category"] == "exact_match")
        cat_divs = {d: sum(1 for x in items if x["div"]["divergence_category"] == d) for d in DIVERGENCE_CATEGORIES}
        per_category_summary[cat] = {
            "n_prompts": len(items),
            "aligned_token_count": cat_tok_sum,
            "exact_greedy_match_rate": round(cat_exact / len(items), 4) if items else 0.0,
            "top1_agreement_t0": round(sum(cat_t0_ag) / len(cat_t0_ag), 4) if cat_t0_ag else 0.0,
            "kl_mean": round(cat_kl_sum / cat_tok_sum, 6) if cat_tok_sum else 0.0,
            "kl_prompt_mean": round(sum(cat_prompt_kls) / len(cat_prompt_kls), 6) if cat_prompt_kls else 0.0,
            "kl_max": round(max(x["div"]["kl_max_aligned"] for x in items), 6) if items else 0.0,
            "category_counts": cat_divs,
        }

    ref_meta = ref_data.get("metadata") or {}
    cand_meta = cand_data.get("metadata") or {}
    return {
        "metadata": {
            "ref_label": ref_meta.get("label", "ref"),
            "cand_label": cand_meta.get("label", "cand"),
            "n_prompts": n_prompts,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "spec_fallback_used": bool(ref_meta.get("spec_fallback_used") or cand_meta.get("spec_fallback_used")),
        },
        "summary": {
            "exact_greedy_match_rate": round(exact_matches / n_prompts, 4) if n_prompts else 0.0,
            "top1_agreement_t0": round(t0_rate, 4),
            "top1_agreement_aligned": round(aligned_agrees / aligned_total, 4) if aligned_total else 0.0,
            "aligned_token_count": aligned_total,
            "kl_mean": round(kl_mean, 6),
            "kl_prompt_mean": round(kl_prompt_mean, 6),
            "kl_p50": round(kl_p50, 6),
            "kl_p95": round(kl_p95, 6),
            "kl_max": round(kl_max, 6),
            "kl_t0_mean": round(kl_t0_mean, 6),
            "kl_t0_p95": round(kl_t0_p95, 6),
            "category_counts": cat_counts,
            "bootstrap_ci_95": {
                "kl_mean": _compute_cluster_bootstrap_95(prompt_kl_sums, prompt_aligned_counts),
                "kl_prompt_mean": _compute_bootstrap_95(per_prompt_mean_kls),
                "top1_agreement_t0": _compute_bootstrap_95(t0_agrees),
            },
        },
        "per_category_summary": per_category_summary,
        "divergences": divergences,
    }


def render_kl_diff_markdown(diff: dict[str, Any]) -> str:
    meta = diff["metadata"]
    s = diff["summary"]
    ci = s["bootstrap_ci_95"]
    prompt_mean_line = ""
    if "kl_prompt_mean" in s:
        pm_ci = ci.get("kl_prompt_mean")
        pm_ci_txt = f" (95% CI: [{pm_ci[0]:.6f}, {pm_ci[1]:.6f}])" if pm_ci else ""
        prompt_mean_line = f"- Prompt-macro KL (nats): mean=**{s['kl_prompt_mean']:.6f}**{pm_ci_txt}\n"
    lines = [
        f"# R1 KL-Divergence Probe: `{meta['cand_label']}` vs `{meta['ref_label']}`",
        "",
        f"- Prompts compared: **{meta['n_prompts']}** | Aligned tokens: **{s['aligned_token_count']}** | `spec_fallback_used={meta['spec_fallback_used']}`",
        f"- Exact greedy match rate: **{s['exact_greedy_match_rate']*100:.2f}%**",
        f"- Top-1 agreement ($t=0$): **{s['top1_agreement_t0']*100:.2f}%** (95% CI: [{ci['top1_agreement_t0'][0]*100:.2f}%, {ci['top1_agreement_t0'][1]*100:.2f}%])",
        f"- Top-1 agreement (aligned prefix): **{s['top1_agreement_aligned']*100:.2f}%**",
        f"- Forward KL (token-weighted, nats): mean=**{s['kl_mean']:.6f}** (95% CI: [{ci['kl_mean'][0]:.6f}, {ci['kl_mean'][1]:.6f}]), p50={s['kl_p50']:.6f}, p95={s['kl_p95']:.6f}, max={s['kl_max']:.6f}",
    ]
    if prompt_mean_line:
        lines.append(prompt_mean_line.rstrip("\n"))
    lines.extend([
        "",
        "## Divergence Category Counts",
        "",
        "| Category | Count |",
        "|---|---:|",
    ])
    for k, v in s["category_counts"].items():
        lines.append(f"| `{k}` | {v} |")

    lines.extend(
        [
            "",
            "## Per-Regime Breakdown",
            "",
            "| Regime | N | Exact Match | Top-1 ($t=0$) | Mean KL | Max KL | Errors (Fmt/Fact/Glitch) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cat, cs in diff["per_category_summary"].items():
        cc = cs["category_counts"]
        errs = f"{cc['formatting_error']}/{cc['factual_error']}/{cc['language_glitch']}"
        lines.append(
            f"| `{cat}` | {cs['n_prompts']} | {cs['exact_greedy_match_rate']*100:.1f}% | "
            f"{cs['top1_agreement_t0']*100:.1f}% | {cs['kl_mean']:.6f} | {cs['kl_max']:.6f} | {errs} |"
        )

    non_exact = [d for d in diff["divergences"] if d["divergence_category"] != "exact_match"]
    lines.extend(["", f"## Non-Exact Cases ({len(non_exact)})", ""])
    for d in non_exact[:30]:
        lines.append(
            f"- `{d['case_id']}` (`{d['category']}` -> **{d['divergence_category']}**): "
            f"t*={d['first_diff_idx']}, ref={d['ref_token_at_diff']!r}, cand={d['cand_token_at_diff']!r}, "
            f"margin={d['ref_top1_margin']}, kl_diff={d['kl_at_diff']}"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="R1 Logprob & KL-Divergence Microscope Probe")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="Collect 70-prompt logprobs from an OpenAI-compatible endpoint")
    p_col.add_argument("--label", required=True)
    p_col.add_argument("--url", required=True)
    p_col.add_argument("--ssh", default=None)
    p_col.add_argument("--model", default=None)
    p_col.add_argument("--api-key", default="EMPTY")
    p_col.add_argument("--out", type=Path, required=True)
    p_col.add_argument("--checkpoint", type=Path, default=None)
    p_col.add_argument("--resume", action="store_true")
    p_col.add_argument("--spec-fallback-used", action="store_true")

    p_cmp = sub.add_parser("compare", help="Compare reference vs candidate R1 logprob JSONs")
    p_cmp.add_argument("--ref", type=Path, required=True)
    p_cmp.add_argument("--cand", type=Path, required=True)
    p_cmp.add_argument("--out-json", type=Path, required=True)
    p_cmp.add_argument("--out-md", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "collect":
        asyncio.run(
            collect_kl_probe(
                label=args.label,
                base_url=args.url,
                out_path=args.out,
                ssh_target=args.ssh,
                model_id=args.model,
                api_key=args.api_key,
                checkpoint_path=args.checkpoint,
                resume=args.resume,
                spec_fallback_used=args.spec_fallback_used,
            )
        )
        print(f"Saved R1 probe -> {args.out}")
        return 0

    if args.cmd == "compare":
        ref_data = json.loads(args.ref.read_text(encoding="utf-8"))
        cand_data = json.loads(args.cand.read_text(encoding="utf-8"))
        diff = compare_kl_probes(ref_data, cand_data)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(diff, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        md = render_kl_diff_markdown(diff)
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
        print(md)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
