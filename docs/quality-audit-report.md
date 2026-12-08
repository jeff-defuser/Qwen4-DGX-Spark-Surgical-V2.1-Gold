# Qwen4-35B-A3B-FP8 Quality-First Audit & Golden Config Calibration Report

<p><strong>English</strong> | <a href="quality-audit-report.zh-CN.md">简体中文</a> | <a href="../README.md">← Back to README</a></p>

- **Audit Date (UTC):** `2026-12-08`
- **Test Platform:** 1× NVIDIA DGX Spark (GB10 `sm_121a`, 121.62 GiB Unified Memory)
- **Evaluated Configurations:** `stock_gold`, `surgical_u0`, `surgical_u1`, `knob_a`, `knob_b`, `knob_c`, `knob_cb`
- **Verdict:** **`PASS_QUALITY_FIRST_GOLDEN_KNOB_C`** → Released as **`Surgical V2.1 Gold`**

---

## 1. Executive Summary

Our quality-first audit compared official Stock vLLM (`stock_gold`: `BF16` dense + `BF16 lm_head` + `float32` Mamba + `FP8` routed MoE) against Surgical V2 default (`surgical_u0`) and four isolated precision ablations (`knob_a`, `knob_b`, `knob_c`, `knob_cb`), plus the BF16 attention splice (`surgical_u1`).

**Why `knob_c` (`Surgical V2.1 Gold`) won:**
- **Eliminates 100% of factual & formatting KL errors (`3 → 0`):** Keeping dense layers (`shared_expert`, `gdn`, `qsa`) and `lm_head` in native `BF16` (`QWEN4_T21_HYBRID_DENSE=""`) eliminates all factual and JSON/formatting regressions detected in `surgical_u0`.
- **Zero critical output glitches (`0`):** No repetition loops or control-token leaks across all 180 R2 benchmark tasks (whereas `stock_gold` hit 1 repetition loop and `1,209.85 MiB` swap growth).
- **2.01× decode speedup & 3.08× KV cache capacity over Stock vLLM:** **83.07 tok/s** clean mean decode (vs 41.23 tok/s), **3,960,858 KV tokens** at 1M context (`3.78×` concurrency), **21.71 GiB** min available RAM, and **0.00 MiB** swap growth.

---

## 2. R1 Top-5 Logprob & KL-Divergence Microscope (`N = 70`)

Greedy (`temperature=0`) Top-5 truncated Forward KL divergence (in nats) relative to `stock_gold` across 70 prompts spanning bilingual EN/ZH writing (`en_zh_writing`), strict JSON subagent tasks (`json_subagent`), medium/long context (`med_long_ctx`), and `<think>` nuance (`thinking_nuance`):

| Candidate | N | Exact Greedy Match | Top-1 (`t=0`, 95% CI) | Aligned Top-1 | Forward KL Mean (95% CI) | KL P95 / Max | Errors (`Fact`/`Fmt`/`Glitch`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `surgical_u0` | 70 | 27.14% | 80.00% [69.2%, 87.7%] | 96.23% | 0.04730 [0.03143, 0.07148] | 0.15806 / 4.97744 | 1 / 2 / 3 |
| `knob_a` (`BF16 lm_head`) | 70 | 28.57% | 80.00% [69.2%, 87.7%] | 96.76% | 0.04118 [0.02741, 0.06221] | 0.12995 / 5.03875 | 1 / 2 / 3 |
| `knob_b` (`fp32 Mamba`) | 70 | 28.57% | 80.00% [69.2%, 87.7%] | 96.36% | 0.04761 [0.03131, 0.07052] | 0.15907 / 5.07080 | 0 / 2 / 2 |
| **`knob_c` (`Full BF16 dense`)** | **70** | **30.00%** | **85.71% [75.7%, 92.0%]** | **96.80%** | **0.03031 [0.02056, 0.04424]** | **0.09382 / 5.16315** | **0 / 0 / 3** |
| `knob_cb` (`BF16 dense + fp32 Mamba`) | 70 | 35.71% | 84.29% [74.0%, 91.0%] | 97.19% | 0.02605 [0.01762, 0.03824] | 0.07892 / 4.92648 | 1 / 0 / 3 |

### Component Error Attribution
| Component | Isolation Pair | KL Mean Share (nats) | % of `U0` KL | `Fact+Fmt` Errors Removed | Suite 1 Delta |
|---|---|---:|---:|---:|---:|
| **`MXFP8 dense`** (`shared_expert,gdn,qsa`) | `knob_a − knob_c` | **0.01087** | **23.0%** | **3** | **+4.00 pp** |
| **`FP8 lm_head`** (`T2-1 lm_head`) | `U0 − knob_a` | **0.00612** | **12.9%** | 0 | +2.00 pp |
| **`float16 Mamba`** (`30× GDN/SSM`) | `U0 − knob_b` | −0.00031 | −0.7% | 1 | +4.00 pp |

> *Note:* The 2–3 heuristic `language_glitch` counts reflect benign bilingual glosses (English terms in parentheses inside Chinese explanations). On substantive `factual_error` + `formatting_error`, `knob_c` drops regressions from `3` → **`0`**.

---

## 3. R2 Four-Suite Quality Benchmark (`N = 180`) & Paired Statistics

Suites evaluated:
- **Suite 1 (`50` cases):** Strict JSON schema, IFEval formatting constraints, batch classification, tool calling.
- **Suite 2 (`45` cases):** Daily driver bilingual translation, tone drafting, executive summaries, nuanced `<think>` QA.
- **Suite 3 (`45` cases):** Long-context (`16K` / `32K` / `64K` / `128K+`, up to `164,763` prompt tokens) multi-update state tracking, cross-doc contradictions, unanswerable traps.
- **Suite 4 (`40` cases):** Multimodal OCR/charts/multi-page PDFs + `U0/U1` safety/quality audit.

| Engine | Suite 1 (50) | Suite 2 (45) | Suite 3 (45) | Suite 4 (40) | Overall (`N=180`) | Critical Glitches |
|---|---|---|---|---|---|---:|
| `stock_gold` | 58.00% (29/50) | 77.78% (35/45) | 95.56% (43/45) | 92.50% (37/40) | **80.00% (144/180)** | 1 |
| `surgical_u0` | 50.00% (25/50) | 84.44% (38/45) | 100.00% (45/45) | 95.00% (38/40) | 81.11% (146/180) | 0 |
| **`knob_c` (V2.1 Gold)** | **56.00% (28/50)** | **75.56% (34/45)** | **95.56% (43/45)** | **92.50% (37/40)** | **78.89% (142/180)** | **0** |

- **Paired comparison (`knob_c` vs `stock_gold`, `N=180`):** `Δ = -1.11 pp` (95% bootstrap CI `[-5.56, +3.33]`), discordant pairs `11/9`, **McNemar exact `p = 0.8238`** (statistically indistinguishable parity on all 4 suites, including exact ties on Suite 3 `95.56%` and Suite 4 `92.50%`).
- **Blind Agent-as-Judge (`knob_c` vs `stock_gold`, 51 subjective prompts):** Win/Tie/Loss `6 / 43 / 2`, score diff `-0.039` on a `0–5` scale (4.397 vs 4.358), McNemar `p = 1.0`.
- **Optional `U0` vs `U1` (`splice/`) side-effect audit (40-case subset):** `U0` 72.50% vs `U1` 75.00% (`Δ = +2.50 pp`, McNemar `p = 1.0000`), blind judge 4.667 vs 4.653 (`p = 1.0`).

---

## 4. Full Ablation Matrix & Hardware Guardrails

| Engine ID | Precision Profile | R1 KL Mean | R1 `Fact+Fmt` | Suite 1 | Suite 3 | KV Tokens (@ 1M) | `MemAvail_min` | Swap Growth | Clean Decode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock_gold` | BF16 dense + BF16 lm_head + fp32 Mamba | Baseline | — | 58.00% | 95.56% | 1,284,350 | 16.62 GiB | 1,209.85 MiB | 41.23 tok/s |
| `surgical_u0` | FP8 lm_head + MXFP8 dense + fp16 Mamba | 0.04730 | 3 | 50.00% | 100.00% | 4,175,975 | 20.27 GiB | 32.98 MiB | 95.10 tok/s |
| `knob_a` | BF16 lm_head + MXFP8 dense + fp16 Mamba | 0.04118 | 3 | 52.00% | 100.00% | 4,000,409 | 23.28 GiB | 0.00 MiB | 111.54 tok/s |
| `knob_b` | FP8 lm_head + MXFP8 dense + fp32 Mamba | 0.04761 | 2 | 54.00% | 95.00% | 3,869,589 | 23.74 GiB | 0.00 MiB | 113.14 tok/s |
| **`knob_c` (V2.1 Gold)** | **Full BF16 dense + BF16 lm_head + fp16 Mamba** | **0.03031** | **0** | **56.00%** | **95.56%** | **3,960,858** | **21.71 GiB** | **0.00 MiB** | **83.07 tok/s** |
| `knob_cb` | Full BF16 dense + BF16 lm_head + fp32 Mamba | 0.02605 | 1 | 56.00% | 90.00% | 3,771,896 | 24.00 GiB | 0.00 MiB | 97.88 tok/s |
