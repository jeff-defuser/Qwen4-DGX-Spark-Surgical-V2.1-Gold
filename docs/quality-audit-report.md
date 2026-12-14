# Step 6 (`Surgical V2.1 Gold`) — The "Brain Microscope" & Quality-First Calibration Report

<p><strong>English</strong> | <a href="quality-audit-report.zh-CN.md">简体中文</a> | <a href="quality-audit-report.zh-TW.md">繁體中文</a> | <a href="../README.md">← Back to README</a> | <a href="roadmap-v1-to-v231.md">Full V1→V2.31 Roadmap</a></p>

- **Audit Date (UTC):** `2026-12-08`
- **Test Platform:** 1× NVIDIA DGX Spark (`GB10 / sm_121a`, `121.62 GiB` usable Unified Memory)
- **Evaluated Configurations:** `stock_gold`, `surgical_u0`, `surgical_u1`, `knob_a`, `knob_b`, `knob_c`, `knob_cb`
- **Final Verdict:** **`PASS_QUALITY_FIRST_GOLDEN_KNOB_C`** → Shipped as **`Surgical V2.1 Gold`**

---

## Why This Audit Happened (The Story Behind `Surgical V2.1 Gold`)

When we finished Step 4 (`Surgical V2`), our benchmark dashboard looked intoxicating: single-stream clean decode speed jumped past **`95 tok/s`**, memory usage dropped by ~20 GiB, and conversation capacity passed `4.1 million` tokens. On social media, that would have been the moment to post a victory screenshot and call it a day.

Instead, two things made us stop before deploying V2 onto my daily-driver **ASUS Ascent GX10**:

1. **A Clue Inside `sfxnz`'s Open-Source Repo:**
   In V2, we had borrowed an aggressive speedup called **`T2-1`** from open-source pioneer [`sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark). Even though `Qwen4-35B-A3B-FP8` ships its 256 routed experts in `FP8`, Qwen's creators intentionally kept the model's **160 dense "spine" layers** (`shared_expert`, `gdn`, `qsa`—the shared backbone that touches *every single word*) and its **248K-word vocabulary head (`lm_head`)** in full 16-bit **`BF16`**. `T2-1` squeezed those spine layers down to 8-bit (`MXFP8` + `FP8 lm_head`) at startup so fewer bytes had to walk through GB10's narrow `273 GB/s` memory doorway. While reading `sfxnz`'s codebase carefully, we spotted an internal script named **`fp8_dense_kl_ablation.py`**—a clear sign that `sfxnz` had already noticed probability drift from compressing those spine layers, even though they left `T2-1` ON by default for `95+ tok/s` speed.
2. **My Non-Negotiable Daily-Driver Product Rule:**
   Before moving any engine from our lab machine (MSI EdgeXpert) to my daily production machine (ASUS Ascent GX10), I set one strict rule with **Gemini Neon**:
   > *"Quality comes before `tok/s`. Don't test academic Olympiad math puzzles that I never run in real life. Test the **two real jobs** this machine actually does for me as a non-programmer every day:*
   > *1. **My Daily Driver:** Bilingual English/Chinese writing, translation, tone drafting, and reading huge multi-document files.*
   > *2. **Gemini Neon's Local Subagent:** Strict JSON schemas, IFEval formatting constraints, batch classification, and tool calls—where one crooked bracket breaks an entire automated workflow."*

That rule led us to build a two-stage truth machine—**R1 (the Brain Microscope)** and **R2 (180 Real-Work Tasks)**—and to willingly give up `12 tok/s` of vanity speed (`95.10 → 83.07 tok/s`) so our factual and JSON regressions dropped to **zero**.

---

## 1. Executive Summary: Why `knob_c` (`Surgical V2.1 Gold`) Won

We tested unadorned Official Stock vLLM (`stock_gold`: `BF16` dense spine + `BF16 lm_head` + `float32` Mamba state + `FP8` routed MoE) head-to-head against V2's aggressive default (`surgical_u0`), four isolated precision switches (`knob_a`, `knob_b`, `knob_c`, `knob_cb`), and our optional 26-tensor `BF16` attention overlay (`surgical_u1`).

- **100% of Factual & Strict-JSON Regressions Eliminated (`3 → 0`):** Turning `T2-1` **OFF** (`knob_c`, `QWEN4_T21_HYBRID_DENSE=""`) restores all 160 dense spine layers (`shared_expert`, `gdn`, `qsa`) and the `lm_head` to native **`BF16`**. Every factual and JSON/formatting regression we caught in `surgical_u0` vanished immediately (`Suite 1` Subagent JSON accuracy jumped `+6.0 pp`, from `50.00%` back up to `56.00%`, statistically tied with Stock's `58.00%`).
- **Zero Critical Output Glitches (`0`):** Across all 180 real-world tasks, `knob_c` produced **`0`** infinite repetition loops and **`0`** leaked control tokens—whereas official `stock_gold` hit `1` repetition loop and spilled **`1,209.85 MiB` into SSD swap** under 1M-context pressure.
- **Still `2.01×` Faster & `3.08×` Larger Memory Than Stock vLLM:** Even without `T2-1`, our lossless native `sm_121a` kernels (`O1`, `T2-2`, `O6`), `DFlash2` 7-word drafter, and `O_DIRECT` PLE streaming delivered **`83.07 tok/s`** clean mean decode (vs Stock's `41.23 tok/s`), **`3,960,858` KV tokens** at 1M context (`3.78×` concurrency), **`21.71 GiB`** minimum free unified RAM, and **`0.00 MiB` SSD swap growth**.

---

## 2. Stage R1: The "Brain Microscope" (`KL Divergence` Across `N = 70` Prompts)

### What Is `KL Divergence` in Plain Human Language?

If you only check whether two AI engines answer `"Paris"` to `"What is the capital of France?"`, subtle brain damage stays invisible—until an edge case makes a JSON parser explode at 2 a.m.

Instead of just checking the final chosen word, **KL Divergence (`Forward KL`, measured in `nats`) acts like a Brain Microscope comparing word-by-word confidence**:
- At every single word step (`temperature=0`), we ask Official Stock vLLM (`stock_gold`) for its **top 5 candidate words and exact confidence percentages** (for example: `"{"` at `96%`, `"```"` at `3%`, ...).
- Then we feed the *exact same prefix* to our custom engine and measure how much its confidence percentages drifted away from Stock's:
  - **`0.000` nats** = Identical brain state.
  - **Tiny drift (`~0.02–0.03` nats)** = Normal floating-point rounding whisper; same decisions.
  - **Higher spikes** = Compressed layers are blurring the model's judgment—even if it barely picked the right word today, it is much closer to slipping on strict JSON punctuation or nuanced facts.

We ran 70 targeted prompts across four real daily categories: bilingual EN/ZH writing (`en_zh_writing`), strict JSON subagent tasks (`json_subagent`), medium/long context (`med_long_ctx`), and `<think>` reasoning nuance (`thinking_nuance`):

| Candidate Engine | N | Exact Full-Answer Match | First-Divergence Top-1 (`t=0`, 95% CI) | Teacher-Forced Aligned Top-1 | Forward KL Mean (`nats`, 95% CI) | KL P95 / Max | Substantive Errors (`Fact` / `Fmt` / `Glitch`*) |
|---|---:|---:|---:|---:|---:|---:|---|
| `surgical_u0` *(V2 w/ `T2-1` ON)* | 70 | 27.14% | 80.00% [69.2%, 87.7%] | 96.23% | 0.04730 [0.03143, 0.07148] | 0.15806 / 4.97744 | `1 / 2 / 3` |
| `knob_a` *(Restore `BF16 lm_head` only)* | 70 | 28.57% | 80.00% [69.2%, 87.7%] | 96.76% | 0.04118 [0.02741, 0.06221] | 0.12995 / 5.03875 | `1 / 2 / 3` |
| `knob_b` *(Restore `fp32` Mamba only)* | 70 | 28.57% | 80.00% [69.2%, 87.7%] | 96.36% | 0.04761 [0.03131, 0.07052] | 0.15907 / 5.07080 | `0 / 2 / 2` |
| **`knob_c` (`Full BF16 dense` = V2.1 Gold)** | **70** | **30.00%** | **85.71% [75.7%, 92.0%]** | **96.80%** | **0.03031 [0.02056, 0.04424]** | **0.09382 / 5.16315** | **`0 / 0 / 3`** |
| `knob_cb` *(`BF16` dense + `fp32` Mamba)* | 70 | 35.71% | 84.29% [74.0%, 91.0%] | 97.19% | 0.02605 [0.01762, 0.03824] | 0.07892 / 4.92648 | `1 / 0 / 3` |

### Pinpointing the Exact Culprit (Component Error Attribution)

By flipping one precision switch at a time, the microscope showed us *exactly* which shortcut was hurting the brain and which shortcut was harmless:

| Precision Shortcut Tested | Isolation Pair | KL Drift Added (`nats`) | Share of `U0` Drift | `Fact + Fmt` Errors Removed When Reverted | Subagent `Suite 1` Gain When Reverted |
|---|---|---:|---:|---:|---:|
| **`MXFP8` Dense Spine** (`shared_expert, gdn, qsa`) | `knob_a − knob_c` | **`0.01087`** | **`23.0%`** | **`3` (All of them!)** | **`+4.00 pp`** |
| **`FP8` Vocabulary Head** (`T2-1 lm_head`) | `U0 − knob_a` | **`0.00612`** | **`12.9%`** | `0` | `+2.00 pp` |
| **`float16` Mamba State** (`30× GDN/SSM` cache) | `U0 − knob_b` | `−0.00031` | `−0.7%` | `1` | `+4.00 pp` |

**Plain-English Takeaway:** Compressing `float16` Mamba conversation memory added **zero** measurable probability drift (`-0.7%` noise floor) while saving huge amounts of unified RAM. The real culprit was `T2-1` squeezing the 160 shared dense spine layers and `lm_head` (`35.9%` of total KL drift and **all 3** factual/formatting failures). Turning `T2-1` completely off (`knob_c`) cured the problem at its root.

> *\*Note on the `Glitch` column:* Those 2–3 heuristic `language_glitch` flags were harmless false alarms triggered when the model helpfully included English technical terms in parentheses inside Chinese explanations. On real **`factual_error` + `formatting_error`**, `knob_c` reduced regressions from `3` → **`0`**.

---

## 3. Stage R2: The 180-Task Real-Work Audit & Blind Judge

Numbers under a microscope still have to prove themselves on real daily work. We built four practical test suites (`N = 180` total) modeled directly on our two real jobs:

- **Suite 1 — Local Subagent Strict Execution (`50` tasks):** Strict JSON Schema generation, IFEval rule constraints (exact word/bullet counts, forbidden words), batch classification, and multi-tool calling.
- **Suite 2 — Daily-Driver Bilingual Writing (`45` tasks):** English ↔ Chinese translation, multi-tone drafting, executive summaries, and nuanced `<think>` Q&A.
- **Suite 3 — Long-Document Fact Tracking (`45` tasks):** Multi-update state tracking across `16K` / `32K` / `64K` / `128K+` contexts (up to **`164,763` prompt tokens**), cross-document contradiction spotting, and unanswerable-question traps.
- **Suite 4 — Multimodal Vision & Overlay Check (`40` tasks):** Receipt/chart OCR, multi-page PDF analysis, and `U0/U1` (`splice/`) side-effect verification.

| Engine | Suite 1: Subagent (50) | Suite 2: Daily EN/ZH (45) | Suite 3: Long-Doc (45) | Suite 4: Multimodal (40) | Overall (`N=180`) | Critical Glitches |
|---|---|---|---|---|---|---:|
| `stock_gold` *(Official vLLM)* | `58.00% (29/50)` | `77.78% (35/45)` | `95.56% (43/45)` | `92.50% (37/40)` | **`80.00% (144/180)`** | `1` *(loop)* |
| `surgical_u0` *(V2 `T2-1` ON)* | `50.00% (25/50)` ⚠️ | `84.44% (38/45)` | `100.00% (45/45)` | `95.00% (38/40)` | `81.11% (146/180)` | `0` |
| **`knob_c` (`Surgical V2.1 Gold`)** | **`56.00% (28/50)`** ✅ | **`75.56% (34/45)`** | **`95.56% (43/45)`** | **`92.50% (37/40)`** | **`78.89% (142/180)`** | **`0`** |

> **Look closely at `surgical_u0` vs `knob_c` in Suite 1:** If you only looked at the 180-task average, `surgical_u0` (`81.11%`) would have fooled you into thinking `T2-1` was "fine"—while it was quietly failing **half (`50.00%`)** of strict Subagent JSON tasks! Restoring the `BF16` spine in `knob_c` brought Suite 1 right back in line with Official Stock vLLM (`28/50` vs `29/50`, a single-question difference).

### Statistical Proof That `knob_c` Matches Official Stock vLLM Quality
- **Paired McNemar Test (`knob_c` vs `stock_gold`, `N = 180`):** Accuracy difference `Δ = -1.11 pp` (95% bootstrap CI `[-5.56, +3.33]`), discordant pairs `11` vs `9`, **exact McNemar `p = 0.8238`**—statistically indistinguishable parity across all four suites, with exact ties on Long-Doc Suite 3 (`95.56%`) and Multimodal Suite 4 (`92.50%`).
- **Blind Agent-as-Judge (`51` open-ended writing prompts):** An independent blind judge graded anonymized `knob_c` vs `stock_gold` essays side-by-side: **6 Wins / 43 Ties / 2 Losses**, scoring `4.358` vs `4.397` on a `0–5` scale (`Δ = -0.039`, McNemar `p = 1.0`).
- **Optional 26-Tensor `BF16` Attention Splice Audit (`U0` vs `U1`, [`../splice/README.md`](../splice/README.md)):** Tested across a 40-case safety & instruction subset, `U0` scored `72.50%` vs `U1` `75.00%` (`Δ = +2.50 pp`, McNemar `p = 1.0000`) and `4.667` vs `4.653` in blind judging (`p = 1.0`)—confirming zero measurable intelligence degradation when mounting the uncensored overlay.

---

## 4. Full Precision-vs-Hardware Ablation Matrix

Here is the complete picture combining Brain Microscope precision, real-work Subagent/Long-Doc scores, 1M-context conversation memory, unified RAM headroom, SSD swap, and clean decode speed:

| Engine ID | Precision Profile | R1 KL Mean (`nats`) | R1 `Fact+Fmt` Regressions | Suite 1 (Subagent) | Suite 3 (Long-Doc) | KV Cache Capacity (@ 1M) | Min Free RAM (`MemAvail_min`) | SSD Swap Growth | Clean Mean Decode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock_gold` | `BF16` dense + `BF16 lm_head` + `fp32` Mamba | Baseline | — | `58.00%` | `95.56%` | `1,284,350` | `16.62 GiB` | `1,209.85 MiB` ⚠️ | `41.23 tok/s` |
| `surgical_u0` | `FP8 lm_head` + `MXFP8` dense + `fp16` Mamba | `0.04730` | `3` ⚠️ | `50.00%` ⚠️ | `100.00%` | `4,175,975` | `20.27 GiB` | `32.98 MiB` | `95.10 tok/s` |
| `knob_a` | `BF16 lm_head` + `MXFP8` dense + `fp16` Mamba | `0.04118` | `3` ⚠️ | `52.00%` | `100.00%` | `4,000,409` | `23.28 GiB` | `0.00 MiB` | `111.54 tok/s` |
| `knob_b` | `FP8 lm_head` + `MXFP8` dense + `fp32` Mamba | `0.04761` | `2` ⚠️ | `54.00%` | `95.00%` | `3,869,589` | `23.74 GiB` | `0.00 MiB` | `113.14 tok/s` |
| **`knob_c` (V2.1 Gold)** | **Full `BF16` dense + `BF16 lm_head` + `fp16` Mamba** | **`0.03031`** | **`0`** ✅ | **`56.00%`** | **`95.56%`** | **`3,960,858`** | **`21.71 GiB`** | **`0.00 MiB`** ✅ | **`83.07 tok/s`** |
| `knob_cb` | Full `BF16` dense + `BF16 lm_head` + `fp32` Mamba | `0.02605` | `1` | `56.00%` | `90.00%` | `3,771,896` | `24.00 GiB` | `0.00 MiB` | `97.88 tok/s` |

### What Happened Next?
Locking in `knob_c` (`QWEN4_T21_HYBRID_DENSE=""`) gave us a **100% clean, rock-solid foundation** to build on:
1. In **Step 7 ([`Surgical V2.2 Golden`](surgical-v22-tuning-report.md))**, we clawed back **`+15.2%` 8K speed** and **`+1.73 GiB` RAM** *without touching a single bit of the 35B brain*—by pinning GB10's fast CPU cores and compressing only the tiny 5-layer `DFlash2` drafter.
2. In **Steps 8 & 9 ([`Surgical V2.3`](surgical-v23-upgrade-report.md) & [`V2.31 Golden`](surgical-v231-tuning-report.md))**, waking up **12 experts (`k=12`)** on top of this clean `BF16` spine vaulted Suite 1 Subagent accuracy from `56.0%` to **`70.0%` (`+14.0 pp`)** and overall 180-task accuracy to **`85.56%`**—decisively beating Official Stock vLLM in both intelligence and speed!
