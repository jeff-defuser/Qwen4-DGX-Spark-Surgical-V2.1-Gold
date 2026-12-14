# Surgical V2.3 Golden Upgrade Report — Waking Up 12 Experts (`k=12`) on NVIDIA DGX Spark

<p><strong>English</strong> | <a href="surgical-v23-upgrade-report.zh-CN.md">简体中文</a> | <a href="surgical-v23-upgrade-report.zh-TW.md">繁體中文</a> | <a href="../README.md">← Back to README</a> | <a href="roadmap-v1-to-v231.md">Full V1→V2.31 Roadmap</a></p>

**Step 8 of the Journey: How an EMNLP 2026 Paper + an Open-Source Reverse Flip Led Us to `k=12` Plain — Beating Stock vLLM on 180 Real Tasks With Zero Code Patches**

- **Date:** `2026-12-12` – `2026-12-13`
- **Target Hardware:** 1× NVIDIA DGX Spark (ASUS Ascent GX10, GB10 `sm_121a`, `121.63 GiB` Unified LPDDR5x @ `273 GB/s`, Driver `580.196.07`, locked `1,989 MHz`)
- **Baseline Stack:** `Surgical V2.2 Golden` (`qwen4-surgical-v2.2:golden`, `num_experts_per_tok = 8`, Cortex-X925 fast-core CPU pinning, online `DFlash2` draft-body quantization)
- **Deployed Stack:** `Surgical V2.3 Golden` (`qwen4-surgical-v2.2:golden` image unchanged + `--hf-overrides '{"text_config":{"num_experts_per_tok": 12}}'`)
- **Target Model:** `Qwen/Qwen4-35B-A3B-FP8` (256 routed experts + 1 shared expert, 40 layers, Full `BF16` dense spine + `BF16` `lm_head`, `O1` `sm_121a` W8A16 MoE, 1M context)
- **Draft Model:** `RadixArk/Qwen4-35B-A3B-Dflash2` (`k=7`, dynamic batch schedule `[[1,2,7],[3,4,4],[5,256,3]]`, online `nvfp4_weight_only` MLP/fc + `fp8_per_block` attention)

> **Spoiler / Follow-Up Chapter:** Right after shipping V2.3, a post-deployment code review by **Gemini Carbon** caught a silent C++ fallback hiding inside our custom `O1` GPU kernel under `k=12`. Fixing that in **[Surgical V2.31 Golden →](surgical-v231-tuning-report.md)** clawed back **`+21.5%` 8K decode speed** and **`+27.7%` prose speed** while keeping 100% bit-exact V2.3 answers!

---

## 1. Where This Idea Came From (A 3-Step Academic + Open-Source Relay)

Up through **Surgical V2.2 Golden**, every optimization we built assumed a fixed model brain: we focused on moving weights faster, pinning fast CPU cores, shrinking the tiny drafter, and protecting full `BF16` dense precision (`knob_c`) so we never lost intelligence for fake `tok/s`.

Then in December 2026, a brilliant chain reaction across academia and open source asked a completely different question: **Can you make a frozen Mixture-of-Experts (`MoE`) model *smarter* at runtime—without fine-tuning a single weight—just by waking up more specialist sub-brains per word?**

Here is the three-step relay that led to **Surgical V2.3 Golden**:

1. **Step 1 — The Academic Paper (Reducing Experts to Save Memory):**  
   In EMNLP 2026, **Ebing & Glavaš** published *"Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs"* (`arXiv:2612.13386`). Remember how `Qwen4-35B-A3B` has **256 tiny specialist sub-brains ("experts")** on each of its 40 layers, and normally wakes up **8 experts** per word? Ebing & Glavaš studied the *opposite* problem: what if your GPU is short on memory and you drop from `8` experts down to `4` at test time? They found that dropping experts changes the total signal strength (vector norm) coming out of the layer, and proposed **Equation 4 (`token_alpha`)**—a runtime rescaling factor to normalize the router's output so the model doesn't get confused when fewer experts speak up.
2. **Step 2 — The Open-Source Reverse Flip (`namastex888`):**  
   Community pioneer **`namastex888`** (`sgl-project/sglang#57122`, PR `#57197`, Reddit `r/Qwen_AI`) read that paper and flipped the idea *in reverse* on `Qwen4-35B-A3B`: instead of waking up *fewer* experts (`8 -> 4`), what if we wake up **twice as many experts (`k=8 -> 16`)** per word and apply Ebing & Glavaš's `Eq. 4 (token_alpha)` in reverse? Testing on an **NVIDIA RTX PRO 6000** workstation GPU (`~1.8 TB/s` GDDR7 memory bandwidth), `namastex888` saw huge reasoning gains for barely `+5.4%` extra latency. Full credit for pioneering test-time MoE Top-K expansion on Qwen4 goes to `namastex888` and Ebing & Glavaš.
3. **Step 3 — Our First-Principles Audit on DGX Spark (`GB10`):**  
   Instead of blindly copy-pasting `k=16 + Eq. 4` onto our DGX Spark, we stopped and checked the **hardware physics**. An RTX PRO 6000 has a **`~1,800 GB/s`** memory highway; our DGX Spark (`GB10`) has a **`273 GB/s`** unified LPDDR5x memory hallway—**`6.5×` narrower**—plus a `DFlash2` 7-word speculative drafter that was trained to imitate a `k=8` brain! Would `k=16 + Eq. 4` choke our narrow doorway or confuse our drafter? We put four controlled candidates (`k=8` stock, `k=12` plain, `k=12 + token_alpha`, `k=16 + token_alpha`) on our twin-Spark ruler to find out.

---

## 2. Executive Summary: What Failed, What Got Excluded, and What Won

1. **`k=16 + Eq. 4 (token_alpha)` — REJECTED on GB10 (Choked the `273 GB/s` Hallway & Hurt the Drafter).**  
   On GB10's `273 GB/s` unified memory, doubling experts from `8` to `16` pushed single-stream step latency up by **`+37.2%`** (`44.78 -> 61.43 ms/step`) and cut `B=1` throughput by **`-23.5%`**. Worse, rescaling router norms with `Eq. 4` at `k=16` shifted the 35B brain's word probabilities far enough away from the `k=8`-trained `DFlash2` drafter that draft acceptance fell by **`-6.0%`** (`4.603 -> 4.325 tok/step`), Python coding accuracy actually *regressed* (`5/8 -> 4/8`), and our 24-task battery finished **`+38.6%` slower** end-to-end. What works on a `1.8 TB/s` GDDR7 card does not automatically survive a `273 GB/s` unified-memory desktop supercomputer.
2. **`k=4 + Eq. 4` (Original Paper Direction) — EXCLUDED (Wrong Physics for 128 GB Unified Memory).**  
   Reducing experts makes sense only when weights don't fit in VRAM and have to crawl across a slow PCIe cable from CPU RAM. On DGX Spark, all 35B FP8 weights sit **100% resident** inside our shared 128 GB room with ~24 GiB to spare. Consulting fewer experts saves zero offload cost, degrades answer accuracy, and makes `<think>` ramble *longer* out of uncertainty.
3. **`k=12` Plain (No `Eq. 4` Hook) — VERIFIED & DEPLOYED as Surgical V2.3 Golden!**  
   Waking up **12 specialists instead of 8** (`+50%` active routed expert brainpower per word) via vLLM's built-in `--hf-overrides` flag—**zero Python patches, zero container rebuild, and zero `Eq. 4` rescaling hook**—hit the exact GB10 physics sweet spot:
   - **180-Case 4-Suite R2 Real-Work Audit:** Overall accuracy jumped from **`146/180 (81.11%)`** (V2.1/V2.2 `knob_c` baseline) to **`154/180 (85.56%)`** (**`+4.44 pp`**, `+11` gained / `-3` regressed, exact two-sided McNemar **`p = 0.0574`**), **surpassing official Stock vLLM (`147/180`, `81.67%`)** while cutting output glitches from `4` down to `3`!
   - **Massive Subagent & Strict-Rule Leap (`Suite 1`):** Accuracy jumped **`+14.0 pp`** (`28/50 -> 35/50`, `56.0% -> 70.0%`), led by `1b_ifeval_constraints` (**`+26.7 pp`**, `9/15 -> 13/15`) and `1c_batch_classify` (**`+20.0 pp`**, `5/10 -> 7/10`).
   - **24-Task Coding/Math/Tool Battery:** Jumped from **`20/24 (83.3%)` to a clean `24/24 (100.0%)`**, while compressing `<think>` rambling by **`-19.0%`** and finishing **`-7.4%` faster on a real stopwatch** (`141.34 -> 130.89 s`)!
   - **Controllable Speed Trade-Off:** Same-path remote `spark-bench` 50/50 composite score is **`87.3`** (`90.6` on loopback; V2.2 = `100.0`). Yet across all 180 real R2 workloads, cleaner/shorter answers (`-3.1%` total tokens) meant total stopwatch time grew by only **`+6.0%`** (`1,231.8 s -> 1,306.0 s`)—still **`1.76×` faster** than Stock vLLM (`2,295.3 s`).

---

## 3. Controlled 4-Way Top-K & `token_alpha` A/B Audit

To test every hypothesis fairly, all four configurations ran back-to-back on the exact same GB10 machine, identical container image (`qwen4-surgical-v2.2:golden`), `temperature=0.0`, `seed=42`, and `max_tokens=3072`:
- **Speed & Drafter Probe:** `B=1` solo stream (3×256 tokens, `ignore_eos=True`) and `B=4` concurrent streams (4×256 tokens) with exact `/metrics` `DFlash2` draft-acceptance deltas.
- **24-Task Auto-Graded Battery:** 8 Python algorithmic coding tasks (graded by executing real unit tests), 6 math tasks (CN+EN), 4 Chinese logic/constraint tasks, and 6 strict OpenAI-schema tool-calling tasks.

| Config | B=1 Speed | B=1 Step Latency | B=4 Agg Speed | Battery Acc (/24) | Code (/8) | Math (/6) | CN (/4) | Tool (/6) | Mean Tokens | Battery Wall Time | Battery DFlash2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`k=8` stock (V2.2 Baseline)** | `50.89 tok/s` | `44.78 ms` | `134.90 tok/s` | `20/24 (83.3%)` | `5/8` | `5/6` | `4/4` | `6/6` | `584.5` | `141.34 s` | `4.603 tok/step` |
| **`k=12` plain (V2.3 Deployed)** | `44.61 tok/s` (`-12.3%`) | `52.49 ms` (`+17.2%`) | `117.26 tok/s` (`-13.1%`) | **`24/24 (100.0%)`** | **`8/8`** | **`6/6`** | **`4/4`** | **`6/6`** | **`473.6` (`-19.0%`)** | **`130.89 s` (`-7.4%`)** | **`4.796 tok/step` (`+4.2%`)** |
| **`k=12 + Eq. 4` (`token_alpha`)** | `45.11 tok/s` (`-11.4%`) | `54.74 ms` (`+22.2%`) | `104.63 tok/s` (`-22.4%`) | `23/24 (95.8%)` | `7/8` | `6/6` | `4/4` | `6/6` | `490.1` (`-16.1%`) | `147.21 s` (`+4.1%`) | `4.551 tok/step` (`-1.1%`) |
| **`k=16 + Eq. 4` (`token_alpha`)** | `38.95 tok/s` (`-23.5%`) | `61.43 ms` (`+37.2%`) | `104.63 tok/s` (`-22.4%`) | `20/24 (83.3%)` | `4/8` | `6/6` | `4/4` | `6/6` | `535.2` (`-8.4%`) | `195.87 s` (`+38.6%`) | `4.325 tok/step` (`-6.0%`) |

### First-Principles Physics: Why GB10 Behaves So Differently From an RTX PRO 6000

1. **The Memory Hallway Math (`3.15 MB` per Expert × 40 Layers):**  
   Each FP8 routed expert (`3 × 2048 × 512 × 1 B`) weighs **`3.15 MB`**. Remember that with `DFlash2` guessing 7 words ahead, the 35B brain isn't checking 1 token per step—it is grading **8 tokens at once (`1 + 7`)** across all 40 layers! Because different words in that 8-token window wake up overlapping but distinct specialists, doubling `k=8 -> 16` increases the unique expert weight bytes hauled through the doorway per verify step by **`~1.6×–1.8×`**. On an RTX PRO 6000 (`1.8 TB/s` GDDR7), that extra traffic barely registers (`+5.4%`). On GB10's `273 GB/s` LPDDR5x hallway, it slaps a **`+37.2%` latency tax** onto every step.
2. **Why Plain `k=12` Beat `Eq. 4 (token_alpha)` — Don't Confuse Your Drafter!**  
   Notice something fascinating in the table above: **`k=12` plain** beat `k=12 + Eq. 4` on *both* accuracy (`24/24` vs `23/24`) and speed (`130.89 s` vs `147.21 s`)! Why? First, Qwen4's softmax router (`norm_topk_prob` / post-routing RMSNorm structure) already handles moderate extra tail experts gracefully without external rescaling—whereas `Eq. 4` was originally derived for *removing* dominant top experts (`8 -> 4`), not adding small tail weights (`9th..12th` ranked experts). Second, adding a Python `token_alpha` router hook cost `~2.25 ms/step` of extra overhead *and* nudged the 35B model's probability distribution away from our `k=8`-trained `DFlash2` drafter (`4.551` and `4.325 tok/step`). Under **`k=12` plain**, the 35B brain's word choices became *more* coherent and predictable, so `DFlash2` acceptance actually **rose by `+4.2%`** (`4.603 -> 4.796 tok/step`)!

---

## 4. Why Fewer `tok/s` Wins in Real Life — Full `spark-bench` Speed Comparison

If you only glance at raw `tok/s` screenshots on social media, `56.52 tok/s` (`k=12`) looks "slower" than `68.22 tok/s` (`k=8`). In real daily work and coding-agent loops, **`k=12` wins handily** for two simple human reasons:
- **A clearer brain hesitates less:** When 12 specialists consult on every step instead of 8, the model stops second-guessing itself in long `"Wait, let me double-check..."` `<think>` loops—writing **`-19.0%` fewer tokens** on hard reasoning problems and finishing the 24-task battery **`7.4%` faster on a wall-clock stopwatch**!
- **One clean JSON tool call beats two fast retries:** When a coding subagent fails an `IFEval` constraint or breaks a schema (`56%` at `k=8` vs `70%` at `k=12`), the orchestrator has to throw away the whole response and run a second round—wasting `100%` of those fast tokens.

Here is the full head-to-head `spark-bench` speed measurement (`spark-bench single --short-runs 5 --long-runs 3 --thinking off`, GPU clock locked at `1,989 MHz`), comparing V2.2 Remote E2E against both V2.3 Remote E2E (identical network/TLS/gateway path) and V2.3 Loopback (`127.0.0.1`):

| Metric | V2.2 Golden (`k=8`, Remote) | V2.3 Golden (`k=12`, Remote E2E) | Delta (Remote vs V2.2) | V2.3 Golden (`k=12`, Loopback) |
|---|---:|---:|---:|---:|
| **Weighted 50/50 Composite Score** | `100.0` | **`87.3`** | `-12.7%` | `90.6` |
| **Single-User / Multi-Agent Subscores** | `100.0 / 100.0` | `85.1 / 89.5` | — | `94.4 / 86.9` |
| **Single-User Short (`c=1`, `n=5`) Decode** | `68.22 tok/s` | `56.52 tok/s` | `-17.2%` | `60.65 tok/s` (`-11.1%`) |
| **Single-User Short (`c=1`) TTFT p50 / ITL p95** | `173.6 / 48.92 ms` | `202.3 / 58.95 ms` | `+16.5% / +20.5%` | `165.3 / 56.82 ms` |
| **Single-User Long (~8K, `c=1`) Decode** | `74.18 tok/s` | `44.84 tok/s` | `-39.6%` | `52.92 tok/s` (`-28.7%`) |
| **Single-User Long (~8K, `c=1`) Prefill** | `5,685.8 tok/s` | `5,105.7 tok/s` | `-10.2%` | `5,242.9 tok/s` (`-7.8%`) |
| **Prefix Cache (~8K) Cold / Warm TTFT** | `1,481.1 / 195.7 ms` | `1,632.2 / 213.7 ms` | `+10.2% / +9.2%` | `1,605.4 / 177.6 ms` |
| **Multi-Agent (`c=4`) Aggregate / Per-Agent** | `118.56 / 41.81 tok/s` | `109.30 / 36.97 tok/s` | `-7.8% / -11.6%` | `103.12 / 34.15 tok/s` |
| **Multi-Agent (`c=8`) Aggregate / Per-Agent** | `160.50 / 28.80 tok/s` | `139.26 / 24.26 tok/s` | `-13.2% / -15.8%` | `139.35 / 24.69 tok/s` |
| **Min `MemAvailable` / Swap Growth** | `24.31 GiB / 0.0 MiB` | `23.49 GiB / 0.0 MiB` | — | `~22–23 GiB / 0.0 MiB` |
| **GPU Temp (avg/max) & Power (avg/max)** | `53.1/58.0 °C`, `22.8/40.6 W` | `56.5/61.0 °C`, `24.0/43.6 W` | `+3.4 °C / +1.2 W` | `1,989 MHz` locked |

### Wait—Why Did Synthetic `Single-User Long (~8K)` Drop `-28.7%..-39.6%`, While Real 20K–164K Tasks Only Dropped `-4.1%`?

Whenever a benchmark row jumps out like `74.18 -> 44.84 tok/s` (`-39.6%` remote / `-28.7%` loopback), our rule is to look under the hood instead of guessing:
1. **Hardware step time barely changed (`+14.2%`):** Raw per-step verification latency (`ITL p50`) on `single_long` only increased from `47.4 ms` to `54.1 ms` (`+14.2%`).
2. **A single-prompt formatting quirk:** `spark-bench`'s `single_long` test repeats **one** synthetic code-review prompt (`HybridScheduler.step()` duplicated across 24 identical files with `--thinking off`). On that specific prompt, waking up `k=12` experts switched the answer's Markdown bullet layout, which lowered `DFlash2` draft acceptance on that one prompt from `~3.5` down to `~2.4 tok/step` *(plus a hidden `O1` kernel fallback we uncovered right afterward in V2.31—see Section 7!)*.
3. **Real long documents tell the true story (`-4.1%`):** On the ~8K `prefix_cache` workload, V2.3 ran at `63.83 tok/s` (`-10.5%`). Better yet, across **all 45 real 20K–164K long-context tasks in R2 Suite 3**, V2.3 averaged **`72.42 tok/s` vs. V2.2's `75.49 tok/s`—a difference of just `-4.1%`**—while raising long-context fact-tracking accuracy to **`44/45 (97.8%)`**!

---

## 5. Full 180-Case 4-Suite R2 Quality Audit (`V2.3 k=12` vs `V2.1/V2.2 knob_c k=8`)

Because V2.2's `DFlash2` drafter diet is 100% mathematically lossless on target model answers (`3/3` greedy SHA-256 bit-exact parity), V2.1 Gold and V2.2 Golden share the exact same `knob_c` (`k=8`) quality baseline. All cumulative wall times below are measured identically as `sum(e2e_ms)` across every single request in the 180-task real-work gauntlet.

### 5.1 Overall 180-Task Scoreboard

| Engine | Overall Pass Rate (`N=180`) | Glitches | Total Output Tokens | Median Decode (`p50`) | Cumulative Wall Time |
|---|---:|---:|---:|---:|---:|
| **Stock vLLM (`stock_gold`, `k=8`)** | `147/180 (81.67%)` | `5` | `41,407` | `40.54 tok/s` | `2,295.3 s` |
| **Surgical V2.1/V2.2 (`knob_c`, `k=8`)** | `146/180 (81.11%)` | `4` | `41,280` | `72.25 tok/s` | `1,231.8 s` |
| **Surgical V2.3 Golden (`k=12` plain)** | **`154/180 (85.56%)`** | **`3`** | **`40,011` (`-3.1%`)** | `70.00 tok/s` | `1,306.0 s` (`+6.0%`) |

- **Paired McNemar Statistical Test (`V2.2 -> V2.3`):** **`+11` tasks newly solved / `-3` regressed**, net **`+8` tasks (`+4.44 pp`)**, exact two-sided **`p = 0.0574`**. For the first time, our custom engine didn't just match official Stock vLLM's quality—it **beat Stock vLLM by `+3.89 percentage points`** while running **`1.76×` faster**!

### 5.2 Per-Suite & Key Subsuite Breakdown

| Suite / Subsuite | V2.2 (`k=8`) | V2.3 (`k=12`) | Delta | Tokens Delta | Wall Time Delta |
|---|---:|---:|---:|---:|---:|
| **Suite 1: Subagent & Structured (`N=50`)** | `28/50 (56.0%)` | **`35/50 (70.0%)`** | **`+14.0 pp`** (`+9/-2`, `p=0.0654`) | `-5.6%` | `+6.1%` (`63.0 -> 66.9 s`) |
| ↳ `1a_json_schema` | `5/15 (33.3%)` | `6/15 (40.0%)` | `+6.7 pp` (`+2/-1`) | — | — |
| ↳ `1b_ifeval_constraints` | `9/15 (60.0%)` | **`13/15 (86.7%)`** | **`+26.7 pp`** (`+4/-0`) | — | — |
| ↳ `1c_batch_classify` | `5/10 (50.0%)` | **`7/10 (70.0%)`** | **`+20.0 pp`** (`+2/-0`) | — | — |
| ↳ `1d_tool_calling` | `9/10 (90.0%)` | `9/10 (90.0%)` | `0.0 pp` (`+1/-1`) | — | — |
| **Suite 2: Daily Driver (`N=45`)** | `38/45 (84.4%)` | `38/45 (84.4%)` | `0.0 pp` (`+0/-0`) | `-7.4%` | `+1.4%` (`373.1 -> 378.4 s`) |
| **Suite 3: Long Context 20K–164K (`N=45`)** | `43/45 (95.6%)` | **`44/45 (97.8%)`** | **`+2.2 pp`** (`+1/-0`) | `+10.1%` | `+10.0%` (`668.9 -> 736.0 s`) |
| ↳ `3a_multi_update_state` | `13/15 (86.7%)` | **`14/15 (93.3%)`** | `+6.7 pp` (fixed `s3_3a_64k_11`) | — | — |
| **Suite 4: Multimodal + U0/U1 (`N=40`)** | `37/40 (92.5%)` | `37/40 (92.5%)` | `0.0 pp` (`+1/-1`, glitch `1->0`) | `-9.9%` | **`-1.7%`** (`126.8 -> 124.7 s`) |

Look at **Suite 1 (`Subagent & Structured`)** and **Suite 4 (`Multimodal`)**:
- When a background subagent has to obey strict negative constraints, exact word/paragraph counts (`1b_ifeval_constraints`: **`60.0% -> 86.7%`**, `+26.7 pp`), or multi-item batch classification (`1c_batch_classify`: **`50.0% -> 70.0%`**, `+20.0 pp`), having 4 extra specialists awake on every layer stops those frustrating "almost right, missed one rule" failures.
- On **Suite 4** (OCR charts, multi-page PDFs, MP4 video frames, and `splice/` overlay checks), V2.3 eliminated the remaining glitch (`1 -> 0`), wrote `-9.9%` more concise responses, and actually finished **`-1.7%` faster** than V2.2!

---

## 6. One-Command Switching (`k=12` Quality Default vs `k=8` Max Speed)

Because `k=12` plain needs zero model weight edits, `scripts/launch.sh` sets `NUM_EXPERTS_PER_TOK=12` by default and passes a clean HuggingFace config override to vLLM:

```text
--hf-overrides '{"text_config":{"num_experts_per_tok": 12}}'
```

Want to switch back to **V2.2's `k=8` mode** anytime for bulk non-thinking text generation or high-concurrency raw `tok/s` tests? You don't need to rebuild Docker or touch a file—just pass one environment variable:

```bash
NUM_EXPERTS_PER_TOK=8 ./scripts/launch.sh
```

---

## 7. Next Chapter: The Hidden C++ Trap That Led to Surgical V2.31 Golden (`2026-12-13`)

We thought V2.3 was finished—until **Gemini Carbon** ran a post-deployment code review and spotted something none of our accuracy tests could see!

### 7.1 What Was Quietly Hiding Under `k=12`
Back in V2, when we wrote our custom `O1` native `sm_121a` Small-M `W8A16` TensorCore MoE CUDA kernel (`kernels/moe_w8a16_sm121.cu`), we assumed `Qwen4-35B-A3B` would *always* use `8` experts. So the C++ kernel hardcoded `kTopK = 8` (including a `sorted_token_ids[...] >> 3` bit-shift and `TORCH_CHECK(topk_ids.size(1) == 8)`). When V2.3 raised `k` to `12`, `O1` threw a C++ `RuntimeError`—and our Python safety net caught it and **silently fell back** to generic `Fp8MoeBackend.TRITON` (`W8A8`)! On top of that, `QWEN4_O1_MAX_M` had been left at `1`, meaning `DFlash2`'s 7-word verification batches (`M=8, 16, 20` across `c=1..4`) were running on Triton too.

### 7.2 How Surgical V2.31 Golden Fixed It (`qwen4-surgical-v2.31:golden`)
1. **Generalized `O1` (`kernels/moe_w8a16_sm121.cu` & `.py`) to `top_k = 1..16`:** Added compile-time unrolled template specializations for `top_k in {8, 12, 16}` + a generic `1..16` path, expanded static scratch to `MAX_TOP_K = 16`, and added a clean `1 <= top_k <= 16` guard in `hooks/qwen4_site_hooks.py`. Verified **100% bit-exact** (`max_diff = 0.0`) vs. V2.2 at `k=8` (`M=1..255`), `cos = 0.999990` vs. FP32 at `k=12`, and passing all `I8` + `I12` GPU safety/fuzz tests.
2. **Raised `QWEN4_O1_MAX_M` from `1` to `20`:** Cold-L2 (64 MiB flush) CUDA-Graph silicon microbenchmarks at `top_k = 12` proved `O1 W8A16` beats `Triton FP8` across every speculative batch size (`M=1`: `-2.15 ms/step`, `M=8` [`c=1`]: **`-3.10 ms/step`**, `M=16` [`c=2`]: **`-4.26 ms/step`**, `M=20` [`c=4`]: **`-4.09 ms/step`**).
3. **Tested & Rejected All-FP8 Drafter (`CandB` vs `CandA`):** Switching `DFlash2` `mlp/fc` from `nvfp4_weight_only` to `fp8_per_block` (`CandB`) slowed down `code_py` (`100.88 -> 88.48 tok/s`), `thinking_low` (`97.15 -> 93.37 tok/s`), and `spark-bench` composite (`100.0 -> 99.1`), so V2.31 retains V2.2's faster `nvfp4_weight_only` MLP/fc + `fp8_per_block` attention drafter (`CandA`).

### 7.3 V2.31 vs V2.3 Speed Clawback Summary (`1,989 MHz` locked)

| Metric | V2.3 (`k=12`, `O1` fallback) | **V2.31 Golden (`k=12`, `O1` `MAX_M=20`)** | Delta (`V2.31` vs `V2.3`) | V2.31 CandB (All-FP8 Drafter) |
|---|---:|---:|---:|---:|
| **`spark-bench` 50/50 Score (V2.3 = 100)** | `100.0` *(87.3 vs V2.2)* | **`102.8`** *(89.8 vs V2.2)* | **`+2.8%`** | `101.9` |
| **Single-User / Multi-Agent Subscores** | `100.0 / 100.0` | **`104.2 / 101.5`** | **`+4.2% / +1.5%`** | `103.5 / 100.3` |
| **Single-User Short (`c=1`) Decode / TTFT p50** | `56.52 tok/s` / `202.3 ms` | **`58.75 tok/s` / `189.1 ms`** | **`+3.9%` / `-6.5%`** | `58.45 tok/s` / `192.7 ms` |
| **Single-User Long (~8K, `c=1`) Decode** | `44.84 tok/s` | **`54.50 tok/s`** | **`+21.5%`** | `52.88 tok/s` |
| **Multi-Agent (`c=4` / `c=8`) Aggregate** | `109.30 / 139.26 tok/s` | **`110.49 / 141.95 tok/s`** | **`+1.1% / +1.9%`** | `111.13 / 138.00 tok/s` |
| **Loopback `prose` / `code_py` / `thinking_low` (med)** | `30.08 / 100.83 / 95.98 tok/s` | **`38.40 / 100.88 / 97.15 tok/s`** | **`+27.7% / +0.0% / +1.2%`** | `39.01 / 88.48 / 93.37 tok/s` |
| **Greedy SHA-256 Output Parity (`3/3`)** | Baseline (`k=12`) | **`3/3` Exact Match** | **100% Bit-Exact** | `3/3` Exact Match |

👉 **Continue to Step 9 for the full kernel detective story & silicon microbenchmarks:** **[Surgical V2.31 Golden Tuning & Bugfix Report →](surgical-v231-tuning-report.md)**
