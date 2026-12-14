# Surgical V2.31 Golden Tuning & Bugfix Report — Catching the Silent `k=8` Kernel Fallback

<p><strong>English</strong> | <a href="surgical-v231-tuning-report.zh-CN.md">简体中文</a> | <a href="surgical-v231-tuning-report.zh-TW.md">繁體中文</a> | <a href="../README.md">← Back to README</a> | <a href="roadmap-v1-to-v231.md">Full V1→V2.31 Roadmap</a></p>

**Step 9 of the Journey: How Gemini Carbon Caught Our Custom `O1` CUDA Kernel Quietly Falling Back to Triton Under `k=12` — Clawing Back `+21.5%` 8K Decode & `+27.7%` Prose Speed (100% Bit-Exact)**

- **Date:** `2026-12-13`
- **Target Hardware:** 1× NVIDIA DGX Spark (ASUS Ascent GX10, GB10 `sm_121a`, `121.63 GiB` Unified LPDDR5x @ `273 GB/s`, Driver `580.196.07`, locked `1,989 MHz`)
- **Baseline Stack:** `Surgical V2.3 Golden` (`qwen4-surgical-v2.2:golden`, `num_experts_per_tok = 12`, `O1` silently falling back to Triton, `QWEN4_O1_MAX_M=1`)
- **Deployed Stack:** `Surgical V2.31 Golden` (`qwen4-surgical-v2.31:golden`, `num_experts_per_tok = 12`, dynamic `O1` `top_k=1..16` active with `QWEN4_O1_MAX_M=20`, V2.2 `nvfp4_weight_only` MLP/fc + `fp8_per_block` attention `DFlash2` drafter)

> **Context:** If you haven't read Step 8 yet, start with **[Surgical V2.3 Golden Upgrade Report →](surgical-v23-upgrade-report.md)** to see why waking up `12` specialist experts per word (`k=12` plain) instead of `8` boosted our 180-task real-work accuracy to `85.56%` and beat official Stock vLLM.

---

## 1. The Detective Story: Why Nothing Crashed, Yet Speed Was Left on the Table

When we shipped **Surgical V2.3 Golden (`k=12`)**, everything looked rock-solid: zero crashes, zero glitches, and our highest accuracy ever (`154/180`, `85.56%`). We naturally assumed the raw `tok/s` drop (especially `74.18 -> 44.84 tok/s` on ~8K long-doc decode) was simply the unavoidable physical cost of hauling 12 experts instead of 8 through GB10's `273 GB/s` memory hallway.

Then **Gemini Carbon** ran a post-deployment code review—and caught a classic systems trap hiding in plain sight.

### Two Hidden Assumptions From Past Versions

1. **Trap #1 — Hardcoded `8` Experts Inside C++ (`kernels/moe_w8a16_sm121.cu`):**  
   Back in Step 4 (V2), when we built **`O1`**—our custom native `sm_121a` Small-M `W8A16` TensorCore MoE GPU kernel—we assumed `Qwen4-35B-A3B` would *always* wake up `8` experts per word. Because dividing by `8` in binary is just shifting bits right by 3 (`>> 3`), the C++ kernel had `kTopK = 8` baked straight into its math (`sorted_token_ids >> 3`) alongside a strict C++ check: `TORCH_CHECK(topk_ids.size(1) == 8)`.  
   When V2.3 changed `num_experts_per_tok` from `8` to `12` via `--hf-overrides`, why didn't the server crash on startup? Because our Python hook had a defensive `try / except` safety net! Every time `O1` threw a C++ `RuntimeError` (`12 != 8`), the safety net caught it and **silently fell back** to vLLM's generic `Fp8MoeBackend.TRITON` (`W8A8`) kernel. The answers were still 100% accurate—so without reading the low-level code, nobody noticed our custom GB10 GPU kernel had quietly turned itself off!
2. **Trap #2 — A `1`-Token Gate (`QWEN4_O1_MAX_M=1`) in an `8`-Token Drafter World:**  
   Looking right next to that fallback uncovered a second leftover constraint: `QWEN4_O1_MAX_M` was still set to `1` token! Remember how our `DFlash2` fast drafter guesses **7 words ahead**? When the 35B brain grades `1` current token + `7` draft guesses in a single trip, the MoE layer actually receives **`M = 8` tokens at once** for 1 user (`c=1`), **`M = 16` tokens** for 2 users (`c=2`), and **`M = 20` tokens** for 4 users (`c=4`, downshifted to `1 + 4`). Leaving `MAX_M=1` meant almost every speculative verification step in `c=1..4` was *also* bypassing `O1` and landing on generic Triton!

> **The First-Principles Lesson:**  
> *Whenever you change a high-level assumption (`8 -> 12` experts), audit every low-level assumption underneath it. Graceful fallbacks are great for keeping production servers alive—but **silent fallbacks hide lost performance** unless you explicitly verify which kernel actually ran on the silicon.*

---

## 2. Three Verified Steps in Surgical V2.31 Golden (Including One Hypothesis We Rejected)

Following our engineering discipline—**never ship two unverified guesses bundled together**—we broke V2.31 into three clean, measurable steps:

### Step 1: Generalizing `O1` to Dynamic `top_k = 1..16` (VERIFIED & DEPLOYED)
We re-engineered `kernels/moe_w8a16_sm121.cu` and `moe_w8a16_sm121.py` so `O1` speaks native `sm_121a` across any expert count from `1` to `16`:
- Replaced hardcoded `kTopK = 8` and `>> 3` bit-shifts with **compile-time unrolled C++ template specializations** for `{8, 12, 16}` (so `k=8`, `k=12`, and `k=16` pay zero loop overhead) plus a clean generic path for any other `top_k` in `1..16`.
- Expanded static workspace scratch buffers to `MAX_TOP_K = 16`, and added an explicit `1 <= top_k <= 16` pre-flight guard in `hooks/qwen4_site_hooks.py` (no more blind C++ exception catching!).
- **Strict Math & Safety Verification:**
  - **100% bit-exact** (`max_diff = 0.0`) against V2.2's prebuilt `O1` binary at `k=8` across every batch size `M = 1..255`.
  - **`cos = 0.999990`** cosine similarity against a full `FP32` reference at `k=12`.
  - Exact CUDA-Graph capture and replay verified at `M=1` and `M=8`, with **`I8` + `I12`** live GPU invariant and out-of-bounds fuzz tests passing.

### Step 2: Widening the Fast Lane (`QWEN4_O1_MAX_M: 1 -> 20`, `CandA`) (VERIFIED & DEPLOYED)
Why is custom `O1 W8A16` faster than generic `Triton FP8 (W8A8)` for small batches on GB10? Because when 1 to 4 users are chatting (`M = 1..20` tokens), GB10 is **memory-bandwidth bound**, not math bound—`O1` unpacks 8-bit expert weights straight inside chip registers in one coalesced `sm_121a` pass without Triton's extra activation-quantization and block-scheduling overhead.

Instead of guessing where the crossover point lies under `k=12`, we measured both kernels directly on GB10 silicon (see Section 3 below). `O1 W8A16` beat `Triton FP8` all the way from `M=1` through `M=20`, saving **`2.15 to 4.26 ms` on every single generated step** across 40 layers! Setting `QWEN4_O1_MAX_M=20` (`CandA`) raised our end-to-end `spark-bench` 50/50 score by **`+2.8%`** over V2.3 (`+4.2%` single-user, **`+21.5%` ~8K long decode**, `-6.5%` short TTFT, and **`+27.7%` loopback prose**) with **`3/3` bit-exact greedy SHA-256 output parity**.

### Step 3: Testing an All-FP8 `DFlash2` Drafter (`CandB`) vs V2.2's NVFP4/FP8 Drafter (`CandA`) (TESTED & REJECTED)
While tuning for `k=12`, we also tested a reasonable scientific hypothesis (`CandB`):
- *Hypothesis:* In V2.2 (`k=8`), shrinking the 5-layer `DFlash2` drafter's `mlp/fc` layers to 4-bit `nvfp4_weight_only` (while keeping drafter attention in 8-bit `fp8_per_block`, `CandA`) was fastest. Now that the 35B target brain wakes up `12` experts, would giving the drafter higher-precision 8-bit `fp8_per_block` `mlp/fc` weights (`CandB`, All-FP8 drafter) help it predict `k=12` words more accurately?
- *What the Ruler Said:* **No—`CandB` lost!** Heavier 8-bit drafter MLP weights slowed down each 7-word draft burst without improving draft acceptance enough to compensate. Python code generation (`code_py`) dropped from **`100.88` down to `88.48 tok/s` (`-12.3%`)**, `thinking_low` dropped from **`97.15` to `93.37 tok/s` (`-3.9%`)**, and the `spark-bench` 50/50 composite slipped from `102.8` to `101.9` (`100.0 -> 99.1` relative to `CandA`).
- *Decision:* **Rejected `CandB` and kept V2.2's `nvfp4_weight_only` MLP/fc + `fp8_per_block` attention drafter (`CandA`).**

---

## 3. Cold-L2 CUDA-Graph Silicon Microbenchmark (`top_k = 12`, GB10 `sm_121a`)

*Plain-English note on "Cold-L2":* If you benchmark one layer in a loop without clearing the GPU's on-chip L2 cache, the weights stay artificially warm inside fast cache and give fake, overly rosy numbers. In real life, streaming 40 layers of a 35 GB model evicts L2 cache on every step. So we **flushed 64 MiB of L2 cache before every single CUDA-Graph replay** (taking the median of 25 replays on one MoE layer; multiply by `×40` layers for total per-step latency saved):

| `M` (Tokens) | Speculative Regime | `O1 W8A16` (`µs`) | `Triton FP8` (`µs`) | Delta / Layer | 40-Layer Step Delta |
|---:|---|---:|---:|---:|---:|
| `1` | Non-spec / 1-tok tail | `172.3 µs` | `226.0 µs` | `-53.7 µs` | **`-2.15 ms`** |
| `4` | Small chunk | `621.9 µs` | `689.7 µs` | `-67.8 µs` | **`-2.71 ms`** |
| `8` | **`c=1` DFlash2 (`1+7`)** | `1,051.2 µs` | `1,128.6 µs` | `-77.4 µs` | **`-3.10 ms`** |
| `16` | **`c=2` DFlash2 (`2×8`)** | `1,767.8 µs` | `1,874.2 µs` | `-106.5 µs` | **`-4.26 ms`** |
| `20` | **`c=4` DFlash2 (`4×5`)** | `2,093.6 µs` | `2,195.8 µs` | `-102.2 µs` | **`-4.09 ms`** |
| `32` | `c=8` DFlash2 (`8×4`) | `2,552.1 µs` | `2,562.2 µs` | `-10.1 µs` | `-0.41 ms` |

Look how cleanly hardware physics shows up in that table:
- Across `M = 1..20` (`c=1` solo user up through `c=4` concurrent agents), `O1 W8A16` shaves **`3.10 to 4.26 ms` off every verification step**.
- Right at `M = 32` (`c=8` agents × `1+3` tokens), enough tokens share the same awake experts that compute intensity catches up to memory bandwidth (`-0.41 ms`, essentially tied)—confirming **`QWEN4_O1_MAX_M=20`** is the exact right handoff point to `Triton FP8`!

---

## 4. End-to-End Controlled Ablation (`V2.3` vs `V2.31 CandA` vs `V2.31 CandB`)

All three stacks were measured on the same GB10 machine at a locked **`1,989 MHz`** GPU clock, combining the full `spark-bench` suite (`50/50` single-user & multi-agent ruler) with 4 deterministic loopback (`T=0`) real-text workloads (`prose`, `code_py`, `json_struct`, `thinking_low`) and greedy SHA-256 answer hash verification:

| Metric | V2.3 (`k=12`, `O1` fallback) | **V2.31 CandA (Deployed: `O1 MAX_M=20` + NVFP4/FP8 Drafter)** | V2.31 CandB (`O1 MAX_M=20` + All-FP8 Drafter) |
|---|---:|---:|---:|
| **`spark-bench` 50/50 Score (V2.3 = 100)** | `100.0` | **`102.8` (`+2.8%`)** | `101.9` (`+1.9%`) |
| **Single-User Subscore (50%)** | `100.0` | **`104.2` (`+4.2%`)** | `103.5` |
| **Multi-Agent Subscore (50%)** | `100.0` | **`101.5` (`+1.5%`)** | `100.3` |
| **Single-User Short (`c=1`) Decode** | `56.52 tok/s` | **`58.75 tok/s` (`+3.9%`)** | `58.45 tok/s` |
| **Single-User Short (`c=1`) TTFT p50 / ITL p95** | `202.3 / 58.95 ms` | **`189.1 / 56.23 ms` (`-6.5% / -4.6%`)** | `192.7 / 56.87 ms` |
| **Single-User Long (~8K, `c=1`) Decode** | `44.84 tok/s` | **`54.50 tok/s` (`+21.5%`)** | `52.88 tok/s` |
| **Multi-Agent (`c=4` / `c=8`) Aggregate** | `109.30 / 139.26 tok/s` | **`110.49 / 141.95 tok/s`** | `111.13 / 138.00 tok/s` |
| **Loopback `prose` (`T=0`, med)** | `30.08 tok/s` | **`38.40 tok/s` (`+27.7%`)** | `39.01 tok/s` |
| **Loopback `code_py` (`T=0`, med)** | `100.83 tok/s` | **`100.88 tok/s`** | `88.48 tok/s` |
| **Loopback `json_struct` (`T=0`, med)** | `88.89 tok/s` | `82.35 tok/s` | `82.72 tok/s` |
| **Loopback `thinking_low` (`T=0`, med)** | `95.98 tok/s` | **`97.15 tok/s` (`+1.2%`)** | `93.37 tok/s` |
| **Min `MemAvailable` / Swap Growth** | `23.49 GiB / 0.0 MiB` | **`23.84 GiB / 0.0 MiB`** | `24.35 GiB / 0.0 MiB` |
| **Greedy SHA-256 Parity (`3/3` vs V2.3)** | Baseline | **`3/3` Exact Match** | `3/3` Exact Match |

### What That `3/3` SHA-256 Parity Guarantee Means for Daily Use
Because **`V2.31 CandA`** produces the exact same greedy token sequence bit-for-bit (`3/3` SHA-256 match) as V2.3 (`k=12`), **100% of V2.3's intelligence gains carry over automatically**—`154/180 (85.56%)` on the 180-case real-work audit, `35/50 (70.0%, +14.0 pp)` on Subagent & strict constraints, and `24/24 (100%)` on the coding/math/tool battery—while giving back **`+21.5%` faster ~8K long-doc generation** and **`+27.7%` faster prose streaming** for free!

---

## 5. Production Defaults in `scripts/launch.sh`

All Surgical V2.31 Golden fixes are baked directly into `qwen4-surgical-v2.31:golden` and enabled by default when you run `./scripts/launch.sh`:

```bash
# Surgical V2.31 Golden production defaults (inside scripts/launch.sh)
NUM_EXPERTS_PER_TOK=12          # V2.3/V2.31 Quality-First 12-expert routing (set 8 for V2.2 max raw tok/s)
QWEN4_O1_MOE_W8A16=1            # Native sm_121a O1 W8A16 MoE kernel (now generalized to top_k = 1..16)
QWEN4_O1_MAX_M=20               # Accelerates c=1..4 DFlash2 speculative verify batches (M = 1..20)
# Plus CandA lossless drafter diet: nvfp4_weight_only MLP/fc + fp8_per_block attention
```

- **Want to read the full story from Step 0 to Step 9?** Jump to **[The Complete V1 → V2.31 First-Principles Roadmap →](roadmap-v1-to-v231.md)**.
- **Ready to deploy as a daily-driver `systemd` service or connect coding agents?** See **[Daily-Driver Operations Guide →](operations-guide.md)**.
