# Qwen4-35B-A3B-FP8 on NVIDIA DGX Spark — Surgical V2.3 Golden Upgrade & Benchmark Report

<p><strong>English</strong> | <a href="surgical-v23-upgrade-report.zh-CN.md">简体中文</a> | <a href="../README.md">← Back to README</a></p>

**Test-Time MoE Top-K Expansion (`k=8 -> 12` Plain), EMNLP 2026 "Watch Your Norms" (`token_alpha`) A/B Audit, and Full `spark-bench` + 180-Case R2 Verification**

- **Date:** `2026-12-12` – `2026-12-13`
- **Target Hardware:** 1× NVIDIA DGX Spark (ASUS Ascent GX10, GB10 `sm_121a`, 121.63 GiB Unified LPDDR5x @ 273 GB/s, Driver `580.196.07`, locked `1,989 MHz`)
- **Baseline Stack:** `Surgical V2.2 Golden` (`qwen4-surgical-v2.2:golden`, `num_experts_per_tok = 8`, Cortex-X925 CPU pinning, online DFlash2 draft body quantization)
- **Deployed Stack:** `Surgical V2.3 Golden` (`qwen4-surgical-v2.2:golden` image unchanged + `--hf-overrides '{"text_config":{"num_experts_per_tok": 12}}'`)
- **Target Model:** `Qwen/Qwen4-35B-A3B-FP8` (256 routed experts + 1 shared expert, 40 layers, Full BF16 dense + BF16 `lm_head`, `O1` `sm_121a` W8A16 MoE, 1M context)
- **Draft Model:** `RadixArk/Qwen4-35B-A3B-Dflash2` (`k=7`, dynamic batch schedule `[[1,2,7],[3,4,4],[5,256,3]]`, online `nvfp4_weight_only` MLP/fc + `fp8_per_block` attention)

---

## 1. Executive Summary

Following December 2026 community work by **`namastex888`** (`sgl-project/sglang#57122`, PR `#57197`, Reddit `r/Qwen_AI`) — who pioneered test-time MoE Top-K expansion (`k=8 -> 16`) on `Qwen4-35B-A3B` together with a reverse application of EMNLP 2026 *"Watch Your Norms"* Eq. 4 (`token_alpha`, Ebing & Glavaš, `arXiv:2612.13386`) on an RTX PRO 6000 (GDDR7 ~1.8 TB/s) — we ran a 4-way controlled A/B audit on GB10 (`k=8` stock, `k=12` plain, `k=12 + token_alpha`, `k=16 + token_alpha`), followed by full `spark-bench` speed verification and the complete 180-case 4-suite R2 quality audit. Full credit for the test-time MoE Top-K expansion idea goes to `namastex888` and Ebing & Glavaš.

**Key Findings & Decisions:**
1. **`k=16 + Eq. 4 (token_alpha)` — REJECTED on GB10.** On unified LPDDR5x (273 GB/s vs. PRO 6000 ~1.8 TB/s GDDR7), doubling `k=8 -> 16` increased single-stream decode step latency by **+37.2%** (`44.78 -> 61.43 ms/step`), cut `B=1` throughput by **-23.5%**, degraded DFlash2 efficiency by **-6.0%**, regressed coding accuracy (`5/8 -> 4/8`), and finished **+38.6% slower** end-to-end.
2. **`k=12` Plain (No Eq. 4 Hook) — VERIFIED & DEPLOYED as Surgical V2.3 Golden.** Raising `num_experts_per_tok` from `8` to `12` via native vLLM `--hf-overrides` (zero code patch, zero image rebuild) hits the GB10 bandwidth/quality sweet spot:
   - **Full 180-Case 4-Suite R2 Quality Audit:** Pass rate jumped from **`146/180 (81.11%)`** (V2.1/V2.2 `knob_c` lossless baseline) to **`154/180 (85.56%)`** (**`+4.44 pp`**, `+11` gained / `-3` regressed, exact two-sided McNemar **`p = 0.0574`**), outperforming official `stock_gold` (`147/180`, `81.67%`). Glitches dropped from `4` to `3`.
   - **Concentrated Agent/Structured Gains (`Suite 1`):** Subagent & strict instruction-following jumped **`+14.0 pp`** (`28/50 -> 35/50`, `56.0% -> 70.0%`), led by `1b_ifeval_constraints` (**`+26.7 pp`**, `9/15 -> 13/15`) and `1c_batch_classify` (**`+20.0 pp`**, `5/10 -> 7/10`).
   - **24-Task Auto-Graded Battery:** **`20/24 (83.3%) -> 24/24 (100.0%)`**, with `-19.0%` thinking-token compression and `-7.4%` faster wall time.
   - **Speed Trade-Off (`spark-bench` vs V2.2):** Same-path remote 50/50 composite score is **`87.3`** (`90.6` on loopback; V2.2 = `100.0`), with multi-agent concurrency down `-7.8%` (`c=4`) to `-13.2%` (`c=8`). Across all 180 R2 cases, shorter outputs (`-3.1%` overall, `-7.4%` to `-9.9%` on daily/multimodal) kept total cumulative wall time only **`+6.0%`** above V2.2 (`1,231.8 s -> 1,306.0 s`) — still **1.76× faster** than stock vLLM (`2,295.3 s`).
3. **`k=4 + Eq. 4` — EXCLUDED (Not Applicable).** Weights are 100% resident in GB10's 128 GB unified memory; reducing `k` degrades quality without relieving any offload bottleneck.

---

## 2. Controlled 4-Way Top-K & `token_alpha` A/B Audit

All four variants ran on identical hardware (`NVIDIA GB10`), identical container image (`qwen4-surgical-v2.2:golden`), `temperature=0.0`, `seed=42`, `max_tokens=3072`:
- **Speed Probe:** `B=1` (3×256 tokens, `ignore_eos=True`) and `B=4` concurrent (4×256 tokens) with exact `/metrics` DFlash2 deltas.
- **24-Task Battery:** 8 Python algorithmic coding tasks (unit-test executed), 6 math tasks (CN+EN), 4 Chinese logic/constraint tasks, 6 OpenAI-schema tool-calling tasks.

| Config | B=1 Speed | B=1 Step Latency | B=4 Agg Speed | Battery Acc (/24) | Code (/8) | Math (/6) | CN (/4) | Tool (/6) | Mean Tokens | Battery Wall Time | Battery DFlash2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`k=8` stock (V2.2 Baseline)** | `50.89 tok/s` | `44.78 ms` | `134.90 tok/s` | `20/24 (83.3%)` | `5/8` | `5/6` | `4/4` | `6/6` | `584.5` | `141.34 s` | `4.603 tok/step` |
| **`k=12` plain (V2.3 Deployed)** | `44.61 tok/s` (`-12.3%`) | `52.49 ms` (`+17.2%`) | `117.26 tok/s` (`-13.1%`) | **`24/24 (100.0%)`** | **`8/8`** | **`6/6`** | **`4/4`** | **`6/6`** | **`473.6` (`-19.0%`)** | **`130.89 s` (`-7.4%`)** | **`4.796 tok/step` (`+4.2%`)** |
| **`k=12 + Eq. 4` (`token_alpha`)** | `45.11 tok/s` (`-11.4%`) | `54.74 ms` (`+22.2%`) | `104.63 tok/s` (`-22.4%`) | `23/24 (95.8%)` | `7/8` | `6/6` | `4/4` | `6/6` | `490.1` (`-16.1%`) | `147.21 s` (`+4.1%`) | `4.551 tok/step` (`-1.1%`) |
| **`k=16 + Eq. 4` (`token_alpha`)** | `38.95 tok/s` (`-23.5%`) | `61.43 ms` (`+37.2%`) | `104.63 tok/s` (`-22.4%`) | `20/24 (83.3%)` | `4/8` | `6/6` | `4/4` | `6/6` | `535.2` (`-8.4%`) | `195.87 s` (`+38.6%`) | `4.325 tok/step` (`-6.0%`) |

**Why GB10 behaves differently from RTX PRO 6000:**
- Each FP8 routed expert (`3 × 2048 × 512 × 1 B`) is `3.15 MB`. Across 40 layers with DFlash2 verifying 8 tokens/step, `k=8 -> 16` increases unique expert weight bytes per verify step by ~1.6×–1.8×, causing a `+37.2%` latency tax on 273 GB/s LPDDR5x (vs. `+5.4%` on 1.8 TB/s GDDR7).
- `k=16 + token_alpha` shifts target logits far enough from the `k=8`-trained DFlash2 drafter to cut acceptance (`4.603 -> 4.325 tok/step`), whereas `k=12` plain stays well-aligned (`4.796 tok/step`) and avoids the `~2.25 ms/step` Python router hook overhead.

---

## 3. Full `spark-bench` Speed Comparison (V2.3 vs V2.2)

Evaluated with `spark-bench single --short-runs 5 --long-runs 3 --thinking off` at locked `1,989 MHz` GPU clock, comparing V2.2 Remote E2E against both V2.3 Remote E2E (identical network/TLS/gateway path) and V2.3 Loopback (`127.0.0.1`):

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

> **Note on `Single-User Long (~8K)` (`-28.7%` / `-39.6%`) vs. Real 20K–164K Long Context (`-4.1%`):** Per-step verify latency (`ITL p50`) on `single_long` only increased by **`+14.2%`** (`47.4 -> 54.1 ms`). Because `single_long` repeats a single synthetic code-review prompt (`HybridScheduler.step()` × 24 identical files, `--thinking off`), `k=12`'s different markdown structure reduced DFlash2 draft acceptance (`~3.5 -> ~2.4 tok/step`) on that one prompt. On `prefix_cache` (~8K) V2.3 achieved `63.83 tok/s` (`-10.5%`), and across all **45 real 20K–164K tasks in R2 Suite 3**, V2.3 averaged **`72.42 tok/s` vs. V2.2's `75.49 tok/s` (`-4.1%`)** while raising accuracy to **`44/45 (97.8%)`**.

---

## 4. Full 180-Case 4-Suite R2 Quality Audit (`V2.3 k=12` vs `V2.1/V2.2 knob_c k=8`)

Because V2.2's DFlash2 draft quantization is mathematically lossless on target outputs (`3/3` greedy SHA-256 parity), V2.1 and V2.2 share the exact `knob_c` (`k=8`) target quality baseline. Cumulative wall times are computed identically as `sum(e2e_ms)` across all 180 cases.

### 4.1 Overall Summary

| Engine | Overall Pass Rate (`N=180`) | Glitches | Total Output Tokens | Median Decode (`p50`) | Cumulative Wall Time |
|---|---:|---:|---:|---:|---:|
| **Stock vLLM (`stock_gold`, `k=8`)** | `147/180 (81.67%)` | `5` | `41,407` | `40.54 tok/s` | `2,295.3 s` |
| **Surgical V2.1/V2.2 (`knob_c`, `k=8`)** | `146/180 (81.11%)` | `4` | `41,280` | `72.25 tok/s` | `1,231.8 s` |
| **Surgical V2.3 Golden (`k=12` plain)** | **`154/180 (85.56%)`** | **`3`** | **`40,011` (`-3.1%`)** | `70.00 tok/s` | `1,306.0 s` (`+6.0%`) |

- **Paired McNemar Test (V2.2 -> V2.3):** **`+11` gained / `-3` regressed**, net **`+8` cases (`+4.44 pp`)**, exact two-sided **`p = 0.0574`**.

### 4.2 Per-Suite & Key Subsuite Breakdown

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

---

## 5. Configuration & Switching (`V2.3 k=12` vs `V2.2 k=8`)

`scripts/launch.sh` defaults to `NUM_EXPERTS_PER_TOK=12` (Surgical V2.3 Golden), passing:

```text
--hf-overrides '{"text_config":{"num_experts_per_tok": 12}}'
```

To run **Surgical V2.2 Golden (`k=8`)** for maximum raw throughput (e.g., bulk non-thinking generation or high-concurrency stress tests), no image rebuild is needed:

```bash
NUM_EXPERTS_PER_TOK=8 ./scripts/launch.sh
```

---

## 6. Surgical V2.31 Bugfix & `O1` `top_k = 1..16` Generalization (`2026-12-13`)

### 6.1 Root Cause Fixed
In V2.3 (`k=12`), `kernels/moe_w8a16_sm121.cu` (`O1` native `sm_121a` Small-M W8A16 TensorCore MoE) hardcoded `kTopK = 8` (including `sorted_token_ids[...] >> 3` and `TORCH_CHECK(topk_ids.size(1) == 8)`), causing `O1` to throw a C++ `RuntimeError` and silently fall back to `Fp8MoeBackend.TRITON` (`W8A8`). In addition, `QWEN4_O1_MAX_M` defaulted to `1`, leaving `c=1..4` DFlash2 speculative verification (`M=8, 16, 20`) on Triton.

### 6.2 Surgical V2.31 Changes (`qwen4-surgical-v2.31:golden`)
1. **Generalized `O1` (`kernels/moe_w8a16_sm121.cu` & `.py`) to `top_k = 1..16`:** Unrolled compile-time template specializations for `top_k in {8, 12, 16}` + generic `1..16` path, static scratch sized to `MAX_TOP_K = 16`, and explicit `1 <= top_k <= 16` guard in `hooks/qwen4_site_hooks.py`. Verified **100% bit-exact** (`max_diff = 0.0`) against V2.2 prebuilt `O1` at `k=8` across `M=1..255`, `cos = 0.999990` against FP32 reference at `k=12`, and full `I8` + `I12` GPU invariant & bounds-fuzz pass.
2. **Raised `QWEN4_O1_MAX_M` from `1` to `20`:** Cold-L2 (64 MiB flush) CUDA-Graph silicon microbenchmarks at `top_k = 12` showed `O1 W8A16` beats `Triton FP8` across every speculative batch size (`M=1`: `-2.15 ms/step`, `M=8` [`c=1`]: **`-3.10 ms/step`**, `M=16` [`c=2`]: **`-4.26 ms/step`**, `M=20` [`c=4`]: **`-4.09 ms/step`**).
3. **Audited DFlash2 All-FP8 (`CandB`) vs. V2.2 NVFP4/FP8 (`CandA`) at `k=12`:** Switching DFlash2 `mlp/fc` from `nvfp4_weight_only` to `fp8_per_block` (`CandB`) reduced `code_py` (`100.88 -> 88.48 tok/s`), `thinking_low` (`97.15 -> 93.37 tok/s`), and `spark-bench` composite (`100.0 -> 99.1`). V2.31 therefore retains V2.2's `nvfp4_weight_only` MLP/fc + `fp8_per_block` attention drafter config (`CandA`).

### 6.3 End-to-End `spark-bench` & 4-Workload Verification (`V2.31` vs `V2.3`, `1,989 MHz` locked)

| Metric | V2.3 (`k=12`, `O1` fallback) | **V2.31 Golden (`k=12`, `O1` `MAX_M=20`)** | Delta (`V2.31` vs `V2.3`) | V2.31 CandB (All-FP8 Drafter) |
|---|---:|---:|---:|---:|
| **`spark-bench` 50/50 Score (V2.3 = 100)** | `100.0` *(87.3 vs V2.2)* | **`102.8`** *(89.8 vs V2.2)* | **`+2.8%`** | `101.9` |
| **Single-User / Multi-Agent Subscores** | `100.0 / 100.0` | **`104.2 / 101.5`** | **`+4.2% / +1.5%`** | `103.5 / 100.3` |
| **Single-User Short (`c=1`) Decode / TTFT p50** | `56.52 tok/s` / `202.3 ms` | **`58.75 tok/s` / `189.1 ms`** | **`+3.9%` / `-6.5%`** | `58.45 tok/s` / `192.7 ms` |
| **Single-User Long (~8K, `c=1`) Decode** | `44.84 tok/s` | **`54.50 tok/s`** | **`+21.5%`** | `52.88 tok/s` |
| **Multi-Agent (`c=4` / `c=8`) Aggregate** | `109.30 / 139.26 tok/s` | **`110.49 / 141.95 tok/s`** | **`+1.1% / +1.9%`** | `111.13 / 138.00 tok/s` |
| **Loopback `prose` / `code_py` / `thinking_low` (med)** | `30.08 / 100.83 / 95.98 tok/s` | **`38.40 / 100.88 / 97.15 tok/s`** | **`+27.7% / +0.0% / +1.2%`** | `39.01 / 88.48 / 93.37 tok/s` |
| **Greedy SHA-256 Output Parity (`3/3`)** | Baseline (`k=12`) | **`3/3` Exact Match** | **100% Bit-Exact** | `3/3` Exact Match |
