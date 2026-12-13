# Qwen4-35B-A3B-FP8 on NVIDIA DGX Spark — Surgical V2.31 Golden Bugfix & Benchmark Report

<p><a href="../README.md">← Back to README</a></p>

**Dynamic Top-K (`1..16`) `O1` `sm_121a` W8A16 MoE Generalization (`QWEN4_O1_MAX_M=20`) & DFlash2 All-FP8 Drafter A/B Audit**

- **Date:** `2026-12-13`
- **Target Hardware:** 1× NVIDIA DGX Spark (ASUS Ascent GX10, GB10 `sm_121a`, 121.63 GiB Unified LPDDR5x @ 273 GB/s, Driver `580.196.07`, locked `1,989 MHz`)
- **Baseline Stack:** `Surgical V2.3 Golden` (`qwen4-surgical-v2.2:golden`, `num_experts_per_tok = 12`, `O1` falling back to Triton, `QWEN4_O1_MAX_M=1`)
- **Deployed Stack:** `Surgical V2.31 Golden` (`qwen4-surgical-v2.31:golden`, `num_experts_per_tok = 12`, `O1` `top_k=1..16` active with `QWEN4_O1_MAX_M=20`, V2.2 `nvfp4_weight_only` MLP/fc + `fp8_per_block` attention DFlash2 drafter)

---

## 1. Executive Summary

A post-deployment audit of `Surgical V2.3 Golden` (`num_experts_per_tok = 12`) identified that `O1` (`kernels/moe_w8a16_sm121.cu`) hardcoded `kTopK = 8` (`sorted_token_ids >> 3` and `TORCH_CHECK(topk_ids.size(1) == 8)`), throwing a C++ `RuntimeError` under `k=12` and silently falling back to `Fp8MoeBackend.TRITON` (`W8A8`). In addition, `QWEN4_O1_MAX_M=1` left DFlash2 speculative verification (`M=8` at `c=1`, `M=16` at `c=2`, `M=20` at `c=4`) running on Triton.

**Surgical V2.31 Golden** delivers three verified updates:
1. **Generalized `O1` (`kernels/moe_w8a16_sm121.cu` & `.py`) to `top_k = 1..16` + Guarded `hooks/qwen4_site_hooks.py`:** **VERIFIED & DEPLOYED.** 100% bit-exact (`max_diff = 0.0`) vs. V2.2 prebuilt `O1` at `k=8` across `M=1..255`, `cos = 0.999990` vs. FP32 reference at `k=12`, CUDA-graph capture/replay exact at `M=1` & `M=8`, and `I8` + `I12` GPU invariant & OOB bounds-fuzz tests passing.
2. **Raised `QWEN4_O1_MAX_M` from `1` to `20` (`CandA`):** **VERIFIED & DEPLOYED.** Cold-L2 CUDA-Graph microbenchmarks at `k=12` proved `O1 W8A16` beats `Triton FP8` across `M=1..20` by **`-2.15 to -4.26 ms/step`**. End-to-end on GB10, `CandA` raised the `spark-bench` 50/50 composite score by **`+2.8%`** over V2.3 (`+4.2%` single-user, `+21.5%` 8K decode, `-6.5%` short TTFT, `+27.7%` loopback prose) with **`3/3` bit-exact greedy SHA-256 parity**.
3. **DFlash2 All-FP8 Drafter (`CandB`, `mlp/fc: fp8_per_block`) vs. V2.2 NVFP4/FP8 (`CandA`):** **TESTED & REJECTED (`CandA` retained).** At `k=12`, switching the 5-layer DFlash2 MLP/fc from 4-bit `nvfp4_weight_only` to 8-bit `fp8_per_block` regressed `code_py` (`100.88 -> 88.48 tok/s`, `-12.3%`), `thinking_low` (`97.15 -> 93.37 tok/s`, `-3.9%`), and `spark-bench` composite (`100.0 -> 99.1`).

---

## 2. Cold-L2 CUDA-Graph Silicon Microbenchmark (`top_k = 12`, GB10 `sm_121a`)

64 MiB L2 flush before each replay, median of 25 replays, single MoE layer (`×40` layers = per-step MoE latency delta):

| `M` (Tokens) | Speculative Regime | `O1 W8A16` (`µs`) | `Triton FP8` (`µs`) | Delta / Layer | 40-Layer Step Delta |
|---:|---|---:|---:|---:|---:|
| `1` | Non-spec / 1-tok tail | `172.3 µs` | `226.0 µs` | `-53.7 µs` | **`-2.15 ms`** |
| `4` | Small chunk | `621.9 µs` | `689.7 µs` | `-67.8 µs` | **`-2.71 ms`** |
| `8` | **`c=1` DFlash2 (`1+7`)** | `1,051.2 µs` | `1,128.6 µs` | `-77.4 µs` | **`-3.10 ms`** |
| `16` | **`c=2` DFlash2 (`2×8`)** | `1,767.8 µs` | `1,874.2 µs` | `-106.5 µs` | **`-4.26 ms`** |
| `20` | **`c=4` DFlash2 (`4×5`)** | `2,093.6 µs` | `2,195.8 µs` | `-102.2 µs` | **`-4.09 ms`** |
| `32` | `c=8` DFlash2 (`8×4`) | `2,552.1 µs` | `2,562.2 µs` | `-10.1 µs` | `-0.41 ms` |

---

## 3. End-to-End Controlled Ablation (`1,989 MHz` locked)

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
