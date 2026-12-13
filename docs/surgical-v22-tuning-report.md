# Qwen4-35B-A3B-FP8 on NVIDIA DGX Spark — Surgical V2.2 Tuning Report

<p><a href="../README.md">← Back to README</a> | <a href="surgical-v23-upgrade-report.md">Surgical V2.3 Upgrade Report →</a></p>

**Cortex-X925 CPU Pinning & Lossless DFlash2 Draft-Body Online Quantization**

- **Date:** `2026-12-11`
- **Target Hardware:** 1× NVIDIA DGX Spark (ASUS Ascent GX10, GB10 `sm_121a`, 121.63 GiB Unified LPDDR5x Memory, Driver `580.196.07`, CUDA `13.0`, locked `1,989 MHz`)
- **Baseline Stack:** `Surgical V2.1 Golden` (`qwen4-surgical-v2.1:golden`)
- **Deployed Stack:** `Surgical V2.2 Golden` (`qwen4-surgical-v2.2:golden`, adding `patches/0011-dflash2-draft-quantization-config.patch`)
- **Target Model:** `Qwen/Qwen4-35B-A3B-FP8` (Full BF16 dense + BF16 `lm_head`, `O1` `sm_121a` W8A16 MoE, `T2-2` prefill MoE, `O6` `sm_121a` DFlash2 fused context KV, `PLE` `O_DIRECT` AIO, 1M context)
- **Draft Model:** `RadixArk/Qwen4-35B-A3B-Dflash2` (753.71 MiB BF16, `k=7`, dynamic batch schedule `[[1,2,7],[3,4,4],[5,256,3]]`)

---

## 1. Executive Summary

We audited four public single-Spark `Qwen4-35B-A3B` optimizations against `Surgical V2.1 Golden`, strictly separating **100% target-lossless runtime optimizations** from lossy 4-bit target-weight quantization:

1. **Cortex-X925 Big-Core CPU Pinning (`--cpuset-cpus="5-9,15-19"`):** **VERIFIED & DEPLOYED.** Live thread inspection proved Linux EAS parked `VLLM::EngineCore`, `vllm`, and `vllm-rs` on the 2.81 GHz Cortex-A725 efficiency cores (`0-4,10-14`). Pinning to the ten 3.90 GHz Cortex-X925 cores yielded **+4.6% single-user short decode** (`64.02 -> 66.99 tok/s`) and **-6.5% warm 8K TTFT** (`206.04 -> 192.67 ms`).
2. **DFlash2 Draft-Body Online Quantization (`0011-dflash2-draft-quantization-config.patch`):** **VERIFIED & DEPLOYED.** Quantizing the 5-layer DFlash2 drafter body at load time (`400 MiB` `mlp/fc -> nvfp4_weight_only` via `MarlinNvFp4LinearKernel`, `90 MiB` `self_attn -> fp8_per_block` via `DeepGemmFp8BlockScaledMMKernel`) reduced L2-cold `M=8` draft linear execution from **2.311 ms to 0.857 ms** (**-1.454 ms/round**), pushed end-to-end `spark-bench` `single_short` decode to **68.22 tok/s (+6.6%)**, `single_long` (8K) decode to **74.18 tok/s (+15.2%)**, raised the 50/50 composite score to **102.4**, and freed **+1.73 GiB** of unified RAM (`22.58 -> 24.31 GiB`) with **3/3 bit-exact SHA-256 greedy parity**.
3. **`_mbx_depth.observe` Sync Patch:** **REJECTED (Not Applicable).** Specific to a third-party fork; does not exist in `vllm/vllm-openai:qwen4`.
4. **QSA Ring `--block-size 2176` & `w5-02-split128`:** **REJECTED (Superseded / Not Applicable).** Already superseded by `0004-pr54912-qsa-ring-widening.patch` (`PACKED_BLOCK_SIZE=1024`) and full BF16 dense retention (`QWEN4_T21_HYBRID_DENSE=""`).

---

## 2. Three-Stage Controlled Ablation (`spark-bench`)

Evaluated with `spark-bench single --short-runs 5 --long-runs 3 --thinking off` at a locked `1,989 MHz` GPU clock:

| Metric | Stage 0: V2.1 Unpinned | Stage 1: + X925 CPU Pinning | Stage 2: V2.2 (+ DFlash2 Body Quant) | Total Delta (Stage 2 vs 0) |
|---|---:|---:|---:|---:|
| **Weighted 50/50 Composite Score** | `100.0` | `100.7` | **`102.4`** | **`+2.4%`** |
| **Single-User / Multi-Agent Subscores** | `100.0 / 100.0` | `103.2 / 98.2` | **`104.1 / 100.6`** | `+4.1% / +0.6%` |
| **Single-User Short (`c=1`, `n=5`) Decode** | `64.02 tok/s` | `66.99 tok/s` (`+4.6%`) | **`68.22 tok/s`** | **`+6.6%`** |
| **Single-User Short (`c=1`) TTFT p50 / ITL p95** | `177.5 / 49.99 ms` | `173.4 / 50.76 ms` | **`173.6 / 48.92 ms`** | `-2.2% / -2.1%` |
| **Single-User Long (~8K, `c=1`) Decode** | `64.42 tok/s` | `64.86 tok/s` (`+0.7%`) | **`74.18 tok/s`** | **`+15.2%`** |
| **Single-User Long (~8K, `c=1`) Prefill** | `5,632.9 tok/s` | `5,662.3 tok/s` | **`5,685.8 tok/s`** | `+0.9%` |
| **Prefix Cache (~8K) Cold / Warm TTFT** | `1,495.7 / 206.0 ms` | `1,471.3 / 192.7 ms` | **`1,481.1 / 195.7 ms`** | `-1.0% / -5.0%` |
| **Multi-Agent (`c=4` / `c=8`) Aggregate** | `118.48 / 158.61 tok/s` | `112.17 / 161.41 tok/s` | **`118.56 / 160.50 tok/s`** | `+0.1% / +1.2%` |
| **Min `MemAvailable` Under Load** | `22.58 GiB` | `22.58 GiB` | **`24.31 GiB`** | **`+1.73 GiB`** |
| **Swap Growth / Greedy Parity (`3/3`)** | `0.00 MiB` / Baseline | `0.00 MiB` / `3/3` Exact | **`0.00 MiB` / `3/3` Exact** | **100% Bit-Exact** |

---

## 3. Isolated L2-Cold CUDA-Graph Microbenchmark (`M=8`, 21 DFlash2 Linear Layers)

| Online Quantization Scheme | Dispatched GB10 (`sm_121`) Kernels | Median GPU Time | Saved vs BF16 |
|---|---|---:|---:|
| **`BF16` Baseline** | `cuBLAS` BF16 GEMM | `2,311.3 µs` | — |
| **`mlp/fc: nvfp4_weight_only` + `self_attn: BF16`** | `MarlinNvFp4LinearKernel` + `cuBLAS` | `1,034.1 µs` | `-1,277.2 µs` |
| **`mlp/fc: nvfp4_weight_only` + `self_attn: fp8_per_block` (Deployed)** | `MarlinNvFp4LinearKernel` + `DeepGemmFp8BlockScaledMMKernel` | **`857.1 µs`** | **`-1,454.2 µs`** |
| **`mlp/fc: nvfp4_weight_only` + `self_attn: fp8_per_channel`** | `MarlinNvFp4LinearKernel` + `CutlassFP8ScaledMMLinearKernel` | `840.1 µs` | `-1,471.2 µs` |
| **All 21 Layers `nvfp4_weight_only`** | `MarlinNvFp4LinearKernel` | `741.1 µs` | `-1,570.2 µs` |

> **Systemd tip:** When passing regex patterns inside `quantization_config` in a systemd unit file, use `[.]` instead of `\\.` to avoid systemd backslash unescaping.
