# Step 7 (`Surgical V2.2 Golden`) — Fast CPU Cores & Lossless Drafter Diet Report

<p><strong>English</strong> | <a href="surgical-v22-tuning-report.zh-CN.md">简体中文</a> | <a href="surgical-v22-tuning-report.zh-TW.md">繁體中文</a> | <a href="../README.md">← Back to README</a> | <a href="roadmap-v1-to-v231.md">Full V1→V2.31 Roadmap</a></p>

**`Cortex-X925` Performance-Core CPU Pinning & Lossless `DFlash2` Draft-Body Online Quantization**

- **Date:** `2026-12-11`
- **Target Hardware:** 1× NVIDIA DGX Spark (ASUS Ascent GX10, `GB10 / sm_121a`, `121.63 GiB` Unified LPDDR5x Memory, Driver `580.196.07`, CUDA `13.0`, locked `1,989 MHz` GPU clock)
- **Baseline Stack:** `Surgical V2.1 Golden` (`qwen4-surgical-v2.1:golden`)
- **Deployed Stack:** `Surgical V2.2 Golden` (`qwen4-surgical-v2.2:golden`, adding `patches/0011-dflash2-draft-quantization-config.patch`)
- **Target Model (35B Main Brain):** `Qwen/Qwen4-35B-A3B-FP8` (Full `BF16` dense spine + `BF16 lm_head`, `O1` `sm_121a` W8A16 MoE, `T2-2` prefill MoE, `O6` `sm_121a` DFlash2 fused context KV, `PLE` `O_DIRECT` AIO, `1M` context)
- **Draft Model (Fast Guesser):** `RadixArk/Qwen4-35B-A3B-Dflash2` (`753.71 MiB` `BF16` on disk, `k=7`, dynamic batch gearbox `[[1,2,7],[3,4,4],[5,256,3]]`)

---

## Why V2.2 Happened (Winning Back Speed Without Touching a Single Bit of the 35B Brain)

In Step 6 ([`Surgical V2.1 Gold`](quality-audit-report.md)), we made a principled sacrifice: we turned off lossy compression on Qwen4's 160 dense spine layers (`knob_c`), trading `12 tok/s` of raw speed to bring factual and strict-JSON regressions down to **zero**.

A few days later, open source won again. While studying community experiments—specifically **[`Djordje-Stojanovic/dgx-spark-inferencetune`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune)**—we asked a first-principles question:

> *"Can we win back speed and free up even more unified memory **without changing a single bit** of the 35B main brain's calculations?"*

Rather than blindly copy-pasting another repo's script, we isolated **four public single-Spark ideas**, strictly separating **100% target-lossless optimizations** from lossy 4-bit shortcuts on the main model. **Two survived our ruler and shipped; two were rejected.**

---

## 1. The Four Ideas We Audited (2 Kept, 2 Rejected — and Why)

### Idea 1 (KEPT ✅): Waking Up GB10's 10 Fast CPU Cores (`--cpuset-cpus="5-9,15-19"`)

**The First-Principles Physics:**  
It's easy to forget that an NVIDIA DGX Spark isn't *just* a GPU—the `GB10` superchip pairs its Blackwell GPU with a **20-core Grace ARM CPU**. Just like a modern smartphone chip has "performance" cores and "battery-saver" cores, GB10's 20 CPU cores are split into two very different teams:
- **10 Fast Performance Cores (`Cortex-X925`, cores `5-9` and `15-19`):** Run up to **`3.90 GHz`** with massive out-of-order execution engines.
- **10 Slower Efficiency Cores (`Cortex-A725`, cores `0-4` and `10-14`):** Cap out at **`2.81 GHz`** to save power on background chores.

**Why Linux Made the Wrong Choice:**  
When we inspected our live V2.1 container threads, we caught a surprise: Linux's **Energy Aware Scheduler (`EAS`)** was parking `VLLM::EngineCore`, `vllm`, and `vllm-rs` on the **slow `2.81 GHz` cores (`0-4, 10-14`)**! Why? Because an LLM serving thread dispatches a burst of GPU kernels, pauses for a millisecond waiting for the GPU to finish, and wakes up to schedule the next step. To Linux's power-saving heuristics, a thread that sleeps every millisecond looks like a "light background app" that doesn't deserve a `3.90 GHz` big core—even though every microsecond of CPU scheduling delay directly stalls the GPU between tokens!

**Measured Result:**  
Adding one Docker flag (`--cpuset-cpus="5-9,15-19"`) to lock the engine onto the ten `3.90 GHz` `Cortex-X925` cores immediately boosted single-user short chat decode by **`+4.6%`** (`64.02 → 66.99 tok/s`) and cut warm 8K first-token latency (`TTFT`) by **`-6.5%`** (`206.04 → 192.67 ms`)—for zero code complexity.

---

### Idea 2 (KEPT ✅): A Lossless Diet for *Only* the 5-Layer `DFlash2` Drafter (`0011` Patch)

**Why Shrinking the Drafter Is 100% Mathematically Lossless to the 35B Brain:**  
Wait—didn't we just learn in V2.1 that compressing layers hurts JSON accuracy?  
Yes, **when you compress the 35B main brain**! Compressing the **drafter** (`DFlash2`) works under completely different math:
- Remember how speculative decoding works: the tiny 5-layer `DFlash2` model (`753.71 MiB` in `BF16`) is just a fast assistant scribbling **7 word guesses** on a sticky note.
- The untouched **35B main brain** still grades every single guess using its full `BF16` spine. If the drafter guesses all 7 words right, awesome—you get 7 words in one trip. If the drafter stumbles on word #5, the 35B brain throws word #5 away and writes its own exact word. **The final answer is mathematically guaranteed to come from the 35B main brain's standards (`3/3` bit-exact `SHA-256` greedy parity!).**

**Respecting Our V1 Lesson (Weights vs. Memory):**  
In Step 2 (V1), we proved you must **never compress the drafter's conversation memory (`Draft KV`)**, which we kept in crisp `bfloat16`. Here in `patches/0011-dflash2-draft-quantization-config.patch`, we compressed **only the drafter's static body weights** at load time so GB10 hauls far fewer bytes through its `273 GB/s` narrow doorway on every draft round:
- `400 MiB` of drafter `mlp` & `fc` weights → compressed to 4-bit **`nvfp4_weight_only`** (dispatched via `MarlinNvFp4LinearKernel`).
- `90 MiB` of drafter `self_attn` (`qkv_proj`, `o_proj`) weights → compressed to 8-bit **`fp8_per_block`** (dispatched via `DeepGemmFp8BlockScaledMMKernel`).

**Measured Result:**  
Across all 21 linear layers of `DFlash2`, L2-cold GPU execution time at `M=8` dropped by **63%**—from **`2.311 ms` down to `0.857 ms`** (**`-1.454 ms` saved on every single 7-word draft round**). Combined with CPU pinning, end-to-end `spark-bench` short decode climbed to **`68.22 tok/s` (`+6.6%`)**, ~8K long-doc decode jumped to **`74.18 tok/s` (`+15.2%`)**, the `50/50` composite score hit **`102.4`**, and free unified RAM grew by **`+1.73 GiB`** (`22.58 → 24.31 GiB`).

---

### Idea 3 (REJECTED ❌): `_mbx_depth.observe` Sync Patch — *Not Applicable*

**Why We Rejected It:**  
In community tuning threads, people often share patch bundles mixed from different forks. Inspecting the vLLM source proved `_mbx_depth.observe` was a custom mailbox-telemetry call specific to a third-party fork—it does not exist anywhere in official `vllm/vllm-openai:qwen4`. Never apply cargo-cult patches for code paths you don't even run.

---

### Idea 4 (REJECTED ❌): QSA Ring `--block-size 2176` & `w5-02-split128` — *Superseded / Violates Quality Rule*

**Why We Rejected It:**  
1. **QSA/Mamba block sizing was already solved cleaner:** Our `0004-pr54912-qsa-ring-widening.patch` already packs 4 Mamba state checkpoints cleanly inside `PACKED_BLOCK_SIZE=1024` across the full `1M` context window with zero SSD swap.
2. **No lossy shortcuts on the 35B spine:** `w5-02-split128` belonged to a quantized target-model dense path, directly conflicting with our V2.1 `knob_c` rule (`QWEN4_T21_HYBRID_DENSE=""`) that keeps all 160 dense spine layers in full `BF16`.

---

## 2. Three-Stage Controlled Benchmark (`spark-bench`)

To prove each gain cleanly—rather than lumping everything together and guessing what worked—we ran `spark-bench single --short-runs 5 --long-runs 3 --thinking off` at a locked `1,989 MHz` GPU clock across three cumulative stages:
- **Stage 0:** `Surgical V2.1 Gold` baseline (unpinned CPU cores, `BF16` drafter body)
- **Stage 1:** Stage 0 + `Cortex-X925` big-core CPU pinning (`--cpuset-cpus="5-9,15-19"`)
- **Stage 2 (`Surgical V2.2 Golden`):** Stage 1 + `DFlash2` load-time draft-body quantization (`0011`)

| Metric | Stage 0: V2.1 Unpinned | Stage 1: + X925 CPU Pinning | Stage 2: V2.2 (+ DFlash2 Body Quant) | Total Gain (Stage 2 vs 0) |
|---|---:|---:|---:|---:|
| **Weighted 50/50 Composite Score** | `100.0` | `100.7` | **`102.4`** | **`+2.4%`** |
| **Single-User / Multi-Agent Subscores** | `100.0 / 100.0` | `103.2 / 98.2` | **`104.1 / 100.6`** | `+4.1% / +0.6%` |
| **Single-User Short (`c=1`, `n=5`) Decode** | `64.02 tok/s` | `66.99 tok/s` (`+4.6%`) | **`68.22 tok/s`** | **`+6.6%`** |
| **Single-User Short (`c=1`) TTFT p50 / ITL p95** | `177.5 / 49.99 ms` | `173.4 / 50.76 ms` | **`173.6 / 48.92 ms`** | `-2.2% / -2.1%` |
| **Single-User Long (~8K, `c=1`) Decode** | `64.42 tok/s` | `64.86 tok/s` (`+0.7%`) | **`74.18 tok/s`** | **`+15.2%`** |
| **Single-User Long (~8K, `c=1`) Prefill** | `5,632.9 tok/s` | `5,662.3 tok/s` | **`5,685.8 tok/s`** | `+0.9%` |
| **Prefix Cache (~8K) Cold / Warm TTFT** | `1,495.7 / 206.0 ms` | `1,471.3 / 192.7 ms` | **`1,481.1 / 195.7 ms`** | `-1.0% / -5.0%` |
| **Multi-Agent (`c=4` / `c=8`) Aggregate** | `118.48 / 158.61 tok/s` | `112.17 / 161.41 tok/s` | **`118.56 / 160.50 tok/s`** | `+0.1% / +1.2%` |
| **Min Free Unified RAM (`MemAvailable`)** | `22.58 GiB` | `22.58 GiB` | **`24.31 GiB`** | **`+1.73 GiB` freer** |
| **SSD Swap Growth / Greedy SHA-256 Parity (`3/3`)** | `0.00 MiB` / Baseline | `0.00 MiB` / `3/3` Exact | **`0.00 MiB` / `3/3` Exact** | **100% Bit-Exact** |

---

## 3. Under the Hood: Choosing the Exact Drafter Recipe (L2-Cold Microbenchmark)

Why did we mix **4-bit `nvfp4`** for the drafter's `mlp/fc` layers with **8-bit `fp8_per_block`** for its `self_attn` layers, instead of squeezing all 21 drafter layers down to 4-bit `nvfp4`?

Because a drafter's real-world speed equals **`(how fast it guesses 7 words) × (how many guesses the 35B brain accepts)`**!
- We measured all 21 `DFlash2` linear layers at batch size `M=8` inside an isolated **L2-cache-cold CUDA Graph** (flushing GB10's L2 cache between runs so weights genuinely travel across the `273 GB/s` memory bus, just like real inference after the giant 35B model evicts the cache):

| Drafter Online Quantization Recipe | Dispatched GB10 (`sm_121`) GPU Kernels | Median GPU Time (`M=8`) | Time Saved vs `BF16` |
|---|---|---:|---:|
| **`BF16` Baseline** *(V2.1)* | `cuBLAS` BF16 GEMM | `2,311.3 µs` | — |
| **`mlp/fc: nvfp4_weight_only` + `self_attn: BF16`** | `MarlinNvFp4LinearKernel` + `cuBLAS` | `1,034.1 µs` | `-1,277.2 µs` |
| **`mlp/fc: nvfp4_weight_only` + `self_attn: fp8_per_block` (Deployed in V2.2)** | `MarlinNvFp4LinearKernel` + `DeepGemmFp8BlockScaledMMKernel` | **`857.1 µs`** | **`-1,454.2 µs`** |
| **`mlp/fc: nvfp4_weight_only` + `self_attn: fp8_per_channel`** | `MarlinNvFp4LinearKernel` + `CutlassFP8ScaledMMLinearKernel` | `840.1 µs` | `-1,471.2 µs` |
| **All 21 Layers `nvfp4_weight_only`** | `MarlinNvFp4LinearKernel` | `741.1 µs` | `-1,570.2 µs` |

**Why the deployed `nvfp4 + fp8_per_block` hybrid won:**  
Compressing `mlp/fc` to `nvfp4` and `self_attn` to block-scaled `fp8` already captured **92.6% of the maximum possible time savings** (`-1,454.2 µs` out of `-1,570.2 µs`), while keeping the drafter's 5 attention layers sharp in 8-bit `fp8` so its 7-word guesses stay tightly aligned with the 35B brain on 8K+ long documents (`+15.2%` end-to-end 8K speedup!).

> **Operational Tip for `systemd` Users:** When putting regex targets inside `quantization_config` in a `.service` unit file (see [`operations-guide.md`](operations-guide.md)), write **`[.]`** instead of `\\.` so `systemd` never eats your backslashes.

### Where This Led Next
With `+1.73 GiB` of freshly freed unified RAM (`24.31 GiB` free!) and a `0.857 ms` lightweight drafter in our pocket, we suddenly had the memory and bandwidth headroom to ask an even bolder question in **Steps 8 & 9 ([`Surgical V2.3`](surgical-v23-upgrade-report.md) & [`V2.31 Golden`](surgical-v231-tuning-report.md))**: *What happens if we wake up **12 experts per word (`k=12`)** instead of 8?*
