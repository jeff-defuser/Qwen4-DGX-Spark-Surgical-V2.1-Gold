# Qwen4 DGX Spark Surgical V2.31 Golden

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-Surgical%20V2.31%20Golden-goldenrod.svg" alt="Version: Surgical V2.31 Golden">
  <img src="https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: NVIDIA DGX Spark GB10">
  <img src="https://img.shields.io/badge/Model-Qwen4--35B--A3B--FP8-purple.svg" alt="Model: Qwen4-35B-A3B-FP8">
  <img src="https://img.shields.io/badge/Context-1M%20Tokens%20(3.78x%20KV)-orange.svg" alt="Context: 1M Tokens">
</p>

**Quality-First, 100% Apache-2.0 / MIT serving stack, native `sm_121a` CUDA/C11 kernels, Z3 formal invariant proofs, optional BF16 attention splice, and KL/quality benchmark suite for running [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on 1× NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB Unified Memory).**

Built and battle-tested on **ASUS Ascent GX10** and **MSI EdgeXpert** DGX Spark systems.

---

## Credits & Upstream Inspiration

This project builds on outstanding open-source work from the DGX Spark and vLLM communities:

- **[`sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark)** (Apache-2.0 / MIT) — Major inspiration and core foundation. Several key infrastructure tricks and kernels are borrowed or adapted from `sfxnz` (and `sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark`): `O_DIRECT` safetensors loading, 512 B `O_DIRECT` Linux AIO PLE offload with async Layer-0 overlap, CuTeDSL AOT ELF disk caching, `sm_121` FP8 prefill MoE kernel patterns, and regime-split dense/lm_head experimentation.
- **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)** (Apache-2.0) — Provides the Rank-3 bilingual EN+ZH refusal edit basis (`splice/edit_basis.safetensors`) and reference script (`splice/apply_edit_basis.py`) used by our lossless FP8-preserving `splice/` overlay builder.
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** (Apache-2.0, license officially added 2026-12-07) — DFlash2 speculative drafter used for 7-token dynamic-K speculative decoding.
- **vLLM & Upstream PR Contributors** — PRs `#71659`, `#66787`, `#71874`, `#71743`, `#54912`, `#71367`, `#66791`, `#71906`, `#71760`, plus FlashInfer and Qwen Team. Full commit-pinned attributions are documented in [`NOTICE`](NOTICE).
- **[`namastex888`](https://github.com/sgl-project/sglang/issues/57122) (`sgl-project/sglang#57122`, PR `#57197`, `r/Qwen_AI`) & Ebing & Glavaš (*"Watch Your Norms"*, EMNLP 2026, `arXiv:2612.13386`)** — Original inspiration for **Surgical V2.3 Golden**: `namastex888` pioneered test-time MoE Top-K expansion (`num_experts_per_tok`) on `Qwen4-35B-A3B` building on Ebing & Glavaš's router-norm study. Our V2.3 work audits that idea specifically on GB10's 273 GB/s unified memory + DFlash2 and adopts `k=12` plain as the verified GB10 sweet spot.
- **[`Djordje-Stojanovic/dgx-spark-inferencetune`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune)** — Inspiration for **Surgical V2.2 Golden**'s Cortex-X925 big-core CPU pinning (`--cpuset-cpus="5-9,15-19"`) and online DFlash2 draft-body quantization (`patches/0011-dflash2-draft-quantization-config.patch`).

### What's New in Surgical V2.2, V2.3 & V2.31 Golden
- **Surgical V2.31 Golden (Current Default — `qwen4-surgical-v2.31:golden`, `QWEN4_O1_MAX_M=20`):** Fixes `O1` (`kernels/moe_w8a16_sm121.cu`) silently falling back to Triton under `k=12` (`RuntimeError('topk_ids must be [M, 8]')`), generalizes `O1` W8A16 TensorCore MoE to dynamic `top_k = 1..16` (100% bit-exact at `k=8`, `-2.15 to -4.26 ms/step` faster than Triton across `M=1..20` at `k=12`), and raises `QWEN4_O1_MAX_M` from `1` to `20` (`c=1..4` DFlash2 speculative verify). Claws back **`+2.8%` overall `spark-bench` score** (`+4.2%` single-user, `+21.5%` 8K decode, `+27.7%` prose) with **`3/3` bit-exact greedy SHA-256 parity** vs V2.3 (`k=12`). Also verifies via A/B benchmark that V2.2's `nvfp4_weight_only` MLP/fc + `fp8_per_block` attn DFlash2 drafter outperforms all-FP8 DFlash2 at `k=12` (`100.88` vs `88.48 tok/s` code, `97.15` vs `93.37 tok/s` thinking).
- **Surgical V2.3 Golden (`NUM_EXPERTS_PER_TOK=12`):** Test-time MoE Top-K expansion (`k=8 -> 12` plain via native vLLM `--hf-overrides`). Lifts the full **180-case 4-suite R2 quality audit** from `146/180 (81.11%)` to **`154/180 (85.56%)`** (`+4.44 pp`, `+11/-3`, McNemar `p=0.0574`), led by **Suite 1 Subagent/Structured `+14.0 pp`** (`1b_ifeval_constraints` `+26.7 pp`, `1c_batch_classify` `+20.0 pp`) and **Suite 3 Long Context `97.8%`**, while keeping total 180-case wall time only `+6.0%` above V2.2 (`1.76×` faster than stock vLLM). See [`docs/surgical-v23-upgrade-report.md`](docs/surgical-v23-upgrade-report.md).
- **Surgical V2.2 Golden (`qwen4-surgical-v2.2:golden`, `0011` patch):** Pins container threads to GB10's ten 3.90 GHz Cortex-X925 performance cores (`--cpuset-cpus="5-9,15-19"`) and adds lossless online DFlash2 draft-body quantization (`mlp/fc -> nvfp4_weight_only`, `self_attn -> fp8_per_block`), delivering `+6.6%` short decode, `+15.2%` 8K decode, and `+1.73 GiB` freer RAM with `3/3` bit-exact greedy parity. See [`docs/surgical-v22-tuning-report.md`](docs/surgical-v22-tuning-report.md).

### What Surgical V2.1 Gold Adds
1. **Quality-First Golden Calibration (`knob_c`):** Disables lossy `T2-1` dense/lm_head quantization (`QWEN4_T21_HYBRID_DENSE=""`) so all 160 dense layers (`shared_expert`, `gdn`, `qsa`) and the 248K-vocab `lm_head` stay in native **BF16**—eliminating 100% of factual/formatting KL regressions while keeping **2.01× decode speedup** over stock vLLM.
2. **Packed Mamba Multi-Checkpoint Prefix Caching (`0009`):** `PACKED_BLOCK_SIZE=1024`, `MIN_MAMBA_STATES=4` with `FP8` KV + `FP8` indexer KV + `float16` Mamba SSM state → **~3.96M KV tokens** (`3.78×` concurrency at **1M context**) with **0.00 MiB swap growth**.
3. **GB10 `sm_121a` Native Kernels & Surgical Fixes:**
   - `O1` native `sm_121a` W8A16 TensorCore decode MoE (`kernels/moe_w8a16_sm121.cu`)
   - `T2-2` `sm_121a` FP8 TC prefill MoE (`kernels/moe_fp8_prefill_sm121.cu`)
   - `O6` `sm_121a` DFlash2 fused context KV append (`kernels/dflash2_sm121.cu`)
   - `qsa.py` SM120 family detection fix for GB10 `sm_121` (`0008`) & scheduler async lookahead fix (`0010`)
4. **Formal Verification & End-to-End Audit Suite:**
   - **7 Z3 formal invariant proofs** (`tests/proofs/test_i1..i7`, 25/25 passing)
   - **Historical bug regressions (`B1..B13`)** + **GPU/runtime fuzzing & `compute-sanitizer` memcheck (`I8..I14`)**
   - **`spark-llm-bench` (`bench/`):** R1 Top-5 KL-divergence microscope, R2 180-case 4-suite quality audit, multimodal OCR/PDF/video generator scripts, and A/A + A/B hardware telemetry runner.

---

## Measured Performance & Quality Audit (`1× NVIDIA DGX Spark GB10`)

Measured head-to-head against official `vllm/vllm-openai:qwen4` (`stock_gold`) at **`max_model_len = 1,048,576` (1M context)** on NVIDIA GB10 (`sm_121a`, 121.6 GiB Unified Memory):

### Surgical V2.1 → V2.2 → V2.3 → V2.31 Golden Progression (`1× GB10`, `1,989 MHz` locked)

Measured with `spark-bench` (`--short-runs 5 --long-runs 3 --thinking off`, same-path remote E2E) and the full **180-case 4-suite R2 programmatic quality audit** (`bench/quality_runner.py --suite all`):

| Metric | Stock vLLM (`k=8`) | Surgical V2.1 Gold (`k=8`) | Surgical V2.2 Golden (`k=8`) | Surgical V2.3 (`k=12`) | **Surgical V2.31 Golden (`k=12`, Default)** |
|---|---:|---:|---:|---:|---:|
| **`spark-bench` 50/50 Score (V2.2 = 100)** | — | `97.7` | **`100.0`** | `87.3` *(90.6 loop)* | **`89.8`** (`+2.8%` vs V2.3) |
| **Single-User Short (`c=1`) Decode** | — | `64.02 tok/s` | **`68.22 tok/s`** | `56.52 tok/s` | **`58.75 tok/s`** (`+3.9%` vs V2.3) |
| **Single-User Long (~8K, `c=1`) Decode** | — | `64.42 tok/s` | **`74.18 tok/s`** | `44.84 tok/s` | **`54.50 tok/s`** (`+21.5%` vs V2.3) |
| **Multi-Agent (`c=4` / `c=8`) Aggregate** | — | `118.48 / 158.61 tok/s` | **`118.56 / 160.50 tok/s`** | `109.30 / 139.26 tok/s` | **`110.49 / 141.95 tok/s`** |
| **Min Available Unified RAM / Swap Growth** | `16.62 GiB / 1,210 MiB` | `22.58 GiB / 0.0 MiB` | **`24.31 GiB / 0.0 MiB`** | `23.49 GiB / 0.0 MiB` | **`23.84 GiB / 0.0 MiB`** |
| **R2 180-Case Programmatic Pass Rate** | `147/180 (81.67%)` | `146/180 (81.11%)` | `146/180 (81.11%)` | **`154/180 (85.56%)`** | **`154/180 (85.56%)`** *(3/3 bit-exact)* |
| **R2 Suite 1: Subagent & IFEval (`N=50`)** | `29/50 (58.0%)` | `28/50 (56.0%)` | `28/50 (56.0%)` | **`35/50 (70.0%)`** | **`35/50 (70.0%)`** (**`+14.0 pp`**) |
| **R2 Suite 3: Long Context 20K–164K (`N=45`)** | `43/45 (95.6%)` | `43/45 (95.6%)` | `43/45 (95.6%)` | **`44/45 (97.8%)`** | **`44/45 (97.8%)`** |
| **R2 180-Case Glitches / Output Tokens** | `5` / `41,407` | `4` / `41,280` | `4` / `41,280` | **`3` / `40,011`** | **`3` / `40,011` (`-3.1%`)** |
| **R2 180-Case Cumulative Wall Time** | `2,295.3 s` | `1,231.8 s` | `~1,231.8 s` | `1,306.0 s` | **`≤1,306.0 s`** (**`1.76×+`** vs Stock) |

### Why Surgical V2.3 Looks Slower on Paper — and Why That's Our Goal

At first glance, the `spark-bench` table above looks like a step backward: moving from V2.2 (`k=8`) to V2.3 (`k=12`) reduces raw decode throughput everywhere (`-11%` to `-17%` single-stream short, `-29%` to `-40%` 8K non-thinking decode, `-8%` to `-13%` multi-agent `c=4`/`c=8`).

That trade-off is **intentional** — and follows the exact same **Quality-First** philosophy that made V2.1 Gold disable lossy `T2-1` dense quantization (giving up `95 → 83 tok/s` to eliminate factual/formatting KL regressions):

1. **Better First-Try Accuracy Beats Faster Wrong Answers:** Activating 12 routed experts per token (`+50%` routed capacity) raises the full 180-case R2 pass rate from `81.11%` to **`85.56%`** (`+4.44 pp`, surpassing even official Stock vLLM), pushes **Suite 1 Subagent/IFEval constraints up `+14.0 pp`** (`1b_ifeval_constraints` `+26.7 pp`, `1c_batch_classify` `+20.0 pp`), and takes the 24-task coding/math/tool battery from `20/24` to **`24/24 (100%)`**. In real agentic workflows, avoiding a single failed tool call or constraint violation saves an entire retry round.
2. **Shorter Thinking & Tighter Outputs Offset the Bandwidth Tax:** With richer expert capacity per step, the model hesitates and backtracks less. Mean output length dropped **`-19.0%`** on the 24-task reasoning battery — making V2.3 finish **`-7.4%` faster in real wall time** (`130.89 s` vs `141.34 s`) despite slower per-token decode. Across the full 180-case R2 suite, tighter outputs (`-3.1%` overall, `-7.4%` to `-9.9%` on daily/multimodal tasks) kept total wall time only **`+6.0%`** above V2.2 (`1.76×` faster than Stock vLLM).
3. **Zero Lock-In Between Speed and Quality:** V2.2 (`k=8`) and V2.3/V2.31 (`k=12`) run on the same container stack. Keep `NUM_EXPERTS_PER_TOK=12` (default) for daily coding, reasoning, and agent orchestration; pass `NUM_EXPERTS_PER_TOK=8` whenever you want peak raw tok/s.
4. **Why `Single-User Long (~8K)` Shows `-29%` to `-40%` While Real 20K–164K Long Context Only Drops `-4.1%`:** In `spark-bench`, `single_long` repeats a single synthetic code-review prompt (`HybridScheduler.step()` × 24 identical files, `--thinking off`). Under `k=12`, per-step verify latency (`ITL p50`) only rose `+14.2%` (`47.4 → 54.1 ms`), matching the expected MoE bandwidth cost; the larger tok/s drop came solely from a formatting shift on that one prompt that temporarily lowered DFlash2 draft acceptance (`~3.5 → ~2.4 tok/step`). On `prefix_cache` (also ~8K) V2.3 ran at `63.83 tok/s` (`-10.5%`), and across **all 45 real 20K–164K long-context tasks in R2 Suite 3**, V2.3 averaged **`72.42 tok/s` vs V2.2's `75.49 tok/s` (only `-4.1%`)** while achieving **`44/45 (97.8%)`** accuracy (`100%` across the 32K, 64K, and 128K/164K tiers).

> **Baseline Calibration (`V2.1 Gold` vs `Stock` & `T2-1 ON`):**

| Metric | Stock vLLM (`stock_gold`) | Surgical V2 Default (`T2-1` ON) | **Surgical V2.1 Gold (`knob_c`)** |
|---|---:|---:|---:|
| **Clean Mean Decode Throughput** | 41.23 tok/s | 95.10 tok/s | **83.07 tok/s (2.01×)** |
| **Daily Driver (Suite 2) Decode / TTFT P50** | — | — | **58.11 tok/s / 153.5 ms** |
| **Long Context (16K–164K) Decode** | — | — | **75.49 tok/s** |
| **GPU KV Cache Capacity (@ 1M ctx)** | 1,284,350 tok (1.22×) | 4,175,975 tok (3.98×) | **3,960,858 tok (3.78×)** |
| **Min Available Unified RAM Under Load** | 16.62 GiB | 20.27 GiB | **21.71 GiB** |
| **Swap Growth Under Load** | 1,209.85 MiB | 32.98 MiB | **0.00 MiB** |
| **R1 Top-5 Forward KL Mean (vs Stock)** | Baseline | 0.04730 nats | **0.03031 nats** |
| **R1 Factual + Formatting Errors (`N=70`)** | 0 | 3 (1 Fact + 2 Fmt) | **0 (100% eliminated)** |
| **R2 Critical Glitches (`N=180`)** | 1 (repetition loop) | 0 | **0** |
| **R2 4-Suite Overall Pass Rate (`N=180`)** | 80.00% (144/180) | 81.11% (146/180) | **78.89% (McNemar p=0.824, parity)** |

> **Why disable `T2-1` in V2.1 Gold?** Our R1 KL microscope isolated `MXFP8 dense` (`shared_expert,gdn,qsa`) and `FP8 lm_head` as the source of 35.9% of total KL divergence and all 3 factual/formatting regressions (`r1_json_14`, `r1_json_08`, `r1_think_06`) plus an 8.0 pp Suite 1 JSON/subagent dip. Keeping dense layers and `lm_head` in native `BF16` (`QWEN4_T21_HYBRID_DENSE=""`) eliminates 100% of those errors while retaining **2× decode throughput**, **3× KV capacity**, and **0 MiB swap**.  
> See [`docs/quality-audit-report.md`](docs/quality-audit-report.md) for the complete ablation matrix (`stock_gold`, `surgical_u0`, `surgical_u1`, `knob_a`, `knob_b`, `knob_c`, `knob_cb`).

---

## Quick Start

### 1. Prerequisites
- **Hardware:** NVIDIA DGX Spark (GB10, `sm_121a`, 128 GB Unified Memory) — e.g. ASUS Ascent GX10, MSI EdgeXpert, NVIDIA DGX Spark FE.
- **Software:** Docker with NVIDIA Container Toolkit (`--gpus all`), CUDA 13.x driver (`580+`), and `hf` / `huggingface-cli` to download model weights.
- **Disk Space:** ~35 GB for `Qwen4-35B-A3B-FP8` + ~1 GB for `Qwen4-35B-A3B-Dflash2`.

### 2. Download Model & DFlash2 Drafter Weights (Both Apache-2.0)
```bash
export MODELS_DIR="${HOME}/models"
mkdir -p "${MODELS_DIR}"

# Target model (~35 GB)
huggingface-cli download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-FP8"

# DFlash2 speculative drafter (~0.8 GB, Apache-2.0)
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-Dflash2"
```

### 3. Build the Docker Image
Builds on `vllm/vllm-openai:qwen4`, applies the 10 patches (`0001..0011`), AOT-compiles all 4 native `sm_121a` CUDA extensions + `ple_aio_native.so`, and runs build-time invariant checks:
```bash
git clone https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden.git
cd Qwen4-DGX-Spark-Surgical-V2.31-Golden

docker build -t qwen4-surgical-v2.31:golden .
```

### 4. Launch Surgical V2.31 Golden
```bash
# Default V2.31 Golden config (k=12 plain, O1 W8A16 top_k=12 MAX_M=20, Full BF16 dense+lm_head, T2-2/O6 sm_121a kernels, DFlash2 k=7 dynK + quantized draft body, X925 CPU pinning, 1M context)
MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# Optional: launch V2.2 Golden (k=8) for maximum raw throughput
NUM_EXPERTS_PER_TOK=8 MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# Stop cleanly (drains active requests & releases GPU lease)
./scripts/stop.sh
```

> **First boot note:** CuTeDSL compiles 54 warmup kernels on first launch and persists them to `~/.cache/qwen4-surgical-v2-jit/cutedsl`. Subsequent restarts reuse the AOT disk cache and boot much faster.

### 5. Test the API
```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "Explain why unified memory benefits MoE inference in 3 bullets."}],
    "reasoning_effort": "high",
    "max_tokens": 256
  }'
```

> **Important — Qwen4 `reasoning_effort` values:**  
> Accepted: **`none`** (or `off`), **`low`**, **`high`** (recommended default), **`xhigh`**.  
> Rejected (`HTTP 400`): **`minimal`**, **`medium`**, **`max`**. Never configure `medium` as default effort!

---

## Key Runtime Knobs (`scripts/launch.sh`)

Every optimization can be independently toggled via environment variables for A/B testing:

| Env Variable | V2.31 Golden Default | Purpose |
|---|---:|---|
| `NUM_EXPERTS_PER_TOK` | `12` | **V2.3/V2.31 Golden quality sweet spot (`k=12` plain):** passes `--hf-overrides '{"text_config":{"num_experts_per_tok": 12}}'`. Set `8` to revert to V2.2 stock `k=8` max-speed mode. |
| `QWEN4_O1_MOE_W8A16` / `QWEN4_O1_MAX_M` | `1` / `20` | **V2.31 native `sm_121a` W8A16 TensorCore decode MoE (`top_k=1..16`):** covers `c=1..4` DFlash2 speculative verify (`M=1..20`), eliminating V2.3's `k=8` fallback and saving `2.15–4.26 ms/step`. |
| `CPUSET_CPUS` | `5-9,15-19` | **V2.2 X925 big-core pinning:** keeps `EngineCore` and `vllm-rs` off the 2.81 GHz Cortex-A725 cores. |
| `DRAFT_QUANT_CONFIG` | `mlp/fc: nvfp4, attn: fp8` | **V2.2 DFlash2 body online quant (`0011`):** verified faster than all-FP8 drafter at `k=12` (`100.9` vs `88.5 tok/s` code), `-1.45 ms/round` draft latency. |
| `QWEN4_T21_HYBRID_DENSE` | `""` *(empty)* | **Golden Quality-First setting:** keeps dense layers & `lm_head` in native `BF16`. Set `lm_head,shared_expert,gdn,qsa` to enable `T2-1` max-speed mode (~95 tok/s, higher KL). |
| `QWEN4_T22_PREFILL_MOE` | `1` | Native `sm_121a` FP8 TC prefill MoE kernel (`min_m=2048`) |
| `QWEN4_O6_DFLASH2_FAST` | `1` | Native `sm_121a` DFlash2 fused context KV append kernel |
| `SPEC_MODE` | `dflash2` | `dflash2` \| `mtp` \| `none` |
| `DYNK_SCHEDULE` | `[[1,2,7],[3,4,4],[5,256,3]]` | Dynamic speculative tokens by batch size |
| `DRAFT_LM_HEAD_QUANT` | `nvfp4` | Quantized draft `lm_head` for DFlash2 |
| `MAMBA_SSM_CACHE_DTYPE` | `float16` | Set `float32` (`knob_cb`) for full FP32 Mamba state (~3.77M KV tokens) |
| `MAX_MODEL_LEN` | `1048576` | 1M context window (`GPU_MEM_UTIL=0.75`, `KV_CACHE_DTYPE=fp8`, `INDEXER_KV_DTYPE=fp8`) |
| `QWEN4_PLE_AIO` / `QWEN4_ODIRECT_LOAD` | `1` / `1` | 512 B `O_DIRECT` Linux AIO PLE disk offload + fast direct weight loader |
| `QWEN4_CUTEDSL_DISK_CACHE` | `1` | Persistent AOT ELF cache for CuTeDSL kernels |
| `UNCENSORED` | `0` | Set `1` to mount the optional BF16 attention-spliced overlay (`splice/`) |

---

## Optional: Lossless FP8-Preserving BF16 Attention Splice (`splice/`)

Credited to **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)** (Apache-2.0).

In `Qwen4-35B-A3B-FP8`, routed experts are FP8-quantized, while the 26 attention output projections (`linear_attn.out_proj.weight` + `self_attn.o_proj.weight`, layers `8..33`) remain unquantized **BF16** in shards `00031..00033`. Our `splice/build_uncensored_shards.py` builds a zero-duplication overlay:
- Hardlinks untouched shards `00001..00030` + configs/tokenizer (`0` extra disk space; stock weights stay `:ro` untouched).
- Modifies only the 26 BF16 attention tensors in `00031..00033` (~8.1 GB) and verifies bit-exact equality on every untouched tensor.
- Verified in our R2 audit (`surgical_u0` vs `surgical_u1`) with no measurable everyday quality loss (`Δ = +2.50 pp`, McNemar `p=1.0000`).

See [`splice/README.md`](splice/README.md) for usage, then launch with `UNCENSORED=1 ./scripts/launch.sh`.

---

## Benchmarks, Quality Audit & Formal Verification

Install the local Python toolchain via [`uv`](https://docs.astral.sh/uv/):

```bash
# 1. Run unit tests for harness, splice, and audit tooling
uv run --with pytest --with hypothesis pytest tests/ --ignore=tests/engine -v

# 2. Run all 7 Z3 formal invariant proofs (I1..I7, 25/25 passing)
uv run --with pytest --with z3-solver --with sympy pytest tests/proofs/ -v

# 3. Generate deterministic synthetic multimodal benchmark assets locally (not committed to git)
uv run python scripts/generate_round4_assets.py
uv run python scripts/generate_suite4_assets.py

# 4. Run single-node or A/B benchmarks via spark-bench
uv run spark-bench single \
  --run-name v23_golden_check \
  --label "DGX-Spark (Surgical V2.3 Golden)" \
  --url http://127.0.0.1:8000/v1

# 5. Run live GPU container bug regressions (B1..B12) & fuzz invariants (I8..I14)
#    See tests/engine/README.md (includes compute-sanitizer --tool memcheck for I12)
```

---

## Repository Structure

```text
.
├── Dockerfile                         # Pinned vllm/vllm-openai:qwen4 + AOT sm_121a build + self-checks
├── LICENSE & NOTICE                   # Apache-2.0 license + full commit-pinned upstream attributions
├── patches/                           # 10 minimal surgical vLLM patches (0001..0011)
├── kernels/                           # 4 native sm_121a CUDA kernels + C11 O_DIRECT AIO + CuTeDSL cache
├── hooks/                             # qwen4_site_hooks.py & qwen4_odirect_loader.py
├── scripts/                           # launch.sh, stop.sh, gpu_lease.sh + benchmark/audit/asset-gen CLIs
├── bench/                             # spark-llm-bench: A/B runner, KL microscope, 4-suite quality audit
├── splice/                            # Optional FP8-preserving BF16 attention splice (yanauto Heretic basis)
├── tests/
│   ├── engine/                        # B1..B12 regressions + I8..I14 GPU fuzz/memcheck tests
│   ├── proofs/                        # Z3 formal invariant proofs (I1..I7) & PROOF_SUMMARY.md
│   └── test_*.py                      # Harness, splice, KL probe & audit unit tests
└── docs/
    ├── operations-guide.md            # Production serving, systemd template, client configs (EN)
    ├── operations-guide.zh-CN.md      # 生产部署、systemd 模板与客户端接入指南 (ZH)
    ├── quality-audit-report.md        # R1 KL microscope + R2 4-suite Golden calibration report (EN)
    └── quality-audit-report.zh-CN.md  # 质量优先全面审计与 Golden Config 校准报告 (ZH)
```

---

## Documentation
- **Surgical V2.31 Bugfix & `O1` `top_k=1..16` Benchmark Report:** [`docs/surgical-v231-tuning-report.md`](docs/surgical-v231-tuning-report.md)
- **Surgical V2.3 Golden Upgrade & 180-Case Benchmark Report:** [English (`docs/surgical-v23-upgrade-report.md`)](docs/surgical-v23-upgrade-report.md) | [简体中文 (`docs/surgical-v23-upgrade-report.zh-CN.md`)](docs/surgical-v23-upgrade-report.zh-CN.md)
- **Surgical V2.2 Tuning Report (X925 Pinning & DFlash2 Body Quant):** [`docs/surgical-v22-tuning-report.md`](docs/surgical-v22-tuning-report.md)
- **Production Operations & Client Setup:** [English (`docs/operations-guide.md`)](docs/operations-guide.md) | [简体中文 (`docs/operations-guide.zh-CN.md`)](docs/operations-guide.zh-CN.md)
- **Quality Audit & Golden Calibration Report:** [English (`docs/quality-audit-report.md`)](docs/quality-audit-report.md) | [简体中文 (`docs/quality-audit-report.zh-CN.md`)](docs/quality-audit-report.zh-CN.md)
- **Z3 Formal Invariant Proofs (`I1..I7`):** [`tests/proofs/PROOF_SUMMARY.md`](tests/proofs/PROOF_SUMMARY.md)
- **GPU Container Regression & Fuzz Tests:** [`tests/engine/README.md`](tests/engine/README.md)

## License
Released under the **Apache License 2.0** ([`LICENSE`](LICENSE)). See [`NOTICE`](NOTICE) for full upstream attributions and component licenses. Zero AGPL code is included.
