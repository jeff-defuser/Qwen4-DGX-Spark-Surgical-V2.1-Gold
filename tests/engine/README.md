# Surgical V2.31 Golden — Historical Bug Locks (`B1..B13`) & Live GPU Safety Tests (`I8..I14`)

<p><strong>English</strong> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.zh-TW.md">繁體中文</a> | <a href="../../README.md">← Back to Main README</a> | <a href="../../docs/roadmap-v1-to-v231.md">Full V1→V2.31 Roadmap</a></p>

## Why These Tests Exist: Never Step in the Same Trap Twice

During **Step 5** of our roadmap—inspired by **[Poteto (`@poteto`)](https://github.com/poteto)**'s ([X `@poteto`](https://x.com/poteto)) engineering prompt philosophy (*"cut 50% of the codebase, make it faster, and turn every historical bug into a permanent lock"*), we adopted a simple first-principles rule:

> **Every painful bug we ever hit from `V1` to `V2.31` must become an automated trap so neither we—nor any future contributor or AI agent—can ever re-introduce it.**

While [`tests/proofs/PROOF_SUMMARY.md`](../proofs/PROOF_SUMMARY.md) proves pure mathematical invariants (`I1..I7`) offline using Microsoft's `Z3` solver, the tests in `tests/engine/` run **live inside the `qwen4-surgical-v2.31:golden` container on real NVIDIA DGX Spark hardware (`GB10`, `sm_121a`)** against `/work/hooks`, `/work/kernels`, `/work/scripts/launch.sh`, and our patched vLLM modules.

---

## What These Automated Guards Protect Against (In Plain English)

### 1. Historical Bug Regression & Property Locks (`B1..B13`)

`B1..B12` execute directly inside the GPU container (`tests/engine/test_historical_bugs_msi.py`), while `B13` runs on the host ([`tests/test_historical_bugs.py`](../test_historical_bugs.py)) and maintains the unified `B1..B13` registry:

| Bug ID | Component / Patch | Plain-English Trap It Prevents Forever |
|---|---|---|
| **`B1`** | `0002` (`DFlash2` Context Slot) | Stops `DFlash2` draft queries right at the `1M`-token ceiling (`query_pos >= max_model_len`) from clamping backward and silently overwriting an earlier conversation memory slot. |
| **`B2`** | `0004` (`qsa_indexer.py`) | Ensures QSA attention ring widening (`qsa_ring_capacity`) cleanly handles 7-word speculation (`K=5..8`) without crashing block-alignment assertions. |
| **`B3`** | `0008` (`ops/qsa.py`) | Prevents GPU capability checks hardcoded for desktop Blackwell `(12, 0)` from rejecting DGX Spark's `GB10` chip (`(12, 1)` / `sm_121a`). |
| **`B4`** | `0006` (`low_latency_gemm.py`, `hyperconnection.py`) | Ensures single-GPU (`TP=1`) skinny `N × 2048` shapes, unquantized `BF16` `ParallelLMHead`, and HyperConnection (`hc_up_gate_mix`) route cleanly on `sm_121`. |
| **`B5`** | `0003` + `0007` + `hooks/` | Protects `DFlash2` config options and ensures the drafter copies a clean `BF16` `lm_head` *before* any post-load target quantization runs. |
| **`B6`** | `0001` (`DFlash2` Aux Taps) | Locks exact 5-layer `DFlash2` hidden-state tap points (`[19, 23, 27, 31, 35]` → start of `[20, 24, 28, 32, 36]`) after HyperConnection & PLE mixing. |
| **`B7`** | `0009` (Packed Mamba Cache) | Guarantees our 4-per-page Packed Mamba checkpoints stay strictly ordered, never overlap, and never lose trailing prefix-cache blocks during sparse memory cleanup. |
| **`B8`** | `0010` (Async Scheduler) | Stops the async scheduler from launching an orphaned "zombie" speculative GPU step that stalls the next request when draft placeholders hit `max_tokens`. |
| **`B9`** | `scripts/launch.sh` | Guards Bash curly-brace expansions (`SPEC_CONFIG`, `DYNK_SCHEDULE`, `ENGRAM_CONFIG`) so every launch mode always emits 100% valid JSON. |
| **`B10`** | `hooks/qwen4_odirect_loader.py` | Fuzzes safetensors headers (`<1 MiB`, `>128 MiB`, unaligned offsets, `PLE` shards `00002..00010`, `mtp.*`) to guarantee exact byte loading and zero dual-ring buffer aliasing. |
| **`B11`** | `kernels/ple_aio_offload.py` & `ple_aio_native.c` | Runs a state-machine fuzzer across CUDA Graph capture transitions + direct C `ctypes` fuzzing on our `512 B` `O_DIRECT` AIO SSD dictionary reader, checking bit-exact parity against `preadv`. |
| **`B12`** | `kernels/hybrid_fp8_dense.py` & `moe_fp8_prefill_sm121.py` | Guards matrix dispatch boundaries, `128`-aligned CuDNN bucketing, and ensures `O1` & `T2-2` MoE CUDA kernels safely mask negative warmup sentinel `topk_ids` instead of crashing. |
| **`B13`** | `splice/` & `bench/` *(host test)* | Locks the 26-tensor `BF16`-only `splice/` safety abort, `<think>` truncation rules at `max_tokens=128`, and bilingual refusal-detector boundaries (`tests/test_historical_bugs.py`). |

### 2. Live GB10 GPU Fuzzing & Memory-Bounds Checks (`I8..I14`)

In `tests/engine/test_gpu_invariants_msi.py`, **Hypothesis** property-based fuzzing bombards our live `sm_121a` CUDA kernels (`O1` W8A16 decode MoE across dynamic `1..16` experts, `T2-2` FP8 prefill MoE, `O6` `DFlash2` KV concat) and C11 `O_DIRECT` hooks with randomized batch shapes, unaligned offsets, and negative sentinel expert IDs (`I12`).

Finally, we run NVIDIA's hardware-level **`compute-sanitizer --tool memcheck`** directly over `I12`—the GPU equivalent of checking every single pointer read and write under a microscope—confirming **`0` out-of-bounds or illegal GPU memory accesses** down to a single byte.

---

## Prerequisites (Why `gpu_lease.sh` Comes First!)

Remember Physical Fact #1 from our main README: your DGX Spark puts CPU and GPU inside **one shared 128 GB Unified Memory room**. If a live `1M`-context server or benchmark is already using ~96 GB of that room and a GPU test suite suddenly spins up heavy CUDA allocations at the same time, they can collide or trigger Linux memory pressure.

1. **Always acquire the cooperative GPU lease lock (`/tmp/spark-gpu.lease`) first**—it acts like an *"Occupied"* sign on the workshop door and automatically releases on exit:
   ```bash
   ./scripts/gpu_lease.sh acquire "$(whoami)-tests" "GPU test run" 1800 1
   trap './scripts/gpu_lease.sh release "$(whoami)-tests"' EXIT
   ```

2. **(Optional) Prepare a transient `pytest` + `hypothesis` host mount** so you can run full randomized property fuzzing without modifying or rebuilding the clean production `Dockerfile`:
   ```bash
   mkdir -p /tmp/spark_test_pydeps
   docker run --rm -v /tmp/spark_test_pydeps:/tmp/spark_test_pydeps --entrypoint bash qwen4-surgical-v2.31:golden \
     -c "python3 -m pip install --no-cache-dir --target=/tmp/spark_test_pydeps pytest hypothesis"
   ```

---

## Running the Live Engine & GPU Suites

### 1. Standard `unittest` (Zero Extra Dependencies)
Runs all deterministic `B1..B12` regression locks and `I8..I14` GPU sanity checks using only Python's built-in `unittest` inside the production image:
```bash
docker run --rm --gpus all -v "$PWD:/work" -w /work --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "python3 -m unittest discover -s tests/engine -v"
```

### 2. Full `pytest` + `hypothesis` Randomized Property & GPU Fuzz Suite
Generates hundreds of randomized tensor dimensions, safetensors layouts, AIO offsets, and state-machine transitions on live GB10 silicon:
```bash
docker run --rm --gpus all \
  -v "$PWD:/work" -v /tmp/spark_test_pydeps:/tmp/spark_test_pydeps:ro \
  -w /work -e PYTHONPATH=/tmp/spark_test_pydeps --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "python3 -m pytest tests/engine/ -v"
```

### 3. NVIDIA `compute-sanitizer --tool memcheck` on `I12` (`O1` & `T2-2` `topk_ids` Bounds Safety)
Verifies under NVIDIA's hardware memory sanitizer that neither our `O1` decode MoE kernel nor our `T2-2` prefill MoE kernel ever reads or writes 1 byte out of bounds—even when fed negative warmup sentinel `topk_ids` or out-of-range expert indices:
```bash
docker run --rm --gpus all \
  -v "$PWD:/work" -v /usr/local/cuda-13.0/compute-sanitizer:/opt/compute-sanitizer:ro \
  -w /work --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "/opt/compute-sanitizer/compute-sanitizer --tool memcheck python3 tests/engine/test_gpu_invariants_msi.py --i12-memcheck"
```
