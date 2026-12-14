# Formal Mathematical Invariant Proofs Summary (`I1..I7`)

<p><strong>English</strong> | <a href="PROOF_SUMMARY.zh-CN.md">简体中文</a> | <a href="PROOF_SUMMARY.zh-TW.md">繁體中文</a> | <a href="../../README.md">← Back to Main README</a> | <a href="../../docs/roadmap-v1-to-v231.md">Full V1→V2.31 Roadmap</a></p>

## What Is a Formal Proof (`Z3`), and Why Isn't Normal Unit Testing Enough?

When you test software the normal way (unit testing), you feed a function 5, 50, or 100 sample inputs and check that it doesn't crash. That catches everyday typos—but in a custom 1-million-token GPU inference engine, an obscure memory-alignment bug, floating-point bit trick, or async scheduler race might survive 10,000 random tests and only explode on the 10,001st weird combination after three hours of heavy work.

A **formal mathematical proof** using Microsoft's **`Z3` Theorem Prover** (paired with `SymPy`) does something fundamentally stronger:
- Instead of checking examples, `Z3` translates our low-level engine rules into pure mathematical equations and asks: *"Does there exist **any** integer, memory offset, warp lane, or byte pattern anywhere in the universe that breaks this rule?"*
- It is like **proving from geometry that a physical lock cannot jam under any possible key**—rather than trying 20 keys from your pocket and hoping for the best.
- Even better: whenever an assumption only holds under specific configuration rules (as in `I2`, `I3` on sudden stop tokens, or `I5` on older sibling kernels), `Z3` doesn't shrug—it immediately computes and prints an **exact mathematical counterexample ("concrete witness")**, showing us the exact numbers that would fail and proving how our production guardrails resolve them.

We introduced this proof suite during **Step 5** of our roadmap—driven by **[Poteto (`@poteto`)](https://github.com/poteto)**'s ([X `@poteto`](https://x.com/poteto)) engineering prompt cleanup pass (*"cut half the codebase, strip out clutter, and mathematically lock in our hard-won invariants"*). All **25 formal proofs** across `I1..I7` execute locally in **2.56 seconds**.

---

## Reproducible Verification Command

No GPU is required—run all 25 `Z3` + `SymPy` proofs on any laptop or DGX Spark in under 3 seconds:

```bash
uv run --with pytest --with z3-solver --with sympy pytest tests/proofs/ -v
```

- **Measured Result:** **`25 passed in 2.56s`** (`tests/proofs/test_i1_*.py .. test_i7_*.py`), while `uv run python -m unittest discover -s tests -v` continues to pass with zero regressions.

---

## At-a-Glance Summary (`I1..I7`)

| Inv ID | Component / Source | Outcome | 1-Sentence Plain-Human Guarantee |
|---|---|---|---|
| **I1** | **QSA Ring Widening** (`patches/0004`, `qsa_indexer.py`) | **PROVED** | No matter how many words our drafter guesses ahead (`K`), the attention ring buffer always picks a clean, evenly divisible slot size that never overflows or wastes more than 2× space. |
| **I2** | **Mamba Multi-Checkpoint** (`patches/0009`, `checkpoint.py`) | **PROVED (coupled)** / *Witness (uncoupled)* | Packing 4 Mamba memory save-points into each 1,024-token page always lands cleanly on cache block boundaries and never loses trailing history when block sizes divide evenly. |
| **I3** | **Scheduler Async Lookahead** (`patches/0010`, `scheduler.py`) | **PROVED (no EOS)** / *Witness (early EOS & pre-0010)* | When async 7-word drafting hits a request's token limit, the patched scheduler never deadlocks, never exceeds `max_tokens`, and launches zero wasted "zombie" steps unless an unpredictable stop-word appears mid-flight. |
| **I4** | **PTX Bit-Exact `FP8 -> BF16/FP16`** (`gemm_internal.cuh`, `qsa.py`) | **PROVED** | Our custom GPU assembly shortcuts unpack all `256` possible `FP8` byte values with 100% bit-for-bit mathematical perfection across every single non-`NaN` number (including `-0.0` and tiny subnormals). |
| **I5** | **SMEM XOR Swizzle** (`moe_fp8_prefill_sm121.cu`, `norms_hc_ple.cu`) | **PROVED (primary)** / *Witness (sibling kernels)* | All 32 parallel threads in a GPU warp fetch data from 32 separate shared-memory drawers simultaneously with zero "elbow-bumping" bank stalls in our primary prefill and PLE kernels. |
| **I6** | **`O_DIRECT` & `512B/4096B` AIO Alignment** (`qwen4_odirect_loader.py`, `ple_aio_native.c`) | **PROVED** | Every direct NVMe SSD read—for both 38 GB startup weights and live phrase-dictionary lookups—always cuts along strict `512 B` / `4096 B` hardware sector boundaries without clipping a single byte or overflowing a slot. |
| **I7** | **MoE Tile Upper Bound & CuDNN Bucketing** (`moe_fp8_prefill_sm121.py`, `hybrid_fp8_dense.py`) | **PROVED** | Regardless of how unevenly tokens scatter across all 256 experts, our pre-allocated GPU tile workspace is mathematically guaranteed never to overflow, and CuDNN batch buckets always round cleanly up to multiples of `128`. |

---

## Two-Layer Breakdown: Plain-Human Guarantees + Full Technical Witnesses

Each proof below is presented in two layers: **Layer 1** gives the plain-English meaning for any reader; **Layer 2** preserves the complete formal `Z3` specification, equations, concrete counterexample witnesses, and engineering resolutions.

### `I1` — QSA Ring Widening (`patches/0004-pr54912-qsa-ring-widening.patch`, `qsa_indexer.py::qsa_ring_capacity`)
- **Plain-Human Guarantee:** No matter how many draft words we speculate ahead (`K`, such as our 7-word `DFlash2` drafter), the QSA attention ring sizing formula is mathematically guaranteed to return a valid, block-aligned ring capacity in bounded steps—or raise a clean `ValueError` when physically impossible instead of corrupting memory.
- **Technical Witness & Resolution (`PROVED`):**
  - `Z3` `Int` proof (`UNSAT` of negation across unbounded `r >= 1`, `K >= 0`, `b >= r` with `b % r == 0`) confirms every returned capacity `C` satisfies:
    `(C >= r + K) /\ (C % r == 0) /\ (b % C == 0) /\ (C <= min(b, 2 * minimal))`
    with loop iterations strictly bounded by `cdiv(r + K, r)`.
  - Cross-checked against `Z3` `Optimize` minimum `C` across the `(r, K, b)` grid, including `K=5..8, r=4, b=16 -> C=16` and the explicit `ValueError` guard at `r=4, K=16, b=848`.

### `I2` — Packed Mamba Multi-Checkpoint (`patches/0009-surgical-packed-mamba-prefix-cache.patch`, `checkpoint.py`, `single_type_kv_cache_manager.py`)
- **Plain-Human Guarantee:** Storing up to 4 Mamba state checkpoints inside every 1,024-token page always produces strictly increasing, non-overlapping, cache-aligned save points and preserves every trailing checkpoint block during memory cleanup, provided the Mamba page size is an exact multiple of the prefix-cache hash block size (as enforced by our `1024 / 16` production config).
- **Technical Witness & Resolution (`PROVED [coupled] / COUNTEREXAMPLE [uncoupled]`):**
  - **Proved:**
    1. `0 < off < query_len`, `off % checkpoint_alignment == 0`, valid column bounds, and strictly increasing offsets;
    2. `query_start % hash_block_size != 0` emits `0` checkpoints in both branches;
    3. `reachable_block_mask` preserves all `num_ckpt_blocks` trailing blocks `last_col - k`;
    4. `(query_start + off) % hash_block_size == 0` holds universally when `cache_hit_alignment_tokens % hash_block_size == 0` and `mamba_block_size % hash_block_size == 0`.
  - **Uncoupled Counterexample Witness:** When `mamba_block_size % hash_block_size != 0` (`seq_len=200, query_len=200, hbs=64, mbs=32, align=16, hit_align=64, max_ckpts=4`), `compute_mamba_prefill_multi_checkpoints` emits `offs=[96, 128, 160, 192]`, where `off=96` (`k=3`) and `off=160` (`k=1`) violate `(query_start + off) % 64 == 0` (`96 % 64 == 32`).
  - **Resolution:** Enforce `mamba_block_size % hash_block_size == 0` (already satisfied by our Packed Mamba production config: `hash_block_size=16`, `mamba_block_size=1024`) or add `(pos - 0) % hash_block_size == 0` check in Branch 2.

### `I3` — Scheduler Async Lookahead (`patches/0010-surgical-scheduler-async-lookahead.patch`, `scheduler.py::_needs_no_more_steps`)
- **Plain-Human Guarantee:** Under asynchronous speculative decoding, patch `0010` mathematically eliminates the pre-patch bug that launched wasted "zombie" GPU steps at `max_tokens`, guarantees output tokens never exceed `max_tokens`, and proves the scheduler never deadlocks even if all 7 guessed words get rejected at once (while proving that at most 1 already-in-flight step can be discarded if the model spontaneously emits an unpredictable stop-token early).
- **Technical Witness & Resolution (`PROVED [no EOS] / COUNTEREXAMPLE [early EOS & pre-0010]`):**
  - **Pre-`0010` Counterexample (historical bug reproduced by `Z3`):** `Z3` Bounded Model Checking (`BMC`, `horizon=5, max_tokens=8, K=6`, no EOS) emits trace:
    `t=0:(out=0,ph=0) -> t=1:(0,5) -> t=2:(4,5) -> t=3:(4,11,q=(5,6)) -> t=4:(8,6,fin=True) -> t=5:(8,0,orphaned=1)` — reproducing an orphaned speculative GPU step launched even without EOS.
  - **Patched `0010` without EOS (`PROVED`):** Across bounded horizon `H=6`, patch `0010` has **`0` orphaned steps**, enforces `out <= max_tokens` (exact cap even under mid-draft overshoot `out + ph > max_tokens`), and has **`0` deadlocks/stalls** (`ph > 0 => q0 > 0`; upon full draft rejection `ph` drains to `0` and scheduling resumes cleanly with at most `1` sync bubble).
  - **Patched `0010` with early EOS (documented inherent counterexample):** For `max_tokens=10, K=6`, `Z3` finds trace `t=1:(out=0,ph=7) -> t=2:(0,13,q=(7,6)) -> t=3:(6,6,fin=True via EOS) -> t=4:(6,0,orphaned=1)`: because stop/EOS tokens cannot be known before GPU execution finishes, `1` already-dispatched async step can inherently be discarded upon early EOS inside `update_from_output` (`request.is_finished()`).

### `I4` — PTX Bit-Exact `FP8 -> BF16 / FP16` Conversion (`gemm_internal.cuh::fp8x4_to_bf16x4`, `qsa.py::_maybe_dequant`)
- **Plain-Human Guarantee:** Exhaustively testing every single one of the `256` possible 8-bit `FP8` byte patterns across all 4 packed SIMD lanes proves that our ultra-fast inline PTX GPU assembly produces the exact same bits—down to the very last bit—as full textbook IEEE floating-point conversion for all `254` real numbers (including `-0.0` and all `14` tiny subnormal values).
- **Technical Witness & Resolution (`PROVED`):**
  - `Z3` `BitVec(32)` exhaustive equivalence proof across all 4 packed byte lanes (`256` byte states/lane):
  - `fp8x4_to_bf16x4` (`prmt.b32` + mask/shift + `2^120` `BF16` multiply) is **bit-exact** to reference `E4M3 -> F32 -> BF16` across all **254 non-NaN bytes** (including `-0.0 = 0x80` and all 14 subnormals), while the 2 `E4M3` `NaN` codes (`0x7F`, `0xFF`) deterministically decode to `+480.0` (`0x43F0`) and `-480.0` (`0xC3F0`).
  - `qsa.py::_maybe_dequant` PTX (`shf.r.wrap.b32` + `lop3` `0xE4` + `prmt` + `& 0xBF80BF80`) is proved **bit-exact** to `exact_e4m3(b) * 2^-8` `FP16` across all 254 non-NaN bytes (and `+-480 * 2^-8` for `0x7F`/`0xFF`).

### `I5` — Shared Memory (`SMEM`) XOR Swizzle Bank-Conflict Freedom (`moe_fp8_prefill_sm121.cu::swiz64`, `gemm_internal.cuh::swiz128_col`, `norms_hc_ple.cu`)
- **Plain-Human Guarantee:** In GPU shared memory (which has 32 parallel drawers called "banks"), our primary XOR address-scrambling formulas (`swiz64` in `T2-2` prefill MoE and `swiz128_col` in `norms_hc_ple` / `cp.async16`) mathematically guarantee that parallel threads never line up at the same drawer at the same time—while pinpointing minor 2-way collisions in older sibling helper kernels for future optimization.
- **Technical Witness & Resolution (`PROVED [primary] / COUNTEREXAMPLE [sibling kernels]`):**
  - **Proved (`ForAll` over `lane 0..31`):**
    1. `moe_fp8_prefill_sm121.cu::swiz64` (`col ^ (((row >> 1) & 3) << 4)`) maps all 32 warp lanes of MMA `uint32_t` loads to **32 distinct SMEM banks** `(addr >> 2) & 31` (`addr % 4 == 0`), and `cp.async16` is 16B-aligned with `0` bank conflicts per 8-lane (`128B`) phase;
    2. `gemm_internal.cuh::swiz128_col` (`(col16 ^ (row & 7)) << 4`) is 16B-aligned with `0` conflicts per 8-lane `ldmatrix.m8n8.x4` phase in `norms_hc_ple.cu` (`sU`, `sW`) and `cp.async16` in `moe_w8a16.cu` / `linear_bf16.cu`.
  - **Sibling Kernel Counterexample Witnesses:**
    - *(a)* `gemm_internal.cuh::swiz64` (`(row * 64) + ((col16 ^ (row & 3)) << 4)`) used in `linear_fp8.cu` `ldmatrix.x4` exhibits a 2-way bank conflict (`lane 0` at `addr=0, bank=0` collides with `lane 4` at `addr=256, bank=0`);
    - *(b)* `moe_w8a16.cu` / `linear_bf16.cu` `uint4` 16B SMEM loads with `swiz128_col` (`group_id = lane >> 2, tid = lane & 3`) collide in 8-lane phases (`lane 1` and `lane 4` both access 16B bank-group `1`, a 2-way intra-8-lane conflict).
  - **Recommendation:** Replace `gemm_internal.cuh::swiz64` with `((row >> 1) & 3)` and load `moe_w8a16`/`linear_bf16` SMEM via `ldmatrix.x4` or `(row * 128) + ((col16 ^ (row & 7)) << 4)` with 8-col-per-phase indexing.

### `I6` — `O_DIRECT` & `512B / 4096B` Linux AIO Alignment (`qwen4_odirect_loader.py`, `ple_aio_native.c`)
- **Plain-Human Guarantee:** Direct NVMe SSD streaming (`O_DIRECT`, which bypasses Linux's RAM cache) crashes immediately if any read is misaligned by even 1 byte; `Z3` universally proves across 64-bit file offsets that both our fast weight loader and our live C11 phrase-dictionary reader always construct properly aligned `512 B` / `4096 B` read windows that completely enclose the requested tensor slice and never overflow their pre-allocated C buffer slots.
- **Technical Witness & Resolution (`PROVED`):**
  - `Z3` `Int` + `BitVec(64)` universal proofs:
    1. `qwen4_odirect_loader.py::_plan_chunks` preserves `w_start % ALIGN == 0`, `w_end % ALIGN == 0`, `[data_base+start, data_base+end) ⊆ [w_start, w_end)`, and `off + nbytes <= w_end - w_start <= win_size` across both single-entry and merged-window steps for `ALIGN in {512, 4096}`;
    2. `ple_aio_native.c::execute_slice_aio` bitmask math `off & ~amask` and `(off + rb + amask) & ~amask` matches exact Euclidean floor/ceil, guarantees `a_off % align == 0`, `a_len % align == 0`, `[off, off+rb) ⊆ [a_off, a_off+a_len)`, `0 <= in_off < align < 65536` (`uint16_t`-safe), and `a_len <= 8192 <= slot_bytes` for all `rb <= 4096` (with an explicit `-EINVAL` guard above `slot_bytes`).

### `I7` — MoE Tile Upper Bound & CuDNN Bucketing (`moe_fp8_prefill_sm121.py`, `hybrid_fp8_dense.py`)
- **Plain-Human Guarantee:** Even in the worst imaginable traffic jam where tokens scatter awkwardly across all 256 experts during long-document reading, the total number of GPU compute tiles can never exceed our pre-allocated safety formula `min(n_pairs, (n_pairs // bm) + E)` (and never allocates zero bytes on an empty batch), while CuDNN batch bucketing always picks a monotonically increasing `128`-aligned bucket at least as large as `m`.
- **Technical Witness & Resolution (`PROVED`):**
  - **Part (a) — MoE Tile Bound:** `Z3` `Int` proves
    `sum_{e=0}^{E-1} ceil(c_e / bm) <= min(n_pairs, (n_pairs // bm) + E)`
    both **exactly for `E=256, bm in {64, 128}`** and **universally for all `E >= 1, bm >= 1`** via three proved inductive lemmas (`ceil(c/bm) <= c`, `ceil(c/bm) <= c//bm + 1`, and `a//bm + b//bm <= (a+b)//bm`), plus `n_pairs == 0 => max_tiles == 0` (`alloc_tiles = E + 1 >= 1`).
  - **Part (b) — CuDNN Bucketing:** `Z3` `Int` proves universally for all `m >= 1` that `select_cudnn_bucket(m) >= m`, `select_cudnn_bucket(m) % 128 == 0`, and `select_cudnn_bucket` is monotonically non-decreasing.
