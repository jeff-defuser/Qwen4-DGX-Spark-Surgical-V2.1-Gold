# From Stock vLLM to Surgical V2.31 Golden — A First-Principles Engineering Journal

<p>
  <strong>English</strong> | <a href="roadmap-v1-to-v231.zh-CN.md">简体中文</a> | <a href="roadmap-v1-to-v231.zh-TW.md">繁體中文</a> | <a href="../README.md">← Back to README</a>
</p>

> **Who this document is for:**  
> Future-me looking back months or years from now—and anyone who just started vibe coding, has little computer science, math, or LLM systems background, and wants to see *how* a custom AI inference engine is actually built step by step.  
> No showing off. No unexplained walls of jargon. Just the honest story of what broke, what we borrowed from open-source pioneers, what failed, and how first-principles thinking took us from copy-pasting scripts to **Surgical V2.31 Golden**.

---

## Prologue: From Vibe-Coding Tetris & MiaAI Lab's Lighthouse to Building Our Own Engine

When I started coding with AI, I wasn't a systems programmer. I was vibe-coding mini Tetris games.

When I got my NVIDIA DGX Spark (`GB10`, 128 GB unified memory) to run local AI models, my entire "engineering method" at the beginning was: open GitHub, find **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)** ([`@MiaAI_lab`](https://x.com/MiaAI_lab)), download their `TensorFold` engine and their `sparkDash` dashboard, run the script, and call it a day. Zero brain required.

Looking back, **MiaAI Lab was my mentor and lighthouse**. Seeing their tools work made me realize a quiet 30-watt box sitting on a desk could genuinely run frontier-class models locally.

Eventually, curiosity took over. I stopped wanting to just press someone else's "run" button—I wanted to understand *why* an engine was fast or slow, *why* memory filled up, and whether "faster" optimizations were secretly making the AI dumber. One step at a time, I started building my own tools and engine:
1. First, I built my own zero-dependency, NeXTSTEP-styled cluster dashboard: **[`jeff-defuser/dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**.
2. Next, together with **Gemini Neon** (my AI co-engineer) and **Gemini Carbon** (code reviewer), I went down the rabbit hole of building a custom inference engine for **[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)**.

What follows is the complete **10-step crash course** (`Step 0` through `Step 9 / V2.31`). At every step, we asked four questions:
1. **What wall did we hit?**
2. **What does first-principles hardware physics say?**
3. **Who in the open-source community can we learn from—and what failed when we tested it?**
4. **What did we actually achieve?**

---

## Before Step 0: Understanding the Machine & the Brain in Plain English

If you understand **two physical mismatches**, every single step below will make intuitive sense.

### Mismatch 1: Your DGX Spark Is Not a Cloud Server
Most official AI engines (like out-of-the-box `vLLM` or `SGLang`) are tuned for giant data-center GPUs like NVIDIA H100s:
- **Cloud GPU (H100):** Has two separate rooms (CPU RAM + GPU VRAM) and a massive **3,350 GB/s** superhighway feeding weights into the GPU cores.
- **Your DGX Spark (`GB10`):** Puts the CPU and GPU inside **one shared 128 GB room** (*Unified Memory*), connected by a **273 GB/s** hallway.

What happens on a 273 GB/s hallway?
- **Math is cheap; moving bytes is expensive.** When 1 to 8 people (or coding agents) use the server, the GPU math cores spend **~90% of their time sitting idle**, waiting for billions of model weights to walk down that 273 GB/s hallway.
- **"CPU Offloading" is a trap.** On a cloud GPU, offloading big tables "from GPU to CPU RAM" saves precious GPU memory. On DGX Spark, CPU RAM and GPU memory are **the exact same 128 GB pool**—so "offloading to CPU" just creates a duplicate second copy inside the same room!

### Mismatch 2: `Qwen4-35B-A3B-FP8` Is Four Different Organs Stitched Together
`Qwen4-35B-A3B-FP8` isn't a plain textbook AI model. Inside its 33 weight files (`safetensors` shards), it has four very different organs:
1. **256 Tiny Specialists per Layer (*MoE — Mixture of Experts*):** Across 40 layers, instead of one giant dense block, each layer has **256 specialist mini-brains** plus 1 shared generalist. Total size is 35 billion parameters, but for each word it writes, it normally wakes up only **8 specialists** (`~3B` active parameters—hence `35B-A3B`).
2. **A Hybrid Memory System (*30 Mamba/GDN Layers + 10 Sparse Attention Layers*):** Most layers (30 of 40) keep a rolling summary state (*Mamba / Gated DeltaNet*), while every 4th layer (10 layers) looks back across the full conversation (*QSA — Qwen Sparse Attention*). That hybrid mix breaks naive conversation-caching in many engines!
3. **A 27-Layer Native Vision & Video Eye:** Lets the model read screenshots, charts, multi-page PDFs, and raw MP4 video files directly.
4. **A Massive Phrase Encyclopedia (*PLE / Engram Dictionary*):** Layer 1 attaches a giant lookup dictionary of common word patterns. Out of 33 model files on disk, **9 entire files (1,565 tensors, over 10 GB!) are nothing but this lookup dictionary**, even though any single word only touches tiny slices of it.

Keep those four organs and that `273 GB/s` shared room in mind. Now let's walk the road from Day 1 to V2.31.

---

## Step 0 — Build the Ruler Before Touching the Engine
**Stage:** Pre-V1 Baseline (`Round 1`) · **Inspiration:** Scientific control + MiaAI Lab's `TensorFold`

### 1. The Problem
When people start tweaking local LLMs, they usually change three flags, ask *"Write me a poem"*, eyeball `tok/s`, and declare victory. Worse, if you experiment directly on your daily-driver machine, one bad crash freezes your whole workspace.

### 2. First-Principles Mindset
**If your ruler wobbles by 15%, every optimization is superstition.** And if a "fast" GPU trick silently corrupts math or JSON by flipping one bit on a brand-new chip (`GB10 / sm_121a`), speed is worthless.

### 3. What We Did
- **Twin-Spark Lab:** Kept my daily-driver **ASUS Ascent GX10** protected and paired it with an identical **MSI EdgeXpert** (`GB10`, 121.6 GiB usable RAM, GPU clocks locked to `1,989 MHz`).
- **Built `spark-llm-bench`:** A repeatable `50/50` scoreboard—**50% solo user snappiness** (short chat, 8K document reading, multi-turn cache reflex) and **50% multi-agent teamwork** (4 and 8 coding agents working simultaneously)—plus **3 greedy `SHA-256` fingerprint checks** (`temperature=0, seed=42` on math, strict JSON, and Python code).
- **Calibrated A/A Noise:** Running identical Stock `vllm/vllm-openai:qwen4` on both machines scored `100.0` (ASUS) vs `101.8` (MSI)—locking our measurement floor to **`±1.8%`** with **`3/3` bit-identical answers**.
- **The Wake-Up Call:** Stock vLLM crawled at **`~37.3 tok/s`** solo, took `2.7 seconds` to read an 8K prompt (`3,175 tok/s`), and still lagged `536–613 ms` on warm follow-ups. Yet on the exact same day, testing MiaAI Lab's **`TensorFold`** (with `DFlash2`) hit **`151.4 tok/s`** on 8K decoding while leaving **`71 GiB` of RAM free** (vs vLLM's `24 GiB`).

### 4. What We Learned
The GB10 chip wasn't slow at all—**Stock vLLM's cloud-server defaults were choking it.**

---

## Step 1 — Turn the Official Knobs First (Zero Code Changes)
**Stage:** Flag-Tuned Official vLLM (`Round 2`) · **Inspiration:** Systematic 14-config sweep across vLLM, TensorFold & SGLang

### 1. The Problem
Before writing custom code or patching vLLM, how far can official command-line flags take us if we simply stop treating DGX Spark like an H100 cloud server?

### 2. First-Principles Mindset
Never perform surgery when removing a heavy backpack solves half the problem. Look for places where default settings waste memory bandwidth or duplicate unified RAM.

### 3. What We Tested (Including Traps We Uncovered!)
Across 14 tested configurations with **zero code edits**, four discoveries stood out:
1. **Stop double-parking in unified RAM (`--engram-config '{"cpu_offload":false}'`):** Turning off CPU offload for the giant phrase table immediately **saved `13.5 GiB` of RAM** (`73.3 → 59.8 GiB`) and doubled 128K conversation capacity!
2. **Stop converting activations on the fly (`--moe-backend marlin`, `+18.8 pts`):** By default, vLLM converted 16-bit live numbers (`BF16`) into 8-bit (`FP8`, `W8A8`) at every layer before multiplying. On 100 cloud users, that saves math; on 1–8 local users, **the conversion overhead took longer than the multiplication itself!** Switching to `W8A16` (`Marlin`—reading `FP8` weights directly against `BF16` activations) gave an instant `+18.8%` leap.
3. **Stop spoon-feeding long documents (`--max-num-batched-tokens 16384`, `+11.7 pts`):** Default `2048` forced the GPU to read an 8K file in four tiny bites. Widening to `16384` boosted 8K reading speed by **`+58%–77%`** (`3,175 → 5,588 tok/s`).
4. **Guessing 2 words beat guessing 3—and `MTP=1` exposed a hidden cache bug!** Stock vLLM's built-in guesser (`MTP=3`) guessed 3 words ahead, but word #3 was wrong **80% of the time**, wasting memory bandwidth. Dropping to `MTP=2` jumped solo speed from `38.0 → 48.0 tok/s`. When we tried `MTP=1`, vLLM internally rounded its memory page size to `2,112` tokens (`4 × 2,112 = 8,448 > 8,000`)—causing **100% cache misses** on 8K prompts (`501 ms → 1,825 ms`)! *(We also tested SGLang ARM64 here and caught its Mamba prefix cache returning `0` cached tokens every single turn.)*

### 4. What We Achieved — and Why We Had to Go Deeper
Composite score jumped **`+42.5%` (`100.0 → 142.5`)** and saved `13.5 GiB` RAM without touching a single line of source code. **And then we hit a brick wall:** official vLLM still couldn't pass `58 tok/s` on 8K docs or break the `~500 ms` follow-up lag wall. To go further, it was time for surgery.

---

## Step 2 — Surgical V1: Transplanting TensorFold's Drafter into vLLM
**Stage:** `Surgical V1` (`Round 3`, Steps A → E++) · **Inspiration:** MiaAI Lab's `TensorFold` + `RadixArk/Qwen4-35B-A3B-Dflash2` + upstream vLLM PRs (`#66787`, `#71874`, `#54912`)

### 1. The Problem
Why was MiaAI Lab's `TensorFold` writing 8K answers at `100+ tok/s` while our best flag-tuned vLLM was stuck at `58 tok/s`? Yet `TensorFold` only had 3 concurrency slots (`PARALLEL=3`), making 4–8 coding agents wait in line, whereas vLLM had industrial-grade batching and native video support.

### 2. First-Principles Mindset
**Combine the best organ from each engine.**
`TensorFold` was fast because instead of vLLM's weak 1-layer built-in `MTP` guesser, it used an external **5-layer `DFlash2` draft assistant** (`0.74 GiB`, [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)) that peeked at 5 internal layers of the big 35B brain (`layers 20, 24, 28, 32, 36`) to accurately guess **7 words at a time**. When 5 out of 7 guesses are right, the big 35B brain traverses the narrow `273 GB/s` hallway **once** and produces **6 words**!

### 3. The Surgery — Including a Failed Experiment That Taught Us an Iron Law
We performed a 6-step controlled transplant (`Steps A → E++`) onto vLLM:
- **Transplanted `DFlash2` (`k=7`) into vLLM:** Adapted upstream vLLM PRs to tap Qwen4's internal post-mix features and run the 5-layer `DFlash2` drafter inside vLLM. **8K writing speed doubled overnight (`49.2 → 108.2 tok/s`, `+120%`)!**
- **Built an Automatic Concurrency "Gearbox" (`Dynamic-K: 7 → 4 → 3`):** Guessing 7 words per user is awesome for 1–2 users, but when 8 agents run at once, `8 × 8 = 64` draft tokens clog the verification step! Adding automatic downshifting (`1–2 users → guess 7`, `3–4 users → guess 4`, `5+ users → guess 3`) lifted 4-agent and 8-agent team speeds to `122.4` and `142.8 tok/s`.
- **Crucial Failed Experiment (`Step D` — Never Compress Draft Memory!):** We thought, *"Hey, the 35B brain uses `FP8` conversation cache (`KV Cache`)—let's compress the tiny 5-layer drafter's `KV Cache` to `FP8` too!"* Result: **speed dropped backwards (`57.9 → 51.0 tok/s`)!** Why? Because a tiny 5-layer model is fragile; rounding its memory made its guesses slightly sloppier, dropping acceptance rates. That failure gave us an iron law kept all the way to V2.31: **`FP8` cache for the main brain, always `BF16` cache for the drafter.**
- **Smashed the 500 ms Follow-Up Wall (`147 ms`):** Tightening hybrid Mamba/Attention cache block alignment slashed warm 8K follow-up delay from **`536 ms` down to `147 ms`** (`-72.6%`—faster than a human blink).

### 4. What We Achieved
**`Surgical V1` was born:** `112.2 tok/s` on 8K docs, `147 ms` warm follow-ups, and strong 8-agent teamwork.

---

## Step 3 — Quitting the X/Reddit `tok/s` Vanity Game (The 1M Real-Work Gauntlet)
**Stage:** 1-Million-Token Multimodal Qualification (`Round 4`) · **Inspiration:** Real-world stress testing + [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)

### 1. The Mindset Shift
On X and Reddit, local AI benchmarks often turn into a vanity contest: *"Look at my screenshot—`X` tokens per second on a 50-word prompt!"*

At Step 3, **we quit playing that game.** Yes, we still want higher `tok/s`, **but naked `tok/s` without a real work scenario or stress test tells you nothing.** What happens when you feed the engine a **1,000,000-token codebase/book (~10,000 pages)**? What happens when 8 agents send 32K-token tasks simultaneously? What happens when you send charts, a 5-page PDF, and a raw MP4 video? Does it spill gigabytes onto slow SSD swap and freeze your Linux machine?

### 2. First-Principles Solution: Packed Mamba Checkpoints & Zero-Copy 26-Tensor Surgery
1. **Fair Baseline Upgrade:** First, we upgraded Official Stock vLLM to its strongest 1M-context multimodal flags (`B=16K`, `cpu_offload=false`) so we weren't beating up a strawman.
2. **Packed Mamba Prefix Caching (`1,024` tokens/page, `4` Mamba checkpoints/page — `patch 0009`):** At 1,000,000 tokens, saving a Mamba rolling-memory snapshot every 128 tokens eats too much RAM, while saving one every 2,000+ tokens ruins follow-up cache hits. Packing **4 evenly spaced Mamba checkpoints inside each 1,024-token block** kept warm follow-ups crisp (`179 ms`) with **zero SSD swap** all the way to `1,000,000` tokens!
3. **Surgical 26-Tensor `BF16` Overlay (`splice/`, `UNCENSORED=0/1`):** Inspecting all 33 weight files revealed a gift: while Qwen4's 256 experts in shards `00001..00030` are quantized to `FP8`, its attention output matrices in shards `00031..00033` are still pure, unquantized **`BF16`**. Using `yanauto`'s Apache-2.0 bilingual Rank-3 edit basis, we hardlinked the first 30 files (**0 extra bytes on disk, original weights 100% untouched**) and surgically edited **only 26 `BF16` tensors** in shards `31..33`—giving an optional `UNCENSORED=1` toggle with zero FP8 degradation.

### 3. What Happened to Rival Engines in the 1M Gauntlet
- **SGLang + DFlash2:** Crashed at 900K–1M tokens—free RAM plunged to `0.42 GiB`, dumped **`6.07 GB` onto SSD swap**, and froze the host machine.
- **Pure C++/CUDA Engine:** Fast on short text, **zero vision/PDF/video support**, and timed out at 900K & 1M tokens.
- **TensorFold:** Gentle on RAM (`50+ GiB` free) and passed 1M solo, but bottlenecked 4–8 concurrent agents behind its 3-slot queue and fell back to frame-sampling on video.
- **Surgical V1:** **Only engine to sweep all 4 pillars** (`6/6` up to 1M tokens, `5/5` native video/PDF/OCR, 8-agent stress, `0.00 MiB` swap).

---

## Step 4 — Surgical V2: Open-Source Cross-Pollination & Native GPU Kernels
**Stage:** `Surgical V2 (H3)` (`Round 5`) · **Inspiration:** [`sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark) + Custom `sm_121a` CUDA/C11 Surgery

### 1. The Problem
Surgical V1 survived 1M context, but free OS RAM dipped to `15.95 GiB` under heavy load (close to our `15 GiB` safety floor), conversation memory topped out at `2.28M` tokens, and restarting the container took nearly **5 minutes** of GPU compiler warmup.

### 2. The Power of Open Source (`sfxnz`) + Unified-Memory Physics
Around this time, another builder in the open-model community—**[`sfxnz`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark)**—shared brilliant DGX Spark infrastructure tricks under Apache-2.0 / MIT. **This is the magic of open source:** nobody builds in a vacuum; we study each other's work, test every piece on our own ruler, and everyone gets better.

Combining `sfxnz`'s breakthroughs with our own `DFlash2` surgical stack unlocked **three massive physical wins**:
1. **Evicting the Giant 9-Shard Phrase Dictionary from RAM (`O_DIRECT Linux AIO`):** Remember those 9 weight files (`1,565` tensors!) holding nothing but the Layer-1 phrase lookup dictionary (`PLE`)? Why let them eat unified RAM 24/7—and why let Linux's file cache (`Page Cache`) keep a secret duplicate copy of `38.77 GB` of weights in RAM after boot? Using `512-byte` aligned `O_DIRECT` (which bypasses Linux's duplicate file cache completely):
   - Main weights streamed into GPU memory in **`13.7 seconds` (`2.82 GB/s`)** with **zero lingering cache bloat**.
   - All 9 dictionary shards were **skipped at boot** and streamed tiny slices on-demand straight from NVMe SSD in sub-milliseconds (overlapping asynchronously with Layer 0!).
   - Paired with `float16` Mamba state memory, **we reclaimed `~20 GiB` of unified RAM**—raising free OS RAM to **`22.5 GiB`** *while simultaneously expanding conversation memory from `2.28M` to **`4.12 million` tokens**!*
2. **Slashing Reboot Time from ~5 Minutes to `65 Seconds` (`CuTeDSL` Disk Cache):** Saved the 52–54 compiled startup GPU blocks as `.o` ELF files on disk (`0.06s` reload on subsequent boots) and trimmed bloated CUDA Graph recordings down to 6 seconds.
3. **Writing Custom Native GB10 (`sm_121a`) GPU Kernels (`CUDA / C++ / PTX`):** We routed long-document reading (`M ≥ 256/2048`) to a custom Blackwell FP8 TensorCore reading kernel (`T2-2`), added a compressed `nvfp4` vocabulary head for the drafter (`PR #71743`), and ran the entire server at an average of just **`30.1 Watts`** (less than an old desk lamp!).

### 3. Sidebar Lesson: Why Write Native GPU Kernels—and How Can a Non-Programmer Do It?
People often ask two questions: *"Why are custom CUDA/PTX kernels faster than PyTorch?"* and *"How did a non-programmer end up shipping custom CUDA and PTX assembly?"*

- **Why it's faster (plain physics):** Generic Python/PyTorch operations are written to work on *every* GPU, often geared toward giant cloud chips (`sm_90`/`sm_100`). Every separate operation reads numbers out of RAM, does a tiny bit of math, and writes them back to RAM. On GB10's narrow `273 GB/s` hallway, those extra round-trips kill speed. A native **`sm_121a` CUDA/PTX kernel** speaks GB10's exact hardware dialect—fusing steps together so data stays inside ultra-fast on-chip registers (`0` memory spills), unpacking 4 compressed `FP8` bytes into `BF16` in a few hardware instructions, and xor-arranging shared memory lanes so 32 threads never jam at the same memory bank door.
- **Why it's achievable now:** Two years ago, you needed years of specialized C++/CUDA training to even attempt this. Today, **AI models like Gemini Neon know low-level PTX and C11 fluently**. What the AI *cannot* replace is the human holding the compass: insisting on real-world benchmarks, checking hardware disassembly (`cuobjdump -sass` confirming `0` spills), and rejecting anything that breaks parity. That realization was one of the biggest lessons of my entire DIY crash course.

---

## Step 5 — The "Poteto Prompt": Cut 64% of the Code, Lock Old Bugs & Prove Math with `Z3`
**Stage:** Production Hardening (`Round 6`) · **Inspiration:** [Poteto (`@poteto`)](https://github.com/poteto) ([X `@poteto`](https://x.com/poteto)) + Microsoft `Z3` Theorem Prover

### 1. The Problem
After five rounds of rapid prototyping, our working folder had ballooned to **24,590 lines** of scripts, old V1 backup folders, experimental microbenchmarks, and half-retired hooks. Fast vibe-coded prototypes turn into fragile spaghetti if you don't clean house.

### 2. First-Principles Mindset (Borrowing Poteto's Prompt!)
For Step 5, I borrowed **[Poteto](https://github.com/poteto)**'s famous engineering prompt mindset:
> *"Cut 50% of the codebase, make it faster, and turn every old bug into a permanent lesson."*

### 3. What We Did
- **Beat the 50% Diet Target (`-63.83%` Code Cut):** Deleted dead V1 directories, folded overlapping patches, stripped brittle experimental startup code, and shrank non-log production code from **`24,590` lines down to `8,895` lines**—*even after adding* 4 ahead-of-time (`AOT`) compiled `sm_121a` CUDA extensions (`O1` W8A16 decode MoE, `T2-2` prefill MoE, `O6` fused DFlash2 KV append, and `O2/T2-1` dense—all verified with **`0` register spills**).
- **Turned 13 Painful Bugs into Permanent Locks (`B1..B13`):** Every historical bug we had ever stepped on (like the `2,112` block-size cache miss trap, scheduler orphaned speculative steps, or `O_DIRECT` alignment edge cases) became an automated regression test in [`tests/engine/`](../tests/engine/README.md).
- **Used `Z3` Mathematical Proofs Instead of Just Hoping Tests Pass (`I1..I7`):** Normal software tests check 10 or 100 sample inputs. For low-level memory math—like *"Can two GPU threads ever collide in shared memory?"* or *"Can a 512-byte direct SSD read ever cross a buffer boundary?"*—we used the **`Z3` theorem prover** to check *every mathematically possible input* in 2.56 seconds (`25/25` formal proofs passing—explained in plain language in [`tests/proofs/PROOF_SUMMARY.md`](../tests/proofs/PROOF_SUMMARY.md)).

---

## Step 6 — Surgical V2.1 Gold: The Big Pivot — Quality Over `tok/s`
**Stage:** `Surgical V2.1 Gold (knob_c)` (`Round 7`) · **Inspiration:** `sfxnz`'s KL Ablation Clue + **My Daily-Driver & Subagent Rule**

### 1. Where This Idea Came From
At the end of Step 5, Surgical V2 (`U0`) was flying at **`95.10 tok/s`** average clean decode (`130 tok/s` on 8K docs!). Why was it *that* fast? Partly because in Step 4 we had enabled **`T2-1`** (adapted from `sfxnz`), which compressed Qwen4's **160 dense "spine" layers** (`shared_expert`, `gdn`, `qsa`) and its **248,320-word final vocabulary head (`lm_head`)** from 16-bit (`BF16`) down to 8-bit (`MXFP8 / FP8`).

Inside `sfxnz`'s repo, we had noticed an experimental script (`fp8_dense_kl_ablation.py`) checking word-probability drift (`KL divergence`), though `sfxnz` left `T2-1` turned **ON** by default for maximum speed.

Before promoting V2 onto my daily-driver ASUS GX10, I paused and set **two non-negotiable personal rules**:
1. **Quality is ALWAYS #1 over `tok/s`.** If an optimization costs even a tiny bit of reliability, turn it off.
2. **Don't test Olympiad math or LeetCode puzzles—test my actual life as a non-programmer:**
   - **Job 1 (My Daily Driver):** Bilingual English/Chinese writing, translation, tone drafting, summarizing reports, reading charts/PDFs/screenshots.
   - **Job 2 (Gemini Neon's Local Subagent):** Acting as a tireless local "worker bee" for Gemini Neon—reading long folders of documents, extracting **strict JSON** (zero markdown chatter when forbidden!), following multi-rule `IFEval` constraints, tracking facts across 12 budget updates in 128K+ docs, and calling tools cleanly.

### 2. Catching Silent "Brain Drift" Under the KL Microscope
We built two new instruments in `bench/`:
- **The R1 "Brain Microscope" (`bench/kl_probe.py`, 70 probes):** Instead of just checking final text, it inspected the model's top-5 internal word probabilities (`logprobs`) at every token compared to untouched Official Stock vLLM (`BF16` dense + `BF16 lm_head` + `float32` Mamba).
- **The R2 180-Case Real-Work Audit (`bench/quality_suites.py`)** + **51-Prompt Blind Judge.**

**What the microscope caught red-handed:**
- With `T2-1` turned ON (`surgical_u0`), probability drift (`Forward KL`) jumped to `0.04730 nats`, Subagent strict JSON/constraint accuracy **dropped `-8.0 percentage points`** (`58% → 50%`), and it committed **3 real factual/formatting errors** (for example, printing `# Reasoning` markdown headers when strictly ordered to return pure JSON!).
- By testing 4 isolated switches (`Knob A`, `Knob B`, `Knob C`, `Knob CB`), we proved **exact blame**:
  - `MXFP8` dense layers caused **23.0%** of the drift and **all 3 factual/JSON errors**.
  - `FP8 lm_head` caused another **12.9%** of the drift.
  - Meanwhile, **`float16` Mamba memory caused `-0.7%` drift (zero harm—pure statistical noise)** while saving huge amounts of RAM!

### 3. The Decision That Defined This Project (`Knob C` → `Surgical V2.1 Gold`)
We flipped `T2-1` **OFF by default** (`QWEN4_T21_HYBRID_DENSE=""`).
- Yes, clean average speed stepped down from `95.10 tok/s` to **`83.07 tok/s`**.
- In exchange: **100% of factual and formatting KL errors vanished (`3 → 0`)**, critical glitches stayed **`0`** (Stock vLLM actually hit `1` infinite repetition loop and `1,210 MiB` of SSD swap!), and we still ran **2.01× faster** than Stock vLLM (`41.23 tok/s`) with **3.08× more conversation memory (`3.96M` tokens)** and **`0.00 MiB` swap**.
- Full breakdown: **[`docs/quality-audit-report.md`](quality-audit-report.md)**.

---

## Step 7 — Surgical V2.2 Golden: Open Source Wins Again (Whole-Chip Thinking)
**Stage:** `Surgical V2.2 Golden` · **Inspiration:** [`Djordje-Stojanovic/dgx-spark-inferencetune`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune)

### 1. The Problem
Once V2.1 Gold was serving my daily agents (`Pi`, `Hermes`, `DSH`, `Kimi Code`), we asked: *"Can we win back the speed we gave up in V2.1 **without touching a single bit of the 35B brain's accuracy**?"*

### 2. First-Principles Mindset & Open-Source Filtering
Another DGX Spark builder, **[`Djordje-Stojanovic`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune)**, published tuning experiments for `Qwen4-35B-A3B`. Instead of blindly copying everything, we audited 4 public ideas against our strict "100% lossless to the 35B target brain" rule—**rejecting 2** that were fork-specific or already superseded by our patches, and **verifying 2 brilliant physical wins**:

1. **Look at the CPU, Not Just the GPU (`Cortex-X925` Big-Core Pinning):**
   GB10's 20-core ARM CPU is split in half: **10 fast `3.90 GHz` performance cores (`Cortex-X925`, cores `5-9, 15-19`)** and **10 slower `2.81 GHz` efficiency cores (`Cortex-A725`, cores `0-4, 10-14`)**. Live thread inspection revealed a shocker: Linux's energy-saving scheduler was parking our main `VLLM::EngineCore` and Rust API server **on the slow 2.81 GHz cores!** Simply pinning Docker to the 10 fast cores (`--cpuset-cpus="5-9,15-19"`) gave **`+4.6%` faster short chat** and **`-6.5%` faster warm cache replies** for free.
2. **Put the *Drafter Assistant* on a Diet, Never the Main Brain (`patch 0011`):**
   Remember speculative decoding? The tiny 5-layer `DFlash2` assistant *only proposes guesses*; the 35B main brain still grades every single word with 100% full strictness. That means shrinking `DFlash2`'s body weights (`400 MiB` MLP/fc layers to `nvfp4` + `90 MiB` attention layers to `fp8`) is **mathematically lossless to the final answer**! Drafter layer time plunged from **`2.31 ms → 0.86 ms`** (`-63%`).

### 3. What We Achieved
- Short solo decode rose to **`68.22 tok/s` (`+6.6%`)**, 8K long-doc decode jumped to **`74.18 tok/s` (`+15.2%`)**, free unified RAM rose by **`+1.73 GiB` (`24.31 GiB` free)**, and greedy outputs remained **`3/3` SHA-256 bit-identical** to V2.1!
- Full report: **[`docs/surgical-v22-tuning-report.md`](surgical-v22-tuning-report.md)**.

---

## Step 8 — Surgical V2.3 Golden: Making the Model Smarter at Runtime (`8 → 12` Experts)
**Stage:** `Surgical V2.3 Golden` · **Inspiration:** Academic Paper (Ebing & Glavaš, EMNLP 2026) + Open-Source Flip by [`namastex888`](https://github.com/sgl-project/sglang/issues/57122)

### 1. Where This Idea Came From (Paper + Open-Source Experiment)
Up to V2.2, every optimization made the engine faster, cleaner, or safer—while matching the stock model's `~81%` intelligence ceiling. Then an awesome chain reaction happened in the open-source community:
1. **The Academic Paper:** Researchers **Ebing & Glavaš** (*"Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs"*, EMNLP 2026, `arXiv:2612.13386`) studied what happens when you wake up *fewer* experts per word at runtime (say `8 → 4`) to save compute, introducing a router-scaling formula (`Eq. 4 / token_alpha`) to keep quality stable.
2. **The Open-Source Flip:** Community hacker **[`namastex888`](https://github.com/sgl-project/sglang/issues/57122)** (`sglang#57122`, PR `#57197`, Reddit `r/Qwen_AI`) asked the opposite question on `Qwen4-35B-A3B`: *"All 256 experts are already sitting in memory! What if we wake up **more** experts (`8 → 16` + `Eq. 4`) at runtime without any retraining?"* On their workstation `RTX PRO 6000` (`~1,800 GB/s` GDDR7 memory), `k=16 + Eq. 4` noticeably boosted hard reasoning!

### 2. Testing Against GB10's `273 GB/s` Physics (Why `16` Failed and `12` Won)
We didn't blindly copy `k=16 + Eq. 4`. Why? **First-principles bandwidth math:** an RTX PRO 6000 has **`6.5×` wider memory bandwidth** than DGX Spark's `273 GB/s` unified memory! Each FP8 expert weighs `3.15 MB`; across 40 layers, doubling experts from `8 → 16` hauls way more weight bytes down our narrow hallway.

So we ran a controlled 4-way A/B test on GB10 (`k=8` stock, `k=12` plain, `k=12 + Eq. 4`, and `k=16 + Eq. 4`):
- **`k=16 + Eq. 4` — REJECTED on GB10:** Step latency ballooned **`+37.2%`**, throughput dropped `-23.5%`, and shifting the probabilities too far from our `k=8`-trained `DFlash2` drafter lowered draft acceptance and actually hurt Python coding (`5/8 → 4/8`), finishing **`+38.6%` slower** overall!
- **`k=12` Plain (Zero `Eq. 4` Hook Needed!) — THE GB10 SWEET SPOT:** Simply passing `--hf-overrides '{"text_config":{"num_experts_per_tok": 12}}'` (zero image rebuild, zero Python hook overhead!) hit magic balance:
  - **24-Task Coding/Math/Logic/Tool Battery:** Jumped from `20/24 (83.3%)` to a **perfect `24/24 (100%)`**!
  - **Full 180-Case Real-Work Audit:** Jumped from `146/180 (81.11%)` to **`154/180 (85.56%)`** (`+4.44 pp`, `+11` tasks fixed vs `-3`), **surpassing Official Stock vLLM (`81.67%`)**!
  - **Subagent & Strict Formatting (`Suite 1`):** Skyrocketed **`+14.0 percentage points`** (`56% → 70%`, including **`+26.7 pp`** on strict `IFEval` constraints!).

### 3. The Counter-Intuitive Discovery: Slower `tok/s`, Faster Real Completion!
On paper, waking up 50% more experts per word reduced raw `tok/s` by `~11%–17%` on short prompts (and only `-4.1%` across all 45 real 20K–164K long-context tasks: `75.5 → 72.4 tok/s`).
**Yet on the 24-task reasoning battery, `k=12` finished `7.4%` FASTER on a real wall clock (`130.9s` vs `141.3s`)!** Why? Because with 12 specialists consulting on every step instead of 8, the model second-guessed itself far less—**cutting rambling `<think>` tokens by `-19.0%`**. Getting it right cleanly on the first try beats generating confused retries fast.
- Full report: **[`docs/surgical-v23-upgrade-report.md`](surgical-v23-upgrade-report.md)**.

---

## Step 9 — Surgical V2.31 Golden: Trust Nothing, Audit Everything
**Stage:** `Surgical V2.31 Golden` (Current Default) · **Credit:** Post-Deployment Code Review by **Gemini Carbon**

### 1. The Hidden Bug Caught in Review
V2.3 (`k=12`) was already working great and passing every accuracy test. Why didn't anyone notice anything was broken? **Because nothing crashed.**

During a post-deployment code review, **Gemini Carbon** inspected how our V1/V2 custom CUDA kernels interacted with V2.3's new `k=12` setting—and spotted two silent performance leaks:
1. **A Hardcoded `8` Inside C++ (`O1` Silent Fallback):** Back when we wrote our custom `O1` `sm_121a` W8A16 MoE GPU kernel (`kernels/moe_w8a16_sm121.cu`), Qwen4 always used `8` experts. So the C++ code had `kTopK = 8` hardcoded (`TORCH_CHECK(topk_ids.size(1) == 8)` and bit-shift `>> 3`). Under `k=12`, `O1` threw an internal C++ error on the first call, our Python safety wrapper caught it quietly so the server wouldn't crash, and **the engine silently fell back to generic Triton (`W8A8`) for the rest of the run!**
2. **A Conservative Batch Cap (`QWEN4_O1_MAX_M=1`):** Even before V2.3, `O1` was capped at `M=1` token—meaning whenever `DFlash2` checked `1 + 7 = 8` draft words at once (`M=8` for 1 user, `M=16` for 2 users, `M=20` for 4 users), `O1` wasn't even running!

### 2. First-Principles Mindset
**Silent fallbacks are both a blessing and a trap.** Safety fallbacks keep production servers alive, *which also means they hide performance regressions unless you audit your assumptions whenever a parameter changes.*

### 3. What We Fixed (and One Idea We Tested & Rejected!)
1. **Generalized `O1` (`moe_w8a16_sm121.cu`) to Dynamic `top_k = 1..16`:** Added dedicated unrolled fast paths for `k = 8, 12, 16` plus any `1..16`, verified **100% bit-exact (`max_diff = 0.0`)** at `k=8`, `0.999990` cosine similarity against FP32 reference at `k=12`, and zero out-of-bounds reads under `compute-sanitizer`.
2. **Widened `QWEN4_O1_MAX_M` from `1` to `20`:** Cold-L2 silicon microbenchmarks proved `O1 W8A16` beat generic Triton across every 1-to-4 agent speculative batch size at `k=12`—saving **`2.15 to 4.26 milliseconds` per decode step** across 40 layers!
3. **Tested All-FP8 Drafter (`CandB`) vs V2.2's NVFP4/FP8 Drafter (`CandA`) — and Kept `CandA`:** We wondered if changing the 5-layer `DFlash2` drafter from 4-bit `nvfp4` MLP to 8-bit `fp8` would align better with `k=12`. Real benchmarks said **no**: Python coding speed dropped from `100.88 → 88.48 tok/s` (`-12.3%`) with zero accuracy gain. Having a calibrated ruler saved us from shipping a regression!

### 4. What We Achieved
With **`3/3` bit-exact greedy SHA-256 parity** against V2.3 (`k=12`), **Surgical V2.31 Golden** clawed back **`+2.8%` overall `spark-bench` score**, **`+4.2%` single-user score**, **`+21.5%` 8K long-doc decode speed (`44.84 → 54.50 tok/s`)**, and **`+27.7%` prose streaming speed**—while preserving every ounce of V2.3's `85.56%` real-work intelligence and `0.00 MiB` swap.
- Full report: **[`docs/surgical-v231-tuning-report.md`](surgical-v231-tuning-report.md)**.

---

## Epilogue: 7 Takeaways from a Non-Programmer's Inference Engine Crash Course

If I look back at this repo two years from now, here are the seven lessons I never want to forget:

1. **Build the ruler before touching the engine.** Without twin-machine parity (`±1.8%`) and real-work tests, 80% of "optimizations" are illusions.
2. **Respect physical hardware over cloud defaults.** Unified memory (`128 GB` shared room) and narrow bandwidth (`273 GB/s` hallway) flip data-center rules upside down.
3. **Ignore X/Reddit `tok/s` vanity screenshots.** If an engine can't hold a 1M-token book, serve 8 concurrent agents, read PDFs/videos, and stay at `0` swap, its short-prompt `tok/s` is just a party trick.
4. **Quality beats raw speed every single time.** Giving up `95 → 83 tok/s` in V2.1 to eliminate JSON/factual drift—and trading a few `tok/s` in V2.3 (`k=12`) for `+14%` smarter subagents and shorter thinking—made the daily experience night-and-day better.
5. **Open source is a relay race.** From **MiaAI Lab**'s lighthouse (`TensorFold` & `sparkDash`), to **`sfxnz`**, **`RadixArk`**, **`yanauto`**, **`Djordje-Stojanovic`**, **`namastex888`**, **Ebing & Glavaš**, **[Poteto](https://github.com/poteto)**, and **vLLM PR authors**—we stood on giants' shoulders, tested honestly, and passed our findings forward.
6. **Clean your code and lock your old bugs.** Cutting `64%` of dead code and turning old bugs + math assumptions into `B1..B13` tests and `Z3` proofs kept the stack sane as we iterated to V2.31.
7. **With first principles and great AI partners, low-level systems DIY is open to everyone.** Going from vibe-coding Tetris to co-engineering zero-spill `sm_121a` CUDA/PTX kernels with **Gemini Neon** and **Gemini Carbon** proved that curiosity, humility, and rigorous testing matter more than credentials.

*— Jeff (`@jeff-defuser`), Gemini Neon & Gemini Carbon · December 2026*
