# Qwen4 DGX Spark Surgical V2.31 Golden

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.zh-TW.md">繁體中文</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-Surgical%20V2.31%20Golden-goldenrod.svg" alt="Version: Surgical V2.31 Golden">
  <img src="https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: NVIDIA DGX Spark GB10">
  <img src="https://img.shields.io/badge/Model-Qwen4--35B--A3B--FP8-purple.svg" alt="Model: Qwen4-35B-A3B-FP8">
  <img src="https://img.shields.io/badge/Context-1M%20Tokens%20(10%2C000%20Pages)-orange.svg" alt="Context: 1M Tokens">
</p>

**A Quality-First custom inference engine for running [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on a single NVIDIA DGX Spark (GB10, 128 GB Unified Memory) — and a step-by-step engineering journal of how a non-programmer went from vibe-coding Tetris to DIY-building a formally verified serving stack.**

Built and battle-tested on twin DGX Spark systems: **ASUS Ascent GX10** (daily production) and **MSI EdgeXpert** (experiment lab).

**Contributors:** **[Jeff (`@jeff-defuser`)](https://github.com/jeff-defuser)** · **Gemini Neon** *(AI Co-Engineer)* · **Gemini Carbon** *(AI Code Reviewer)*

> **Read the full step-by-step story first:** [**From Stock vLLM to Surgical V2.31 — The Complete First-Principles Roadmap →**](docs/roadmap-v1-to-v231.md)

---

## Why This Repository Exists (A Note to Future-Me & Fellow Vibe Coders)

This is my first real engineering repository on GitHub. It serves two purposes:

1. **If you own an NVIDIA DGX Spark:** You can clone this repo and immediately deploy a rock-solid, 1-million-token multimodal [`Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) server that is nearly **2× faster** than out-of-the-box vLLM, holds **3× more conversation memory** (`~3.96 million` tokens, `0` SSD swap), and actually answers **more accurately** than stock defaults (`85.56%` vs `81.67%` across 180 real daily & agent tasks).
2. **If you are curious *how* we got here:** This repo records every step, every pivot, every failed experiment, and the **first-principles mindset** behind `V1 → V2.31`—written in plain language for normal humans, not compiler specialists, so I can look back months or years from now and remember how each decision was made.

### From Copy-Pasting Without a Brain to Building My Own Tools & Engine

A few months ago, I had almost zero computer science, math, or LLM systems background. I started out vibe-coding tiny browser Tetris games.

When I first got my DGX Spark and wanted to run Local AI, my workflow was 100% "no brain": go to GitHub, grab **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)**'s engine (`TensorFold`) and monitoring dashboard (`sparkDash`), run the script, and hope it worked. **Huge shoutout to [Mia's AI Lab](https://x.com/MiaAI_lab)**—Mia was like a distant mentor and lighthouse showing what these compact desktop supercomputers could actually do.

Fast-forward to today, and step by step I began building my own instruments and my own engine:
- Replaced black-box monitoring with my own zero-dependency NeXTSTEP dashboard: **[`jeff-defuser/dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**.
- Built a twin-machine measurement harness (`spark-llm-bench`) and co-engineered this custom inference engine from the ground up with AI partners (**Gemini Neon** and **Gemini Carbon**).
- Built a zero-pollution long-horizon agentic harness (**[`harness/`](harness/README.md)** · companion benchmark suite **[`jeff-defuser/dgx-spark-agentic-harness`](https://github.com/jeff-defuser/dgx-spark-agentic-harness)**) so local `Qwen4-35B-A3B` subagents in **Pi** and **Hermes** execute multi-hour autonomous jobs (`1,460+` tasks, `504K` context probe, `c=16` concurrent storm) with `100%` completion reliability.

This repo isn't here to brag or compete in X/Reddit "`tok/s` screenshot Olympics." Without real-world workloads—long books, strict JSON coding subagents, charts/PDFs/videos, and zero disk thrashing—naked `tok/s` numbers tell you nothing. Our principle is simple: **Quality comes first, and real-world speed comes from respecting hardware physics and learning openly from the community.**

---

## A 2-Minute Plain-Human Primer (No CS Degree Needed)

Before looking at the roadmap, five simple physical facts explain **95%** of every decision in this repo:

1. **Unified Memory (One Shared 128 GB Room):**
   Cloud servers (like an H100) have two separate rooms: CPU RAM and super-fast GPU VRAM. Your DGX Spark (`GB10`) puts the CPU and GPU in **one shared 128 GB room**. Software built for cloud servers often "offloads data from GPU to CPU to save VRAM"—which on a DGX Spark literally means keeping **two copies of the exact same suitcase inside the same room**, wasting gigabytes for nothing.
2. **Memory Bandwidth (`273 GB/s` — Fast Brain, Narrow Doorway):**
   GB10 calculates math blazingly fast, but the hallway carrying model weights from memory into the math cores only moves `273 GB/s` (compared to `1,800–3,350+ GB/s` on giant workstation/cloud GPUs). When 1 to 8 users/agents are chatting, the chip spends **90% of its time waiting for weights to walk through that doorway**, not doing math. Every byte you avoid hauling through that doorway makes the AI faster.
3. **Mixture of Experts / MoE (256 Specialists, Only Consulting a Few Per Word):**
   `Qwen4-35B-A3B` has 35 billion parameters total, organized as **256 tiny specialist sub-brains ("experts")** on each of its 40 layers. By default, for each word it writes, a router picks **8 experts** (`~3B` active parameters). Later (in V2.3), we discovered that waking up **12 experts** per word makes the model noticeably smarter at strict rules and coding—for only a modest hallway cost.
4. **Speculative Decoding / Fast Drafter (`DFlash2` — Guess 7 Words, Check Once):**
   Hauling billions of weights through the narrow doorway just to produce *one word* is wasteful. If a tiny `0.8 GB` assistant model (`DFlash2`) quickly guesses **7 words ahead**, the big `35B` brain can grade all 7 guesses in **a single doorway trip**—doubling writing speed without changing the big brain's standards by even 0.01%.
5. **Why Write Native GPU Kernels (`CUDA / C++ / PTX`)—and How Can a Non-Programmer Do It?**
   High-level Python frameworks are like cooking through three translators using generic recipes written for giant cloud kitchens—making extra trips to the fridge (RAM) at every step. A custom `CUDA / PTX` kernel speaks directly to GB10's exact chip dialect (`sm_121a`), carrying a full tray in **one** trip and arranging shared counter space so 32 workers never bump elbows. Two years ago, writing zero-spill GPU assembly required a veteran systems programmer. Today, if a human provides first-principles questions, real-world skepticism, and a strict ruler, an AI co-engineer like **Gemini Neon** makes custom low-level kernel surgery completely achievable.

---

## The Journey from Stock vLLM to Surgical V2.31 Golden

Every version of this engine came from hitting a real wall, borrowing openly from open-source pioneers or academic papers, testing on real hardware, and throwing away ideas that didn't survive. Here is how the story unfolded in plain words *(for the full step-by-step journal with every failed experiment and pivot, read **[`docs/roadmap-v1-to-v231.md`](docs/roadmap-v1-to-v231.md)**)*:

**Before V1 — Build the ruler, then turn the official knobs.** Before touching a single line of engine code, we paired two identical DGX Sparks (keeping my daily-driver ASUS GX10 safe while experimenting on an MSI EdgeXpert) and locked measurement noise down to `±1.8%` with strict answer-hash checks. On Day 1, out-of-the-box vLLM crawled at `~36–37 tok/s`, yet MiaAI Lab's `TensorFold` flew on the exact same machine—proving our GB10 chip wasn't slow; cloud-server defaults were choking it. Simply fixing four cloud assumptions with official flags—turning off unified-RAM "CPU offload" double-parking (`13.5 GiB` saved instantly!), widening reading batches, switching small-batch expert math (`W8A16`), and tuning built-in lookahead—boosted overall performance by `+42.5%` without editing any code. And right there, official flags hit a brick wall.

**Surgical V1 — Our first real surgery, and quitting the `tok/s` vanity game.** Why was `TensorFold` still twice as fast on long documents? Because it used a tiny 5-layer draft assistant (`RadixArk`'s `DFlash2`) to guess 7 words ahead, whereas vLLM had stronger multi-agent scheduling and native video support. So we performed an actual transplant: grafting `TensorFold`'s `DFlash2` drafter idea onto vLLM, adding an automatic "gearbox" (`7 → 4 → 3` guesses) so 8 agents talking at once wouldn't jam the hallway, and learning our first lesson from a failed test (*never compress the tiny drafter's own memory*). That doubled 8K writing speed to `112 tok/s` and cut follow-up lag from `536 ms` to `147 ms`. Next, we quit the X/Reddit "`tok/s` screenshot" game for good and threw a real **1-million-token (~10,000-page) multimodal stress test** at every engine. By packing 4 Mamba memory checkpoints into every 1,024-token page—and building a zero-copy 26-tensor `BF16` overlay (`splice/`, based on `yanauto`'s Heretic work)—Surgical V1 sailed through 1M tokens, PDFs, and MP4 video with **zero SSD swap**, while rival setups ran out of memory or timed out.

**Surgical V2 — Open-source cross-pollination, native GPU kernels, and the Poteto cleanup.** Even after passing 1M context, free RAM was tight and reboots took nearly 5 minutes. Studying open-source DGX Spark work by [`sfxnz`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark) unlocked a huge leap: Qwen4 carries 9 massive weight files that are nothing but a Layer-1 phrase lookup dictionary. By streaming that dictionary straight from NVMe SSD on demand (`O_DIRECT`, bypassing Linux's duplicate file cache), writing native GB10 (`sm_121a`) CUDA/PTX kernels, and caching compiled startup blocks on disk, we reclaimed `~20 GiB` of RAM, expanded conversation memory to `~4.12 million` tokens, and cut warm reboots to `65 seconds` at just `30 Watts`. Then, borrowing **[Poteto](https://github.com/poteto)**'s famous engineering prompt mindset (*"cut 50% of the codebase, make it faster, and learn from old bugs"*), we deleted **`63.8%`** of our accumulated prototype clutter, locked 13 old bugs (`B1..B13`) into regression tests, and used Microsoft's `Z3` math solver to formally prove 7 low-level memory rules.

**Surgical V2.1 Gold — The big pivot: choosing brain quality over speed charts.** At `95 tok/s`, V2 looked unbeatable on paper. Before trusting it as my daily driver on ASUS GX10, though, I set one strict rule: don't test Olympiad puzzles—test my two real everyday jobs as a non-programmer (**bilingual daily writing/reading** and **strict JSON / instruction-following as Gemini Neon's local subagent**), and put quality 100% ahead of `tok/s`. We built a word-by-word "Brain Microscope" (`KL divergence`) plus a 180-task real-work audit, and caught V2's compressed dense spine layers (`T2-1`) causing 3 factual and strict-JSON errors (like leaking `# Reasoning` markdown into pure JSON tool calls). We immediately turned `T2-1` **off** (`knob_c`), happily giving up `95 → 83 tok/s` to bring factual and formatting regressions down to **zero**—still **2× faster** and **3× more spacious** than Stock vLLM.

**Surgical V2.2, V2.3 & V2.31 Golden — Whole-chip eyes, a smarter brain at runtime, and trusting nothing.** Once quality was locked in, open source kept making the engine better. In **V2.2** (inspired by [`Djordje-Stojanovic`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune)), we checked the CPU side of GB10 and discovered Linux was parking our engine on the 10 slow efficiency cores (`2.81 GHz`) instead of the 10 fast `3.90 GHz` `Cortex-X925` cores! Pinning to the fast cores and shrinking *only* the draft assistant's weights (100% lossless to the 35B main brain) won back `+6.6%` to `+15.2%` speed and `+1.73 GiB` free RAM. In **V2.3**, combining an EMNLP 2026 paper (Ebing & Glavaš) with an open-source experiment by [`namastex888`](https://github.com/sgl-project/sglang/issues/57122), we tested waking up more specialist experts per word at runtime: `16` experts choked GB10's `273 GB/s` memory hallway, while **`12` experts (`k=12` plain)** hit the sweet spot—lifting our 180-task real-work accuracy from `81.11%` to **`85.56%`** (beating official Stock vLLM, with **`+14%`** on strict subagent tasks!) and cutting rambling `<think>` chains by `-19%` so hard reasoning tasks actually finished *faster* on a stopwatch. Finally, in **V2.31**, a post-deployment code review by **Gemini Carbon** caught that our custom `O1` CUDA kernel still had `8` experts hardcoded in C++ and was silently falling back to slower generic code under `k=12`! Generalizing `O1` to `1..16` experts and widening it to cover multi-word draft checks (`MAX_M=20`) clawed back **`+21.5%` 8K decode** and **`+27.7%` prose speed** with 100% bit-identical answers.

---

## Measured Real-World Results (`1× NVIDIA DGX Spark GB10`)

Tested head-to-head against official `vllm/vllm-openai:qwen4` at **`1,048,576` (`1M`) context** on identical GB10 hardware (`1,989 MHz` locked clock), combining `spark-bench` speed tests with our **180-case real-work audit** (Subagent JSON/rules, bilingual daily writing, 20K–164K long documents, and OCR/PDF/multimodal):

| What Matters in Daily Use | Official Stock vLLM (`k=8`) | Surgical V2.1 Gold (`k=8`) | Surgical V2.2 Golden (`k=8`) | Surgical V2.3 (`k=12`) | **Surgical V2.31 Golden (`k=12`, Default)** |
|---|---:|---:|---:|---:|---:|
| **180-Task Real-Work Accuracy** | `147/180 (81.67%)` | `146/180 (81.11%)` | `146/180 (81.11%)` | **`154/180 (85.56%)`** | **`154/180 (85.56%)`** *(bit-exact)* |
| **Subagent JSON & Strict Rules (`N=50`)** | `29/50 (58.0%)` | `28/50 (56.0%)` | `28/50 (56.0%)` | **`35/50 (70.0%)`** | **`35/50 (70.0%)`** (**`+14.0 pp`**) |
| **Long-Doc Fact Tracking 20K–164K (`N=45`)** | `43/45 (95.6%)` | `43/45 (95.6%)` | `43/45 (95.6%)` | **`44/45 (97.8%)`** | **`44/45 (97.8%)`** |
| **Total Time to Finish All 180 Tasks** | `2,295.3 s` | `1,231.8 s` | `~1,231.8 s` | `1,306.0 s` | **`≤1,306.0 s`** (**`1.76×+` faster** than Stock) |
| **Single-User Short Chat Speed (`c=1`)** | `~36–41 tok/s` | `64.02 tok/s` | **`68.22 tok/s`** | `56.52 tok/s` | **`58.75 tok/s`** (`+3.9%` vs V2.3) |
| **Single-User ~8K Long-Doc Speed (`c=1`)** | `~47 tok/s` | `64.42 tok/s` | **`74.18 tok/s`** | `44.84 tok/s` | **`54.50 tok/s`** (`+21.5%` vs V2.3) |
| **4-Agent / 8-Agent Team Throughput** | `74.8 / 97.9 tok/s` | `118.5 / 158.6 tok/s` | **`118.6 / 160.5 tok/s`** | `109.3 / 139.3 tok/s` | **`110.5 / 142.0 tok/s`** |
| **Active Conversation Memory (@ 1M Ctx)** | `1.28M tokens` | `3.96M tokens` | **`3.96M tokens`** | `3.96M tokens` | **`3.96M tokens` (`3.08×` Stock)** |
| **Free Unified RAM / SSD Swap Growth** | `16.6 GiB / +1,210 MiB` | `22.6 GiB / 0.0 MiB` | **`24.3 GiB / 0.0 MiB`** | `23.5 GiB / 0.0 MiB` | **`23.8 GiB / 0.0 MiB` (Zero Swap)** |

### Why V2.31 (`k=12`) Intentionally Runs Fewer `tok/s` Than V2.2 (`k=8`) — and Why That Wins

If you only look at raw tokens-per-second, V2.2 (`68.2 tok/s`) looks "faster" than V2.31 (`58.8 tok/s`). We chose `k=12` as our default on purpose:

1. **One right answer beats two fast wrong retries:** Consulting **12 experts** instead of 8 boosts active specialist capacity by `+50%`. On strict Subagent formatting & classification tasks, accuracy jumped **`+14 percentage points`** (`56% → 70%`), and our 24-task coding/math/tool test went from `20/24` to **`24/24 (100%)`**. When a coding agent avoids one broken tool call, it saves an entire retry round.
2. **A clearer brain rambles less:** With richer knowledge per step, the model second-guesses itself less inside `<think>` blocks (`-19%` shorter thinking on hard reasoning, finishing the 24-task battery **`7.4%` faster on a stopwatch** despite lower `tok/s`). Across all 45 real 20K–164K long-context tasks, V2.3/V2.31 averaged `72.4 tok/s` vs V2.2's `75.5 tok/s` (only `-4.1%` difference!).
3. **One-command switch, zero rebuild:** Both modes live inside the same Docker image. Run default `k=12` for daily thinking and coding agents, or pass `NUM_EXPERTS_PER_TOK=8` anytime you want V2.2's maximum raw streaming speed.

---

## Quick Start (5 Steps)

### 1. What You Need
- **Hardware:** 1× NVIDIA DGX Spark (`GB10 / sm_121a`, 128 GB Unified Memory) — e.g. ASUS Ascent GX10, MSI EdgeXpert, or NVIDIA DGX Spark Founders Edition.
- **Software:** Ubuntu Linux with Docker, NVIDIA Container Toolkit (`--gpus all`), CUDA 13.x driver (`580+`), and `huggingface-cli`.
- **Disk Space:** `~35 GB` for `Qwen4-35B-A3B-FP8` + `~0.8 GB` for the `DFlash2` fast drafter.

### 2. Download the Main Brain & Fast Drafter (Both Apache-2.0)
```bash
export MODELS_DIR="${HOME}/models"
mkdir -p "${MODELS_DIR}"

# Main 35B FP8 model (~35 GB)
huggingface-cli download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-FP8"

# Tiny 5-layer DFlash2 draft assistant (~0.8 GB)
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-Dflash2"
```

### 3. Build the Surgical V2.31 Golden Container
Starts from official `vllm/vllm-openai:qwen4`, applies our 10 surgical patches (`0001..0011`), compiles all 4 native GB10 `sm_121a` CUDA kernels + the `O_DIRECT` C11 SSD reader, and runs build-time safety checks:
```bash
git clone https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden.git
cd Qwen4-DGX-Spark-Surgical-V2.31-Golden

docker build -t qwen4-surgical-v2.31:golden .
```

### 4. Launch the Engine
```bash
# Default: Surgical V2.31 Golden (Quality-First k=12 experts, 1M context, native sm_121a kernels, fast-core pinned)
MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# Optional: Max-speed V2.2 mode (k=8 experts) — no rebuild needed!
NUM_EXPERTS_PER_TOK=8 MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# Stop cleanly (finishes active requests & releases GPU lock)
./scripts/stop.sh
```

> **First-boot note:** On the very first startup, the engine compiles 54 GPU warmup blocks and saves them to `~/.cache/qwen4-surgical-v2-jit/cutedsl` (~4–5 minutes once). Every restart after that loads from disk and is ready in **~65 seconds**.

### 5. Send a Test Request
```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "Explain unified memory in 3 simple sentences."}],
    "reasoning_effort": "high",
    "max_tokens": 256
  }'
```

> **Important Trap to Avoid — `reasoning_effort` values:**  
> Qwen4 accepts **`none`** (or `off`), **`low`**, **`high`** *(recommended default)*, and **`xhigh`**.  
> It **rejects `medium`, `minimal`, and `max` with `HTTP 400`**! Many coding agents default to `medium`—make sure to set your client to `high` or `low` (see [`docs/operations-guide.md`](docs/operations-guide.md)).

---

## Everyday Runtime Knobs (`scripts/launch.sh`)

Every single optimization can be switched on or off with an environment variable—making it easy to run your own A/B tests:

| Environment Variable | V2.31 Default | Plain-English Meaning |
|---|---:|---|
| `NUM_EXPERTS_PER_TOK` | `12` | **How many specialists wake up per word:** `12` = V2.31 smartest mode; `8` = V2.2 fastest raw `tok/s` mode. |
| `QWEN4_O1_MOE_W8A16` / `QWEN4_O1_MAX_M` | `1` / `20` | **Custom GB10 MoE GPU kernel (`O1`, supports `1..16` experts):** accelerates 1-to-4 concurrent users including 7-word draft checks (`M ≤ 20`). |
| `CPUSET_CPUS` | `5-9,15-19` | **Fast CPU core pinning:** keeps engine threads on GB10's ten `3.90 GHz` Cortex-X925 performance cores and off the slower `2.81 GHz` cores. |
| `DRAFT_QUANT_CONFIG` | `mlp/fc: nvfp4, attn: fp8` | **Lossless drafter diet:** shrinks *only* the tiny 5-layer `DFlash2` guesser so it drafts faster and saves `1.73 GiB` RAM, without altering the 35B brain's answers. |
| `QWEN4_T21_HYBRID_DENSE` | `""` *(off)* | **Quality-First shield (`knob_c`):** keeps the model's 160 dense spine layers & vocabulary head in full `BF16` (`0` JSON/factual drift). |
| `QWEN4_T22_PREFILL_MOE` | `1` | **Custom GB10 reading kernel (`T2-2`):** accelerates long-document reading (`M ≥ 2048` tokens). |
| `QWEN4_O6_DFLASH2_FAST` | `1` | **Custom GB10 drafter memory kernel (`O6`):** speeds up feeding context into the `DFlash2` drafter. |
| `DYNK_SCHEDULE` | `[[1,2,7],[3,4,4],[5,256,3]]` | **Automatic speculation gearbox:** guesses `7` words for 1–2 users, downshifts to `4` for 3–4 users, and `3` for 5+ users so nobody stalls. |
| `MAX_MODEL_LEN` | `1048576` | **1-Million-token context** (~10,000 pages) with `FP8` conversation cache + `float16` Mamba memory (`GPU_MEM_UTIL=0.75`). |
| `QWEN4_PLE_AIO` / `QWEN4_ODIRECT_LOAD` | `1` / `1` | **Direct NVMe SSD streaming:** keeps the giant 9-shard phrase dictionary off RAM and loads 38 GB main weights in ~14 seconds with zero Linux cache bloat. |
| `QWEN4_CUTEDSL_DISK_CACHE` | `1` | **Fast-boot cache:** saves 54 compiled startup GPU blocks on disk (`~5 min → ~65s` restarts). |
| `UNCENSORED` | `0` | Set `1` to mount the optional zero-copy 26-tensor BF16 attention overlay ([`splice/README.md`](splice/README.md)). |

---

## Optional: Surgical 26-Tensor Uncensored Overlay (`splice/`)

Built on **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)** (Apache-2.0).

Instead of re-quantizing or duplicating 35 GB of model files, we noticed that while Qwen4's 256 experts are stored in compressed `FP8` (shards `00001..00030`), its attention output matrices in the last 3 files (`00031..00033`) are still stored in clean, uncompressed **`BF16`**.
- `splice/build_uncensored_shards.py` uses filesystem hardlinks for shards `00001..00030` (**zero extra disk space**, original files stay 100% read-only and untouched).
- Surgically edits **only 26 `BF16` attention tensors** (~8.1 GB on disk) and verifies bit-for-bit identity on every other tensor—verified in our quality audit with zero everyday accuracy loss.
- Details in [`splice/README.md`](splice/README.md); launch anytime with `UNCENSORED=1 ./scripts/launch.sh`.

---

## Long-Horizon Agentic Harness for Pi & Hermes (`harness/`, `v0.5.1`)

An inference engine is half of autonomous local AI; the **agentic harness** is the other half. Commercial coding harnesses set defaults for pay-per-token cloud frontier models (`50%+` of `1M` context before compaction, always-on high thinking). On a local `35B-A3B` sparse-MoE (`k=12`, `~3B` active parameters per token), multi-hour runs need a different discipline:
- **Episodic `< 15K` subagents + *"Compute, Never Eyeball"*:** Pushing one raw `Qwen4-35B-A3B` session across `40` operational logs reached **`504,117` peak context tokens** (`6.04M` cached tokens read in `212s` with **`0` V2.31 engine errors** and `23/23` exact node retrieval), yet un-assisted mental addition across 120 integers drifted (`16,042` vs `26,831`). Our `v0.5.1` worker solved the exact same `40` logs in **`26s` (`8.1×` faster)** at **`6,085` peak tokens (`83×` smaller KV footprint)** with **`0` error**.
- **Hybrid thinking split (`high` -> `off / none`) + Spec-First Blind Judge:** Keep `thinking: high` for initial `< 90`-line script authoring and debugging (`~12%` of turns), run routine batch episodes at `thinking: off` / `reasoning_effort: none` (`~88%` of turns — `43%–90%` fewer output tokens, zero code-churn regressions), and audit untested scripts once with a **Spec-First Stateless Blind Judge** (derives checks from the spec *before* reading worker code comments).
- **34-Minute Simultaneous 3-Client `c=16` Storm Verified:** `Pi (c=8)` + `Local Hermes` (6-module Python bugfix, `10/10` public + hidden unit tests passed) + `NAS Hermes (c=4)` ran concurrently on a single GB10 at `94%–96%` GPU utilization, **`62 °C` peak**, **`42.45 W` peak**, and **`0.0 MiB` swap**.
- **Drop-in templates (zero pollution to your main cloud model):** Copy-ready configs for **Pi** (`~/.pi/agent/`) and **Hermes** (`~/.hermes/` & Docker/NAS) live in **[`harness/README.md`](harness/README.md)**; full 8-arm Latin-Square benchmark code lives in **[`jeff-defuser/dgx-spark-agentic-harness`](https://github.com/jeff-defuser/dgx-spark-agentic-harness)**.

---

## Verify Everything Yourself (Tests, Benchmarks & `Z3` Math Proofs)

Install the lightweight Python runner via [`uv`](https://docs.astral.sh/uv/):

```bash
# 1. Run all 70+ harness, splice, KL microscope, and audit unit tests
uv run --with pytest --with hypothesis pytest tests/ --ignore=tests/engine -v

# 2. Run all 25 Z3 formal mathematical proofs (I1..I7) in ~2.5 seconds
uv run --with pytest --with z3-solver --with sympy pytest tests/proofs/ -v

# 3. Generate deterministic OCR / multi-page PDF / MP4 test files locally
uv run python scripts/generate_round4_assets.py
uv run python scripts/generate_suite4_assets.py

# 4. Benchmark your live server with spark-bench
uv run spark-bench single \
  --run-name my_spark_check \
  --label "DGX-Spark (Surgical V2.31 Golden)" \
  --url http://127.0.0.1:8000/v1
```

---

## Contributors & Open-Source Shoulders We Stood On

### Project Contributors
- **Jeff ([`@jeff-defuser`](https://github.com/jeff-defuser))** — Creator, twin-Spark hardware lab operator (ASUS Ascent GX10 & MSI EdgeXpert), product direction, Daily-Driver & Subagent quality rules, and first-principles testing.
- **Gemini Neon** — AI co-engineer: system architecture, vLLM & native `sm_121a` CUDA/C11/PTX kernel surgery, `Z3` formal invariant proofs, benchmark harness, and technical documentation.
- **Gemini Carbon** — AI code reviewer & post-deployment auditor: caught the V2.3 `O1` hardcoded `k=8` silent fallback that led to Surgical V2.31 Golden, and co-authored this trilingual human-first documentation rewrite.

### Lighthouses, Papers & Open-Source Pioneers
Open source won at every single step of this project—we got better because people shared their experiments openly:
- **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab) ([`@MiaAI_lab`](https://x.com/MiaAI_lab))** — The mentor and lighthouse that sparked my Local AI journey (`sparkDash` and `TensorFold`). Watching `TensorFold`'s `DFlash2` drafter fly on GB10 inspired our V1 surgical transplant into vLLM, and `sparkDash` inspired my companion dashboard **[`jeff-defuser/dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**.
- **[`sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark)** (& `sfxnz`'s DeepSeek Spark repo, Apache-2.0 / MIT) — Core V2 infrastructure foundation: `O_DIRECT` weight loading, 512 B `O_DIRECT` Linux AIO PLE dictionary streaming, CuTeDSL AOT ELF disk caching, `sm_121` FP8 prefill MoE patterns, and the dense KL ablation clue that inspired our V2.1 Brain Microscope.
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** (Apache-2.0) — The 5-layer `DFlash2` fast drafter model powering our 7-word dynamic speculative decoding.
- **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)** (Apache-2.0) — Rank-3 bilingual EN+ZH refusal edit basis powering our lossless 26-tensor `splice/` overlay.
- **[`Djordje-Stojanovic/dgx-spark-inferencetune`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune)** — Inspiration for V2.2's `Cortex-X925` big-core CPU pinning and online `DFlash2` draft-body quantization (`0011`).
- **[`namastex888`](https://github.com/sgl-project/sglang/issues/57122) (`sglang#57122`, PR `#57197`, `r/Qwen_AI`) & Ebing & Glavaš (*"Watch Your Norms"*, EMNLP 2026, `arXiv:2612.13386`)** — Paper + open-source experiment behind V2.3's runtime MoE Top-K expert expansion (`k=8 → 12` plain on GB10).
- **[Poteto (`@poteto`)](https://github.com/poteto) ([X `@poteto`](https://x.com/poteto))** — Whose engineering prompt philosophy (*"cut 50% of the codebase, make it faster, and lock in every lesson from old bugs"*) drove our `-63.8%` codebase diet, `B1..B13` regression locks, and `Z3` formal proofs.
- **vLLM, FlashInfer & Qwen Teams + Upstream PR Authors** — PRs `#71659`, `#66787`, `#71874`, `#71743`, `#54912`, `#71367`, `#66791`, `#71906`, `#71760`. Full commit-pinned credits live in [`NOTICE`](NOTICE).

---

## Documentation Map (English | 简体中文 | 繁體中文)

| Guide / Report | English | 简体中文 | 繁體中文 |
|---|---|---|---|
| **1. Complete V1 → V2.31 Roadmap & Mindset (Start Here!)** | [`docs/roadmap-v1-to-v231.md`](docs/roadmap-v1-to-v231.md) | [`简体中文`](docs/roadmap-v1-to-v231.zh-CN.md) | [`繁體中文`](docs/roadmap-v1-to-v231.zh-TW.md) |
| **2. Daily-Driver Operations, `systemd` & Agent Setup** | [`docs/operations-guide.md`](docs/operations-guide.md) | [`简体中文`](docs/operations-guide.zh-CN.md) | [`繁體中文`](docs/operations-guide.zh-TW.md) |
| **3. V2.1 Gold: Brain Microscope & Quality-First Audit** | [`docs/quality-audit-report.md`](docs/quality-audit-report.md) | [`简体中文`](docs/quality-audit-report.zh-CN.md) | [`繁體中文`](docs/quality-audit-report.zh-TW.md) |
| **4. V2.2 Golden: Fast CPU Cores & Lossless Drafter Diet** | [`docs/surgical-v22-tuning-report.md`](docs/surgical-v22-tuning-report.md) | [`简体中文`](docs/surgical-v22-tuning-report.zh-CN.md) | [`繁體中文`](docs/surgical-v22-tuning-report.zh-TW.md) |
| **5. V2.3 Golden: Waking Up 12 Experts (`k=12`) on GB10** | [`docs/surgical-v23-upgrade-report.md`](docs/surgical-v23-upgrade-report.md) | [`简体中文`](docs/surgical-v23-upgrade-report.zh-CN.md) | [`繁體中文`](docs/surgical-v23-upgrade-report.zh-TW.md) |
| **6. V2.31 Golden: Catching the Silent `k=8` Kernel Fallback** | [`docs/surgical-v231-tuning-report.md`](docs/surgical-v231-tuning-report.md) | [`简体中文`](docs/surgical-v231-tuning-report.zh-CN.md) | [`繁體中文`](docs/surgical-v231-tuning-report.zh-TW.md) |
| **7. Optional 26-Tensor BF16 Attention Splice (`splice/`)** | [`splice/README.md`](splice/README.md) | [`简体中文`](splice/README.zh-CN.md) | [`繁體中文`](splice/README.zh-TW.md) |
| **8. Z3 Mathematical Proofs Summary (`I1..I7`)** | [`tests/proofs/PROOF_SUMMARY.md`](tests/proofs/PROOF_SUMMARY.md) | [`简体中文`](tests/proofs/PROOF_SUMMARY.zh-CN.md) | [`繁體中文`](tests/proofs/PROOF_SUMMARY.zh-TW.md) |
| **9. Historical Bug Locks (`B1..B13`) & GPU Safety Tests** | [`tests/engine/README.md`](tests/engine/README.md) | [`简体中文`](tests/engine/README.zh-CN.md) | [`繁體中文`](tests/engine/README.zh-TW.md) |
| **10. Long-Horizon Agentic Harness (`v0.5.1`, Pi & Hermes)** | [`harness/README.md`](harness/README.md) | [`简体中文`](harness/README.zh-CN.md) | [`繁體中文`](harness/README.zh-TW.md) |

---

## Repository Structure

```text
.
├── Dockerfile                         # Pinned vllm/vllm-openai:qwen4 + 10 patches + AOT sm_121a CUDA build
├── LICENSE & NOTICE                   # Apache-2.0 license + contributors & upstream commit-pinned credits
├── patches/                           # 10 surgical vLLM patches (0001..0011)
├── kernels/                           # 4 native sm_121a CUDA/PTX kernels + C11 O_DIRECT AIO + CuTeDSL cache
├── hooks/                             # Runtime wiring (qwen4_site_hooks.py) & dual-ring O_DIRECT weight loader
├── scripts/                           # launch.sh, stop.sh, gpu_lease.sh + benchmark/audit/asset generators
├── bench/                             # spark-llm-bench: 50/50 ruler, KL Brain Microscope, 180-case real-work audit
├── splice/                            # Optional zero-copy 26-tensor BF16 attention overlay (yanauto Heretic basis)
├── harness/                           # Drop-in v0.5.1 long-horizon agentic harness templates for Pi & Hermes
├── tests/
│   ├── proofs/                        # 25 Z3 + SymPy formal mathematical proofs (I1..I7)
│   ├── engine/                        # B1..B13 historical bug locks + I8..I14 live GPU fuzz/memcheck tests
│   └── test_*.py                      # 70+ host unit tests for harness, splice, KL probe & statistics
└── docs/                              # Trilingual (EN / 简体中文 / 繁體中文) roadmap, ops guide & tuning reports
```

## License
Released under the **Apache License 2.0** ([`LICENSE`](LICENSE)). See [`NOTICE`](NOTICE) for full upstream attributions and component licenses. Zero AGPL code is included.
