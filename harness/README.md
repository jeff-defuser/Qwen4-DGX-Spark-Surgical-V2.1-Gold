# Long-Horizon Agentic Harness (`v0.5.1`) for `Qwen4-35B-A3B` (`harness/`)

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.zh-TW.md">繁體中文</a>
</p>

> **Full Benchmark Suite & Raw Receipts:** [**`jeff-defuser/dgx-spark-agentic-harness` →**](https://github.com/jeff-defuser/dgx-spark-agentic-harness) (`1,419`-task soak & 8-arm Latin-Square tournaments, `504K`-context overload probe, and `c=16` multi-client stress report)

---

## 1. Why an Engine Needs a Matching Agentic Harness

Running multi-hour autonomous jobs on a local open-weights model requires three aligned layers: **Model** (`Qwen4-35B-A3B-FP8`), **Custom Inference Engine** (`Surgical V2.31 Golden`), and **Agentic Harness**.

Even when V2.31 runs with zero numerical regressions and zero swap, commercial coding harnesses (Pi, Hermes, Claude Code, Codex, Antigravity) configure their defaults for pay-per-token cloud frontier models (`50%+` of `1M` context before compaction, always-on high thinking). On a local `35B-A3B` sparse-MoE (`k=12`, `~3B` active parameters per token), those defaults trigger four predictable failure modes over multi-hour runs:

1. **Long-Context Arithmetic & Rule Dilution (`> 48K` tokens):** In our single-subagent overload probe (`40` operational logs, **`504,117` peak context tokens**, `6.04M` cached tokens read in `212s`), V2.31 recorded **`0` engine errors** and `100%` critical-node retrieval (`23/23`), yet un-assisted mental addition across 120 numbers drifted (`16,042` vs `26,831`). With this `v0.5.1` harness (*"Compute, Never Eyeball"* + `< 15K` fresh episodes), the exact same 40-file audit finished in **`26s` (`8.1×` faster)** at **`6,085` peak tokens (`83×` smaller KV footprint)** with **`0` error**.
2. **Over-Reasoning Code Churn (`thinking=on` during repetitive batches):** Leaving `thinking: high` active across repetitive batch episodes caused workers to "improve" already-working helper scripts mid-batch (`92.85%` compliance). Splitting into **`high` for initial script authoring/debugging (`~12%` of turns)** and **`off / none` for routine batch execution (`~88%` of turns)** reached **`100.0%` compliance** while cutting output tokens by **`43%–90%`**.
3. **Code-Comment Anchoring in Same-Model Reviews (`v0.5.1` Spec-First Blind Judge):** A worker reviewing its own code rationalizes shortcuts, and even a fresh-context Blind Judge can be misled if it reads an authoritative-sounding inline comment in the worker's code *before* checking the spec. Our `v0.5.1` Blind Judge enforces **Mandatory Spec-First Anti-Anchoring**: read the spec and raw input sample *first*, write an independent verification script from the spec, and only *then* inspect the worker's code.
4. **Zero Pollution of Your Main Cloud Orchestrator:** Every file in `harness/pi/` and `harness/hermes/` leaves your default main-session cloud model untouched. The harness activates **only** when delegating local `Qwen4-35B-A3B` subagents or invoking the `local-qwen-long-jobs` skill.

---

## 2. Measured Stress-Test Summary (`Surgical V2.31 Golden` on `1× DGX Spark GB10`)

- **3.8-Hour Multi-Track Soak & `4×4` Latin-Square Tournaments (`1,419` tasks, `~9,500` tool calls @ `c=4`):** `100.0%` native tool-call JSON validity, `100.0%` zero-violation compliance on hybrid episodic + Blind Judge arms (`G + H`), `0` silent `O1 W8A16` fallbacks, `0.0 MiB` swap.
- **34-Minute Simultaneous 3-Client `c=16` Concurrency Storm (`Pi c=8` + `Local Hermes` 6-module Python bugfix + `NAS Hermes c=4`):** Sustained `94%–96%` GB10 GPU utilization, **`62 °C` peak temperature**, **`42.45 W` peak power**, **`22.3 GiB` minimum free RAM**, **`0.0 MiB` swap**, `0` HTTP/tool errors, `10/10` public + hidden holdout unit tests passed on the 6-module Python bugfix, and `100%` exact Oracle match on poisoned `gzip+base64` batch envelopes.

---

## 3. Quick Install (Zero Pollution to Main Sessions)

### Option A — Pi Coding Agent (`~/.pi/agent/`)

1. Merge [`pi/models.qwen4.snippet.json`](pi/models.qwen4.snippet.json) into `~/.pi/agent/models.json` (sets `maxTokens: 32768` and maps `off -> none`, `low -> low`, `high -> high`, `xhigh -> xhigh`, keeping `minimal`/`medium`/`max` as `null` so `/v1/responses` never returns `HTTP 400`).
2. Copy the three split subagents and the on-demand orchestration skill:

```bash
mkdir -p ~/.pi/agent/agents ~/.pi/agent/skills/local-qwen-long-jobs
cp harness/pi/agents/worker-q4-*.md ~/.pi/agent/agents/
cp harness/pi/skills/local-qwen-long-jobs/SKILL.md ~/.pi/agent/skills/local-qwen-long-jobs/SKILL.md
```

*(If your provider key in `models.json` is not named `local-spark`, replace `local-spark/Qwen4-35B-A3B` in `worker-q4-*.md` with `<your-provider>/Qwen4-35B-A3B`.)*

### Option B — Hermes Agent (Local Workstation or Remote/NAS Docker Container)

1. Merge [`hermes/config.model_map.snippet.yaml`](hermes/config.model_map.snippet.yaml) into `~/.hermes/config.yaml` (or `/opt/data/config.yaml` inside `hermes-agent` container). Key settings:
   - `local-exec` (`reasoning_effort: none`) listed before `local` (`reasoning_effort: high`) so `advanced-delegation:model-routing` sees the cheapest/fastest route first.
   - `delegation.oneshot_max_children: 64` so scheduled `cronjob` and `--oneshot` batch runs are not capped at Hermes's default of `2` children.
2. Copy the on-demand skill and sync the route ladder:

```bash
mkdir -p ~/.hermes/skills/autonomous-ai-agents/local-qwen-long-jobs
cp harness/hermes/skills/local-qwen-long-jobs/SKILL.md \
   ~/.hermes/skills/autonomous-ai-agents/local-qwen-long-jobs/SKILL.md
hermes delegation config --show
```

---

## 4. Directory Contents

```text
harness/
├── README.md / README.zh-CN.md / README.zh-TW.md   # Trilingual v0.5.1 guide
├── pi/
│   ├── models.qwen4.snippet.json                   # /v1/responses provider & thinkingLevelMap
│   ├── agents/
│   │   ├── worker-q4-high.md                       # Phase 1: <90-line script authoring & debugging (thinking: high)
│   │   ├── worker-q4-judge.md                      # Phase 2: Spec-First stateless Blind Judge (read-only)
│   │   └── worker-q4-exec.md                       # Phase 3: Fast episodic batch execution (thinking: off)
│   └── skills/local-qwen-long-jobs/SKILL.md        # 4-step orchestrator workflow for Pi
└── hermes/
    ├── config.model_map.snippet.yaml               # local-exec (none) + local (high) + oneshot_max_children: 64
    └── skills/local-qwen-long-jobs/SKILL.md        # 4-step orchestrator workflow & child context contract for Hermes
```
