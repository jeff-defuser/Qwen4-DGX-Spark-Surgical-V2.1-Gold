# Qwen4-35B-A3B-FP8 — Surgical V2.31 Golden Operations & Daily-Driver Guide

<p><strong>English</strong> | <a href="operations-guide.zh-CN.md">简体中文</a> | <a href="operations-guide.zh-TW.md">繁體中文</a> | <a href="../README.md">← Back to README</a> | <a href="roadmap-v1-to-v231.md">Full V1→V2.31 Roadmap</a></p>

- **Release:** `Surgical V2.31 Golden` *(combines V2.1 `knob_c` full-BF16 spine + V2.2 `Cortex-X925` fast-core pinning & lossless `DFlash2` drafter diet + V2.3 `k=12` expert expansion + V2.31 generalized `O1` `top_k=1..16`, `MAX_M=20`)*
- **Docker Image Tag:** `qwen4-surgical-v2.31:golden`
- **Target Hardware:** 1× NVIDIA DGX Spark (`GB10 / sm_121a`, `121.6 GiB` usable Unified Memory — ASUS Ascent GX10, MSI EdgeXpert, or NVIDIA DGX Spark Founders Edition)
- **Companion Audit Reports:** [`quality-audit-report.md`](quality-audit-report.md) (V2.1) | [`surgical-v22-tuning-report.md`](surgical-v22-tuning-report.md) (V2.2) | [`surgical-v23-upgrade-report.md`](surgical-v23-upgrade-report.md) (V2.3) | [`surgical-v231-tuning-report.md`](surgical-v231-tuning-report.md) (V2.31)

---

## Why This Guide Exists (Turning an Experiment Into an Appliance)

Running a quick benchmark in a terminal is easy. Turning a 1-million-token multimodal AI into a **quiet, 24/7 desktop appliance**—one that starts automatically when your DGX Spark boots, never touches SSD swap, and works reliably with strict coding agents like Pi, OpenCode, Hermes, or Kimi Code—takes a handful of non-obvious operational details.

This guide walks through **every production setting** in plain language first (so you know *why* each flag is there before copy-pasting it), gives you a ready-to-enable `systemd --user` service, and documents the two client-side API traps that trip up almost everyone connecting coding agents to Qwen4.

---

## 1. What Makes Up the `Surgical V2.31 Golden` Stack?

If you open our launch command without context, it looks like a cockpit of switches. In reality, every switch maps to one of **five simple physical jobs** on GB10's shared `128 GB` room and `273 GB/s` memory doorway:

1. **Protect the 35B Main Brain's Precision (`knob_c` Quality-First Shield):**
   - `QWEN4_T21_HYBRID_DENSE=""` keeps all **160 dense spine layers** (`shared_expert`, `gdn`, `qsa`) and the **248K-word vocabulary head (`lm_head`)** in uncompressed native **`BF16`**.
   - As proven in our [V2.1 Quality Audit](quality-audit-report.md), turning off lossy dense compression (`T2-1`) eliminated **100% of factual and strict-JSON regressions** (`0` formatting errors, `0` factual errors, `0` repetition loops).
2. **Wake Up 12 Specialists Per Word Instead of 8 (`k=12` + Generalized `O1` Kernel):**
   - `--hf-overrides '{"text_config":{"num_experts_per_tok": 12}}'` asks 12 of Qwen4's 256 specialists to consult on every word instead of 8 (`+50%` active expert knowledge), lifting 180-task real-work accuracy from `81.11%` to **`85.56%`** (`+14.0 pp` on strict Subagent JSON/rules).
   - `QWEN4_O1_MOE_W8A16=1` with `QWEN4_O1_MAX_M=20` runs our V2.31 native `sm_121a` TensorCore MoE decode kernel across `top_k=1..16`, keeping 7-word draft checks (`M=8` for 1 user, `M=16` for 2 users) on the fast custom GPU path.
3. **Keep the Fast Guesser Lean, Keep the Fast CPU Cores Busy (V2.2 Lossless Wins):**
   - `--cpuset-cpus=5-9,15-19` locks the container onto GB10's ten **`3.90 GHz` `Cortex-X925` performance cores** so Linux never parks the engine on the slower `2.81 GHz` efficiency cores.
   - `DFlash2` dynamic speculative decoding guesses up to **7 words ahead** (`DYNK_SCHEDULE=[[1,2,7],[3,4,4],[5,256,3]]`), with load-time weight compression (`nvfp4` on draft `lm_head` + `mlp/fc`, `fp8` on draft `self_attn`) and `bfloat16` draft KV cache—saving `1.73 GiB` RAM while remaining **100% mathematically lossless** to the 35B brain.
   - `QWEN4_T22_PREFILL_MOE=1` (`T2-2` long-document reading kernel for `M ≥ 2048`) and `QWEN4_O6_DFLASH2_FAST=1` (`O6` fused drafter context KV append) accelerate long inputs.
4. **Fit 1 Million Tokens in One 128 GB Room With Zero SSD Swap:**
   - `--max-model-len 1048576` (`1M` tokens, ~10,000 pages) with `--gpu-memory-utilization 0.75`, `FP8` conversation KV cache, `FP8` indexer KV, and `float16` Mamba SSM state (`4` Mamba checkpoints packed per `1,024`-token block).
   - `QWEN4_PLE_AIO=1` and `QWEN4_ODIRECT_LOAD=1` stream the giant 9-shard phrase dictionary (`PLE`) straight from NVMe SSD via `O_DIRECT` Linux AIO and load main weights without polluting the Linux page cache—leaving **~23–24 GiB of unified RAM completely free** under heavy load.
5. **Boot in ~65 Seconds Instead of 5 Minutes:**
   - `QWEN4_CUTEDSL_DISK_CACHE=1` plus persistent `/cache/jit` mounts save all **54 compiled GPU warmup blocks** to disk on first boot so every future restart is ready in about a minute.

### Measured Production Baselines (ASUS Ascent GX10 / DGX Spark)

| Production Metric | V2.1 Gold Baseline (`knob_c`, `k=8`) | V2.31 Golden Default (`knob_c`, `k=12`) |
|---|---|---|
| **GPU Conversation Memory (`KV Cache` @ 1M Ctx)** | **3,925,166 – 3,960,858 tokens** (`3.74×–3.78× @ 1M`) | **~3,960,000 tokens** (`3.08×` Stock vLLM) |
| **180-Task Real-Work Accuracy** | `146/180 (81.11%)` | **`154/180 (85.56%)`** *(Subagent JSON `+14.0 pp`)* |
| **Single-User Decode Speed** | R2 clean mean **83.07 tok/s** *(Daily: **58.11 tok/s**, TTFT P50 **153.5 ms**; Long: **75.49 tok/s**)* | `spark-bench` short **58.75 tok/s** / ~8K **54.50 tok/s** *(20K–164K R2 avg **72.4 tok/s**)* |
| **Available Unified RAM (Steady State)** | **~23 GiB** (`MemAvailable_min = 21.71 GiB` under R2 load) | **~23.8 GiB** under `spark-bench` load |
| **SSD Swap Usage / Growth** | **0 B / 0.00 MiB** | **0 B / 0.00 MiB** |
| **Full Warm-up Stress Sweep** (`1K–240K`, batched `2×32K`/`4×8K`, `<think>`, 800-tok decode) | **PASS** (`107 s`) | **PASS** |

---

## 2. Running 24/7 as a Background Appliance (`systemd --user`)

If you use `./scripts/launch.sh`, your engine is already configured with every V2.31 Golden default. If you want your DGX Spark to **start the AI server automatically on boot** and restart it cleanly if Docker ever resets—without needing `sudo` root services—use a Linux user service (`systemd --user`).

### Quick Anatomy of the Service File Before You Paste It
- **`ExecStartPre` cache folders:** Creates persistent subfolders under `~/.cache/qwen4-surgical-v21-golden-jit/` for Triton, FlashInfer, CuTeDSL, TorchInductor, and DeepGEMM so compiled GPU code survives container restarts.
- **`--cpuset-cpus=5-9,15-19` & `--shm-size=16g`:** Pins worker threads to the 10 fast `3.90 GHz` ARM cores and gives IPC shared memory plenty of breathing room.
- **`127.0.0.1:8000` binding:** Keeps the raw inference port private to your machine by default (expose safely over Tailscale or an authenticated proxy if needed).
- **Watch the `[.]` inside `--speculative-config`!** In `systemd` unit files, backslashes like `\.` get eaten by `systemd`'s own string parser before Docker ever sees them. Writing `[.]` inside regex patterns (`re:.*[.]mlp...`) matches a literal dot cleanly with zero escaping headaches.

First, allow your user services to stay alive even when you aren't logged in via SSH:
```bash
loginctl enable-linger "$USER"
mkdir -p ~/.config/systemd/user
```

Create `~/.config/systemd/user/qwen4-surgical-v231.service` *(if you are upgrading an existing `qwen4-surgical-v23.service`, you can update that file in place)*:

```ini
[Unit]
Description=Qwen4-35B-A3B-FP8 Surgical V2.31 Golden (k=12 plain, O1 top_k=1..16 MAX_M=20, 1M ctx, Full BF16 dense+lm_head, X925 pinned, DFlash2 quant)
After=network-online.target docker.service

[Service]
Type=simple
Restart=on-failure
RestartSec=10
ExecStartPre=-/usr/bin/docker rm -f qwen4-35b-fp8
ExecStartPre=/usr/bin/mkdir -p %h/.cache/qwen4-surgical-v21-golden-jit/triton \
  %h/.cache/qwen4-surgical-v21-golden-jit/vllm \
  %h/.cache/qwen4-surgical-v21-golden-jit/flashinfer \
  %h/.cache/qwen4-surgical-v21-golden-jit/inductor \
  %h/.cache/qwen4-surgical-v21-golden-jit/cuda \
  %h/.cache/qwen4-surgical-v21-golden-jit/deepgemm \
  %h/.cache/qwen4-surgical-v21-golden-jit/torch_extensions \
  %h/.cache/qwen4-surgical-v21-golden-jit/cutedsl \
  %h/.cache/qwen4-surgical-v21-golden-jit/b12x \
  %h/.cache/qwen4-surgical-v21-golden-jit/xdg
ExecStart=/usr/bin/docker run --rm --name qwen4-35b-fp8 \
  --cpuset-cpus=5-9,15-19 \
  --gpus all --ipc=host --network host --shm-size=16g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v %h/models/Qwen4-35B-A3B-FP8:/model:ro \
  -v %h/models/Qwen4-35B-A3B-Dflash2:/drafter:ro \
  -v %h/.cache/qwen4-surgical-v21-golden-jit:/cache/jit \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e TRITON_CACHE_DIR=/cache/jit/triton -e VLLM_CACHE_ROOT=/cache/jit/vllm \
  -e FLASHINFER_WORKSPACE_BASE=/cache/jit/flashinfer \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/jit/inductor -e CUDA_CACHE_PATH=/cache/jit/cuda \
  -e DG_JIT_CACHE_DIR=/cache/jit/deepgemm -e TORCH_EXTENSIONS_DIR=/cache/jit/torch_extensions \
  -e CUTE_DSL_CACHE_DIR=/cache/jit/cutedsl -e B12X_COMPILE_CACHE_DIR=/cache/jit/b12x \
  -e XDG_CACHE_HOME=/cache/jit/xdg \
  -e VLLM_QWEN4_PACKED_BLOCK_SIZE=1024 -e VLLM_QWEN4_MIN_MAMBA_STATES_PER_BLOCK=4 \
  -e QWEN4_DFLASH_AUX_MODE=post_mix \
  -e QWEN4_PLE_AIO=1 -e QWEN4_PLE_AIO_ASYNC=1 -e QWEN4_PLE_AIO_ASYNC_MIN_TOKENS=257 \
  -e QWEN4_PLE_AIO_THREADS=4 -e QWEN4_PLE_AIO_QD=64 -e QWEN4_ODIRECT_LOAD=1 \
  -e QWEN4_CUTEDSL_DISK_CACHE=1 \
  -e QWEN4_O1_MOE_W8A16=1 -e QWEN4_O1_MAX_M=20 \
  -e QWEN4_T22_PREFILL_MOE=1 -e QWEN4_T22_MIN_M=2048 -e QWEN4_T22_BM_MODE=0 \
  -e QWEN4_T21_HYBRID_DENSE= -e QWEN4_O2_DENSE_TC=1 \
  -e QWEN4_O6_DFLASH2_FAST=1 -e QWEN4_O6_CONV_EDGE=0 \
  qwen4-surgical-v2.31:golden /model \
  --served-model-name Qwen4-35B-A3B Qwen4-35B-A3B-FP8 Qwen/Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 8000 --trust-remote-code \
  --hf-overrides '{"text_config":{"num_experts_per_tok": 12}}' \
  --tensor-parallel-size 1 \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --mamba-ssm-cache-dtype float16 --gpu-memory-utilization 0.75 \
  --max-model-len 1048576 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --disable-flashinfer-autotune --moe-backend triton \
  --skip-mm-profiling --enable-auto-tool-choice \
  --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --engram-config '{"disk_offload": true}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,32,64,128,256],"decode_cudagraph_capture_request_sizes":[1,2,4,8,16]}' \
  --speculative-config '{"method":"dflash","model":"/drafter","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","draft_lm_head_quantization":"nvfp4","num_speculative_tokens_per_batch_size":[[1,2,7],[3,4,4],[5,256,3]],"quantization_config":{"targets":{"re:.*[.]mlp[.](gate_up_proj|down_proj)$":"nvfp4_weight_only","re:.*[.]fc$":"nvfp4_weight_only","re:.*[.]self_attn[.](qkv_proj|o_proj)$":"fp8_per_block"}}}'
ExecStop=/usr/bin/docker stop -t 15 qwen4-35b-fp8

[Install]
WantedBy=default.target
```

Enable the service and watch it come online:
```bash
systemctl --user daemon-reload
systemctl --user enable --now qwen4-surgical-v231.service
docker logs -f --tail 100 qwen4-35b-fp8
free -h && nvidia-smi --query-gpu=name,clocks.gr,temperature.gpu,power.draw --format=csv
```

> **Easy Runtime Customizations:**
> - **Switch to V2.2 max-speed `k=8` mode (`68.2 tok/s` short / `74.2 tok/s` 8K):** Change `"num_experts_per_tok": 12` to `"num_experts_per_tok": 8` (or run `NUM_EXPERTS_PER_TOK=8 ./scripts/launch.sh`). No Docker rebuild needed.
> - **Mount the optional 26-tensor `BF16` uncensored splice (`U1`, [`../splice/README.md`](../splice/README.md)):** Change the model volume to `-v %h/models/Qwen4-35B-A3B-FP8-uncensored:/model:ro` (or pass `UNCENSORED=1` to `scripts/launch.sh`).
> - **Full `float32` Mamba state (`knob_cb`, `~3.77M` KV tokens):** Change `--mamba-ssm-cache-dtype float16` to `--mamba-ssm-cache-dtype float32`.
> - **Safe remote access across devices:** Keep vLLM bound to `127.0.0.1` and put an authenticated reverse proxy or `tailscale serve` in front of it—never expose an unauthenticated port `8000` to the public internet.

---

## 3. Connecting Coding Agents & Avoiding Two Common `HTTP 400` Traps

Once the server is up, it speaks standard OpenAI-compatible protocols on `http://127.0.0.1:8000/v1`:
- **Supported Endpoints:** `/v1/responses` *(recommended for modern coding agents)*, `/v1/chat/completions`, `/v1/completions`, `/v1/models`
- **Served Model Aliases:** `Qwen4-35B-A3B`, `Qwen4-35B-A3B-FP8`, `Qwen/Qwen4-35B-A3B-FP8` (all three point to the exact same loaded engine, so client configs never break over naming)
- **Context & Output Window:** `contextWindow = 1,048,576` (`1M` tokens), recommended client `maxTokens = 32,768`
- **Modalities:** `text` and `image` (multimodal vision is active; `--skip-mm-profiling` simply skips redundant startup memory probing)

### Trap #1 (Most Common!): The `reasoning_effort` Reject List

Many coding assistants (Pi, Hermes, OpenCode, Kimi Code, Cursor/Continue configs) copy OpenAI's default setting and send `"reasoning_effort": "medium"`. **Qwen4's official chat template does not define `"medium"`—and the server will immediately reject the request with `HTTP 400`!**

- **Accepted values:** `none` (or `off`), `low`, **`high`** *(recommended everyday default)*, `xhigh`
- **Rejected with `HTTP 400`:** `minimal`, **`medium`**, `max` — always set your agent's default thinking effort to **`high`** (or `low` / `none` for instant non-thinking replies)!

### Trap #2: Connecting Pi & Multimodal Agents to the Fast Rust Frontend (`/v1/responses`)

To keep HTTP overhead tiny on GB10, we enable vLLM's high-speed Rust frontend (`VLLM_USE_RUST_FRONTEND=1`, powered by `vllm-rs`). It flies—but `vllm-rs` validates `/v1/responses` payloads more strictly than OpenAI's cloud servers in two places that affect agents like **Pi (`pi-ai`)**:

1. **Asking for OpenAI's encrypted thinking blob (`include: ["reasoning.encrypted_content"]`):** Cloud OpenAI hides raw chain-of-thought inside encrypted blobs, so agents send an `include` array asking for it back on multi-turn tool loops. Your local Qwen4 server already returns its `<think>` reasoning openly as plain text, so `vllm-rs` rejects non-empty `include` fields with `HTTP 400`. **Fix:** Strip the top-level `include` key.
2. **Returning screenshots directly inside a tool output (`input_image` inside `function_call_output.output`):** When a browser or UI agent takes a screenshot, it often packs that `input_image` right inside the tool result. Today, `vllm-rs` only allows text inside `function_call_output` (`function_call_output only supports text content parts; got part type 'input_image'`). **Fix:** Keep the text inside `function_call_output` (or leave a short note if it was image-only), and move the screenshot(s)—clearly labeled with their `call_id`—into a `user` message immediately after that tool-output batch. Because the conversation history before the tool output never changes, **prefix caching stays 100% intact** and Qwen4 sees the screenshot cleanly!

Drop this tiny, deterministic Python normalizer into any lightweight local reverse proxy sitting in front of `POST /v1/responses`:

```python
import json
from typing import Any

def normalize_responses_body(body: bytes | None) -> bytes | None:
    if not body:
        return body
    try:
        doc = json.loads(body)
    except ValueError:
        return body
    if not isinstance(doc, dict):
        return body

    changed = doc.pop("include", None) is not None
    items = doc.get("input")
    if isinstance(items, list):
        new_items: list[Any] = []
        pending_images: list[dict[str, Any]] = []
        input_changed = False

        def flush_images() -> None:
            if pending_images:
                new_items.append({"role": "user", "content": list(pending_images)})
                pending_images.clear()

        for item in items:
            if isinstance(item, dict) and item.get("type") == "function_call_output":
                output = item.get("output")
                if isinstance(output, list):
                    kept = [p for p in output if not (isinstance(p, dict) and p.get("type") == "input_image")]
                    images = [p for p in output if isinstance(p, dict) and p.get("type") == "input_image"]
                    if images:
                        input_changed = True
                        rewritten = dict(item)
                        rewritten["output"] = kept if kept else "[image attached in following user message]"
                        new_items.append(rewritten)
                        call_id = item.get("call_id")
                        label = f"Attached image(s) from tool output ({call_id}):" if call_id else "Attached image(s) from tool output:"
                        pending_images.append({"type": "input_text", "text": label})
                        pending_images.extend(images)
                        continue
                new_items.append(item)
            else:
                flush_images()
                new_items.append(item)
        flush_images()
        if input_changed:
            doc["input"] = new_items
            changed = True

    return json.dumps(doc).encode() if changed else body
```

### Quick 2-Second Health Check
Verify your server is awake and answering cleanly:

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
curl -sS "$OPENAI_BASE_URL/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "reasoning_effort": "none",
    "max_tokens": 16
  }'
```

### Next Step: Drop-In Long-Horizon Subagent Harness (`v0.5.1`) for Pi & Hermes
For multi-hour autonomous batch, ETL, code-fix, and forensic workloads (`100%` reliability across `1,460+` tasks and `c=16` concurrent load without polluting your main cloud-model session), install the split `high` / `off` worker profiles and Spec-First Blind Judge templates in **[`../harness/README.md`](../harness/README.md)**.
