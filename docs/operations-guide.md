# Qwen4-35B-A3B-FP8 — Surgical V2.31 Golden Operations & Deployment Guide

<p><strong>English</strong> | <a href="operations-guide.zh-CN.md">简体中文</a> | <a href="../README.md">← Back to README</a></p>

**Release:** `Surgical V2.31 Golden` *(builds on V2.1 `knob_c` + V2.2 X925 pinning & DFlash2 body quant + V2.3 `k=12` + V2.31 `O1` `top_k=1..16` `MAX_M=20`)*  
**Docker Image Tag:** `qwen4-surgical-v2.31:golden`  
**Target Hardware:** 1× NVIDIA DGX Spark (GB10 `sm_121a`, 121.6 GiB Unified Memory — ASUS Ascent GX10, MSI EdgeXpert, NVIDIA DGX Spark FE)  
**Audit Evidence:** [`surgical-v23-upgrade-report.md`](surgical-v23-upgrade-report.md) | [`surgical-v22-tuning-report.md`](surgical-v22-tuning-report.md) | [`quality-audit-report.md`](quality-audit-report.md)

---

## 1. Golden Configuration Summary (`knob_c`)

`Surgical V2.1 Gold` pairs the Surgical V2 engine with the **Quality-First Golden Calibration (`knob_c`)**:
- **Disabled lossy `T2-1` (`QWEN4_T21_HYBRID_DENSE=""`):** All 160 dense layers (`shared_expert`, `gdn`, `qsa`) and the 248K-vocab `lm_head` stay in native **`BF16`**, eliminating 100% of formatting/factual KL regressions (`0` formatting errors, `0` factual errors, `0` critical glitches).
- **All lossless `sm_121a` speedups enabled:**
  - `O1` native `sm_121a` W8A16 TensorCore decode MoE (`QWEN4_O1_MOE_W8A16=1`)
  - `T2-2` `sm_121a` FP8 TC prefill MoE (`QWEN4_T22_PREFILL_MOE=1`)
  - `O6` `sm_121a` DFlash2 fused context KV append (`QWEN4_O6_DFLASH2_FAST=1`)
  - `DFlash2` dynamic speculative decoding (`k=7`, `DYNK_SCHEDULE=[[1,2,7],[3,4,4],[5,256,3]]`, `nvfp4` draft `lm_head`)
  - `PLE O_DIRECT AIO` (`QWEN4_PLE_AIO=1`, `QWEN4_ODIRECT_LOAD=1`)
  - `CuTeDSL` persistent AOT disk cache (`QWEN4_CUTEDSL_DISK_CACHE=1`, 54 compiled units cached on disk)
  - `FP8` KV cache + `FP8` indexer KV + `float16` Mamba SSM state (`max_model_len=1,048,576`)

### Measured Production Baseline (ASUS Ascent GX10 / DGX Spark)
| Metric | Value |
|---|---|
| GPU KV Cache Capacity | **3,925,166 – 3,960,858 tokens** (`3.74×–3.78× @ 1M` context) |
| Clean Mean Decode Throughput | **83.07 tok/s** (Daily Driver: **58.11 tok/s**, TTFT P50 **153.5 ms**; Long Context: **75.49 tok/s**) |
| Available Unified RAM (Steady State) | **~23 GiB** (`MemAvailable_min = 21.71 GiB` under load) |
| Swap Usage / Growth | **0 B / 0.00 MiB** |
| Warm-up Sweep (`1K–240K`, batched `2×32K`/`4×8K`, thinking, 800-tok decode) | **PASS** (`107 s`) |

---

## 2. Production `systemd --user` Unit Template

To run `Surgical V2.3 Golden` as an auto-starting background service on your DGX Spark (`loginctl enable-linger "$USER"`), create `~/.config/systemd/user/qwen4-surgical-v23.service`:

```ini
[Unit]
Description=Qwen4-35B-A3B-FP8 Surgical V2.3 Golden (k=12 plain, 1M ctx, Full BF16 dense+lm_head, X925 pinned, DFlash2 quant)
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

Enable and monitor:
```bash
systemctl --user daemon-reload
systemctl --user enable --now qwen4-surgical-v23.service
docker logs -f --tail 100 qwen4-35b-fp8
free -h && nvidia-smi --query-gpu=name,clocks.gr,temperature.gpu,power.draw --format=csv
```

> **Optional overrides:**
> - **Uncensored BF16 attention splice (`U1`):** Mount `%h/models/Qwen4-35B-A3B-FP8-uncensored:/model:ro` (or pass `UNCENSORED=1` to `scripts/launch.sh`).
> - **Full `float32` Mamba state (`knob_cb`, ~3.77M KV tokens):** Change `--mamba-ssm-cache-dtype float16` to `--mamba-ssm-cache-dtype float32`.
> - **Remote access over Tailscale:** Keep vLLM bound to `127.0.0.1` and front it with an authenticated reverse proxy / `tailscale serve`.

---

## 3. API Endpoints & Critical Client Rules

- **Supported OpenAI Wires:** `/v1/responses` (recommended for coding agents), `/v1/chat/completions`, `/v1/completions`, `/v1/models`
- **Context / Output Limits:** `contextWindow = 1,048,576` (`1M`), recommended `maxTokens = 32,768`
- **Modalities:** `text`, `image` (multimodal vision enabled; `--skip-mm-profiling` active)
- **CRITICAL — Qwen4 Reasoning Effort Matrix:**
  - **Accepted:** `none` (or `off`), `low`, `high` *(recommended default)*, `xhigh`
  - **Rejected (`HTTP 400`):** `minimal`, `medium`, `max` — never configure `medium` as default effort in client configs (Pi, Hermes, OpenCode, Kimi Code, etc.)!

### `/v1/responses` Compatibility Notes (`VLLM_USE_RUST_FRONTEND=1`)

When serving with the Rust frontend (`vllm-rs`), two `/v1/responses` request shapes sent by coding agents such as Pi (`pi-ai`) trigger `HTTP 400` unless normalized by a front-end reverse proxy:

1. **Non-empty `include` (e.g. `["reasoning.encrypted_content"]`)**: `vllm-rs` returns `400` because reasoning arrives as plain text in its reasoning item. Drop the top-level `include` field.
2. **`input_image` parts inside `function_call_output.output`**: `vllm-rs` rejects non-text parts in tool results (`function_call_output only supports text content parts; got part type 'input_image'`). Keep the text parts in `function_call_output` (or use a placeholder string if image-only) and hoist the `input_image` parts—labeled by `call_id`—into a `user` message immediately following the contiguous `function_call_output` batch.

Deterministic Python normalizer for a reverse proxy in front of `POST /v1/responses`:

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

### Quick Health Check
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
