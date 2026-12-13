# Qwen4-35B-A3B-FP8 — Surgical V2.31 Golden 生产运维与部署指南

<p><a href="operations-guide.md">English</a> | <strong>简体中文</strong> | <a href="../README.zh-CN.md">← 返回主文档</a></p>

**正式版本：** `Surgical V2.31 Golden` *（基于 V2.1 `knob_c` + V2.2 X925 大核绑核与 DFlash2 本体量化 + V2.3 `k=12` + V2.31 `O1` `top_k=1..16` `MAX_M=20`）*  
**Docker 镜像标签：** `qwen4-surgical-v2.31:golden`  
**目标硬件：** 单台 NVIDIA DGX Spark（GB10 `sm_121a`，121.6 GiB 统一内存 — 如 ASUS Ascent GX10、MSI EdgeXpert、NVIDIA DGX Spark FE）  
**质量审计与升级报告：** [`surgical-v23-upgrade-report.zh-CN.md`](surgical-v23-upgrade-report.zh-CN.md) | [`surgical-v22-tuning-report.md`](surgical-v22-tuning-report.md) | [`quality-audit-report.zh-CN.md`](quality-audit-report.zh-CN.md)

---

## 1. Golden 配置摘要（`knob_c`）

`Surgical V2.1 Gold` 基于 Surgical V2 镜像启用 **质量优先 Golden 校准（`knob_c`）**：
- **关闭有损 `T2-1`（`QWEN4_T21_HYBRID_DENSE=""`）：** 全部 160 层稠密层（`shared_expert`、`gdn`、`qsa`）与 248K 词表 `lm_head` 保持原生 **`BF16`**，100% 消除默认 V2 中的格式/事实 KL 回归（`0` 格式错误、`0` 事实错误、`0` 严重死循环）。
- **保留全部无损 `sm_121a` 加速特性：**
  - `O1` 原生 `sm_121a` W8A16 TensorCore 解码 MoE（`QWEN4_O1_MOE_W8A16=1`）
  - `T2-2` 原生 `sm_121a` FP8 TC Prefill MoE（`QWEN4_T22_PREFILL_MOE=1`）
  - `O6` 原生 `sm_121a` DFlash2 融合上下文 KV 追加（`QWEN4_O6_DFLASH2_FAST=1`）
  - `DFlash2` 动态推测解码（`k=7`，`DYNK_SCHEDULE=[[1,2,7],[3,4,4],[5,256,3]]`，`nvfp4` 草稿 `lm_head`）
  - `PLE O_DIRECT AIO`（`QWEN4_PLE_AIO=1`，`QWEN4_ODIRECT_LOAD=1`）
  - `CuTeDSL` 持久化 AOT 磁盘缓存（`QWEN4_CUTEDSL_DISK_CACHE=1`，磁盘缓存 54 个已编译单元）
  - `FP8` KV Cache + `FP8` Indexer KV + `float16` Mamba SSM 状态（`max_model_len=1,048,576`）

### 生产实测基线（ASUS Ascent GX10 / DGX Spark）
| 指标 | 实测值 |
|---|---|
| GPU KV Cache 容量 | **3,925,166 – 3,960,858 tokens**（`1M` 上下文下 `3.74×–3.78×` 并发） |
| 全套件洁净平均解码速度 | **83.07 tok/s**（日常写作：**58.11 tok/s**，TTFT P50 **153.5 ms**；长上下文：**75.49 tok/s**） |
| 稳态可用统一内存 | **~23 GiB**（高负载下 `MemAvailable_min = 21.71 GiB`） |
| Swap 占用 / 增长量 | **0 B / 0.00 MiB** |
| 全范围预热压测（`1K–240K`、`2×32K`/`4×8K` 并发、思考模式、800-tok 解码） | **PASS**（`107 s`） |

---

## 2. 生产级 `systemd --user` 服务模板

在 DGX Spark 上启用开机自启常驻服务（需先执行 `loginctl enable-linger "$USER"`），创建 `~/.config/systemd/user/qwen4-surgical-v23.service`：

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

启用与日常巡检命令：
```bash
systemctl --user daemon-reload
systemctl --user enable --now qwen4-surgical-v23.service
docker logs -f --tail 100 qwen4-35b-fp8
free -h && nvidia-smi --query-gpu=name,clocks.gr,temperature.gpu,power.draw --format=csv
```

> **可选运行时调整：**
> - **启用无损 BF16 注意力 Splice（`U1`）：** 将权重挂载路径改为 `%h/models/Qwen4-35B-A3B-FP8-uncensored:/model:ro`（或 `scripts/launch.sh` 传入 `UNCENSORED=1`）。
> - **全精度 `float32` Mamba 状态（`knob_cb`，约 377 万 KV tokens）：** 将 `--mamba-ssm-cache-dtype float16` 改为 `--mamba-ssm-cache-dtype float32`。
> - **远程安全访问（Tailscale）：** 建议保持 vLLM 仅监听 `127.0.0.1`，外层通过带鉴权的反向代理与 `tailscale serve` 暴露 HTTPS 端口。

---

## 3. API 协议与客户端关键注意事项

- **支持协议：** `/v1/responses`（推荐用于编程 Agent）、`/v1/chat/completions`、`/v1/completions`、`/v1/models`
- **上下文与输出上限：** `contextWindow = 1,048,576`（`1M`），推荐 `maxTokens = 32,768`
- **支持模态：** `text`、`image`（已开启多模态视觉，`--skip-mm-profiling` 生效）
- **关键规范 — Qwen4 `reasoning_effort` 取值矩阵：**
  - **合法值：** `none`（或 `off`）、`low`、`high` *（推荐默认）*、`xhigh`
  - **非法值（`HTTP 400`）：** `minimal`、`medium`、`max` — 切勿在客户端（Pi、Hermes、OpenCode、Kimi Code 等）中将默认思考强度配置为 `medium`！

### `/v1/responses` 兼容性说明（`VLLM_USE_RUST_FRONTEND=1`）

使用 Rust 前端（`vllm-rs`）对外提供 `/v1/responses` 时，部分编程 Agent（如 Pi / `pi-ai`）发送的以下两类字段会触发 `HTTP 400`，建议在外层反向代理中做确定性改写：

1. **非空 `include`（如 `["reasoning.encrypted_content"]`）**：`vllm-rs` 直接以明文返回 reasoning item，携带非空 `include` 会报错 `400`；直接移除顶层 `include` 字段即可。
2. **`function_call_output.output` 中的 `input_image`**：`vllm-rs` 仅支持工具输出中包含文本分片（报错 `function_call_output only supports text content parts; got part type 'input_image'`）。保留其中的文本分片（若仅含图片则填入占位文本），并将 `input_image` 按 `call_id` 标注后提升到紧随连续 `function_call_output` 批次之后的 `user` 消息中即可保持多模态识别与前缀缓存命中。

反向代理侧的 Python 规范化参考实现（作用于 `POST /v1/responses`）：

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

### 快速健康检查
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
