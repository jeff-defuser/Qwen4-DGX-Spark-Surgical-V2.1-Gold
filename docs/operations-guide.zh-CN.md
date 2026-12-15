# Qwen4-35B-A3B-FP8 — Surgical V2.31 Golden 日常生产部署与客户端接入指南

<p><a href="operations-guide.md">English</a> | <strong>简体中文</strong> | <a href="operations-guide.zh-TW.md">繁體中文</a> | <a href="../README.zh-CN.md">← 返回 README</a> | <a href="roadmap-v1-to-v231.zh-CN.md">完整 V1→V2.31 路线图</a></p>

- **正式发布版本：** `Surgical V2.31 Golden` *（融合 V2.1 `knob_c` 全 `BF16` 稠密主干配置 + V2.2 `Cortex-X925` 性能大核绑定与无损 `DFlash2` 草稿模型量化压缩 + V2.3 `k=12` 专家扩容 + V2.31 通用 `O1` `top_k=1..16` / `MAX_M=20` 算子）*
- **Docker 镜像标签 (`Image Tag`)：** `qwen4-surgical-v2.31:golden`
- **目标硬件：** 单台 NVIDIA DGX Spark（`GB10 / sm_121a`，`121.6 GiB` 可用统一内存 `Unified Memory` —— 如 ASUS Ascent GX10、MSI EdgeXpert 或 NVIDIA DGX Spark 官方版）
- **配套审计与调优报告：** [`quality-audit-report.zh-CN.md`](quality-audit-report.zh-CN.md) (V2.1) | [`surgical-v22-tuning-report.zh-CN.md`](surgical-v22-tuning-report.zh-CN.md) (V2.2) | [`surgical-v23-upgrade-report.zh-CN.md`](surgical-v23-upgrade-report.zh-CN.md) (V2.3) | [`surgical-v231-tuning-report.zh-CN.md`](surgical-v231-tuning-report.zh-CN.md) (V2.31)

---

## 为什么需要这份指南？

在终端里临时运行一条命令测试模型并不复杂；但如果要把一个支持 **100 万词元上下文 (`1M Context`)** 的多模态大模型，部署为一台**开机自动就绪、连续运行数周都不触发固态硬盘交换分区 (`0 Swap`)、并且能稳定服务 Pi / OpenCode / Hermes 等编程智能体 (`Coding Agents`)** 的日常主力机，有几处关键配置需要提前处理妥当。

这份指南不会直接罗列参数让你照抄。我们会先结合硬件物理结构说明**每一组配置的作用**，再提供一份可直接启用的 `systemd --user` 开机自启服务模板，最后说明接入第三方客户端时最常见的两类 `HTTP 400` 兼容性问题及解决方法。

---

## 1. `Surgical V2.31 Golden` 的五层物理设计说明

启动脚本中的环境变量看起来较多，其实全部围绕着 GB10 的两项核心硬件特征——**CPU 与 GPU 共享的 128 GB 统一内存池 (`Unified Memory`)**，以及 **`273 GB/s` 的内存带宽上限 (`Memory Bandwidth`)**，分别解决 **5 个具体问题**：

1. **保持 35B 主模型核心层的计算精度（V2.1 `knob_c` 质量优先配置）：**
   - `QWEN4_T21_HYBRID_DENSE=""`（留空即关闭有损压缩 `T2-1`）：让模型对精度最敏感的 **160 层稠密主干网络 (`Dense Layers`: `shared_expert`、`gdn`、`qsa`)** 和 **24.8 万词表输出头 (`lm_head`)** 保持未压缩的原生 **`BF16`** 精度。
   - 如 [V2.1 质量审计报告](quality-audit-report.zh-CN.md) 中的 `KL` 散度逐词概率检测所示：关闭 `T2-1` 后，事实偏移与严格 JSON 格式错误全部消除（`0` 格式错误、`0` 事实错误、`0` 重复死循环）。
2. **每生成一个词元激活 12 位专家，并由原生 GPU 算子加速（V2.3 `k=12` + V2.31 `O1` 算子）：**
   - `--hf-overrides '{"text_config":{"num_experts_per_tok": 12}}'`：在运行期将每词激活的专家数从默认 8 位扩充到 **12 位**（激活专家参数容量增加 `+50%`），使 180 题真实工作评测总准确率从 `81.11%` 提升至 **`85.56%`**（其中本地子代理严格 JSON 与规则遵循准确率提升 `+14.0 pp`）。
   - `QWEN4_O1_MOE_W8A16=1` 配合 `QWEN4_O1_MAX_M=20`：启用 V2.31 升级后的原生 `sm_121a` TensorCore MoE 解码算子 (`O1`)，动态支持 `1..16` 位专家，完整覆盖单并发及双并发下的 7 词草稿批量核验（`M=8` 与 `M=16`）。
3. **压缩草稿模型体积，并将推理线程固定在高性能 CPU 核心上（V2.2 主模型 100% 无损提速）：**
   - `--cpuset-cpus=5-9,15-19`：将推理引擎线程固定在 GB10 的 10 颗 **`3.90 GHz` `Cortex-X925` 性能大核 (`Big Cores`)** 上，避免被 Linux 调度器分配到 `2.81 GHz` 的省电能效核上而拖慢算子派发。
   - `DFlash2` 动态推测解码 (`Dynamic Speculative Decoding`)：由轻量草稿模型每次预先猜测 **7 个候选词**，再由 35B 主模型一次性核验，并根据并发请求数自动调整步数（`DYNK_SCHEDULE=[[1,2,7],[3,4,4],[5,256,3]]`）。启动加载时仅对草稿模型的静态权重做在线量化压缩（草稿 `lm_head` 与 `mlp/fc` 使用 `nvfp4`，草稿 `self_attn` 使用 `fp8`），同时保留草稿模型自身的对话缓存为 `bfloat16`——既节省了 `1.73 GiB` 内存，又保证 35B 主模型输出 **100% 比特级无损**。
   - `QWEN4_T22_PREFILL_MOE=1`（`T2-2` 长文档阅读预填充算子，`M ≥ 2048`）与 `QWEN4_O6_DFLASH2_FAST=1`（`O6` 草稿上下文融合追加算子）协同加速长文本预填充。
4. **在 128 GB 统一内存中容纳 100 万词元上下文，并保持零磁盘交换 (`0 Swap`)：**
   - `--max-model-len 1048576`（约一万页文档的容量），配合 `--gpu-memory-utilization 0.75`、`FP8` 对话记忆缓存 (`KV Cache`)、`FP8` 索引器缓存 (`Indexer KV`) 以及紧凑打包的 `float16` Mamba 状态缓存（每 `1,024` 词元块存放 `4` 个 Mamba 检查点）。
   - `QWEN4_PLE_AIO=1` 与 `QWEN4_ODIRECT_LOAD=1`：将占 9 个分片的词组嵌入表 (`PLE`) 留在 NVMe 固态硬盘上按需异步直读 (`O_DIRECT` Linux AIO)，主模型加载时也绕过操作系统页缓存 (`Page Cache`) 的重复拷贝——在高负载下依然保留 **约 23–24 GiB 空闲统一内存**。
5. **持久化算子编译缓存，热启动约 65 秒就绪：**
   - `QWEN4_CUTEDSL_DISK_CACHE=1` 配合持久化的 `/cache/jit` 挂载目录，在首次启动时将 **54 个预热编译完成的 GPU 算子模块**保存到磁盘，之后每次重启无需重新编译约 5 分钟，只需约一分钟即可对外提供服务。

### 主力生产机实测基线（ASUS Ascent GX10 / DGX Spark）

| 生产核心指标 | V2.1 Gold 审计基线 (`knob_c`, `k=8`) | V2.31 Golden 当前默认 (`knob_c`, `k=12`) |
|---|---|---|
| **GPU 对话记忆池容量 (`KV Cache` @ 1M 上下文)** | **3,925,166 – 3,960,858 tokens**（`1M` 下 `3.74×–3.78×` 并发） | **~3,960,000 tokens**（官方原版的 `3.08 倍`） |
| **180 题真实工作总准确率** | `146/180 (81.11%)` | **`154/180 (85.56%)`** *（本地子代理 JSON 提升 `+14.0 pp`）* |
| **单流解码生成速度 (`Decode Throughput`)** | R2 全套件洁净均值 **83.07 tok/s** *（日常写作：**58.11 tok/s**，TTFT P50 **153.5 ms**；长文：**75.49 tok/s**）* | `spark-bench` 短对话 **58.75 tok/s** / ~8K **54.50 tok/s** *（R2 20K–164K 长文均值 **72.4 tok/s**）* |
| **稳态剩余可用统一内存 (`MemAvailable`)** | **~23 GiB**（R2 高压最低 `MemAvailable_min = 21.71 GiB`） | `spark-bench` 高压最低 **23.8 GiB** |
| **Swap 磁盘交换占用 / 增长量** | **0 B / 0.00 MiB** | **0 B / 0.00 MiB** |
| **全范围预热压力扫描**（`1K–240K`、`2×32K`/`4×8K` 并发、思考模式、800-tok 解码） | **PASS**（`107 s`） | **PASS** |

---

## 2. 生产级开机自启配置（`systemd --user` 用户服务模板）

平时手动测试或调试时，直接运行 `./scripts/launch.sh` 就已经包含了全部 V2.31 Golden 默认优化。如果希望 DGX Spark **开机自动在后台启动模型服务**、异常退出时自动重启，同时避免使用高权限的 `root` 系统级服务，推荐使用 Linux 原生的用户级服务 (`systemd --user`)。

### 服务配置中的 4 项实用细节
- **`ExecStartPre` 预建编译缓存目录：** 在 `~/.cache/qwen4-surgical-v21-golden-jit/` 下为 Triton、FlashInfer、CuTeDSL、Inductor、DeepGEMM 等建立独立子目录，容器销毁重建后也不会丢失编译缓存。
- **`--cpuset-cpus=5-9,15-19` 与 `--shm-size=16g`：** 绑定 10 颗 `3.90 GHz` 性能大核，并为进程间共享内存 (`Shared Memory`) 分配 16 GB 空间。
- **默认仅绑定本机 `127.0.0.1:8000`：** 避免未开启身份验证的推理端口直接暴露在局域网或公网中。
- **`systemd` 正则表达式转义注意事项（使用 `[.]` 代替 `\.`）：** 在 `systemd` 的 `.service` 文件中，反斜杠 `\` 会先被 `systemd` 自身解析消耗一层，容易破坏正则表达式。在 `--speculative-config` 的 `quantization_config` 中使用字符集 **`[.]`** 匹配小数点，无需编写反斜杠，更加稳妥。

先开启当前用户的后台常驻权限（退出 SSH 会话后服务仍可继续运行）：
```bash
loginctl enable-linger "$USER"
mkdir -p ~/.config/systemd/user
```

创建 `~/.config/systemd/user/qwen4-surgical-v231.service`*（如果之前配置过 `qwen4-surgical-v23.service`，直接更新对应内容即可）*：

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

启动服务并检查运行状态：
```bash
systemctl --user daemon-reload
systemctl --user enable --now qwen4-surgical-v231.service
docker logs -f --tail 100 qwen4-35b-fp8
free -h && nvidia-smi --query-gpu=name,clocks.gr,temperature.gpu,power.draw --format=csv
```

> **常见运行期参数调整（无需重新构建镜像）：**
> - **切换到 V2.2 高解码速度模式（`k=8`，短对话 `68.2 tok/s` / 8K `74.2 tok/s`）：** 将 `"num_experts_per_tok": 12` 改为 `"num_experts_per_tok": 8`（或运行 `NUM_EXPERTS_PER_TOK=8 ./scripts/launch.sh`）。
> - **挂载可选的 26 张量 `BF16` 注意力无损覆盖层（`U1`，详见 [`../splice/README.zh-CN.md`](../splice/README.zh-CN.md)）：** 将模型挂载路径改为 `-v %h/models/Qwen4-35B-A3B-FP8-uncensored:/model:ro`（或为 `scripts/launch.sh` 传入 `UNCENSORED=1`）。
> - **切换全精度 `float32` Mamba 状态（`knob_cb`，约 `377 万` KV tokens）：** 将 `--mamba-ssm-cache-dtype float16` 改为 `--mamba-ssm-cache-dtype float32`。
> - **跨设备远程安全访问（Tailscale）：** 请保持 vLLM 仅监听 `127.0.0.1`，外层通过带身份验证的反向代理 (`Reverse Proxy`) 或 `tailscale serve` 提供加密 HTTPS 访问入口，不要将无鉴权的 `8000` 端口直接暴露到公网。

---

## 3. 接入编程智能体 (`Coding Agents`) 与常见 `HTTP 400` 兼容性注意事项

服务就绪后，会在 `http://127.0.0.1:8000/v1` 提供标准 OpenAI 兼容接口：
- **支持的 API 端点 (`Endpoints`)：** `/v1/responses`*（推荐用于现代编程 Agent）*、`/v1/chat/completions`、`/v1/completions`、`/v1/models`
- **同时注册的三个模型名称：** `Qwen4-35B-A3B`、`Qwen4-35B-A3B-FP8`、`Qwen/Qwen4-35B-A3B-FP8`（填写任意一个均可识别，避免客户端因后缀差异报错）
- **上下文与单次输出上限：** `contextWindow = 1,048,576`（`1M`），客户端推荐配置 `maxTokens = 32,768`
- **支持模态 (`Modalities`)：** `text`、`image`（多模态视觉输入已开启，`--skip-mm-profiling` 仅跳过启动期冗余的显存探测以缩短启动时间）

### 注意事项一：`reasoning_effort` 思考强度取值范围

不少第三方 AI 客户端和编程工具（如 Pi、Hermes、OpenCode、Kimi Code 等）沿用了 OpenAI 的默认参数，在请求中默认发送 `"reasoning_effort": "medium"`。**而 Qwen4 官方聊天模板并未定义 `"medium"` 这一档位——一旦传入该值，服务端会拒绝请求并返回 `HTTP 400`。**

- **支持取值（正常处理）：** `none`（或 `off`，关闭思考直接输出）、`low`、**`high`** *（推荐设为日常默认值）*、`xhigh`
- **不支持取值（返回 `HTTP 400`）：** `minimal`、**`medium`**、`max` —— 配置客户端时，请先检查并将默认的 `medium` 改为 **`high`**。

### 注意事项二：多模态编程 Agent 对接 Rust 前端 (`/v1/responses`) 的请求规范化

为了降低网关层的 CPU 开销，我们启用了 vLLM 的高性能 Rust 前端（`VLLM_USE_RUST_FRONTEND=1`，底层为 `vllm-rs`）。它的转发效率高，但对 `/v1/responses` 请求体结构的校验比云端 OpenAI 接口更严格。像 **Pi (`pi-ai`)** 这类依赖多轮工具调用与网页截图的编程 Agent，发送的以下两类字段结构会触发 `HTTP 400`：

1. **包含加密思考请求字段（非空 `include`，如 `["reasoning.encrypted_content"]`）：** 云端 OpenAI 接口不返回明文思维链，而是通过加密字段供下一轮续写，因此客户端会附带 `include` 请求该字段。本地 Qwen4 默认直接返回明文 `<think>` 思考块，`vllm-rs` 遇到非空 `include` 字段会报 `400` 错误。**处理方法：** 在转发前移除顶层的 `include` 字段即可。
2. **工具返回结果中直接内嵌图片（`function_call_output.output` 中包含 `input_image`）：** 当 Agent 调用浏览器截图或绘图工具时，常会将图片直接放在工具返回值中传回。目前 `vllm-rs` 要求 `function_call_output` 内仅包含纯文本（否则报错 `function_call_output only supports text content parts; got part type 'input_image'`）。**处理方法：** 保留工具输出中的文本内容（若仅有图片无文字，则填入一句简短的文本占位说明），并将其中携带的 `input_image` 标注对应的调用编号 (`call_id`)，移至紧接在该批工具输出之后的下一条 `user` 用户消息中。这样模型既能正常读取图片，此前历史消息的内容也无需改动，**前缀缓存 (`Prefix Caching`) 依然可以 100% 命中**。

在本机的轻量反向代理（拦截 `POST /v1/responses`）中加入以下 Python 请求规范化函数，即可解决上述两类兼容性报错：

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

### 快速健康自检 (`Quick Health Check`)
随时可在终端执行以下命令，确认推理服务在线且响应正常：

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

### 下一步：安装面向 Pi 与 Hermes 的长周期子代理调度模板 (`harness/`, `v0.5.1`)
如果你需要让本地 `Qwen4-35B-A3B` 连续数小时自主执行批处理、脏数据清洗、多模块修 Bug 或故障取证（已通过 `1,460+` 项任务与三端 `c=16` 满载并发验证，且不触碰日常主会话云端模型配置），可直接复制 **[`../harness/README.zh-CN.md`](../harness/README.zh-CN.md)** 中的分角色子代理与盲审模板。
