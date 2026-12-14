# Qwen4-35B-A3B-FP8 — Surgical V2.31 Golden 日常生产部署与客户端防坑指南

<p><a href="operations-guide.md">English</a> | <strong>简体中文</strong> | <a href="operations-guide.zh-TW.md">繁體中文</a> | <a href="../README.zh-CN.md">← 返回 README</a> | <a href="roadmap-v1-to-v231.zh-CN.md">完整 V1→V2.31 路线图</a></p>

- **正式发布版本：** `Surgical V2.31 Golden` *（融合 V2.1 `knob_c` 全 `BF16` 主干护盾 + V2.2 `Cortex-X925` 大核绑核与无损 `DFlash2` 草稿瘦身 + V2.3 `k=12` 专家扩容 + V2.31 通用 `O1` `top_k=1..16` / `MAX_M=20` 算子）*
- **Docker 镜像标签 (`Image Tag`)：** `qwen4-surgical-v2.31:golden`
- **目标硬件：** 单台 NVIDIA DGX Spark（`GB10 / sm_121a`，`121.6 GiB` 可用统一内存 `Unified Memory` —— 如 ASUS Ascent GX10、MSI EdgeXpert 或 NVIDIA DGX Spark 官方版）
- **配套审计与调优报告：** [`quality-audit-report.zh-CN.md`](quality-audit-report.zh-CN.md) (V2.1) | [`surgical-v22-tuning-report.zh-CN.md`](surgical-v22-tuning-report.zh-CN.md) (V2.2) | [`surgical-v23-upgrade-report.zh-CN.md`](surgical-v23-upgrade-report.zh-CN.md) (V2.3) | [`surgical-v231-tuning-report.zh-CN.md`](surgical-v231-tuning-report.zh-CN.md) (V2.31)

---

## 为什么需要这份指南？（把实验室引擎变成省心的 24 小时桌面家电）

在终端里临时敲一行命令跑个分很容易；但要把一个支持 **100 万词元上下文 (`1M Context`)** 的多模态大模型，变成一台**开机自动就绪、连续跑几周都不爆固态硬盘交换分区 (`0 Swap`)、并且能稳稳接住 Pi / OpenCode / Hermes 等严苛编程智能体 (`Coding Agents`)** 的安静桌面主力机，中间藏着几个新手极易踩坑的细节。

这份指南不搞「先扔一堆天书参数让你硬抄」那一套。我们会先从物理常识讲清楚**每一组配置为什么要这么设**，再给出一份可直接启用的 `systemd --user` 开机自启服务模板，最后把接入第三方客户端最常见的两个 `HTTP 400` 报错一次性帮你排干净。

---

## 1. 一眼看懂 `Surgical V2.31 Golden` 的五层物理设计

如果直接看启动脚本里的一长串环境变量，很容易眼花。其实它们全部围绕着 GB10 的「**128 GB 共享大客厅 (`Unified Memory`)**」和「**`273 GB/s` 窄走廊 (`Memory Bandwidth`)**」，各司其职地干着 **5 件大白话的事**：

1. **守住 35B 主脑的思考精度（V2.1 `knob_c` 质量优先护盾）：**
   - `QWEN4_T21_HYBRID_DENSE=""`（留空即关闭有损 `T2-1`）：让模型最敏感的 **160 层稠密主干网络 (`Dense Layers`: `shared_expert`、`gdn`、`qsa`)** 和 **24.8 万词表输出头 (`lm_head`)** 保持未压缩的原生 **`BF16`** 高精度。
   - 正如我们在 [V2.1 质量审计报告](quality-audit-report.zh-CN.md) 中用「大脑显微镜」证实的那样：关掉 `T2-1` 后，事实漂移与严格 JSON 格式崩坏 **100% 清零**（`0` 格式错误、`0` 事实错误、`0` 重复死循环）。
2. **每写一词唤醒 12 位专家会诊，并跑在专属 GPU 快车道上（V2.3 `k=12` + V2.31 `O1` 算子）：**
   - `--hf-overrides '{"text_config":{"num_experts_per_tok": 12}}'`：在运行期将每词激活的专家数从默认 8 位扩充到 **12 位**（激活专家知识容量 `+50%`），让 180 题真实工作准确率从 `81.11%` 跃升至 **`85.56%`**（子代理严格 JSON 与规则遵守暴涨 `+14.0 pp`）。
   - `QWEN4_O1_MOE_W8A16=1` 配合 `QWEN4_O1_MAX_M=20`：启用 V2.31 升级后的原生 `sm_121a` TensorCore MoE 解码算子 (`O1`)，动态支持 `1..16` 位专家，稳稳覆盖单人及双人 7 词草稿批量核验（`M=8` 与 `M=16`）。
3. **让速记小助手轻装快跑，让快核全力干活（V2.2 100% 主脑无损提速）：**
   - `--cpuset-cpus=5-9,15-19`：把引擎线程锁死在 GB10 的 10 颗 **`3.90 GHz` `Cortex-X925` 性能大核 (`Big Cores`)** 上，防止 Linux 误将其停靠到 `2.81 GHz` 慢核上打瞌睡。
   - `DFlash2` 动态推测解码 (`Dynamic Speculative Decoding`)：小草稿助手一口气先猜 **7 个词**，并根据并发人数自动换挡（`DYNK_SCHEDULE=[[1,2,7],[3,4,4],[5,256,3]]`）；加载时仅对草稿助手本体做在线瘦身（草稿 `lm_head` 与 `mlp/fc` 用 `nvfp4`，草稿 `self_attn` 用 `fp8`），同时保留草稿自身记忆为 `bfloat16`——既省下 `1.73 GiB` 内存，又对 35B 主脑输出 **100% 比特级无损**。
   - `QWEN4_T22_PREFILL_MOE=1`（`T2-2` 长文档阅读预填充算子，`M ≥ 2048`）与 `QWEN4_O6_DFLASH2_FAST=1`（`O6` 草稿上下文融合追加算子）协同加速长文阅读。
4. **在一间 128 GB 客厅里装下 100 万词元上下文，且零固态盘卡顿 (`0 Swap`)：**
   - `--max-model-len 1048576`（约一万页书），配合 `--gpu-memory-utilization 0.75`、`FP8` 对话记忆缓存 (`KV Cache`)、`FP8` 索引器缓存 (`Indexer KV`) 以及紧凑打包的 `float16` Mamba 状态记忆（每 `1,024` 词页塞入 `4` 个 Mamba 检查点）。
   - `QWEN4_PLE_AIO=1` 与 `QWEN4_ODIRECT_LOAD=1`：把占 9 个分片的超大词组字典 (`PLE`) 留在 NVMe 固态硬盘上按需异步直读 (`O_DIRECT` Linux AIO)，主模型加载也绕过系统页缓存 (`Page Cache`) 重复拷贝——高负载下依然留出 **约 23–24 GiB 空闲统一内存**。
5. **约 65 秒热启动就绪（告别每次重启干等 5 分钟）：**
   - `QWEN4_CUTEDSL_DISK_CACHE=1` 配合持久化的 `/cache/jit` 挂载目录，在首次启动时把 **54 个预热编译好的 GPU 算子模块**落盘保存，之后每次重启只需约一分钟即可对外服务。

### 主力生产机实测基线（ASUS Ascent GX10 / DGX Spark）

| 生产核心指标 | V2.1 Gold 审计基线 (`knob_c`, `k=8`) | V2.31 Golden 当前默认 (`knob_c`, `k=12`) |
|---|---|---|
| **GPU 对话记忆池容量 (`KV Cache` @ 1M 上下文)** | **3,925,166 – 3,960,858 tokens**（`1M` 下 `3.74×–3.78×` 并发） | **~3,960,000 tokens**（官方原版的 `3.08 倍`） |
| **180 题真实工作总准确率** | `146/180 (81.11%)` | **`154/180 (85.56%)`** *（子代理 JSON 大涨 `+14.0 pp`）* |
| **单人吐字解码速度 (`Decode Throughput`)** | R2 全套件洁净均值 **83.07 tok/s** *（日常写作：**58.11 tok/s**，TTFT P50 **153.5 ms**；长文：**75.49 tok/s**）* | `spark-bench` 短对话 **58.75 tok/s** / ~8K **54.50 tok/s** *（R2 20K–164K 长文均值 **72.4 tok/s**）* |
| **稳态剩余可用统一内存 (`MemAvailable`)** | **~23 GiB**（R2 高压最低 `MemAvailable_min = 21.71 GiB`） | `spark-bench` 高压最低 **23.8 GiB** |
| **Swap 磁盘交换占用 / 增长量** | **0 B / 0.00 MiB** | **0 B / 0.00 MiB** |
| **全范围预热压力扫描**（`1K–240K`、`2×32K`/`4×8K` 并发、思考模式、800-tok 解码） | **PASS**（`107 s`） | **PASS** |

---

## 2. 生产级开机自启配置（`systemd --user` 用户服务模板）

平时手动体验或做实验，直接跑 `./scripts/launch.sh` 就已经包含了全部 V2.31 Golden 默认优化。如果你想让 DGX Spark **开机自动在后台拉起大模型服务**、异常退出自动重启，同时又不需要动用高风险的 `root` 系统级服务，推荐使用 Linux 原生的用户级服务 (`systemd --user`)。

### 粘贴前先看懂这 4 个贴心细节
- **`ExecStartPre` 预建编译缓存目录：** 在 `~/.cache/qwen4-surgical-v21-golden-jit/` 下为 Triton、FlashInfer、CuTeDSL、Inductor、DeepGEMM 等建好独立文件夹，容器销毁重建也不会丢失编译成果。
- **`--cpuset-cpus=5-9,15-19` 与 `--shm-size=16g`：** 锁死 10 颗 `3.90 GHz` 大核，并给进程间共享内存 (`Shared Memory`) 留足 16 GB 空间。
- **默认仅绑定本机 `127.0.0.1:8000`：** 防止未鉴权的推理端口直接暴露在局域网或公网。
- **`systemd` 正则转义小窍门（为什么写 `[.]` 而不是 `\.`）：** 在 `systemd` 的 `.service` 文件里，反斜杠 `\` 会先被 `systemd` 自己吞掉一层转义，很容易把正则表达式改坏。在 `--speculative-config` 的 `quantization_config` 里用字符集 **`[.]`** 匹配小数点，完全不需要反斜杠，百试百灵！

先开启当前用户的后台常驻权限（这样退出 SSH 后服务也不会被系统关掉）：
```bash
loginctl enable-linger "$USER"
mkdir -p ~/.config/systemd/user
```

创建 `~/.config/systemd/user/qwen4-surgical-v231.service`*（如果你之前配过 `qwen4-surgical-v23.service`，直接把内容更新过去即可）*：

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

启动服务并做日常健康巡检：
```bash
systemctl --user daemon-reload
systemctl --user enable --now qwen4-surgical-v231.service
docker logs -f --tail 100 qwen4-35b-fp8
free -h && nvidia-smi --query-gpu=name,clocks.gr,temperature.gpu,power.draw --format=csv
```

> **常见运行期微调（无需重新编译镜像）：**
> - **切换到 V2.2 极致吐字速度模式（`k=8`，短对话 `68.2 tok/s` / 8K `74.2 tok/s`）：** 把 `"num_experts_per_tok": 12` 改为 `"num_experts_per_tok": 8`（或使用脚本 `NUM_EXPERTS_PER_TOK=8 ./scripts/launch.sh`）。
> - **挂载可选的 26 张量 `BF16` 注意力无损覆盖层（`U1`，详见 [`../splice/README.zh-CN.md`](../splice/README.zh-CN.md)）：** 将模型挂载路径改为 `-v %h/models/Qwen4-35B-A3B-FP8-uncensored:/model:ro`（或给 `scripts/launch.sh` 传 `UNCENSORED=1`）。
> - **切换全精度 `float32` Mamba 状态（`knob_cb`，约 `377 万` KV tokens）：** 将 `--mamba-ssm-cache-dtype float16` 改为 `--mamba-ssm-cache-dtype float32`。
> - **跨设备远程安全访问（Tailscale）：** 请保持 vLLM 仅监听 `127.0.0.1`，外层通过带鉴权的反向代理 (`Reverse Proxy`) 或 `tailscale serve` 暴露加密 HTTPS 入口，切勿将裸 `8000` 端口直接暴露到公网。

---

## 3. 接入编程智能体 (`Coding Agents`) 与两个必看 `HTTP 400` 防坑指南

服务就绪后，会在 `http://127.0.0.1:8000/v1` 提供标准 OpenAI 兼容接口：
- **支持的 API 端点 (`Endpoints`)：** `/v1/responses`*（最推荐用于现代编程 Agent）*、`/v1/chat/completions`、`/v1/completions`、`/v1/models`
- **同时注册的三个模型别名：** `Qwen4-35B-A3B`、`Qwen4-35B-A3B-FP8`、`Qwen/Qwen4-35B-A3B-FP8`（填哪一个都能通，彻底避免客户端因为名字差个后缀报错）
- **上下文与单次输出上限：** `contextWindow = 1,048,576`（`1M`），客户端推荐配置 `maxTokens = 32,768`
- **支持模态 (`Modalities`)：** `text`、`image`（多模态视觉已开启，`--skip-mm-profiling` 只是跳过启动期冗余的显存探测以加快启动）

### 第一大坑（90% 的人第一次都会踩！）：`reasoning_effort` 思考强度取值限制

很多第三方 AI 客户端和编程助手（如 Pi、Hermes、OpenCode、Kimi Code 等）照搬了 OpenAI 的默认习惯，在后台悄悄发 `"reasoning_effort": "medium"`。**但 Qwen4 官方聊天模板里根本没有定义 `"medium"` 这一档——只要传进来，服务端就会当场拒绝并返回 `HTTP 400`！**

- **合法取值（正常放行）：** `none`（或 `off`，不思考秒回）、`low`、**`high`** *（强烈推荐设为日常默认值）*、`xhigh`
- **非法取值（直接报 `HTTP 400`）：** `minimal`、**`medium`**、`max` —— 在配置任何客户端前，请务必检查并把默认的 `medium` 改成 **`high`**！

### 第二大坑：让 Pi 等多模态编程 Agent 丝滑对接高速 Rust 前端 (`/v1/responses`)

为了把网关层的 CPU 开销压到最低，我们开启了 vLLM 的高性能 Rust 前端（`VLLM_USE_RUST_FRONTEND=1`，底层为 `vllm-rs`）。它速度极快，但对 `/v1/responses` 请求格式的校验比云端 OpenAI 更死板。像 **Pi (`pi-ai`)** 这类深度依赖多轮工具调用与网页截图的编程 Agent，发来的两种请求结构会撞上 `HTTP 400`：

1. **请求加密思考字段（非空 `include`，如 `["reasoning.encrypted_content"]`）：** 云端 OpenAI 不公开原始思维链，只给一串加密密文，所以 Agent 会在请求里带上 `include` 索要这串密文以便下一轮续写。但我们本地的 Qwen4 本来就光明正大地直接返回明文 `<think>` 思考块，`vllm-rs` 看到非空 `include` 反而不认识并报错 `400`。**解决办法：** 在转发前直接删掉顶层的 `include` 字段即可。
2. **工具返回结果里直接塞了截图（`function_call_output.output` 中包含 `input_image`）：** 当 Agent 调用浏览器截图或画图工具时，往往会把图片直接装进工具返回值里发回来。但目前 `vllm-rs` 规定工具输出里只能放纯文本（否则报错 `function_call_output only supports text content parts; got part type 'input_image'`）。**解决办法：** 把工具输出里的文字留下（如果只有图没文字，就填一句占位提示），再把里面的 `input_image` 图片标上对应的调用编号 (`call_id`)，「拎」到紧挨着这批工具输出后面的下一条 `user` 用户消息里。这样不仅模型能清清楚楚看到截图，而且前面的历史对话一字未改，**前缀缓存 (`Prefix Caching`) 依然 100% 命中！**

只需在你本机的轻量反向代理（拦截 `POST /v1/responses`）里放上下面这段经过实战检验的 Python 规范化函数，所有现代编程 Agent 就能零报错丝滑运行：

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

### 两秒快速健康自检 (`Quick Health Check`)
随时在终端粘贴下面这段命令，确认引擎在线且响应正常：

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
