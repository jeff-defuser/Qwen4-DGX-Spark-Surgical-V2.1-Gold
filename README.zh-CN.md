# Qwen4 DGX Spark Surgical V2.31 Golden

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-Surgical%20V2.31%20Golden-goldenrod.svg" alt="Version: Surgical V2.31 Golden">
  <img src="https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: NVIDIA DGX Spark GB10">
  <img src="https://img.shields.io/badge/Model-Qwen4--35B--A3B--FP8-purple.svg" alt="Model: Qwen4-35B-A3B-FP8">
  <img src="https://img.shields.io/badge/Context-1M%20Tokens%20(3.78x%20KV)-orange.svg" alt="Context: 1M Tokens">
</p>

**面向单台 NVIDIA DGX Spark（GB10，`sm_121a`，128 GB 统一内存）的「质量优先」100% Apache-2.0 / MIT 推理引擎栈：包含原生 `sm_121a` CUDA/C11 算子、Z3 形式化不变量证明、无损保留 FP8 的可选 BF16 注意力 Splice 工具，以及完整的 KL 散度显微镜与四大套件评测框架，用于高效部署 [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)。**

已在 **ASUS Ascent GX10** 与 **MSI EdgeXpert** 两台 DGX Spark 主机上完成生产部署与全面实测验证。

---

## 致谢与上游灵感来源

本项目站在 DGX Spark 与 vLLM 开源社区的肩膀上，特此致谢：

- **[`sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark)**（Apache-2.0 / MIT）— 核心灵感与重要基石。本项目借鉴或改编了 `sfxnz`（及 `sfxnz/DeepSeek-V4.1-Flash-1017-EXL3-2.7bpw-vLLM-2x-DGX-Spark`）的多项关键工程技巧与算子模式：包括 `O_DIRECT` 权重直读加载、512 B `O_DIRECT` Linux AIO PLE 卸载与 Layer-0 异步重叠、CuTeDSL AOT ELF 磁盘缓存、`sm_121` FP8 Prefill MoE 算子模式以及分段式 Dense/lm_head 混合精度框架。
- **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)**（Apache-2.0）— 提供了双语（中/英）Rank-3 拒答编辑基（`splice/edit_basis.safetensors`）及参考重建脚本（`splice/apply_edit_basis.py`），支撑本项目的无损 FP8 覆盖层构建工具 `splice/`。
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)**（Apache-2.0，已于 2026-12-07 正式补充 Apache-2.0 许可证）— 提供用于动态 K（`k=7`）推测解码的 DFlash2 草稿模型。
- **vLLM 与上游 PR 贡献者** — 集成并适配 PR `#71659`、`#66787`、`#71874`、`#71743`、`#54912`、`#71367`、`#66791`、`#71906`、`#71760`，以及 FlashInfer 与 Qwen 团队。所有固定 Commit 的完整版权声明见 [`NOTICE`](NOTICE)。
- **[`namastex888`](https://github.com/sgl-project/sglang/issues/57122)（`sgl-project/sglang#57122`、PR `#57197`、`r/Qwen_AI`）与 Ebing & Glavaš（*"Watch Your Norms"*，EMNLP 2026，`arXiv:2612.13386`）** — **Surgical V2.3 Golden** 的核心创意来源：`namastex888` 基于 Ebing & Glavaš 的路由器范数论文，率先在 `Qwen4-35B-A3B` 上提出并实践了测试期 MoE Top-K 扩容（`num_experts_per_tok`）思路。本仓库 V2.3 针对 GB10 273 GB/s 统一内存与 DFlash2 进行了受控 A/B 验证，并选定 `k=12` plain 作为 GB10 最优甜点。
- **[`Djordje-Stojanovic/dgx-spark-inferencetune`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune)** — **Surgical V2.2 Golden** 中 Cortex-X925 大核绑核（`--cpuset-cpus="5-9,15-19"`）与 DFlash2 草稿模型本体在线量化（`patches/0011-dflash2-draft-quantization-config.patch`）的灵感来源。

### Surgical V2.2、V2.3 与 V2.31 Golden 新增特性
- **Surgical V2.31 Golden（当前默认 — `qwen4-surgical-v2.31:golden`，`QWEN4_O1_MAX_M=20`）：** 修复 `O1`（`kernels/moe_w8a16_sm121.cu`）在 `k=12` 下因写死 `kTopK=8` 而静默回退到 Triton 的 Bug，将 `O1` 原生 `sm_121a` W8A16 TensorCore MoE 扩展至动态 `top_k = 1..16`（`k=8` 100% 比特级一致，`k=12` 下 `M=1..20` 单步比 Triton 快 `2.15–4.26 ms`），并将 `QWEN4_O1_MAX_M` 从 `1` 提升至 `20`（完整覆盖 `c=1..4` DFlash2 验证步）。在保持与 V2.3 **`3/3` 贪心 SHA-256 比特级一致**的前提下，`spark-bench` 综合得分追回 **`+2.8%`**（单用户 **`+4.2%`**、8K 解码 **`+21.5%`**、长散文 `prose` **`+27.7%`**）；同时通过实机 A/B 验证确认 V2.2 的 `nvfp4_weight_only` MLP/fc + `fp8_per_block` 注意力草稿量化在 `k=12` 下优于全 `fp8_per_block` 草稿方案（代码生成 `100.88` vs `88.48 tok/s`，思考推理 `97.15` vs `93.37 tok/s`）。
- **Surgical V2.3 Golden（`NUM_EXPERTS_PER_TOK=12`）：** 通过 vLLM 原生 `--hf-overrides` 进行测试期 MoE Top-K 扩容（`k=8 -> 12` plain）。全量 **180 题四套件 R2 质量审计**总通过率从 `146/180 (81.11%)` 跃升至 **`154/180 (85.56%)`**（`+4.44 pp`，`+11/-3`，McNemar `p=0.0574`），其中 **Suite 1 子代理与结构化任务大涨 `+14.0 pp`**（`1b_ifeval_constraints` `+26.7 pp`、`1c_batch_classify` `+20.0 pp`），**Suite 3 长上下文达 `97.8%`**；180 题累计耗时仅比 V2.2 增加 `+6.0%`（仍比官方 Stock vLLM 快 `1.76×`）。详见 [`docs/surgical-v23-upgrade-report.zh-CN.md`](docs/surgical-v23-upgrade-report.zh-CN.md)。
- **Surgical V2.2 Golden（`qwen4-surgical-v2.2:golden`，`0011` 补丁）：** 将容器线程绑定至 GB10 的 10 颗 3.90 GHz Cortex-X925 性能核（`--cpuset-cpus="5-9,15-19"`），并对 5 层 DFlash2 草稿模型本体做目标无损在线量化（`mlp/fc -> nvfp4_weight_only`，`self_attn -> fp8_per_block`），带来短文本 `+6.6%`、8K 解码 `+15.2%` 提速与 `+1.73 GiB` 额外可用内存，且保持 `3/3` 贪心 SHA-256 比特级一致。详见 [`docs/surgical-v22-tuning-report.md`](docs/surgical-v22-tuning-report.md)。

### Surgical V2.1 Gold 的核心增量
1. **质量优先 Golden 校准配置（`knob_c`）：** 关闭有损的 `T2-1` Dense/lm_head 量化（`QWEN4_T21_HYBRID_DENSE=""`），使全部 160 层稠密层（`shared_expert`、`gdn`、`qsa`）与 248K 词表 `lm_head` 保持原生 **BF16**——**100% 消除** R1 事实/格式 KL 回归，同时相对官方 Stock vLLM 保持 **2.01× 解码加速**。
2. **Packed Mamba 多检查点前缀缓存（`0009`）：** 采用 `PACKED_BLOCK_SIZE=1024`、`MIN_MAMBA_STATES=4`，配合 `FP8` KV Cache + `FP8` Indexer KV + `float16` Mamba SSM 状态，在 **1M 上下文**下实现 **~396 万 tokens KV 容量**（`3.78×` 满长并发）且 **Swap 增长 0.00 MiB**。
3. **GB10 `sm_121a` 原生算子与外科手术级修复：**
   - `O1` 原生 `sm_121a` W8A16 TensorCore 解码 MoE 算子（`kernels/moe_w8a16_sm121.cu`）
   - `T2-2` 原生 `sm_121a` FP8 TC Prefill MoE 算子（`kernels/moe_fp8_prefill_sm121.cu`）
   - `O6` 原生 `sm_121a` DFlash2 融合上下文 KV 追加算子（`kernels/dflash2_sm121.cu`）
   - `qsa.py` 针对 GB10 `sm_121` 的 SM120 家族识别修复（`0008`）与调度器异步前瞻修复（`0010`）
4. **形式化证明与端到端质量审计体系：**
   - **7 项 Z3 形式化不变量证明**（`tests/proofs/test_i1..i7`，25/25 全部通过）
   - **历史 Bug 回归测试（`B1..B13`）** + **GPU/运行时模糊测试与 `compute-sanitizer` 内存越界检查（`I8..I14`）**
   - **`spark-llm-bench`（`bench/`）：** R1 Top-5 KL 散度显微镜探针、R2 180 题四大套件质量审计、确定性多模态测试素材生成脚本，以及 A/A、A/B 硬件遥测评测框架。

---

## 实测性能与质量审计对比（`1× NVIDIA DGX Spark GB10`）

在 NVIDIA GB10（`sm_121a`，121.6 GiB 统一内存）上，以 **`max_model_len = 1,048,576`（1M 上下文）** 与官方 `vllm/vllm-openai:qwen4`（`stock_gold`）同台实测：

### Surgical V2.1 → V2.2 → V2.3 → V2.31 Golden 演进实测（`1× GB10`，锁定 `1,989 MHz`）

基于 `spark-bench`（`--short-runs 5 --long-runs 3 --thinking off`，同路径远程 E2E）与全量 **180 题四套件 R2 自动质量审计**（`bench/quality_runner.py --suite all`）：

| 关键指标 | 官方 Stock vLLM (`k=8`) | Surgical V2.1 Gold (`k=8`) | Surgical V2.2 Golden (`k=8`) | Surgical V2.3 (`k=12`) | **Surgical V2.31 Golden (`k=12`，当前默认)** |
|---|---:|---:|---:|---:|---:|
| **`spark-bench` 50/50 速度得分（V2.2 = 100）** | — | `97.7` | **`100.0`** | `87.3` *(loop 90.6)* | **`89.8`**（较 V2.3 `+2.8%`） |
| **单用户短文本 (`c=1`) 解码速度** | — | `64.02 tok/s` | **`68.22 tok/s`** | `56.52 tok/s` | **`58.75 tok/s`**（较 V2.3 `+3.9%`） |
| **单用户长文本 (~8K, `c=1`) 解码速度** | — | `64.42 tok/s` | **`74.18 tok/s`** | `44.84 tok/s` | **`54.50 tok/s`**（较 V2.3 `+21.5%`） |
| **多智能体并发 (`c=4` / `c=8`) 聚合吞吐** | — | `118.48 / 158.61 tok/s` | **`118.56 / 160.50 tok/s`** | `109.30 / 139.26 tok/s` | **`110.49 / 141.95 tok/s`** |
| **高负载最低可用内存 / Swap 增长** | `16.62 GiB / 1,210 MiB` | `22.58 GiB / 0.0 MiB` | **`24.31 GiB / 0.0 MiB`** | `23.49 GiB / 0.0 MiB` | **`23.84 GiB / 0.0 MiB`** |
| **R2 180 题程序自动评测总通过率** | `147/180 (81.67%)` | `146/180 (81.11%)` | `146/180 (81.11%)` | **`154/180 (85.56%)`** | **`154/180 (85.56%)`** *(3/3 比特级一致)* |
| **R2 Suite 1：子代理与强约束 (`N=50`)** | `29/50 (58.0%)` | `28/50 (56.0%)` | `28/50 (56.0%)` | **`35/50 (70.0%)`** | **`35/50 (70.0%)`** (**`+14.0 pp`**) |
| **R2 Suite 3：长上下文 20K–164K (`N=45`)** | `43/45 (95.6%)` | `43/45 (95.6%)` | `43/45 (95.6%)` | **`44/45 (97.8%)`** | **`44/45 (97.8%)`** |
| **R2 180 题 Glitch 数 / 总输出 Tokens** | `5` / `41,407` | `4` / `41,280` | `4` / `41,280` | **`3` / `40,011`** | **`3` / `40,011` (`-3.1%`)** |
| **R2 180 题真实累计请求耗时** | `2,295.3 s` | `1,231.8 s` | `~1,231.8 s` | `1,306.0 s` | **`≤1,306.0 s`**（较 Stock 快 **`1.76×+`**） |

### 为什么 Surgical V2.3 纸面速度「全面变慢」，但这恰恰是我们的目标

单看上面的 `spark-bench` 纯速度表，从 V2.2 (`k=8`) 升到 V2.3 (`k=12`) 似乎是一次「倒退」：单流短文本解码下降 `-11%` 至 `-17%`，8K 无思考解码下降 `-29%` 至 `-40%`，`c=4`/`c=8` 多并发也下降 `-8%` 至 `-13%`。

这正是我们**有意为之的工程取舍**，也完全延续了本项目一贯的 **「质量优先（Quality-First）」** 原则（正如 V2.1 Gold 宁愿关闭有损的 `T2-1`、放弃 `95 → 83 tok/s`，也要把事实与格式回归清零）：

1. **一次做对，远胜于更快地答错：** 每个 token 激活 12 个路由专家（路由容量 `+50%`）后，全量 180 题 R2 自动评测总通过率从 `81.11%` 跃升至 **`85.56%`**（`+4.44 pp`，反超官方 Stock vLLM），**Suite 1 子代理与强约束任务大涨 `+14.0 pp`**（`1b_ifeval_constraints` `+26.7 pp`、`1c_batch_classify` `+20.0 pp`），24 题编码/数学/工具评测集从 `20/24` 提升至 **`24/24 (100%)`**。在真实 Agent 工作流里，少一次格式出错或返工重试，节省的墙钟时间远超每 token 几毫秒的带宽开销。
2. **思考更短、输出更凝练，抵消了大部分带宽税：** 单步表征更充分后，模型在推理中的犹豫与绕路明显减少。24 题思考推理集中，平均输出 token 缩短 **`-19.0%`**，端到端总耗时反比 V2.2 **快 `-7.4%`**（`130.89 s` vs `141.34 s`）；全量 180 题 R2 审计中，日常与多模态输出缩短 `-7.4%` 至 `-9.9%`，真实累计耗时仅比 V2.2 多 **`+6.0%`**（仍比官方 Stock vLLM 快 **`1.76×`**）。
3. **速度与质量随时一键切换、零锁定：** V2.2 (`k=8`) 与 V2.3/V2.31 (`k=12`) 共用同一套容器栈。日常编码、深度推理与 Agent 调度保持默认 `NUM_EXPERTS_PER_TOK=12`；如需纯吞吐压测或大批量非思考生成，传入 `NUM_EXPERTS_PER_TOK=8` 即可无缝切回 V2.2。
4. **为什么 `spark-bench` 的 8K 单题显示「慢了 40%」，而真实 20K–164K 长文本仅慢 `4.1%`：** `spark-bench` 中的 `single_long` 仅由同一道重复 24 份相同代码的合成题目（`HybridScheduler.step()`，`--thinking off`）组成。实测原始数据显示，V2.3 在该题上的单步验证延迟（`ITL p50`）仅从 `47.4 ms` 增至 `54.1 ms`（`+14.2%`，完全符合专家带宽比例），表观字速下降只是因为 `k=12` 在这一道题上改变了排版结构，使 DFlash2 草稿接受长度从 `~3.5` 降到了 `~2.4 tok/step`。在同样 ~8K 长度的 `prefix_cache` 测试中，V2.3 达到 `63.83 tok/s`（仅 `-10.5%`）；而在更有代表性的 **R2 Suite 3 全量 45 道 20K–164K 超长上下文评测**中，V2.3 平均解码速度为 **`72.42 tok/s`**（对比 V2.2 的 **`75.49 tok/s`，实际仅慢 `4.1%`**），且通过率升至 **`44/45 (97.8%)`**（32K、64K、128K/164K 三档均为 `100%`）。

> **V2.1 质量基线校准对比（`V2.1 Gold` vs `Stock` 与 `T2-1 开`）：**

| 关键指标 | 官方 Stock vLLM (`stock_gold`) | Surgical V2 默认 (`T2-1` 开) | **Surgical V2.1 Gold (`knob_c`)** |
|---|---:|---:|---:|
| **全套件洁净平均解码速度** | 41.23 tok/s | 95.10 tok/s | **83.07 tok/s (2.01×)** |
| **日常写作与翻译 (Suite 2) 吞吐 / TTFT P50** | — | — | **58.11 tok/s / 153.5 ms** |
| **长上下文 (16K–164K) 解码速度** | — | — | **75.49 tok/s** |
| **GPU KV Cache 容量（@ 1M 上下文）** | 1,284,350 tok (1.22×) | 4,175,975 tok (3.98×) | **3,960,858 tok (3.78×)** |
| **高负载最低可用内存 (`MemAvailable_min`)** | 16.62 GiB | 20.27 GiB | **21.71 GiB** |
| **高负载 Swap 增长量** | 1,209.85 MiB | 32.98 MiB | **0.00 MiB** |
| **R1 Top-5 Forward KL 均值（相对 Stock）** | 基线 | 0.04730 nats | **0.03031 nats** |
| **R1 事实 + 格式错误数（`N=70`）** | 0 | 3 (1 事实 + 2 格式) | **0（100% 清零）** |
| **R2 严重异常/死循环数（`N=180`）** | 1（重复死循环） | 0 | **0** |
| **R2 四大套件总通过率（`N=180`）** | 80.00% (144/180) | 81.11% (146/180) | **78.89%（McNemar p=0.824，统计持平）** |

> **为什么 V2.1 Gold 默认关闭 `T2-1`？** 通过 R1 KL 散度显微镜消融实验，我们精准定位到 `MXFP8 dense`（`shared_expert,gdn,qsa`）与 `FP8 lm_head` 贡献了总 KL 偏移的 35.9%，并直接导致全部 3 例事实/格式回归（`r1_json_14`、`r1_json_08`、`r1_think_06`）以及 Suite 1 JSON/Subagent 8.0 pp 下滑。将稠密层和 `lm_head` 恢复为原生 `BF16`（`QWEN4_T21_HYBRID_DENSE=""`）后，所有实质性错误 100% 清零，同时保留 **2× 解码吞吐**、**3× KV 容量** 与 **0 MiB Swap 增长**。  
> 完整消融矩阵（`stock_gold`、`surgical_u0`、`surgical_u1`、`knob_a`、`knob_b`、`knob_c`、`knob_cb`）请阅读 [`docs/quality-audit-report.zh-CN.md`](docs/quality-audit-report.zh-CN.md)。

---

## 快速开始

### 1. 环境要求
- **硬件：** NVIDIA DGX Spark（GB10，`sm_121a`，128 GB 统一内存），例如 ASUS Ascent GX10、MSI EdgeXpert、NVIDIA DGX Spark FE。
- **软件：** Docker + NVIDIA Container Toolkit（`--gpus all`）、CUDA 13.x 驱动（`580+`），以及 `huggingface-cli` 用于下载权重。
- **磁盘空间：** `Qwen4-35B-A3B-FP8` 约 35 GB + `Qwen4-35B-A3B-Dflash2` 约 1 GB。

### 2. 下载主模型与 DFlash2 草稿模型权重（均为 Apache-2.0）
```bash
export MODELS_DIR="${HOME}/models"
mkdir -p "${MODELS_DIR}"

# 主模型（约 35 GB）
huggingface-cli download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-FP8"

# DFlash2 推测解码草稿模型（约 0.8 GB，Apache-2.0）
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-Dflash2"
```

### 3. 构建 Docker 镜像
基于 `vllm/vllm-openai:qwen4`，自动应用 10 个外科手术补丁（`0001..0011`）、AOT 预编译 4 个原生 `sm_121a` CUDA 扩展与 `ple_aio_native.so`，并执行构建期不变量自检：
```bash
git clone https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden.git
cd Qwen4-DGX-Spark-Surgical-V2.31-Golden

docker build -t qwen4-surgical-v2.31:golden .
```

### 4. 启动 Surgical V2.31 Golden
```bash
# 默认 V2.31 Golden 配置（k=12 plain、O1 W8A16 top_k=12 MAX_M=20、全 BF16 dense+lm_head、T2-2/O6 原生算子、DFlash2 k=7 动态 K + 草稿本体量化、X925 大核绑核、1M 上下文）
MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# 可选：切换回 V2.2 Golden (k=8) 获取最高纯解码吞吐
NUM_EXPERTS_PER_TOK=8 MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# 优雅停止（等待活跃请求排空并释放 GPU 租约）
./scripts/stop.sh
```

> **首次启动说明：** 首次启动时 CuTeDSL 会编译 54 个预热算子单元并持久化缓存到 `~/.cache/qwen4-surgical-v2-jit/cutedsl`，后续重启可直接命中磁盘缓存大幅缩短冷启动时间。

### 5. 验证 OpenAI 兼容接口
```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "用三点简述统一内存架构对 MoE 大模型推理的优势。"}],
    "reasoning_effort": "high",
    "max_tokens": 256
  }'
```

> **重要提示 — Qwen4 `reasoning_effort` 参数规范：**  
> 合法取值：**`none`**（或 `off`）、**`low`**、**`high`**（推荐默认）、**`xhigh`**。  
> 非法取值（返回 `HTTP 400`）：**`minimal`**、**`medium`**、**`max`**。请勿将客户端默认思考强度配置为 `medium`！

---

## 核心运行参数开关（`scripts/launch.sh`）

所有优化均支持通过环境变量独立开关，方便做 A/B 消融实验：

| 环境变量 | V2.31 Golden 默认值 | 说明 |
|---|---:|---|
| `NUM_EXPERTS_PER_TOK` | `12` | **V2.3/V2.31 Golden 质量甜点（`k=12` plain）：** 自动传入 `--hf-overrides '{"text_config":{"num_experts_per_tok": 12}}'`。设为 `8` 可一键切回 V2.2 最高速度模式。 |
| `QWEN4_O1_MOE_W8A16` / `QWEN4_O1_MAX_M` | `1` / `20` | **V2.31 原生 `sm_121a` W8A16 TensorCore 解码 MoE（`top_k=1..16`）：** 覆盖 `c=1..4` DFlash2 验证步（`M=1..20`），修复 V2.3 回退问题，单步省 `2.15–4.26 ms`。 |
| `CPUSET_CPUS` | `5-9,15-19` | **V2.2 X925 大核绑核：** 避免 Linux EAS 将 `EngineCore` 与 `vllm-rs` 调度到 2.81 GHz Cortex-A725 小核。 |
| `DRAFT_QUANT_CONFIG` | `mlp/fc: nvfp4, attn: fp8` | **V2.2 DFlash2 草稿本体在线量化（`0011`）：** 经 V2.31 实测在 `k=12` 下显著快于全 `fp8_per_block` 草稿方案（代码 `100.9` vs `88.5 tok/s`），单步草稿耗时 `-1.45 ms`。 |
| `QWEN4_T21_HYBRID_DENSE` | `""` *（空）* | **Golden 质量优先核心开关：** 稠密层与 `lm_head` 全量保持原生 `BF16`。如需极致速度（~95 tok/s，KL 略升），可设为 `lm_head,shared_expert,gdn,qsa`。 |
| `QWEN4_T22_PREFILL_MOE` | `1` | 原生 `sm_121a` FP8 TC Prefill MoE 算子（`min_m=2048`） |
| `QWEN4_O6_DFLASH2_FAST` | `1` | 原生 `sm_121a` DFlash2 融合上下文 KV 追加算子 |
| `SPEC_MODE` | `dflash2` | 推测解码模式：`dflash2` \| `mtp` \| `none` |
| `DYNK_SCHEDULE` | `[[1,2,7],[3,4,4],[5,256,3]]` | 按并发 Batch Size 动态调整推测步数 K |
| `DRAFT_LM_HEAD_QUANT` | `nvfp4` | DFlash2 草稿模型 `lm_head` 量化格式 |
| `MAMBA_SSM_CACHE_DTYPE` | `float16` | 可设为 `float32`（`knob_cb`）使用全精度 FP32 Mamba 状态（约 377 万 KV tokens） |
| `MAX_MODEL_LEN` | `1048576` | 1M 上下文窗口（`GPU_MEM_UTIL=0.75`、`KV_CACHE_DTYPE=fp8`、`INDEXER_KV_DTYPE=fp8`） |
| `QWEN4_PLE_AIO` / `QWEN4_ODIRECT_LOAD` | `1` / `1` | 512 B `O_DIRECT` Linux AIO PLE 磁盘卸载 + 直读权重加载器 |
| `QWEN4_CUTEDSL_DISK_CACHE` | `1` | CuTeDSL 算子持久化 AOT ELF 磁盘缓存 |
| `UNCENSORED` | `0` | 设为 `1` 可挂载可选的 BF16 注意力 Splice 覆盖层（见 `splice/`） |

---

## 可选功能：无损保留 FP8 的 BF16 注意力 Splice（`splice/`）

致谢 **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)**（Apache-2.0）。

在 `Qwen4-35B-A3B-FP8` 中，路由专家已量化为 FP8，但第 `8..33` 层的 26 个注意力输出投影矩阵（`linear_attn.out_proj.weight` + `self_attn.o_proj.weight`）仍以未量化的 **BF16** 存放在分片 `00031..00033` 中。`splice/build_uncensored_shards.py` 可零冗余构建覆盖层：
- 对未修改的 `00001..00030` 分片与配置文件使用硬链接（`0` 额外磁盘占用，原版权重保持 `:ro` 零修改）。
- 仅修改 `00031..00033` 中 26 个 BF16 注意力张量（约 8.1 GB），并逐张量校验其余张量位级一致。
- 经 R2 审计（`surgical_u0` vs `surgical_u1`）验证，对日常质量无统计学退化（`Δ = +2.50 pp`，McNemar `p=1.0000`）。

详见 [`splice/README.md`](splice/README.md)，构建后通过 `UNCENSORED=1 ./scripts/launch.sh` 一键启用。

---

## 基准评测、质量审计与形式化证明

推荐使用 [`uv`](https://docs.astral.sh/uv/) 运行本地工具链：

```bash
# 1. 运行评测框架、Splice 与审计脚本单元测试
uv run --with pytest --with hypothesis pytest tests/ --ignore=tests/engine -v

# 2. 运行全部 7 项 Z3 形式化不变量证明（I1..I7，25/25 通过）
uv run --with pytest --with z3-solver --with sympy pytest tests/proofs/ -v

# 3. 本地生成确定性合成多模态测试素材（仓库不包含预生成二进制素材）
uv run python scripts/generate_round4_assets.py
uv run python scripts/generate_suite4_assets.py

# 4. 使用 spark-bench 运行单机或 A/B 性能压测
uv run spark-bench single \
  --run-name v23_golden_check \
  --label "DGX-Spark (Surgical V2.3 Golden)" \
  --url http://127.0.0.1:8000/v1

# 5. 在 DGX Spark 容器内运行历史 Bug 回归 (B1..B12) 与 GPU 模糊测试 (I8..I14)
#    详见 tests/engine/README.md（含 I12 的 compute-sanitizer --tool memcheck）
```

---

## 仓库目录结构

```text
.
├── Dockerfile                         # 基于 vllm/vllm-openai:qwen4 的 sm_121a AOT 构建与自检
├── LICENSE & NOTICE                   # Apache-2.0 许可证及完整的固定 Commit 上游致谢清单
├── patches/                           # 10 个精简的外科手术 vLLM 补丁 (0001..0011)
├── kernels/                           # 4 个原生 sm_121a CUDA 算子 + C11 O_DIRECT AIO + CuTeDSL 缓存
├── hooks/                             # qwen4_site_hooks.py 与 qwen4_odirect_loader.py
├── scripts/                           # launch.sh, stop.sh, gpu_lease.sh 及评测/审计/素材生成脚本
├── bench/                             # spark-llm-bench：A/B 评测、KL 显微镜、四大套件质量审计
├── splice/                            # 可选的 FP8 保护型 BF16 注意力 Splice（基于 yanauto Heretic）
├── tests/
│   ├── engine/                        # B1..B12 历史回归 + I8..I14 GPU 模糊/内存检查测试
│   ├── proofs/                        # Z3 形式化不变量证明 (I1..I7) 与 PROOF_SUMMARY.md
│   └── test_*.py                      # 评测框架、Splice、KL 探针与审计脚本单元测试
└── docs/
    ├── operations-guide.md            # 生产部署、systemd 模板与客户端接入指南 (英文)
    ├── operations-guide.zh-CN.md      # 生产部署、systemd 模板与客户端接入指南 (中文)
    ├── quality-audit-report.md        # R1 KL 显微镜 + R2 四大套件 Golden 校准报告 (英文)
    └── quality-audit-report.zh-CN.md  # 质量优先全面审计与 Golden Config 校准报告 (中文)
```

---

## 完整文档索引
- **Surgical V2.31 缺陷修复与 `O1` `top_k=1..16` 实测报告：** [`docs/surgical-v231-tuning-report.md`](docs/surgical-v231-tuning-report.md)
- **Surgical V2.3 Golden 升级与 180 题全量评测报告：** [English (`docs/surgical-v23-upgrade-report.md`)](docs/surgical-v23-upgrade-report.md) | [简体中文 (`docs/surgical-v23-upgrade-report.zh-CN.md`)](docs/surgical-v23-upgrade-report.zh-CN.md)
- **Surgical V2.2 调优报告（X925 绑核与 DFlash2 草稿量化）：** [`docs/surgical-v22-tuning-report.md`](docs/surgical-v22-tuning-report.md)
- **生产部署、Systemd 与客户端接入指南：** [English (`docs/operations-guide.md`)](docs/operations-guide.md) | [简体中文 (`docs/operations-guide.zh-CN.md`)](docs/operations-guide.zh-CN.md)
- **质量审计与 Golden 校准报告：** [English (`docs/quality-audit-report.md`)](docs/quality-audit-report.md) | [简体中文 (`docs/quality-audit-report.zh-CN.md`)](docs/quality-audit-report.zh-CN.md)
- **Z3 形式化不变量证明摘要（`I1..I7`）：** [`tests/proofs/PROOF_SUMMARY.md`](tests/proofs/PROOF_SUMMARY.md)
- **GPU 容器回归与模糊测试说明：** [`tests/engine/README.md`](tests/engine/README.md)

## 开源协议
本项目采用 **Apache License 2.0** 协议开源（见 [`LICENSE`](LICENSE)）。完整上游组件版权与协议声明见 [`NOTICE`](NOTICE)，不含任何 AGPL 代码。
