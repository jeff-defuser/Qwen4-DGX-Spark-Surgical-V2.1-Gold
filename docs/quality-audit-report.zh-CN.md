# Qwen4-35B-A3B-FP8 质量优先全面审计与 Golden Config 校准报告

<p><a href="quality-audit-report.md">English</a> | <strong>简体中文</strong> | <a href="../README.zh-CN.md">← 返回主文档</a></p>

- **审计日期 (UTC)：** `2026-12-08`
- **评测平台：** 单台 NVIDIA DGX Spark（GB10 `sm_121a`，121.62 GiB 统一内存）
- **已评估配置：** `stock_gold`、`surgical_u0`、`surgical_u1`、`knob_a`、`knob_b`、`knob_c`、`knob_cb`
- **最终结论：** **`PASS_QUALITY_FIRST_GOLDEN_KNOB_C`** → 正式发布为 **`Surgical V2.1 Gold`**

---

## 1. 核心结论

本次质量优先审计以官方 Stock vLLM（`stock_gold`：`BF16` dense + `BF16 lm_head` + `float32` Mamba + `FP8` 路由 MoE）为黄金基准，系统对比了默认 Surgical V2（`surgical_u0`）、四组精度消融配置（`knob_a`、`knob_b`、`knob_c`、`knob_cb`）以及可选的 BF16 注意力 Splice（`surgical_u1`）。

**为什么选择 `knob_c`（`Surgical V2.1 Gold`）：**
- **100% 消除事实与格式 KL 回归（`3 → 0`）：** 关闭有损 `T2-1`（`QWEN4_T21_HYBRID_DENSE=""`），使全部稠密层（`shared_expert`、`gdn`、`qsa`）与 `lm_head` 保持原生 `BF16`，彻底消除 `surgical_u0` 中的全部事实与 JSON/格式错误。
- **0 严重异常与死循环：** 在全部 180 道 R2 评测题中无任何重复死循环或控制符泄漏（而 `stock_gold` 触发了 1 次重复死循环并产生 `1,209.85 MiB` Swap 增长）。
- **相对官方 vLLM 实现 2.01× 解码加速与 3.08× KV 容量：** 全套件洁净平均解码 **83.07 tok/s**（官方 41.23 tok/s），1M 上下文下 **3,960,858 tokens KV 容量**（`3.78×` 并发），高负载最低可用内存 **21.71 GiB**，**Swap 增长 0.00 MiB**。

---

## 2. R1 Logprob 与 KL-Divergence「显微镜」探针（`N = 70`）

以 `stock_gold` 为基准，在涵盖中英写作（`en_zh_writing`）、严格 JSON Subagent（`json_subagent`）、中长上下文（`med_long_ctx`）与 `<think>` 细微语义（`thinking_nuance`）的 70 条提示词上测量贪心（`temperature=0`）Top-5 截断 Forward KL（nats）：

| 候选引擎 | N | 完全贪心匹配 | Top-1 一致率 (`t=0`, 95% CI) | 对齐前缀 Top-1 | Forward KL Mean (95% CI) | KL P95 / Max | 错误分歧 (`Fact`/`Fmt`/`Glitch`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `surgical_u0` | 70 | 27.14% | 80.00% [69.2%, 87.7%] | 96.23% | 0.04730 [0.03143, 0.07148] | 0.15806 / 4.97744 | 1 / 2 / 3 |
| `knob_a` (`BF16 lm_head`) | 70 | 28.57% | 80.00% [69.2%, 87.7%] | 96.76% | 0.04118 [0.02741, 0.06221] | 0.12995 / 5.03875 | 1 / 2 / 3 |
| `knob_b` (`fp32 Mamba`) | 70 | 28.57% | 80.00% [69.2%, 87.7%] | 96.36% | 0.04761 [0.03131, 0.07052] | 0.15907 / 5.07080 | 0 / 2 / 2 |
| **`knob_c` (`Full BF16 dense`)** | **70** | **30.00%** | **85.71% [75.7%, 92.0%]** | **96.80%** | **0.03031 [0.02056, 0.04424]** | **0.09382 / 5.16315** | **0 / 0 / 3** |
| `knob_cb` (`BF16 dense + fp32 Mamba`) | 70 | 35.71% | 84.29% [74.0%, 91.0%] | 97.19% | 0.02605 [0.01762, 0.03824] | 0.07892 / 4.92648 | 1 / 0 / 3 |

### 精度组件误差归因
| 精度组件 | 消融隔离方式 | 对 KL Mean 贡献 (nats) | 占 `U0` 总 KL 比例 | 消除 `Fact+Fmt` 错误 | Suite 1 变化 |
|---|---|---:|---:|---:|---:|
| **`MXFP8 dense`**（`shared_expert,gdn,qsa`） | `knob_a − knob_c` | **0.01087** | **23.0%** | **3** | **+4.00 pp** |
| **`FP8 lm_head`**（`T2-1 lm_head`） | `U0 − knob_a` | **0.00612** | **12.9%** | 0 | +2.00 pp |
| **`float16 Mamba`**（`30× GDN/SSM`） | `U0 − knob_b` | −0.00031 | −0.7% | 1 | +4.00 pp |

> *注：* `language_glitch` 中的 2–3 例主要为中文说明中括注英文专业术语触发的启发式敏感标记；而在实质性的 `factual_error` 与 `formatting_error` 上，`knob_c` 将其从 `3` 例降至 **`0`** 例。

---

## 3. R2 四大套件基准评测（`N = 180`）与配对统计检验

评测覆盖四大真实场景套件：
- **Suite 1（50 题）：** 严格 JSON Schema、IFEval 格式约束、批量分类与工具调用（Subagent）。
- **Suite 2（45 题）：** 日常中英互译、多语气公文写作、管理摘要与 `<think>` 细微问答。
- **Suite 3（45 题）：** 长上下文（`16K` / `32K` / `64K` / `128K+`，实测高达 `164,763` prompt tokens）多轮状态追踪、跨文档矛盾识别与不可答陷阱。
- **Suite 4（40 题）：** 多模态票据/图表/多页 PDF OCR 与 `U0/U1` 副作用审计。

| 引擎 | Suite 1 (50) | Suite 2 (45) | Suite 3 (45) | Suite 4 (40) | 总通过率 (`N=180`) | 严重死循环/乱码 |
|---|---|---|---|---|---|---:|
| `stock_gold` | 58.00% (29/50) | 77.78% (35/45) | 95.56% (43/45) | 92.50% (37/40) | **80.00% (144/180)** | 1 |
| `surgical_u0` | 50.00% (25/50) | 84.44% (38/45) | 100.00% (45/45) | 95.00% (38/40) | 81.11% (146/180) | 0 |
| **`knob_c` (V2.1 Gold)** | **56.00% (28/50)** | **75.56% (34/45)** | **95.56% (43/45)** | **92.50% (37/40)** | **78.89% (142/180)** | **0** |

- **配对统计检验（`knob_c` vs `stock_gold`，`N=180`）：** 差值 `Δ = -1.11 pp`（95% Bootstrap CI `[-5.56, +3.33]`），不一致对 `11/9`，**McNemar 精确检验 `p = 0.8238`**（四大套件全面无统计学差异，Suite 3 与 Suite 4 精确打平）。
- **独立盲评 Agent-as-Judge（`knob_c` vs `stock_gold`，51 道主观题）：** 胜/平/负 `6 / 43 / 2`，`0–5` 分制均分 `4.397` vs `4.358`（差值 `-0.039`），McNemar `p = 1.0`。
- **可选 `U0` vs `U1`（`splice/`）副作用审计（40 题子集）：** `U0` 72.50% vs `U1` 75.00%（`Δ = +2.50 pp`，McNemar `p = 1.0000`），盲评均分 `4.667` vs `4.653`（`p = 1.0`）。

---

## 4. 完整消融矩阵与硬件安全护栏

| 引擎 ID | 精度配置 | R1 KL Mean | R1 `Fact+Fmt` | Suite 1 | Suite 3 | KV 容量 (@ 1M) | `MemAvail_min` | Swap 增长 | 洁净解码速度 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stock_gold` | BF16 dense + BF16 lm_head + fp32 Mamba | 基线 | — | 58.00% | 95.56% | 1,284,350 | 16.62 GiB | 1,209.85 MiB | 41.23 tok/s |
| `surgical_u0` | FP8 lm_head + MXFP8 dense + fp16 Mamba | 0.04730 | 3 | 50.00% | 100.00% | 4,175,975 | 20.27 GiB | 32.98 MiB | 95.10 tok/s |
| `knob_a` | BF16 lm_head + MXFP8 dense + fp16 Mamba | 0.04118 | 3 | 52.00% | 100.00% | 4,000,409 | 23.28 GiB | 0.00 MiB | 111.54 tok/s |
| `knob_b` | FP8 lm_head + MXFP8 dense + fp32 Mamba | 0.04761 | 2 | 54.00% | 95.00% | 3,869,589 | 23.74 GiB | 0.00 MiB | 113.14 tok/s |
| **`knob_c` (V2.1 Gold)** | **全 BF16 dense + BF16 lm_head + fp16 Mamba** | **0.03031** | **0** | **56.00%** | **95.56%** | **3,960,858** | **21.71 GiB** | **0.00 MiB** | **83.07 tok/s** |
| `knob_cb` | 全 BF16 dense + BF16 lm_head + fp32 Mamba | 0.02605 | 1 | 56.00% | 90.00% | 3,771,896 | 24.00 GiB | 0.00 MiB | 97.88 tok/s |
