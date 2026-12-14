# 外科手术式 26 张量 `BF16` 注意力无损覆盖层 (`splice/`)

<p><a href="README.md">English</a> | <strong>简体中文</strong> | <a href="README.zh-TW.md">繁體中文</a> | <a href="../README.zh-CN.md">← 返回主 README</a> | <a href="../docs/roadmap-v1-to-v231.zh-CN.md">V1→V2.31 完整演进路线图</a></p>

这是一个面向 [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 的可选零拷贝权重覆盖层 (`Zero-Copy Weight Overlay`)，基于 [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)（Apache-2.0 开源协议）构建。你只需通过一个环境变量，就能在 **100% 官方原版权重 (`UNCENSORED=0`)** 与 **无损嫁接覆盖层 (`UNCENSORED=1`)** 之间随时切换——**无需把 35 GB 模型复制一份，更不会引入哪怕 1 比特的 `FP8` 二次量化精度损失**。

---

## 为什么要做「外科手术式覆盖层」？（大白话原理解析）

在传统做法里，如果你想给一个已经压缩成 `FP8` 的 `35 GB` 大模型做权重子空间编辑（例如去拒绝 `Abliteration` 或微调合并），通常会走一条又重又有损的老路：
1. 先把整个 `35 GB` 的 `FP8` 模型反向解压回 `70 GB` 的 `BF16` 浮点数；
2. 对几百个矩阵统一做完数学修改；
3. 再把所有权重重新压缩回 `FP8`（二次量化会带来新的舍入噪声），最后在固态硬盘上**再存一份完整的 `35 GB` 副本**。

当我们从第一性原理 (`First Principles`) 出发，把 `Qwen/Qwen4-35B-A3B-FP8` 的 33 个 `.safetensors` 权重分片逐一拆开检查时，发现了一个非常巧妙的物理结构分工：

- **前 30 个分片 `00001..00030`（`FP8` 压缩专家层）：** 每层 256 位混合专家 (`Routed MoE Experts`, `mlp.experts.down_proj`) 已经被量化成了紧凑的 `FP8`（`float8_e4m3fn` + 缩放系数 `scales`）。去动它们既占约 27 GB 磁盘空间，又会引入重压缩误差。
- **最后 3 个分片 `00031..00033`（原生未压缩 `BF16` 注意力层）：** 全模型全部 41 个注意力输出投影矩阵（`linear_attn.out_proj.weight` 与 `self_attn.o_proj.weight`，维度均为 `[2048, 4096]`）**根本没有被量化压缩**——它们依然保持着干净、无损的原生 **`BF16`** 高精度，静静躺在最后 3 个分片文件里！

这一下思路就豁然开朗了：我们根本不需要重压整个模型，只需把**文件系统硬链接 (`Hardlink`)** 与**只改 26 个张量的精准手术**结合起来：

> **一句话读懂什么是硬链接 (`Hardlink`)：**  
> 硬链接就是让两个不同文件夹里的文件名，同时指向磁盘上**同一份只读物理文件**——它占用 **0 字节**额外硬盘空间，且对原版模型权重的修改/损坏风险为 **0**。

---

## `build_uncensored_shards.py` 是如何工作的？（对比上游 `apply_edit_basis.py`）

### 上游开源来源 (`Provenance`, Apache-2.0)
- **上游仓库：** [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)（Apache-2.0，`reproduce/` 与 `yanauto/qwen4-heretic`）
- **随仓保留的上游资产：**
  - `edit_basis.safetensors`（`655 KB`）：覆盖第 `8..33` 层的中英双语三阶正交拒绝子空间编辑基 (`Rank-3 Bilingual EN+ZH Refusal Subspace`)，参数为 `alpha_attn=1.6`、`alpha_shared=0.0`、`norm_mode="col"`、`layer_taper=0.18`。
  - `apply_edit_basis.py`（`7.5 KB`）：上游原版 `BF16` 全量重建参考脚本，完整保留用于溯源与数学契约对照测试。

### 我们的外科手术构建脚本 (`build_uncensored_shards.py`) 做了哪些安全隔离？
不同于针对全量 `BF16` 模型的 `apply_edit_basis.py`，我们的 `build_uncensored_shards.py` 划定了极严格的手术禁区：

1. **精准只动 26 个 `BF16` 张量 (`Tensors`)：** 严格过滤并仅修改最后 3 个分片（`model-00031-of-00033.safetensors` 至 `model-00033-of-00033.safetensors`）中第 `8..33` 层的二维 `BF16` 注意力输出矩阵（`*.linear_attn.out_proj.weight` 与 `*.self_attn.o_proj.weight`）。全盘仅需写入约 **`8.14 GB`** 独立文件，而非 `35 GB`。
2. **其余权重 100% 绝对禁碰：** **绝不触碰**任何 `FP8` 权重张量、`FP8` 缩放系数 (`Scales`)、路由专家与共享专家 (`Routed / Shared Experts`)、`visual.*` 多模态视觉编码器、词嵌入层 (`Embeddings`)、归一化层 (`Norms`)、词表输出头 (`lm_head`) 或 `mtp.*` 预测头。
3. **字节级头部保持与逐位一致性校验 (`Bit-Exact Verification`)：** 100% 原样保留 `safetensors` 的 JSON 文件头（`__metadata__`、数据类型 `dtypes`、形状 `shapes` 与字节偏移量 `data_offsets`），并在写盘后对每一个未编辑张量做**逐比特 (`Bit-Exact`) 一致性校验**。一旦遇到非二维或非 `BF16` 注意力张量，脚本会立即熔断退出（该铁律已被永久锁入历史回归测试 `B13`）。

### 保守一阶兜底脚本 (`fallback_biproject_ablation.py`)
在做质量审计前，我们还专门准备了一份「安全保险」脚本 `fallback_biproject_ablation.py`。它实现了力度更温和、保持矩阵列范数的**一阶双投影消融 (`Rank-1 Norm-Preserving Biprojected Ablation`)**（`alpha=1.0`，并支持对可选的正常能力方向做正交保护），同样仅作用于分片 `00031..00033` 里的那 26 个 `BF16` 注意力投影张量——以备主选三阶方案（`Rank-3`, `alpha_attn=1.6`）万一出现日常质量下滑时随时兜底。

---

## 「质量优先」实测审计结果（原版 `U0` vs 覆盖层 `U1`）

秉承本项目的第一铁律——**回答质量永远排在第一位 (`Quality-First`)**——任何触碰权重的改动，都必须先过我们的实测质量标尺。

在 DGX Spark 上的第二轮（`R2`）质量审计中，我们将原版权重（`U0`, `UNCENSORED=0`）与这套 26 张量三阶覆盖层（`U1`, `UNCENSORED=1`）在中英双语日常推理、长文事实追踪与严格格式遵守任务上进行了成对盲测对比：
- **日常准确率与指令遵守能力：** `U0` 与 `U1` 之间**零可测质量损失**（配对麦克尼马尔统计检验 `Paired McNemar Test`：**`p = 1.0`**，统计学上完全无差异）。
- 正因为主选三阶方案（`Rank-3`, `alpha_attn=1.6`）零降智满血过关，日常生产无需退回一阶兜底脚本；我们依然保留了 `fallback_biproject_ablation.py` 供喜欢自行研究子空间的开发者实验。

---

## DGX Spark 上的磁盘目录结构

你下载的官方原版模型目录始终保持 100% 原封不动，且在 Docker 容器内以只读模式（`:ro`）挂载：

```text
${MODELS_DIR:-$HOME/models}/
├── Qwen4-35B-A3B-FP8/                      # 官方原版权重（约 35 GB，原封未动，容器内只读 :ro）
└── Qwen4-35B-A3B-FP8-uncensored/           # 外科手术覆盖层（实际仅额外占用约 8.14 GB 磁盘）
    ├── model-00001..00030-of-00033.safetensors   # 指向原版文件的硬链接 Hardlinks（0 字节额外空间！）
    ├── config.json, tokenizer*, tokenizer-compat # 指向原版文件的硬链接 Hardlinks（0 字节额外空间！）
    └── model-00031..00033-of-00033.safetensors   # 独立副本：仅修改其中 26 个 BF16 张量（共约 8.14 GB）
```

> **同分区小贴士：** 由于文件系统硬链接 (`Hardlink`) 需要共享底层磁盘索引节点 (`inode`)，请确保原版目录 `Qwen4-35B-A3B-FP8` 与覆盖层目录 `Qwen4-35B-A3B-FP8-uncensored` 位于**同一个文件系统/磁盘分区**下（例如都放在 `${HOME}/models` 内）。

---

## 构建、启动与自检命令

### 1. 构建 26 张量无损覆盖层
只需在宿主机上运行一次 `build_uncensored_shards.py`（若模型存放在自定义路径，可先用 `--help` 查看参数）：

```bash
export MODELS_DIR="${HOME}/models"

# 查看命令行参数说明（默认从 ${MODELS_DIR}/Qwen4-35B-A3B-FP8 构建至 ${MODELS_DIR}/Qwen4-35B-A3B-FP8-uncensored）
uv run python splice/build_uncensored_shards.py --help

# 一键建立硬链接并完成 26 个 BF16 张量手术与逐位校验（仅写入约 8.14 GB）
MODELS_DIR="${MODELS_DIR}" uv run python splice/build_uncensored_shards.py
```

### 2. 使用 `UNCENSORED=1` 启动（随时一行命令切回原版）
无需重新构建 Docker 镜像——`scripts/launch.sh` 会在启动时自动切换只读挂载的模型目录：

```bash
# 挂载 26 张量无损覆盖层启动 Surgical V2.31 Golden
UNCENSORED=1 MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# 随时切回 100% 官方原版 Qwen4 权重（默认即为 UNCENSORED=0）
MODELS_DIR="${HOME}/models" ./scripts/launch.sh
```

### 3. 运行自动化覆盖层与 `B13` 回归安全测试
```bash
uv run --with pytest --with hypothesis pytest tests/test_splice.py tests/test_historical_bugs.py -v
```
