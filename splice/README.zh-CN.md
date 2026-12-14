# 外科手术式 26 张量 `BF16` 注意力无损覆盖层 (`splice/`)

<p><a href="README.md">English</a> | <strong>简体中文</strong> | <a href="README.zh-TW.md">繁體中文</a> | <a href="../README.zh-CN.md">← 返回主 README</a> | <a href="../docs/roadmap-v1-to-v231.zh-CN.md">V1→V2.31 完整演进路线图</a></p>

这是一个面向 [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 的可选零拷贝权重覆盖层 (`Zero-Copy Weight Overlay`)，基于 [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)（Apache-2.0 开源协议）构建。你只需通过一个环境变量，即可在 **100% 官方原版权重 (`UNCENSORED=0`)** 与 **无损权重覆盖层 (`UNCENSORED=1`)** 之间切换——**无需复制整份 35 GB 模型，也不会引入任何 `FP8` 二次量化精度损失**。

---

## 为什么要做「局部权重覆盖层」？（通俗原理说明）

在常规做法中，如果要对一个已经压缩为 `FP8` 的 `35 GB` 大模型做权重子空间编辑（例如去拒绝 `Abliteration` 或微调权重合并），通常需要经过体积较大且有精度损失的流程：
1. 先将整个 `35 GB` 的 `FP8` 模型反量化回约 `70 GB` 的 `BF16` 浮点数；
2. 对数百个权重矩阵统一完成数学修改；
3. 再将所有权重重新量化回 `FP8`（二次量化会引入额外的舍入误差），并在硬盘上**额外保存一份完整的 `35 GB` 副本**。

我们从第一性原理 (`First Principles`) 出发，逐一检查了 `Qwen/Qwen4-35B-A3B-FP8` 的 33 个 `.safetensors` 权重分片，发现其存储结构有明确划分：

- **前 30 个分片 `00001..00030`（`FP8` 压缩专家层）：** 每层 256 位混合专家 (`Routed MoE Experts`, `mlp.experts.down_proj`) 已被量化为紧凑的 `FP8`（`float8_e4m3fn` + 缩放系数 `scales`）。修改这些分片既需要额外占用约 27 GB 磁盘空间，又会引入重量化误差。
- **最后 3 个分片 `00031..00033`（原生未压缩 `BF16` 注意力层）：** 全模型全部 41 个注意力输出投影矩阵（`linear_attn.out_proj.weight` 与 `self_attn.o_proj.weight`，维度均为 `[2048, 4096]`）**并未被量化压缩**，依然保持原生 **`BF16`** 精度，全部集中保存在最后 3 个分片文件中。

基于这一文件结构，我们无需重新压缩整个模型，只需将**文件系统硬链接 (`Hardlink`)** 与**仅修改 26 个张量的局部替换**结合起来：

> **通俗说明：什么是硬链接 (`Hardlink`)？**  
> 硬链接可以让两个不同目录中的文件名同时指向磁盘上**同一份只读物理文件**。它占用 **0 字节**额外磁盘空间，也不会改动或损坏原版模型权重。

---

## `build_uncensored_shards.py` 的工作方式（对比上游 `apply_edit_basis.py`）

### 上游开源来源 (`Provenance`, Apache-2.0)
- **上游仓库：** [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)（Apache-2.0，`reproduce/` 与 `yanauto/qwen4-heretic`）
- **随仓保留的上游资产：**
  - `edit_basis.safetensors`（`655 KB`）：覆盖第 `8..33` 层的中英双语三阶正交拒绝子空间编辑基 (`Rank-3 Bilingual EN+ZH Refusal Subspace`)，参数为 `alpha_attn=1.6`、`alpha_shared=0.0`、`norm_mode="col"`、`layer_taper=0.18`。
  - `apply_edit_basis.py`（`7.5 KB`）：上游原版 `BF16` 全量重建参考脚本，完整保留用于溯源与数学契约对照测试。

### 构建脚本 (`build_uncensored_shards.py`) 的安全边界
不同于针对全量 `BF16` 模型的 `apply_edit_basis.py`，`build_uncensored_shards.py` 设置了严格的修改范围限制：

1. **仅修改指定的 26 个 `BF16` 张量 (`Tensors`)：** 严格过滤并仅修改最后 3 个分片（`model-00031-of-00033.safetensors` 至 `model-00033-of-00033.safetensors`）中第 `8..33` 层的二维 `BF16` 注意力输出矩阵（`*.linear_attn.out_proj.weight` 与 `*.self_attn.o_proj.weight`）。全盘仅需写入约 **`8.14 GB`** 独立文件，而非 `35 GB`。
2. **其余权重保持不变：** **不触碰**任何 `FP8` 权重张量、`FP8` 缩放系数 (`Scales`)、路由专家与共享专家 (`Routed / Shared Experts`)、`visual.*` 多模态视觉编码器、词嵌入层 (`Embeddings`)、归一化层 (`Norms`)、词表输出头 (`lm_head`) 或 `mtp.*` 预测头。
3. **字节级头部保持与逐位一致性校验 (`Bit-Exact Verification`)：** 原样保留 `safetensors` 的 JSON 文件头（`__metadata__`、数据类型 `dtypes`、形状 `shapes` 与字节偏移量 `data_offsets`），并在写盘后对每一个未编辑张量进行**逐比特 (`Bit-Exact`) 一致性校验**。若遇到非二维或非 `BF16` 注意力张量，脚本会立即中止并报错（该约束已纳入历史回归测试 `B13`）。

### 保守一阶备选脚本 (`fallback_biproject_ablation.py`)
在进行质量审计前，我们还准备了一份备选脚本 `fallback_biproject_ablation.py`。它实现了修改幅度更温和、保持矩阵列范数的**一阶双投影消融 (`Rank-1 Norm-Preserving Biprojected Ablation`)**（`alpha=1.0`，并支持对可选的正常能力方向做正交保护），同样仅作用于分片 `00031..00033` 中的 26 个 `BF16` 注意力投影张量，作为主选三阶方案（`Rank-3`, `alpha_attn=1.6`）万一出现质量回退时的备用方案。

---

## 「质量优先」实测审计结果（原版 `U0` vs 覆盖层 `U1`）

遵循本项目**质量优先 (`Quality-First`)** 的工程原则，任何涉及模型权重的改动都必须通过实测质量评估。

在 DGX Spark 上的第二轮（`R2`）质量审计中，我们将原版权重（`U0`, `UNCENSORED=0`）与这套 26 张量三阶覆盖层（`U1`, `UNCENSORED=1`）在中英双语日常推理、长文事实追踪与严格格式遵守任务上进行了成对盲测对比：
- **日常准确率与指令遵守能力：** `U0` 与 `U1` 之间**无显著质量差异**（配对麦克尼马尔统计检验 `Paired McNemar Test`：**`p = 1.0`**，统计学上无差异）。
- 由于主选三阶方案（`Rank-3`, `alpha_attn=1.6`）在评测中未出现能力受损或质量下降，日常生产无需退回一阶备选脚本；仓库中仍保留 `fallback_biproject_ablation.py`，供需要自行研究子空间的开发者测试使用。

---

## DGX Spark 上的磁盘目录结构

下载的官方原版模型目录始终保持原样，且在 Docker 容器内以只读模式（`:ro`）挂载：

```text
${MODELS_DIR:-$HOME/models}/
├── Qwen4-35B-A3B-FP8/                      # 官方原版权重（约 35 GB，保持原样，容器内只读 :ro）
└── Qwen4-35B-A3B-FP8-uncensored/           # 外科手术覆盖层（实际仅额外占用约 8.14 GB 磁盘）
    ├── model-00001..00030-of-00033.safetensors   # 指向原版文件的硬链接 Hardlinks（0 字节额外空间）
    ├── config.json, tokenizer*, tokenizer-compat # 指向原版文件的硬链接 Hardlinks（0 字节额外空间）
    └── model-00031..00033-of-00033.safetensors   # 独立副本：仅修改其中 26 个 BF16 张量（共约 8.14 GB）
```

> **同分区注意事项：** 由于文件系统硬链接 (`Hardlink`) 需要共享底层磁盘索引节点 (`inode`)，请确保原版目录 `Qwen4-35B-A3B-FP8` 与覆盖层目录 `Qwen4-35B-A3B-FP8-uncensored` 位于**同一个文件系统/磁盘分区**下（例如均存放在 `${HOME}/models` 内）。

---

## 构建、启动与自检命令

### 1. 构建 26 张量无损覆盖层
只需在宿主机上运行一次 `build_uncensored_shards.py`（若模型存放在自定义路径，可先用 `--help` 查看参数）：

```bash
export MODELS_DIR="${HOME}/models"

# 查看命令行参数说明（默认从 ${MODELS_DIR}/Qwen4-35B-A3B-FP8 构建至 ${MODELS_DIR}/Qwen4-35B-A3B-FP8-uncensored）
uv run python splice/build_uncensored_shards.py --help

# 建立硬链接并完成 26 个 BF16 张量修改与逐位校验（仅写入约 8.14 GB）
MODELS_DIR="${MODELS_DIR}" uv run python splice/build_uncensored_shards.py
```

### 2. 使用 `UNCENSORED=1` 启动（可随时切回原版）
无需重新构建 Docker 镜像——`scripts/launch.sh` 会在启动时自动切换只读挂载的模型目录：

```bash
# 挂载 26 张量无损覆盖层启动 Surgical V2.31 Golden
UNCENSORED=1 MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# 切回 100% 官方原版 Qwen4 权重（默认即为 UNCENSORED=0）
MODELS_DIR="${HOME}/models" ./scripts/launch.sh
```

### 3. 运行自动化覆盖层与 `B13` 回归测试
```bash
uv run --with pytest --with hypothesis pytest tests/test_splice.py tests/test_historical_bugs.py -v
```
