# Qwen4 DGX Spark Surgical V2.31 Golden

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong> | <a href="README.zh-TW.md">繁體中文</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-Surgical%20V2.31%20Golden-goldenrod.svg" alt="Version: Surgical V2.31 Golden">
  <img src="https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: NVIDIA DGX Spark GB10">
  <img src="https://img.shields.io/badge/Model-Qwen4--35B--A3B--FP8-purple.svg" alt="Model: Qwen4-35B-A3B-FP8">
  <img src="https://img.shields.io/badge/Context-1M%20Tokens%20(10%2C000%20Pages)-orange.svg" alt="Context: 1M Tokens">
</p>

**面向单台 NVIDIA DGX Spark（`GB10`，128 GB 统一内存 `Unified Memory`）的「质量优先 (`Quality-First`)」定制推理引擎 (`Custom Inference Engine`) —— 同时也是一份平实的工程记录：记录一个没有编程背景的普通人如何从写俄罗斯方块小游戏起步，一步步从第一性原理 (`First Principles`) 出发，构建出一套经过数学形式化验证的本地推理服务。**

已在两台同配置 DGX Spark 主机上完成长期运行与对照验证：**ASUS Ascent GX10**（日常主力生产机）与 **MSI EdgeXpert**（平行实验机）。

**贡献者 (`Contributors`)：** **[Jeff (`@jeff-defuser`)](https://github.com/jeff-defuser)** · **Gemini Neon** *（AI 联合工程师）* · **Gemini Carbon** *（AI 代码审查）*

> **推荐先阅读完整演进记录：** [**从原版 Stock vLLM 到 Surgical V2.31 —— 第一性原理演进路线图 →**](docs/roadmap-v1-to-v231.zh-CN.md)

---

## 为什么整理这个仓库

这是我在 GitHub 上的第一个正式工程仓库 (`Repository`)。公开这套代码和文档，主要有两个目的：

1. **给拥有 NVIDIA DGX Spark 的朋友直接部署使用：** 你可以直接用它部署一套稳定支持 **100 万词元上下文 (`1M Token Context`，约一万页文本)** 与图文/PDF/视频多模态 (`Multimodal`) 的 [`Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 本地服务。它比官方默认 `vLLM` **快近 2 倍**、对话记忆容量 (`KV Cache Capacity`) **扩大到 3 倍**（约 `396 万` tokens，**零磁盘交换 `0 Swap`**），并且在 180 道日常写作与智能体 (`Agent`) 测试题上的**综合准确率高于官方默认配置**（`85.56%` vs `81.67%`）。
2. **给自己留一份可回溯的工程记录：** 完整记下从 `V1` 到 `V2.31` 每一步遇到了什么问题、为什么那样思考、借用了哪些开源成果、做错了哪些尝试。全部采用没有计算机、高等数学或大模型底层背景也能读懂的平实语言写成（关键技术术语均保留中英对照），方便几个月或几年后回头翻看时，还能清楚记得每一步的来龙去脉。

### 从照搬现成仓库，到动手构建自己的工具与引擎

几个月前，我几乎没有任何计算机科学、数学或大模型系统背景，只是刚开始用 AI 辅助编程 (`Vibe Coding`) 写过一个迷你俄罗斯方块小游戏。

刚拿到 DGX Spark 接触本地大模型 (`Local AI`) 时，我完全不懂底层原理，只是去 GitHub 下载 **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)** 开源的推理引擎（`TensorFold`）和监控面板（`sparkDash`），照着说明运行脚本。**这里特别感谢 [Mia's AI Lab](https://x.com/MiaAI_lab)** —— 对当时的我来说，Mia 就像引路的导师和灯塔 (`Lighthouse`)，让我第一次看到这台安静的小型桌面主机在本地运行大模型的潜力。

后来，随着使用深入，我开始想弄明白为什么不同引擎速度差距这么大、内存到底花在了哪里、提速之后回答质量有没有受损。顺着这些问题一步步摸索，慢慢做出了两样属于自己的东西：
- 写了一套零外部依赖、采用经典 NeXTSTEP 工作站界面的集群监控面板：**[`jeff-defuser/dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**。
- 搭建了双机对照测试工具（`spark-llm-bench`），并与 AI 工程伙伴（**Gemini Neon** 与 **Gemini Carbon**）一起，从底层逐步改进出了这套定制推理引擎。

把这个过程写下来不是为了炫耀，也不是为了去社交平台上比拼「谁的每秒生成字数 (`tok/s`) 截图更高」。如果脱离了真实的使用场景——比如超长文档阅读、严格 JSON 格式的子代理 (`Subagent`) 调用、图表/PDF/视频理解，以及长时间不写磁盘交换分区 (`Swap`)——单看一个孤立的 `tok/s` 数字没有任何意义。我们的原则很简单：**始终把输出质量 (`Quality`) 放在第一位，同时尊重硬件物理规律、坦诚学习开源社区的经验，去换取真实工作场景下的性能提升。**

---

## 阅读前的基础背景：决定这套引擎设计的 5 个物理事实

不需要专业背景，只要了解下面 **5 个基本事实**，就能理解本仓库绝大多数改动的原因：

1. **统一内存 (`Unified Memory` —— CPU 和 GPU 共用同一块 128 GB 内存)：**
   传统云端服务器显卡（如 H100）有两块物理分离的内存：CPU 主机内存 (`Host RAM`) 和高速 GPU 显存 (`VRAM`)。而 DGX Spark (`GB10`) 让 CPU 和 GPU **共用同一块 128 GB 物理内存**。许多面向云端服务器开发的软件默认会开启「将部分数据从 GPU 卸载到 CPU 内存 (`CPU Offload`) 以节省显存」——这在统一内存机器上，相当于**在同一块内存里把同一份数据存了两遍**，平白浪费了十几 GB 容量。
2. **内存带宽限制 (`Memory-Bandwidth Bound`, `273 GB/s` —— 计算很快，但数据搬运通道较窄)：**
   GB10 芯片的数学运算能力很强，但把模型权重参数 (`Model Weights`) 从内存传输到计算核心的通道带宽只有 `273 GB/s`（云端或大型工作站显卡通常在 `1,800–3,350+ GB/s`）。在个人使用或 1 到 8 个智能体并发时，芯片 **约 90% 的时间都在等待权重数据从内存搬运进来**，而不是在做乘法运算。减少不必要的数据搬运和格式转换，就能直接提升生成速度。
3. **混合专家架构 (`MoE, Mixture of Experts` —— 256 个小型专家模块，每次只启用其中几个)：**
   `Qwen4-35B-A3B` 总共有 350 亿参数，但它的 40 层网络中，每一层都由 **256 个小型路由专家 (`Routed Experts`)** 组成。默认配置下，每生成一个词，路由器 (`Router`) 只挑选其中 **8 个专家**参与计算（实际激活约 30 亿参数，即 `A3B`）。在后续的 V2.3 版本中我们发现：在运行期改为每次启用 **12 个专家**，模型在复杂约束和代码任务上的表现会有明显提升。
4. **推测解码 / 草稿模型 (`Speculative Decoding / DFlash2 Drafter` —— 小模型先猜 7 个词，大模型一次核验)：**
   如果每生成 **1 个词**都要把几十亿参数从内存搬运一遍，带宽利用率很低。为此可以搭配一个只有 `0.8 GB` 的 5 层轻量草稿模型 (`DFlash2`)，让它先快速往后猜测 **7 个候选词**，再由 350 亿参数的主模型**只读取一次权重就同时核验这 7 个词**。这样既能让生成速度接近翻倍，又因为每个词都经过主模型严格核对，输出质量 **100% 不打折扣**。
5. **为什么要编写原生 GPU 算子 (`Native CUDA / C++ / PTX Kernels`)？非程序员为什么也能做到？**
   高层 Python 框架为了兼容各类显卡（尤其是云端大显卡），往往把计算拆成很多通用小步骤，每一步都要反复读写主内存。而针对 GB10 芯片指令集 (`sm_121a`) 编写的原生 `CUDA / PTX` 算子 (`Kernel`)，可以把多个步骤合并在一次内存读取中完成，并合理安排片上共享内存 (`Shared Memory`) 的访问顺序，避免并行线程互相等待。过去编写无寄存器溢出 (`Zero Register Spills`) 的底层 GPU 代码需要多年系统开发经验；现在，只要使用者能从第一性原理理清问题、搭好严格的验证基准，配合 **Gemini Neon** 这样的 AI 工程伙伴，普通人也完全可以完成底层算子的定制与验证。

---

## 从原版 vLLM 到 Surgical V2.31 的演进过程

这套引擎的每一次迭代，都是因为在实际使用中遇到了瓶颈，随后参考开源社区或学术论文的思路，在双机测试基准上验证，保留有效的方法、舍弃无效的尝试。以下是整个过程的简要脉络*（包含每次失败实验与详细数据的十章完整记录，请阅读：**[`docs/roadmap-v1-to-v231.zh-CN.md`](docs/roadmap-v1-to-v231.zh-CN.md)**）*：

**V1 之前 —— 先校准测试标尺，再调优官方参数。** 在修改任何代码之前，我们先用两台相同配置的 DGX Spark 建立了对照测试环境（保持主力机 ASUS GX10 稳定不动，所有实验在 MSI EdgeXpert 上进行），通过零温度贪心解码哈希校验 (`SHA-256`) 将双机测量误差控制在 `±1.8%` 以内。起初运行官方默认 `vLLM` 时，单用户生成速度只有 `~36–37 tok/s`；但同一天在同一台机器上测试 MiaAI Lab 的 `TensorFold` 却快得多——这说明瓶颈不在 GB10 硬件，而在默认软件配置。我们在不改一行源码的前提下，用官方参数修正了四项云端默认假设：关闭在统一内存中重复占空间的 CPU 卸载（直接节省 `13.5 GiB` 内存）、提高长文本单批处理上限、切换适合小并发的专家计算后端 (`W8A16`)，以及调整内置多词预测步数，整体性能提升了 `+42.5%`。到这一步，纯靠官方启动参数已达到上限。

**Surgical V1 —— 跨引擎移植草稿模型，并转向真实场景压力测试。** 为什么 `TensorFold` 在长文本生成上依然快一倍？因为它使用了独立的 5 层轻量草稿模型（`RadixArk` 开源的 `DFlash2`）一次向后猜测 7 个词；而另一方面，`vLLM` 具备更完善的多并发调度和原生视频输入支持。于是我们做了第一次源码级改造：结合上游社区补丁，将 `TensorFold` 采用的 `DFlash2` 推测解码机制移植到 `vLLM` 中，并增加了按并发请求数自动调整猜测长度的动态机制（`7 → 4 → 3` 词），避免多智能体同时请求时发生核验拥堵；同时我们也从一次失败尝试中确认，草稿模型自身的记忆缓存 (`KV Cache`) 必须保持 `BF16` 精度而不能压缩为 `FP8`。这套改造使 8K 文档生成速度翻倍至 `112 tok/s`，多轮对话热缓存响应延迟从 `536 ms` 降至 `147 ms`。随后，我们不再关注短提示词下的单纯 `tok/s` 跑分，而是改用 **100 万词元（约一万页文本）全多模态综合压力测试**。通过在每 `1,024` 词的内存块中紧凑保存 4 个 Mamba 状态检查点，并结合 `yanauto` Heretic 方案通过文件硬链接 (`Hardlinks`) 构建了仅修改 26 个 `BF16` 张量的无损覆盖层（`splice/`），Surgical V1 在 **零磁盘交换 (`0 Swap`)** 的前提下稳定通过了百万上下文、PDF 与原生视频测试，而同期对比的其他方案在 90 万至 100 万上下文时出现了内存耗尽或超时。

**Surgical V2 —— 借鉴开源社区方案、编写原生 GPU 算子与精简代码。** 通过百万上下文测试后，系统剩余可用内存仍然偏紧，且容器重启预热需要近 5 分钟。参考开源社区 [`sfxnz`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark) 发布的 DGX Spark 优化方案后，我们解决了两个核心开销：Qwen4 的 33 个权重分片文件中，有 9 个文件完全是第 1 层的静态词组查找表 (`PLE`)。利用绕过操作系统页面缓存的直接磁盘异步读取技术 (`O_DIRECT Linux AIO`)，引擎在启动时直接跳过这 9 个分片不占内存，运行期按需从 NVMe 固态硬盘亚毫秒级读取所需条目；同时我们针对 GB10 (`sm_121a`) 编译了原生 CUDA/PTX 算子，并将启动期的预编译算子持久化到磁盘。这使系统释放出约 `20 GiB` 内存，对话记忆容量扩大到 `412 万` tokens，热重启时间缩短至 `65 秒`，平均运行功耗仅约 `30 瓦`。接着，受 **[Poteto (`@poteto`)](https://github.com/poteto)** 工程提示词理念（*精简一半代码、提升效率，并将历史 Bug 固化为测试*）启发，我们清理了 **`63.8%`** 的早期冗余实验代码，将此前遇到过的 13 个典型 Bug (`B1..B13`) 写成回归测试，并使用微软 `Z3` 定理证明器对 7 项底层内存对齐与数值转换规则完成了形式化数学证明。

**Surgical V2.1 Gold —— 关键取舍：为了输出质量主动放弃部分字速。** V2 默认配置下的平均生成速度达到了 `95 tok/s`。但在将它部署到主力机 ASUS GX10 之前，我定下了一条明确标准：不用奥数或竞赛题评估，只测试我日常真正依赖的两类任务——**中英双语日常写作阅读**，以及**作为 Gemini Neon 本地子代理 (`Subagent`) 时的严格 JSON 提取与多条件指令遵循**——只要输出质量有退化，宁可降低速度。我们为此编写了逐词对比概率分布的「KL 散度显微镜」(`KL-Divergence Microscope`) 和 180 题实测套件，结果发现：V2 中将 160 层稠密主干网络压缩为 8 位精度的加速项（`T2-1`）会导致子代理任务出现 3 例事实与严格 JSON 格式错误（例如在要求纯 JSON 输出时多输出了 `# Reasoning` 标题）。因此我们在默认配置中**关闭了 `T2-1`**（`knob_c`），主动将平均字速从 `95` 调回 `83 tok/s`，使上述事实与格式回归错误 **降至 0**——同时仍保持官方原版 **2 倍的生成速度**与 **3 倍的对话记忆容量**。

**Surgical V2.2、V2.3 与 V2.31 Golden —— 全芯片视角、运行期增加激活专家与代码审查修复。** 确立质量基线后，来自开源社区的新思路继续带来改进。在 **V2.2**（参考 [`Djordje-Stojanovic`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune) 的实验）中，我们检查了 GB10 的 CPU 线程调度，发现 Linux 默认将引擎核心线程分配到了 10 颗 `2.81 GHz` 的能效核上；将容器绑定至 10 颗 `3.90 GHz` 的 `Cortex-X925` 性能核，并对**仅负责猜词的 5 层草稿模型**进行加载期量化压缩（不影响 35B 主模型核验精度，输出 100% 比特级一致），追回了 `+6.6%` 至 `+15.2%` 的解码速度并多释放出 `+1.73 GiB` 可用内存。在 **V2.3** 中，结合 EMNLP 2026 论文（Ebing & Glavaš）与开源开发者 [`namastex888`](https://github.com/sgl-project/sglang/issues/57122) 的实验，我们在 `273 GB/s` 统一内存上对比了运行期每词激活 `8`、`12`、`16` 个专家的效果：`16` 个专家因内存带宽开销过大导致速度与代码表现双双下降，而 **`12` 个专家（`k=12` plain）** 取得了理想平衡——180 题综合准确率从 `81.11%` 提升至 **`85.56%`**（超过官方原版，其中严格子代理任务提升 **`+14%`**），同时由于单步表征更充分，模型在 `<think>` 推理中的反复犹豫减少了 `-19%`，完成 24 道推理测试的实际总耗时反而**缩短了 `7.4%`**。最后在 **V2.31** 中，**Gemini Carbon** 在上线后代码审查时发现，早先编写的 `O1` 原生 CUDA 算子在 C++ 中写死了 `8` 专家校验，导致 `k=12` 下自动捕获异常并静默回退到了较慢的通用 Triton 算子。我们将 `O1` 扩展为支持 `1..16` 动态专家数并覆盖多词草稿核验批次（`MAX_M=20`），在保持输出逐字完全一致的前提下，追回了 **`+21.5%` 的 8K 解码速度**与 **`+27.7%` 的长散文生成速度**。

---

## 实测数据对比（`1× NVIDIA DGX Spark GB10`）

在相同的 GB10 硬件（锁定 `1,989 MHz` 频率）与 **`1,048,576`（1M 上下文）** 配置下，将官方 `vllm/vllm-openai:qwen4` 与各版本引擎进行同台对比（包含 `spark-bench` 性能测试与 **180 题日常及子代理自动质量审计**）：

| 核心实测指标 | 官方原版 Stock vLLM (`k=8`) | Surgical V2.1 Gold (`k=8`) | Surgical V2.2 Golden (`k=8`) | Surgical V2.3 (`k=12`) | **Surgical V2.31 Golden (`k=12`，当前默认)** |
|---|---:|---:|---:|---:|---:|
| **180 题真实任务总通过率** | `147/180 (81.67%)` | `146/180 (81.11%)` | `146/180 (81.11%)` | **`154/180 (85.56%)`** | **`154/180 (85.56%)`** *(比特级一致)* |
| **子代理 JSON 与严格约束遵循 (`N=50`)** | `29/50 (58.0%)` | `28/50 (56.0%)` | `28/50 (56.0%)` | **`35/50 (70.0%)`** | **`35/50 (70.0%)`** (**`+14.0 pp`**) |
| **20K–164K 长文档事实追踪 (`N=45`)** | `43/45 (95.6%)` | `43/45 (95.6%)` | `43/45 (95.6%)` | **`44/45 (97.8%)`** | **`44/45 (97.8%)`** |
| **完成 180 题的累计总耗时** | `2,295.3 秒` | `1,231.8 秒` | `~1,231.8 秒` | `1,306.0 秒` | **`≤1,306.0 秒`**（为官方原版的 **`1.76 倍+`** 速度） |
| **单用户短文本生成速度 (`c=1 Decode`)** | `~36–41 tok/s` | `64.02 tok/s` | **`68.22 tok/s`** | `56.52 tok/s` | **`58.75 tok/s`**（较 V2.3 `+3.9%`） |
| **单用户 ~8K 长文本生成速度 (`c=1 Decode`)** | `~47 tok/s` | `64.42 tok/s` | **`74.18 tok/s`** | `44.84 tok/s` | **`54.50 tok/s`**（较 V2.3 **`+21.5%`**） |
| **4 / 8 智能体并发总吞吐 (`c=4 / c=8`)** | `74.8 / 97.9 tok/s` | `118.5 / 158.6 tok/s` | **`118.6 / 160.5 tok/s`** | `109.3 / 139.3 tok/s` | **`110.5 / 142.0 tok/s`** |
| **GPU 对话记忆池容量 (`@ 1M` 上下文)** | `128 万 tokens` | `396 万 tokens` | **`396 万 tokens`** | `396 万 tokens` | **`396 万 tokens`（原版的 `3.08 倍`）** |
| **负载下最低可用内存 / Swap 增长** | `16.6 GiB / +1,210 MiB` | `22.6 GiB / 0.0 MiB` | **`24.3 GiB / 0.0 MiB`** | `23.5 GiB / 0.0 MiB` | **`23.8 GiB / 0.0 MiB`（零 Swap）** |

### 为什么默认选用每秒字速略低的 V2.31 (`k=12`)，而不是字速更高的 V2.2 (`k=8`)？

单看每秒生成字数，V2.2（`68.2 tok/s`）高于 V2.31（`58.8 tok/s`）。我们将 `k=12` 设为默认配置，主要基于三点实际考量：

1. **一次答对，比更快地答错后重试更省时间：** 每个词启用 12 个专家（路由专家容量增加 `+50%`）后，子代理严格格式与分类准确率提升了 **`+14 个百分点`**（`56% → 70%`），24 题代码/数学/工具调用测试从 `20/24` 提升到 **`24/24 (100%)`**。在实际 Agent 工作流中，减少一次工具调用格式错误，就能省掉整轮重试的开销。
2. **思考过程更精炼，抵消了大部分带宽成本：** 单步专家信息更充足后，模型在 `<think>` 阶段的无效反复明显减少（24 题推理测试的平均输出长度缩短 **`-19%`**，虽然每秒字速略低，**实际完成全部题目的总时间反而比 V2.2 短 `7.4%`**）。在全部 45 道真实 20K–164K 长文档测试中，V2.3/V2.31 平均解码速度为 `72.4 tok/s`，与 V2.2 的 `75.5 tok/s` **仅相差 `4.1%`**。
3. **同一镜像内随时切换：** 两种配置共用同一个容器镜像。日常推理与 Agent 任务可保持默认 `k=12`；需要最高原始吞吐率时，启动时传入 `NUM_EXPERTS_PER_TOK=8` 即可切回 V2.2 模式。

---

## 快速开始（5 步完成部署）

### 1. 环境要求
- **硬件：** 1 台 NVIDIA DGX Spark（`GB10 / sm_121a`，128 GB 统一内存 `Unified Memory`），如 ASUS Ascent GX10、MSI EdgeXpert 或 NVIDIA DGX Spark 官方版。
- **软件：** Ubuntu Linux、Docker、NVIDIA Container Toolkit（`--gpus all`）、CUDA 13.x 驱动（`580+`）及 `huggingface-cli`。
- **磁盘空间：** 主模型 `Qwen4-35B-A3B-FP8` 约 `35 GB` + 草稿模型 `DFlash2` 约 `0.8 GB`。

### 2. 下载主模型与草稿模型权重（均为 Apache-2.0 许可）
```bash
export MODELS_DIR="${HOME}/models"
mkdir -p "${MODELS_DIR}"

# 35B FP8 主模型权重（约 35 GB）
huggingface-cli download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-FP8"

# 5 层轻量 DFlash2 草稿模型权重（约 0.8 GB）
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-Dflash2"
```

### 3. 构建 Surgical V2.31 Golden 容器镜像 (`Docker Image`)
基于官方 `vllm/vllm-openai:qwen4`，应用 10 个补丁（`0001..0011`），预先编译 (`AOT Compile`) 全部 4 个 GB10 `sm_121a` 原生 CUDA 算子与 C11 `O_DIRECT` 读取库，并执行构建期校验：
```bash
git clone https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden.git
cd Qwen4-DGX-Spark-Surgical-V2.31-Golden

docker build -t qwen4-surgical-v2.31:golden .
```

### 4. 启动服务
```bash
# 默认启动：Surgical V2.31 Golden（质量优先 k=12 专家、1M 上下文、原生 sm_121a 算子、性能核绑定）
MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# 可选：切换至 V2.2 高吞吐模式（k=8 专家）—— 无需重新构建镜像
NUM_EXPERTS_PER_TOK=8 MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# 停止服务（等待进行中的请求结束并释放 GPU 锁）
./scripts/stop.sh
```

> **首次启动说明：** 第一次启动时，引擎会编译 54 个底层 GPU 预热模块并缓存到 `~/.cache/qwen4-surgical-v2-jit/cutedsl`（首次约需 4–5 分钟）。之后的每次重启会直接加载磁盘缓存，**约 65 秒即可就绪**。

### 5. 测试 API 接口
```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "请用三句话通俗解释什么是统一内存（Unified Memory）。"}],
    "reasoning_effort": "high",
    "max_tokens": 256
  }'
```

> **重要配置注意事项 —— `reasoning_effort`（推理强度）取值范围：**  
> Qwen4 仅接受 **`none`**（或 `off`）、**`low`**、**`high`** *（推荐默认）*、**`xhigh`**。  
> **传入 `medium`、`minimal` 或 `max` 会直接返回 `HTTP 400` 错误。** 许多客户端工具默认发送 `medium`，接入前请务必将其改为 `high` 或 `low`（详见 [`docs/operations-guide.zh-CN.md`](docs/operations-guide.zh-CN.md)）。

---

## 常用运行期参数说明 (`scripts/launch.sh`)

各项优化均通过独立的环境变量控制，便于按需调整或自行做 A/B 对比测试：

| 环境变量 (`Env Variable`) | V2.31 默认值 | 功能说明 |
|---|---:|---|
| `NUM_EXPERTS_PER_TOK` | `12` | **每词激活的专家数量：** `12` 为 V2.31 质量优先默认模式；设为 `8` 可切回 V2.2 最高字速模式。 |
| `QWEN4_O1_MOE_W8A16` / `QWEN4_O1_MAX_M` | `1` / `20` | **原生 GB10 MoE 解码算子 (`O1`，支持 `1..16` 专家)：** 加速 1–4 并发及 7 词草稿批量核验（`M ≤ 20`）。 |
| `CPUSET_CPUS` | `5-9,15-19` | **CPU 性能核绑定 (`CPU Pinning`)：** 将容器线程固定在 10 颗 `3.90 GHz` Cortex-X925 性能核上，避开 `2.81 GHz` 能效核。 |
| `DRAFT_QUANT_CONFIG` | `mlp/fc: nvfp4, attn: fp8` | **主模型无损的草稿模型在线量化：** 仅压缩 5 层草稿模型权重，降低草稿延迟并多释放 `1.73 GiB` 内存，不改变 35B 主模型输出。 |
| `QWEN4_T21_HYBRID_DENSE` | `""` *(关闭)* | **质量优先配置 (`knob_c`)：** 保持 160 层稠密主干网络与词表头为原生 `BF16` 精度，避免 JSON 格式与事实偏移。 |
| `QWEN4_T22_PREFILL_MOE` | `1` | **原生 GB10 预填充算子 (`T2-2 Prefill Kernel`)：** 加速长文档阅读阶段（`M ≥ 2048` tokens）。 |
| `QWEN4_O6_DFLASH2_FAST` | `1` | **原生草稿上下文融合算子 (`O6`)：** 加速向 `DFlash2` 草稿模型追加上下文缓存。 |
| `DYNK_SCHEDULE` | `[[1,2,7],[3,4,4],[5,256,3]]` | **动态推测步数表 (`Dynamic-K`)：** 1–2 并发猜 `7` 词，3–4 并发猜 `4` 词，5+ 并发猜 `3` 词，平衡单流速度与高并发吞吐。 |
| `MAX_MODEL_LEN` | `1048576` | **100 万词元上下文 (`1M Context`)**，配合 `FP8` KV 缓存 + `float16` Mamba 状态缓存（`GPU_MEM_UTIL=0.75`）。 |
| `QWEN4_PLE_AIO` / `QWEN4_ODIRECT_LOAD` | `1` / `1` | **NVMe 直接磁盘读取 (`O_DIRECT AIO`)：** 9 个纯 PLE 词组分片不常驻内存、按需异步读取；主权重 ~14 秒直读加载且不占用系统页面缓存。 |
| `QWEN4_CUTEDSL_DISK_CACHE` | `1` | **预编译算子磁盘缓存：** 将 54 个启动期编译模块持久化到磁盘，使后续重启时间从约 5 分钟缩短至约 65 秒。 |
| `UNCENSORED` | `0` | 设为 `1` 可挂载基于硬链接构建的 26 张量 `BF16` 注意力覆盖层（详见 [`splice/README.zh-CN.md`](splice/README.zh-CN.md)）。 |

---

## 可选功能：仅修改 26 个张量的 `BF16` 注意力覆盖层 (`splice/`)

致谢 **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)**（Apache-2.0）。

常规权重修改往往需要复制或重新量化整套 35 GB 模型文件。检查权重结构后可以看到：`Qwen4-35B-A3B-FP8` 虽然将路由专家量化为 `FP8`（位于前 30 个分片 `00001..00030`），但位于最后 3 个分片（`00031..00033`）中的注意力输出投影矩阵仍保持未量化的 **`BF16`** 精度。
- `splice/build_uncensored_shards.py` 对前 30 个分片使用同盘硬链接 (`Hardlinks`，**不占额外磁盘空间，原始权重保持只读不变**)。
- 仅对最后 3 个分片中的 **26 个 `BF16` 注意力张量 (`Tensors`)** 应用正交子空间编辑（约 `8.1 GB`），并逐位校验其余张量完全一致；经 R2 质量审计验证，对日常指令遵循与写作质量无显著影响。
- 构建步骤见 [`splice/README.zh-CN.md`](splice/README.zh-CN.md)，完成后使用 `UNCENSORED=1 ./scripts/launch.sh` 启动。

---

## 本地长周期智能体调度配置：适配 Pi 与 Hermes (`harness/`, `v0.5.1`)

推理引擎解决了算力与稳定性，要让本地 `Qwen4-35B-A3B` 连续几小时无人值守做批处理脏活而不跑偏，还需要适配 `3B` 活跃参数物理特性的外部调度配置（`Harness`）：
- **短窗口分批（`< 15K`）+ 强制代码计算替代心算：** 单代理破限实测中，强制无 Harness 会话连读 `40` 份故障日志推到 **`504,117` 峰值上下文**（`212s` 读取 `603.8 万` 缓存 Token，**V2.31 引擎 `0` 报错**且 `23/23` 故障节点全找对），但跨 `504K` 窗口纯心算漏算了整数总和；采用 `v0.5.1` 规则后，同一任务仅需 **`26s`（快 `8.1` 倍）**、峰值上下文 **`6,085` Token（缩小 `83` 倍）** 且 **零误差**。
- **高/关思考角色拆分 + 强制先读文档盲审：** 仅在写首版 `< 90` 行脚本与排错时开 `high` 思考（约 `12%` 轮次），后续大批量执行一律关思考 `off / none`（约 `88%` 轮次，省 `43%–90%` 输出 Token 且杜绝改坏已有脚本），并在无单测任务上执行一次**先读文档反锚定盲审（Spec-First Blind Judge）**。
- **`34` 分钟三端 `c=16` 同时满载并发验证：** 本地 `Pi (c=8)` + 本地 `Hermes`（6 模块耦合 Python Bug 修复，`10/10` 公开与隐藏单测一次全过）+ `NAS Hermes (c=4)` 同时打满单台 GB10（`94%–96%` GPU 利用率，峰值 **`62 °C` / `42.45 W`**，**全程 `0.0 MiB` Swap**）。
- **开箱即用且不污染主会话：** 面向 **Pi**（`~/.pi/agent/`）与 **Hermes**（`~/.hermes/` 及 NAS 容器）的即插即用模板见 **[`harness/README.zh-CN.md`](harness/README.zh-CN.md)**；完整 8 组拉丁方对照评测代码见关联仓库 **[`jeff-defuser/dgx-spark-agentic-harness`](https://github.com/jeff-defuser/dgx-spark-agentic-harness)**。

---

## 本地测试、评测与 `Z3` 形式化验证

可使用 [`uv`](https://docs.astral.sh/uv/) 运行仓库内的完整验证工具链：

```bash
# 1. 运行评测工具、splice 覆盖层、KL 探针与统计检验单元测试
uv run --with pytest --with hypothesis pytest tests/ --ignore=tests/engine -v

# 2. 运行全部 25 项 Z3 形式化数学不变量证明（I1..I7，约 2.5 秒完成）
uv run --with pytest --with z3-solver --with sympy pytest tests/proofs/ -v

# 3. 在本地生成确定性多模态测试素材（图表 OCR / 多页 PDF / MP4 视频）
uv run python scripts/generate_round4_assets.py
uv run python scripts/generate_suite4_assets.py

# 4. 使用 spark-bench 测试本地运行中的服务
uv run spark-bench single \
  --run-name my_spark_check \
  --label "DGX-Spark (Surgical V2.31 Golden)" \
  --url http://127.0.0.1:8000/v1
```

---

## 贡献者与开源致谢

### 项目贡献者 (`Contributors`)
- **Jeff ([`@jeff-defuser`](https://github.com/jeff-defuser))** — 项目发起人、双 DGX Spark 硬件测试环境维护（ASUS Ascent GX10 & MSI EdgeXpert）、产品目标与日常/子代理质量标准制定、第一性原理实测验证。
- **Gemini Neon** — AI 联合工程师 (`AI Co-Engineer`)：系统架构设计、vLLM 与原生 `sm_121a` CUDA/C11/PTX 算子开发、`Z3` 形式化不变量证明、评测框架实现与技术文档编写。
- **Gemini Carbon** — AI 代码审查与上线后审计 (`AI Code Reviewer`)：在 V2.3 审查中发现 `O1` 算子固定 `k=8` 导致的静默回退问题（推动 V2.31 修复），并共同完成中/繁/英三语文档整理。

### 开源社区与学术论文致谢
这套引擎的每一步都受益于开源社区公开分享的研究与代码：
- **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)（[`@MiaAI_lab`](https://x.com/MiaAI_lab)）** — 本地 AI 入门阶段的引路导师与灯塔（`sparkDash` 与 `TensorFold`）。`TensorFold` 在 GB10 上的 `DFlash2` 表现启发了 V1 将草稿模型移植至 vLLM 的方案，`sparkDash` 也启发了配套监控项目 **[`jeff-defuser/dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**。
- **[`sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark)**（及 `sfxnz` 的 DeepSeek Spark 仓库，Apache-2.0 / MIT）— V2 基础设施的重要基石：包括 `O_DIRECT` 权重加载、512 B `O_DIRECT` Linux AIO PLE 词表按需读取、CuTeDSL AOT ELF 磁盘缓存、`sm_121` FP8 Prefill MoE 算子模式，以及启发 V2.1 质量审计的稠密层 KL 消融实验脚本。
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)**（Apache-2.0）— 用于 7 词动态推测解码的 5 层 `DFlash2` 草稿模型。
- **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)**（Apache-2.0）— 提供中英双语 Rank-3 编辑基，用于构建 `splice/` 26 张量无损注意力覆盖层。
- **[`Djordje-Stojanovic/dgx-spark-inferencetune`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune)** — 启发了 V2.2 中的 `Cortex-X925` 性能核绑定与 `DFlash2` 草稿模型本体在线量化（`0011` 补丁）。
- **[`namastex888`](https://github.com/sgl-project/sglang/issues/57122)（`sglang#57122`、PR `#57197`、`r/Qwen_AI`）与 Ebing & Glavaš（*"Watch Your Norms"*，EMNLP 2026，`arXiv:2612.13386`）** — 学术论文与开源实验结合，启发了 V2.3 运行期 MoE Top-K 专家数扩展（GB10 下采用 `k=12` plain）。
- **[Poteto (`@poteto`)](https://github.com/poteto)（[X `@poteto`](https://x.com/poteto)）** — 其关于大幅精简代码库、提升性能并将历史 Bug 转化为永久验证的工程方法论，启发了第 5 步 `-63.8%` 代码精简、`B1..B13` 回归测试与 `Z3` 形式化证明。
- **vLLM、FlashInfer 与 Qwen 团队及上游 PR 贡献者** — PR `#71659`、`#66787`、`#71874`、`#71743`、`#54912`、`#71367`、`#66791`、`#71906`、`#71760`。所有精确到 Commit 的许可与署名详见 [`NOTICE`](NOTICE)。

---

## 文档导航（English | 简体中文 | 繁體中文）

| 文档与专题报告 | English | 简体中文 | 繁體中文 |
|---|---|---|---|
| **1. 从 V1 到 V2.31 完整演进路线图与工程记录（推荐首读）** | [`English`](docs/roadmap-v1-to-v231.md) | [`docs/roadmap-v1-to-v231.zh-CN.md`](docs/roadmap-v1-to-v231.zh-CN.md) | [`繁體中文`](docs/roadmap-v1-to-v231.zh-TW.md) |
| **2. 日常生产部署、`systemd` 服务与客户端配置指南** | [`English`](docs/operations-guide.md) | [`docs/operations-guide.zh-CN.md`](docs/operations-guide.zh-CN.md) | [`繁體中文`](docs/operations-guide.zh-TW.md) |
| **3. V2.1 Gold：KL 散度检测与质量优先校准报告** | [`English`](docs/quality-audit-report.md) | [`docs/quality-audit-report.zh-CN.md`](docs/quality-audit-report.zh-CN.md) | [`繁體中文`](docs/quality-audit-report.zh-TW.md) |
| **4. V2.2 Golden：CPU 性能核绑定与草稿模型在线量化报告** | [`English`](docs/surgical-v22-tuning-report.md) | [`docs/surgical-v22-tuning-report.zh-CN.md`](docs/surgical-v22-tuning-report.zh-CN.md) | [`繁體中文`](docs/surgical-v22-tuning-report.zh-TW.md) |
| **5. V2.3 Golden：运行期启用 12 专家 (`k=12`) 评测报告** | [`English`](docs/surgical-v23-upgrade-report.md) | [`docs/surgical-v23-upgrade-report.zh-CN.md`](docs/surgical-v23-upgrade-report.zh-CN.md) | [`繁體中文`](docs/surgical-v23-upgrade-report.zh-TW.md) |
| **6. V2.31 Golden：`O1` 算子动态专家数支持与回退修复报告** | [`English`](docs/surgical-v231-tuning-report.md) | [`docs/surgical-v231-tuning-report.zh-CN.md`](docs/surgical-v231-tuning-report.zh-CN.md) | [`繁體中文`](docs/surgical-v231-tuning-report.zh-TW.md) |
| **7. 可选 26 张量 `BF16` 注意力无损覆盖层 (`splice/`)** | [`English`](splice/README.md) | [`splice/README.zh-CN.md`](splice/README.zh-CN.md) | [`繁體中文`](splice/README.zh-TW.md) |
| **8. Z3 形式化数学不变量证明说明 (`I1..I7`)** | [`English`](tests/proofs/PROOF_SUMMARY.md) | [`tests/proofs/PROOF_SUMMARY.zh-CN.md`](tests/proofs/PROOF_SUMMARY.zh-CN.md) | [`繁體中文`](tests/proofs/PROOF_SUMMARY.zh-TW.md) |
| **9. 历史 Bug 回归测试 (`B1..B13`) 与 GPU 内存安全检查** | [`English`](tests/engine/README.md) | [`tests/engine/README.zh-CN.md`](tests/engine/README.zh-CN.md) | [`繁體中文`](tests/engine/README.zh-TW.md) |
| **10. 长周期智能体调度配置 (`v0.5.1`，Pi 与 Hermes 模板)** | [`English`](harness/README.md) | [`harness/README.zh-CN.md`](harness/README.zh-CN.md) | [`繁體中文`](harness/README.zh-TW.md) |

---

## 仓库目录结构

```text
.
├── Dockerfile                         # 基于官方 vllm:qwen4 + 10 个补丁 + AOT 预编译 sm_121a 算子
├── LICENSE & NOTICE                   # Apache-2.0 许可证 + 贡献者与上游 Commit 级完整署名清单
├── patches/                           # 10 个针对 vLLM 的最小化补丁 (0001..0011)
├── kernels/                           # 4 个原生 sm_121a CUDA/PTX 算子 + C11 O_DIRECT AIO + CuTeDSL 磁盘缓存
├── hooks/                             # 运行期挂载钩子 (qwen4_site_hooks.py) 与双缓冲环权重直读加载器
├── scripts/                           # launch.sh, stop.sh, gpu_lease.sh 及评测/审计/素材生成脚本
├── bench/                             # spark-llm-bench：50/50 性能评测、KL 散度探针、180 题质量审计
├── splice/                            # 可选硬链接 26 张量 BF16 注意力覆盖层 (基于 yanauto Heretic 编辑基)
├── harness/                           # 开箱即用的 v0.5.1 长周期智能体调度模板 (适配 Pi 与 Hermes)
├── tests/
│   ├── proofs/                        # 25 项 Z3 + SymPy 形式化数学不变量证明 (I1..I7)
│   ├── engine/                        # B1..B13 历史 Bug 回归测试 + I8..I14 真机 GPU 模糊与越界检查
│   └── test_*.py                      # 70+ 项主机单元测试（评测器、splice、KL 探针与统计检验）
└── docs/                              # 中 / 繁 / 英三语完整演进路线图、部署指南与各阶段评测报告
```

## 开源许可 (`License`)
本项目采用 **Apache License 2.0**（[`LICENSE`](LICENSE)）发布。所有上游组件许可与署名详见 [`NOTICE`](NOTICE)，仓库内不包含任何 AGPL 代码。
