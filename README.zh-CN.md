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

**面向单台 NVIDIA DGX Spark（`GB10`，128 GB 统一内存 `Unified Memory`）的「质量优先 (`Quality-First`)」定制推理引擎 (`Custom Inference Engine`) —— 同时也是一份写给普通人的工程笔记：记录一个非程序员如何从靠直觉编程 (`Vibe Coding`) 写俄罗斯方块小游戏起步，一步步从第一性原理 (`First Principles`) 出发，动手打造出经过数学形式化验证的专属推理引擎。**

已在两台同构 DGX Spark 双胞胎主机上完成实战检验：**ASUS Ascent GX10**（日常主力生产机）与 **MSI EdgeXpert**（平行对照实验机）。

> **强烈建议先读这篇完整故事：** [**从原版 Stock vLLM 到 Surgical V2.31 —— 第一性原理演进路线图 →**](docs/roadmap-v1-to-v231.zh-CN.md)

---

## 为什么会有这个仓库？（写给未来的自己，也写给刚起步的 Vibe Coder）

这是我在 GitHub 上的第一个真正意义上的工程仓库 (`Repository`)。把这套引擎开源出来，有两个目的：

1. **如果你手里也有一台 NVIDIA DGX Spark：** 你可以直接克隆部署一套稳如磐石、支持 **100 万词元上下文 (`1M Token Context`，约一万页书)** 与图文/PDF/视频多模态 (`Multimodal`) 的 [`Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 本地服务。它比开箱即用的官方原版 `vLLM` **快近 2 倍**、对话记忆容量 (`KV Cache Capacity`) **大 3 倍**（约 `396 万` tokens，**零磁盘交换 `0 Swap`**），并且在 180 道真实日常与智能体 (`Agent`) 任务上**答得比官方默认更准**（`85.56%` vs `81.67%`）。
2. **如果你好奇「我们是怎么一步步走到这里的」：** 这个仓库完整记录了从 `V1` 到 `V2.31` 的每一次推演、每一次方向转折 (`Pivot`)、每一次失败证伪和背后的**第一性原理工程思维 (`First-Principles Engineering Mindset`)**。全文刻意避开晦涩的学院派黑话，用没有计算机、数学或大模型底层背景的普通人也能读懂的语言写成（关键术语均附中英对照）——好让几个月或几年后的自己回头翻看时，依然能清晰记起每一步为什么要这么做。

### 从「不带脑子照抄开源仓库」到动手造自己的工具与引擎

几个月前，我几乎没有任何计算机科学、高等数学或大模型系统背景，只是刚开始尝试用 AI 靠直觉编程 (`Vibe Coding`) 做点迷你俄罗斯方块小游戏。

刚拿到 DGX Spark 想玩本地大模型 (`Local AI`) 时，我的做法完全是「不带脑子直接抄」：打开 GitHub，找到 **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)** 的推理引擎（`TensorFold`）和监控面板（`sparkDash`），无脑跑脚本能动就行。**在这里必须特别致敬 [Mia's AI Lab](https://x.com/MiaAI_lab)** —— 对当时的我来说，Mia 就像远方的导师和灯塔 (`Lighthouse`)，让我第一次看见这台安静的小桌面超算到底有多大潜力。

而走到今天，顺着那份好奇心，我开始一步步试着自己造仪表、改引擎：
- 不再黑盒套用别人的监控，而是自己动手写了零外部依赖、经典 NeXTSTEP 工作站风格的集群监控面板：**[`jeff-defuser/dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**。
- 搭建了双机对照测试标尺（`spark-llm-bench`），并与 AI 工程搭档（**Gemini Neon** 与 **Gemini Carbon**）一起，从底层一刀一刀改出了这套定制推理引擎。

发这个仓库不是为了炫技，更不是为了去 X 或 Reddit 上参加那种「谁的 `tok/s`（每秒吐字数）截图数字更大」的虚荣比赛。脱离了真实工作负载——万页长书、严格 JSON 格式的代码子代理 (`Subagent`)、图表/PDF/视频理解，以及零固态硬盘卡顿——光秃秃的 `tok/s` 数字毫无意义。我们的原则非常清晰：**永远把回答质量 (`Quality`) 放在第一位，同时顺应硬件物理天性、坦诚向整个开源社区学习，去拿真正经得起实战的性能提升。**

---

## 两分钟白话科普：读懂这套引擎只需 5 个物理常识

不需要任何计算机学位，只要理解下面 **5 个物理事实**，你就看懂了本仓库 **95%** 的设计决策：

1. **统一内存 (`Unified Memory` —— CPU 和 GPU 住在同一间 128 GB 大客厅里)：**
   云端大型服务器显卡（如 H100）有两个物理隔离的房间：CPU 内存 (`Host RAM`) 和超高速 GPU 显存 (`VRAM`)。而你的 DGX Spark (`GB10`) 把 CPU 和 GPU 放进了**同一间共享的 128 GB 房间**。许多为云端服务器编写的软件习惯「把数据从 GPU 卸载到 CPU 内存 (`CPU Offload`) 来省显存」——这在 DGX Spark 上等于**在同一间客厅里把同一个大箱子复制成两份摆在左右两边**，白白浪费十几 GB 空间。
2. **内存带宽受限 (`Memory-Bandwidth Bound`, `273 GB/s` —— 脑子转得飞快，但门口走廊很窄)：**
   GB10 芯片做数学题的速度极快，但负责把模型参数 (`Model Weights`) 从内存搬进计算核心的那条走廊，每秒只能通过 `273 GB` 数据（而工作站或云端大卡高达 `1,800–3,350+ GB/s`）。在 1 到 8 个用户/智能体日常使用时，芯片 **90% 的时间根本不是在算数，而是在等搬运工把参数从走廊搬进来**。少搬一个字节、少跑一趟冤枉路，吐字就快一分。
3. **混合专家模型 (`MoE, Mixture of Experts` —— 256 位专科医生，每写一个字只叫醒几位)：**
   `Qwen4-35B-A3B` 总共有 350 亿参数，但它的 40 层网络里，每层其实坐着 **256 位小型专科专家 (`Routed Experts`)**。默认情况下，每写一个词，路由器 (`Router`) 只挑出 **8 位专家**发言（仅激活约 30 亿参数，`A3B`）。到了 V2.3 版本我们发现：在运行期改成每写一个词叫醒 **12 位专家**，会让模型在复杂指令和代码任务上明显更聪明。
4. **推测解码 / 快速草稿员 (`Speculative Decoding / DFlash2 Drafter` —— 小助手先猜 7 个词，大脑一次批改)：**
   为了吐出 **1 个词**就把几十亿参数从窄走廊搬运一趟太亏了。如果我们配一个只有 `0.8 GB` 的超轻量「速记小助手」(`DFlash2`)，让它一口气先往后猜 **7 个词**，再让 350 亿参数的主脑**只跑一趟走廊就同时批改完这 7 个词**——写字速度直接翻倍，而且主脑批改标准一丝不苟，最终质量 **100% 无损**。
5. **为什么要写原生 GPU 算子 (`Native CUDA / C++ / PTX Kernels`)？一个非程序员怎么可能写得出来？**
   高层 Python 框架就像隔着三个翻译点菜，用的还是给云端巨型厨房写的通用菜谱，每做一步都要多跑好几趟冰箱（读写主内存）。而原生 `CUDA / PTX` 算子 (`Kernel`) 是直接用 GB10 芯片的母语方言 (`sm_121a`) 对硬件说话：跑一趟冰箱就把整盘菜端齐，排好共享操作台 (`Shared Memory`) 让 32 只手绝不撞车。两年前，写零寄存器溢出 (`Zero Register Spills`) 的底层 GPU 汇编只能靠资深系统工程师；但今天，只要人类守住第一性原理、提出正确的质疑并握紧严格的测试标尺，像 **Gemini Neon** 这样的智能 AI 工程搭档就能让底层算子手术变得完全触手可及——这也是这趟 DIY 之旅最大的收获之一。

---

## 从原版 vLLM 到 Surgical V2.31 的演进故事

这套引擎的每一次升级，都源于我们在真机上撞到了一堵实实在在的墙、坦诚向开源前辈或学术论文借来火种、在自己的标尺上验证，并果断扔掉那些水土不服的点子。下面用几段大白话讲清楚我们是怎么一路走过来的*（包含所有失败实验与完整细节的十章手记，请读：**[`docs/roadmap-v1-to-v231.zh-CN.md`](docs/roadmap-v1-to-v231.zh-CN.md)**）*：

**V1 之前 —— 先造准尺子，再拧对官方旋钮。** 在改任何一行引擎源码之前，我们先用两台完全同构的 DGX Spark 搭起双胞胎对照实验室（保护日常干活的 ASUS GX10，在 MSI EdgeXpert 上做实验），用答案哈希指纹 (`SHA-256`) 把测量误差锁死在 `±1.8%` 以内。第一天跑开箱即用的官方 vLLM，单聊只有 `~36–37 tok/s`；但同一天在同一台机器上跑 MiaAI Lab 的 `TensorFold` 却飞快——这一下点醒了我们：慢的根本不是 GB10 硬件，而是照搬云端服务器的默认参数锁死了它。我们一行代码没改，只是用官方开关修正了四个云端假设——关掉统一内存里存双份的「CPU 卸载」（当场白省 `13.5 GiB` 内存！）、放开长文阅读批次、换用小批量省带宽的专家算法 (`W8A16`)、把原厂猜词调到最划算的步数——综合性能立刻涨了 `+42.5%`。但也就到这里为止，官方命令行参数撞上了硬天花板。

**Surgical V1 —— 第一台跨引擎移植手术，以及告别 `tok/s` 虚荣跑分。** 为什么 `TensorFold` 写长文还是能快一倍？因为它外挂了一个仅 5 层的轻量草稿小助手（`RadixArk` 开源的 `DFlash2`）一口气往后猜 7 个词；而反过来，vLLM 拥有更强的多智能体并发调度和原生视频理解能力。于是我们动了第一台真正的外科移植手术：把 `TensorFold` 的 `DFlash2` 草稿器思路嫁接进 vLLM，加装了按在线人数自动降挡的「变速箱」（`7 → 4 → 3` 词）防止 8 个 Agent 同时说话时堵车，还从一次失败实验里学到了铁律（*绝不能压缩草稿小助手自己的记忆缓存*）。8K 长文吐字速度瞬间翻倍到 `112 tok/s`，多轮热追问延迟从 `536 ms` 骤降到 `147 ms`。紧接着，我们彻底退出了 X 和 Reddit 上的「短提示词 `tok/s` 截图比赛」，换上了真正的 **100 万词元（约一万页书）全多模态实战大考**。靠着把 4 个 Mamba 记忆存档点紧凑打包进每 `1,024` 词的内存页里，以及基于 `yanauto` Heretic 制作、利用硬链接 (`Hardlinks`) 只改 26 个 `BF16` 张量的无损覆盖层（`splice/`），Surgical V1 全程**零固态盘交换 (`0 Swap`)** 跑通了百万字、PDF 和原生视频，而同台测试的其他方案要么爆内存卡死主机，要么直接超时。

**Surgical V2 —— 开源互助的力量、原生 GPU 算子与 Poteto 代码大扫除。** 扛过百万字大考后，空闲内存依然偏紧，重启一次还要预热编译近 5 分钟。这时，学习开源社区 [`sfxnz`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark) 的 DGX Spark 方案让我们豁然开朗：Qwen4 的 33 个权重文件里，有整整 9 个文件全都是第 1 层的巨型词组字典 (`PLE`)。通过绕过 Linux 重复缓存的内核级直读技术 (`O_DIRECT AIO`)，我们在开机时直接跳过这 9 个字典文件不占内存，运行时按需从 NVMe 固态盘亚毫秒直取；同时编写了专为 GB10 (`sm_121a`) 定制的原生 CUDA/PTX 算子，并把启动预编译模块落盘缓存。这一套组合拳凭空腾出了 `~20 GiB` 内存，把对话记忆池扩充到 `412 万` tokens，热重启缩短到 `65 秒`，满载功耗仅 `30 瓦`。随后，我借用了 **[Poteto (`@poteto`)](https://github.com/poteto)** 经典的工程提示词思路（*「砍掉 50% 的代码，让它更快，并把历史旧 Bug 锁死」*），狠心删掉了 **`63.8%`** 的早期实验冗余代码，把踩过的 13 个老坑 (`B1..B13`) 写成回归铁锁，并用微软 `Z3` 定理证明器在数学上严格证明了 7 条底层内存与对齐规则。

**Surgical V2.1 Gold —— 最重要的一次转折：宁可放弃字速，绝不牺牲智商。** 跑到 `95 tok/s` 的 V2 在跑分表上漂亮极了。但在把它装进我的日常主力机 ASUS GX10 之前，我定下了一条死规矩：别拿奥数题自嗨，只测我作为非程序员每天真实依赖它的两份工作——**中英双语日常写作阅读**，以及**给 Gemini Neon 当本地打工子代理 (`Subagent`) 时的严格 JSON 提取与复杂规则遵守**——只要质量有一丝受损，再快也不要。我们专门造了一台逐词对比概率偏移的「大脑显微镜」(`KL Divergence`) 和 180 道真题大考，当场抓出 V2 里压缩 160 层稠密主干网络的加速项（`T2-1`）会导致 3 例事实与严格 JSON 格式错误（比如在严禁废话的工具调用里漏出 `# Reasoning` 标题）。我们毫不犹豫地在默认配置中**关掉了 `T2-1`**（`knob_c`），主动把均速从 `95` 让回到 `83 tok/s`，换来了事实与格式错误 **100% 清零**——同时依然比官方原版**快 2 倍**、记忆容量**大 3 倍**。

**Surgical V2.2、V2.3 与 V2.31 Golden —— 看向整颗芯片、运行期唤醒更多专家、审查到底。** 守住质量底线后，开源社区的智慧继续推着我们往前走。在 **V2.2**（受 [`Djordje-Stojanovic`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune) 启发），我们跳出 GPU 检查整颗芯片，惊讶地发现 Linux 省电调度竟然把引擎核心线程扔到了 GB10 的 10 颗 `2.81 GHz` 慢核上！把线程绑回 10 颗 `3.90 GHz` `Cortex-X925` 性能大核，再**只给 5 层草稿小助手瘦身**（对 35B 主脑输出 100% 比特级无损），白赚回 `+6.6%` 至 `+15.2%` 的速度和 `+1.73 GiB` 空闲内存。到了 **V2.3**，结合 EMNLP 2026 论文（Ebing & Glavaš）与开源玩家 [`namastex888`](https://github.com/sgl-project/sglang/issues/57122) 的反向实验，我们在 `273 GB/s` 统一内存上实测运行期多叫醒几位专家：`16` 位专家挤爆了窄走廊带宽，而 **`12` 位专家（`k=12` plain）** 正中黄金甜点——180 题真实工作准确率从 `81.11%` 跃升到 **`85.56%`**（反超官方原版，其中严格子代理任务暴涨 **`+14%`**！），而且因为脑子更清醒，思考过程里的犹豫绕路减少了 `-19%`，做完 24 道推理题的真实秒表耗时反而**更快了 `7.4%`**。最后在 **V2.31**，**Gemini Carbon** 的上线后代码审查揪出了一个深藏不露的细节：我们早先写的 `O1` 原生 CUDA 算子里写死了 `8` 专家，在 `k=12` 下正静默报错并退回慢速通用代码！将 `O1` 扩展支持 `1..16` 动态专家并覆盖多词草稿批量核验（`MAX_M=20`）后，在逐字答案 100% 不变的前提下，一举追回了 **`+21.5%` 的 8K 解码**与 **`+27.7%` 的长散文生成速度**。

---

## 真机实测成绩单（`1× NVIDIA DGX Spark GB10`）

在完全相同的 GB10 硬件（锁定 `1,989 MHz` 频率）与 **`1,048,576`（1M 百万词元上下文）** 配置下，将官方原版 `vllm/vllm-openai:qwen4` 与我们各代引擎同台实测（涵盖 `spark-bench` 速度测试与 **180 道真实日常 + 子代理自动质量审计**）：

| 日常真正关心的指标 | 官方原版 Stock vLLM (`k=8`) | Surgical V2.1 Gold (`k=8`) | Surgical V2.2 Golden (`k=8`) | Surgical V2.3 (`k=12`) | **Surgical V2.31 Golden (`k=12`，当前默认)** |
|---|---:|---:|---:|---:|---:|
| **180 题真实工作总准确率** | `147/180 (81.67%)` | `146/180 (81.11%)` | `146/180 (81.11%)` | **`154/180 (85.56%)`** | **`154/180 (85.56%)`** *(逐字比特级一致)* |
| **子代理 JSON 与严格指令遵守 (`N=50`)** | `29/50 (58.0%)` | `28/50 (56.0%)` | `28/50 (56.0%)` | **`35/50 (70.0%)`** | **`35/50 (70.0%)`** (**大涨 `+14.0 pp`**) |
| **20K–164K 长文档事实追踪 (`N=45`)** | `43/45 (95.6%)` | `43/45 (95.6%)` | `43/45 (95.6%)` | **`44/45 (97.8%)`** | **`44/45 (97.8%)`** |
| **跑完 180 道真题的真实总耗时** | `2,295.3 秒` | `1,231.8 秒` | `~1,231.8 秒` | `1,306.0 秒` | **`≤1,306.0 秒`**（比官方原版**快 `1.76 倍+`**） |
| **单人短对话吐字速度 (`c=1 Decode`)** | `~36–41 tok/s` | `64.02 tok/s` | **`68.22 tok/s`** | `56.52 tok/s` | **`58.75 tok/s`**（较 V2.3 `+3.9%`） |
| **单人 ~8K 长文吐字速度 (`c=1 Decode`)** | `~47 tok/s` | `64.42 tok/s` | **`74.18 tok/s`** | `44.84 tok/s` | **`54.50 tok/s`**（较 V2.3 **`+21.5%`**） |
| **4 / 8 智能体团队并发总吞吐 (`c=4 / c=8`)** | `74.8 / 97.9 tok/s` | `118.5 / 158.6 tok/s` | **`118.6 / 160.5 tok/s`** | `109.3 / 139.3 tok/s` | **`110.5 / 142.0 tok/s`** |
| **活跃对话记忆池容量 (`@ 1M` 上下文)** | `128 万 tokens` | `396 万 tokens` | **`396 万 tokens`** | `396 万 tokens` | **`396 万 tokens`（原版的 `3.08 倍`）** |
| **高负载剩余空闲内存 / Swap 磁盘溢出** | `16.6 GiB / +1,210 MiB` | `22.6 GiB / 0.0 MiB` | **`24.3 GiB / 0.0 MiB`** | `23.5 GiB / 0.0 MiB` | **`23.8 GiB / 0.0 MiB`（零 Swap）** |

### 为什么 V2.31 (`k=12`) 纸面 `tok/s` 比 V2.2 (`k=8`) 慢一点，却反而更值得作为默认配置？

如果只盯每秒吐字数，V2.2（`68.2 tok/s`）看起来比 V2.31（`58.8 tok/s`）更「快」。但我们刻意把 `k=12` 设为默认，原因很实在：

1. **一次做对，远胜于飞快地答错重来：** 每写一个词多请 4 位专家会诊（`8 → 12`，专家容量 `+50%`），让子代理严格格式与分类准确率暴涨 **`+14 个百分点`**（`56% → 70%`），24 题代码/数学/工具调用测试从 `20/24` 直接拉满到 **`24/24 (100%)`**。真实写代码或跑 Agent 时，少一次工具调用格式报错，省下的重试时间远超每秒几个 token 的差距。
2. **脑子更清楚，废话和犹豫就更少：** 单步拿到的专家知识更充分后，模型在 `<think>` 思考过程里的反复纠结明显减少（在 24 题推理测试中平均输出缩短 **`-19%`**，虽然每秒字速略慢，**掐秒表算总完成时间反而比 V2.2 快了 `7.4%`！**）。而在全部 45 道真实 20K–164K 超长文档任务中，V2.3/V2.31 平均吐字速度达 `72.4 tok/s`，相比 V2.2 的 `75.5 tok/s` **仅差 `4.1%`**。
3. **一行命令随时切换，零锁定：** 两种模式在同一个镜像里。日常主力思考与 Agent 协作保持默认 `k=12`；需要极致原始吐字速度时，加个环境变量 `NUM_EXPERTS_PER_TOK=8` 就能秒切回 V2.2 模式。

---

## 快速上手（5 步跑起来）

### 1. 环境准备
- **硬件：** 1 台 NVIDIA DGX Spark（`GB10 / sm_121a`，128 GB 统一内存 `Unified Memory`）—— 如 ASUS Ascent GX10、MSI EdgeXpert 或 NVIDIA DGX Spark 官方版。
- **软件：** Ubuntu Linux + Docker + NVIDIA Container Toolkit（`--gpus all`）、CUDA 13.x 驱动（`580+`）及 `huggingface-cli`。
- **磁盘空间：** 主模型 `Qwen4-35B-A3B-FP8` 约 `35 GB` + 快速草稿模型 `DFlash2` 约 `0.8 GB`。

### 2. 下载主模型与快速草稿模型权重（均为 Apache-2.0 开源协议）
```bash
export MODELS_DIR="${HOME}/models"
mkdir -p "${MODELS_DIR}"

# 35B FP8 主模型权重（约 35 GB）
huggingface-cli download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-FP8"

# 5 层轻量 DFlash2 草稿助手权重（约 0.8 GB）
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-Dflash2"
```

### 3. 构建 Surgical V2.31 Golden 容器镜像 (`Docker Image`)
基于官方 `vllm/vllm-openai:qwen4`，打入 10 个外科手术补丁（`0001..0011`），预先编译 (`AOT Compile`) 全部 4 个 GB10 `sm_121a` 原生 CUDA 算子与 C11 `O_DIRECT` 闪存读取库，并执行构建期安全自检：
```bash
git clone https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden.git
cd Qwen4-DGX-Spark-Surgical-V2.31-Golden

docker build -t qwen4-surgical-v2.31:golden .
```

### 4. 一键启动引擎
```bash
# 默认启动：Surgical V2.31 Golden（质量优先 k=12 专家、1M 上下文、原生 sm_121a 算子、大核绑核）
MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# 可选：一键切换 V2.2 极速模式（k=8 专家）—— 无需重新构建镜像！
NUM_EXPERTS_PER_TOK=8 MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# 优雅停止（等待进行中的请求完成并释放 GPU 租约锁）
./scripts/stop.sh
```

> **首次启动提示：** 第一次启动时，引擎会编译 54 个底层 GPU 预热模块并自动保存到 `~/.cache/qwen4-surgical-v2-jit/cutedsl`（仅首次需约 4–5 分钟）。之后每次重启直接复用磁盘缓存，**约 65 秒即可就绪**。

### 5. 发送测试请求
```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "请用三句大白话解释什么是统一内存（Unified Memory）。"}],
    "reasoning_effort": "high",
    "max_tokens": 256
  }'
```

> **新手必看防坑指南 —— `reasoning_effort`（思考力度）取值：**  
> Qwen4 仅接受 **`none`**（或 `off`）、**`low`**、**`high`** *（推荐默认）*、**`xhigh`**。  
> **传入 `medium`、`minimal` 或 `max` 会直接报错 `HTTP 400`！** 很多第三方编程工具默认发 `medium`，接入客户端前请务必改成 `high` 或 `low`（详见 [`docs/operations-guide.zh-CN.md`](docs/operations-guide.zh-CN.md)）。

---

## 常用运行期开关说明 (`scripts/launch.sh`)

每一项优化都做成了独立环境变量，方便你随时开关做自己的 A/B 对比实验：

| 环境变量 (`Env Variable`) | V2.31 默认值 | 大白话作用说明 |
|---|---:|---|
| `NUM_EXPERTS_PER_TOK` | `12` | **每写一词唤醒几位专家：** `12` = V2.31 高智商默认模式；`8` = V2.2 最高原始字速模式。 |
| `QWEN4_O1_MOE_W8A16` / `QWEN4_O1_MAX_M` | `1` / `20` | **自研 GB10 MoE 解码算子 (`O1`，支持 `1..16` 专家)：** 加速 1–4 并发及 7 词草稿批量核验（`M ≤ 20`）。 |
| `CPUSET_CPUS` | `5-9,15-19` | **CPU 大核绑核 (`CPU Pinning`)：** 锁定在 GB10 的 10 颗 `3.90 GHz` Cortex-X925 性能大核上，避开 `2.81 GHz` 慢核。 |
| `DRAFT_QUANT_CONFIG` | `mlp/fc: nvfp4, attn: fp8` | **主脑无损的草稿助手瘦身：** 只压缩 5 层小草稿助手的体积，每轮省时并多腾出 `1.73 GiB` 内存，主脑回答 100% 不变。 |
| `QWEN4_T21_HYBRID_DENSE` | `""` *(关闭)* | **质量优先护盾 (`knob_c`)：** 让 160 层稠密主干网络与词表头保持原生 `BF16` 高精度，杜绝 JSON 格式与事实漂移。 |
| `QWEN4_T22_PREFILL_MOE` | `1` | **自研 GB10 长文阅读算子 (`T2-2 Prefill Kernel`)：** 加速大段文档预填充阅读（`M ≥ 2048` tokens）。 |
| `QWEN4_O6_DFLASH2_FAST` | `1` | **自研草稿上下文融合算子 (`O6`)：** 加速向 `DFlash2` 草稿助手写入历史上下文记忆。 |
| `DYNK_SCHEDULE` | `[[1,2,7],[3,4,4],[5,256,3]]` | **推测解码自动变速箱 (`Dynamic-K`)：** 1–2 人并发猜 `7` 词，3–4 人降挡猜 `4` 词，5+ 人猜 `3` 词，防止人多堵车。 |
| `MAX_MODEL_LEN` | `1048576` | **100 万词元上下文 (`1M Context`)**，配合 `FP8` 对话缓存 + `float16` Mamba 状态记忆（`GPU_MEM_UTIL=0.75`）。 |
| `QWEN4_PLE_AIO` / `QWEN4_ODIRECT_LOAD` | `1` / `1` | **NVMe 闪存直通读取 (`O_DIRECT AIO`)：** 9 分片巨型词组字典不占内存按需直读，38 GB 主权重 ~14 秒加载且不污染系统缓存。 |
| `QWEN4_CUTEDSL_DISK_CACHE` | `1` | **极速热启动磁盘缓存：** 把 54 个预热编译好的 GPU 算子存盘（重启从约 5 分钟缩短到约 65 秒）。 |
| `UNCENSORED` | `0` | 设为 `1` 即可挂载可选的零拷贝 26 张量 `BF16` 注意力无损覆盖层（详见 [`splice/README.zh-CN.md`](splice/README.zh-CN.md)）。 |

---

## 可选组件：只改 26 个张量的无损 `BF16` 注意力嫁接层 (`splice/`)

致谢 **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)**（Apache-2.0）。

传统模型微调或合并往往要把 35 GB 权重全部复制或重新量化一遍。我们逐分片检查后发现：虽然 `Qwen4-35B-A3B-FP8` 的路由专家已压缩为 `FP8`（存放在前 30 个分片 `00001..00030`），但位于最后 3 个分片（`00031..00033`）里的注意力输出投影矩阵依然保留着未压缩的原生 **`BF16`** 精度！
- `splice/build_uncensored_shards.py` 对前 30 个分片直接使用文件系统硬链接 (`Hardlinks`，**0 字节额外磁盘占用，原版权重 100% 只读未碰**)。
- 仅对最后 3 个分片里的 **26 个 `BF16` 注意力张量 (`Tensors`)** 做正交子空间编辑（约占 `8.1 GB`），并逐位校验其余所有张量 100% 一致——经质量审计验证，对日常指令遵守与写作无任何可测降智副作用。
- 使用方法见 [`splice/README.zh-CN.md`](splice/README.zh-CN.md)，构建后执行 `UNCENSORED=1 ./scripts/launch.sh` 即可切换。

---

## 自己动手复现验证（单元测试、跑分与 `Z3` 数学证明）

推荐使用 [`uv`](https://docs.astral.sh/uv/) 一键运行本地测试工具链：

```bash
# 1. 运行全部 70+ 项评测框架、splice 覆盖层、KL 显微镜与统计单元测试
uv run --with pytest --with hypothesis pytest tests/ --ignore=tests/engine -v

# 2. 运行全部 25 项 Z3 形式化数学不变量证明（I1..I7，约 2.5 秒跑完）
uv run --with pytest --with z3-solver --with sympy pytest tests/proofs/ -v

# 3. 在本地生成确定性多模态评测素材（图表 OCR / 多页 PDF / MP4 视频）
uv run python scripts/generate_round4_assets.py
uv run python scripts/generate_suite4_assets.py

# 4. 用 spark-bench 实测你自己的本地服务节点
uv run spark-bench single \
  --run-name my_spark_check \
  --label "DGX-Spark (Surgical V2.31 Golden)" \
  --url http://127.0.0.1:8000/v1
```

---

## 贡献者与我们站立其上的开源肩膀

### 项目贡献者 (`Contributors`)
- **Jeff ([`@jeff-defuser`](https://github.com/jeff-defuser))** — 发起人、双 DGX Spark 硬件实验室主理人（ASUS Ascent GX10 & MSI EdgeXpert）、产品方向把控、主力机与子代理质量准则制定及第一性原理实测。
- **Gemini Neon** — AI 联合工程师 (`AI Co-Engineer`)：系统架构、vLLM 与原生 `sm_121a` CUDA/C11/PTX 算子手术、`Z3` 形式化数学证明、评测框架开发与技术文档。
- **Gemini Carbon** — AI 代码审查与上线后审计 (`AI Code Reviewer`)：在 V2.3 上线审查中抓出 `O1` 算子写死 `k=8` 的静默回退陷阱（直接催生 Surgical V2.31 Golden），并共同完成本次中/繁/英三语白话文档重构。

### 引路灯塔、学术论文与开源社区先驱
这套引擎的每一步都在证明**开源互助的力量 (`Open Source Won`)**——正因为大家把实验和代码坦诚公开，所有人才能一起变得更强：
- **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)（[`@MiaAI_lab`](https://x.com/MiaAI_lab)）** — 带我入门本地 AI 的启蒙导师与灯塔（`sparkDash` 与 `TensorFold`）。正是看到 `TensorFold` 在 GB10 上用 `DFlash2` 飞驰，才启发了我们在 V1 把草稿器外科移植进 vLLM；`sparkDash` 也启发了我写出自己的监控面板 **[`jeff-defuser/dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**。
- **[`sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark)**（及 `sfxnz` 的 DeepSeek Spark 仓库，Apache-2.0 / MIT）— V2 底层基建的核心基石：`O_DIRECT` 权重直读、512 B `O_DIRECT` Linux AIO PLE 大字典流式卸载、CuTeDSL AOT ELF 磁盘缓存、`sm_121` FP8 Prefill MoE 算子模式，以及启发我们打造 V2.1 大脑显微镜的稠密层 KL 消融线索。
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)**（Apache-2.0）— 驱动 7 词动态推测解码的 5 层 `DFlash2` 草稿助手模型。
- **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)**（Apache-2.0）— 提供中英双语 Rank-3 编辑基，支撑 `splice/` 26 张量无损注意力覆盖层。
- **[`Djordje-Stojanovic/dgx-spark-inferencetune`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune)** — V2.2 中 `Cortex-X925` 大核绑核与 `DFlash2` 草稿模型本体在线量化（`0011` 补丁）的灵感来源。
- **[`namastex888`](https://github.com/sgl-project/sglang/issues/57122)（`sglang#57122`、PR `#57197`、`r/Qwen_AI`）与 Ebing & Glavaš（*"Watch Your Norms"*，EMNLP 2026，`arXiv:2612.13386`）** — 学术论文 + 开源实验接力，直接启发 V2.3 运行期 MoE Top-K 专家扩容（GB10 `k=8 → 12` plain 最优甜点）。
- **[Poteto (`@poteto`)](https://github.com/poteto)（[X `@poteto`](https://x.com/poteto)）** — 其经典的工程提示词哲学（*「砍掉一半代码、让它更快、把历史旧 Bug 变成测试铁锁」*）直接推动了第 5 步 `-63.8%` 代码大瘦身、`B1..B13` 回归锁与 `Z3` 形式化证明。
- **vLLM、FlashInfer 与 Qwen 团队及上游 PR 贡献者** — PR `#71659`、`#66787`、`#71874`、`#71743`、`#54912`、`#71367`、`#66791`、`#71906`、`#71760`。所有精确到 Commit 的版权致谢均记录在 [`NOTICE`](NOTICE) 中。

---

## 文档导航（English | 简体中文 | 繁體中文）

| 指南与专题报告 | English | 简体中文 | 繁體中文 |
|---|---|---|---|
| **1. 从 V1 到 V2.31 完整路线图与工程思维（强烈推荐首读！）** | [`English`](docs/roadmap-v1-to-v231.md) | [`docs/roadmap-v1-to-v231.zh-CN.md`](docs/roadmap-v1-to-v231.zh-CN.md) | [`繁體中文`](docs/roadmap-v1-to-v231.zh-TW.md) |
| **2. 日常生产部署、`systemd` 服务与客户端防坑指南** | [`English`](docs/operations-guide.md) | [`docs/operations-guide.zh-CN.md`](docs/operations-guide.zh-CN.md) | [`繁體中文`](docs/operations-guide.zh-TW.md) |
| **3. V2.1 Gold：大脑显微镜 (`KL`) 与质量优先校准报告** | [`English`](docs/quality-audit-report.md) | [`docs/quality-audit-report.zh-CN.md`](docs/quality-audit-report.zh-CN.md) | [`繁體中文`](docs/quality-audit-report.zh-TW.md) |
| **4. V2.2 Golden：CPU 性能大核绑核与无损草稿瘦身报告** | [`English`](docs/surgical-v22-tuning-report.md) | [`docs/surgical-v22-tuning-report.zh-CN.md`](docs/surgical-v22-tuning-report.zh-CN.md) | [`繁體中文`](docs/surgical-v22-tuning-report.zh-TW.md) |
| **5. V2.3 Golden：运行期唤醒 12 专家 (`k=12`) 质量跃迁报告** | [`English`](docs/surgical-v23-upgrade-report.md) | [`docs/surgical-v23-upgrade-report.zh-CN.md`](docs/surgical-v23-upgrade-report.zh-CN.md) | [`繁體中文`](docs/surgical-v23-upgrade-report.zh-TW.md) |
| **6. V2.31 Golden：抓出 `O1` 算子写死 `k=8` 静默回退修复报告** | [`English`](docs/surgical-v231-tuning-report.md) | [`docs/surgical-v231-tuning-report.zh-CN.md`](docs/surgical-v231-tuning-report.zh-CN.md) | [`繁體中文`](docs/surgical-v231-tuning-report.zh-TW.md) |
| **7. 可选 26 张量 `BF16` 注意力无损嫁接层 (`splice/`)** | [`English`](splice/README.md) | [`splice/README.zh-CN.md`](splice/README.zh-CN.md) | [`繁體中文`](splice/README.zh-TW.md) |
| **8. Z3 形式化数学不变量证明通俗解读 (`I1..I7`)** | [`English`](tests/proofs/PROOF_SUMMARY.md) | [`tests/proofs/PROOF_SUMMARY.zh-CN.md`](tests/proofs/PROOF_SUMMARY.zh-CN.md) | [`繁體中文`](tests/proofs/PROOF_SUMMARY.zh-TW.md) |
| **9. 历史 Bug 回归锁 (`B1..B13`) 与 GPU 内存安全测试** | [`English`](tests/engine/README.md) | [`tests/engine/README.zh-CN.md`](tests/engine/README.zh-CN.md) | [`繁體中文`](tests/engine/README.zh-TW.md) |

---

## 仓库目录结构

```text
.
├── Dockerfile                         # 基于官方 vllm:qwen4 + 10 个手术补丁 + AOT 预编译 sm_121a 算子
├── LICENSE & NOTICE                   # Apache-2.0 许可证 + 贡献者与上游 Commit 级完整致谢清单
├── patches/                           # 10 个极简 vLLM 外科手术补丁 (0001..0011)
├── kernels/                           # 4 个原生 sm_121a CUDA/PTX 算子 + C11 O_DIRECT AIO + CuTeDSL 磁盘缓存
├── hooks/                             # 运行期自动挂载钩子 (qwen4_site_hooks.py) 与双缓冲环权重直读加载器
├── scripts/                           # launch.sh, stop.sh, gpu_lease.sh 及评测/审计/素材生成脚本
├── bench/                             # spark-llm-bench：50/50 速度标尺、KL 大脑显微镜、180 题真实工作审计
├── splice/                            # 可选零拷贝 26 张量 BF16 注意力覆盖层 (基于 yanauto Heretic 编辑基)
├── tests/
│   ├── proofs/                        # 25 项 Z3 + SymPy 形式化数学不变量证明 (I1..I7)
│   ├── engine/                        # B1..B13 历史 Bug 回归锁 + I8..I14 真机 GPU 模糊与越界检查
│   └── test_*.py                      # 70+ 项主机单元测试（评测器、splice、KL 探针与统计检验）
└── docs/                              # 中 / 繁 / 英三语完整演进路线图、运维指南与分代调优报告
```

## 开源许可 (`License`)
本项目采用 **Apache License 2.0**（[`LICENSE`](LICENSE)）开源发布。所有上游组件许可与致谢详见 [`NOTICE`](NOTICE)，仓库内不包含任何 AGPL 代码。
