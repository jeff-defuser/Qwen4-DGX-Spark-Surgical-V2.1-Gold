# 本地 `Qwen4-35B-A3B` 长周期智能体调度配置 (`harness/`, `v0.5.1`)

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong> | <a href="README.zh-TW.md">繁體中文</a>
</p>

> **完整压测代码与原始实验战报：** [**`jeff-defuser/dgx-spark-agentic-harness` →**](https://github.com/jeff-defuser/dgx-spark-agentic-harness)（`1,419` 项长稳压测与 8 组拉丁方对照实验、`504K` 超长上下文破限测试、三端 `c=16` 并发风暴完整数据）

---

## 1. 为什么有了 V2.31 推理引擎，还需要配套的调度配置 (`Harness`)

让本地开源权重模型无人值守地连续工作几小时，需要三层配合：**模型**（`Qwen4-35B-A3B-FP8`）、**定制推理引擎**（`Surgical V2.31 Golden`）和 **外部调度配置 (`Harness`)**。

即便 V2.31 引擎在数值精度和内存管理上完全稳定，主流智能体软件（Pi、Hermes、Claude Code、Codex、Antigravity）的默认参数都是按“按量计费的云端超大模型”设计的（例如满 `50%` 上下文才压缩、全程开启高思考）。放到本地 `35B-A3B` 稀疏 MoE（`k=12`，每个词仅激活约 `3B` 参数）上跑长周期脏活时，会遇到四个物理瓶颈：

1. **超长上下文下的注意力稀释与心算误差（`> 48K` Token）：** 在单代理破限测试中，我们禁用 `bash` 强制单个 `Qwen4-35B-A3B` 会话连读 `40` 份故障日志，峰值上下文推到 **`504,117` Token**（`22` 轮 / `85` 次工具调用累计命中读取 `603.8 万` 缓存 Token，耗时 `212s`）。**V2.31 引擎全程 `0` 报错**，且 `23/23` 个故障节点 **100% 找对**，证明引擎和超长文本检索都没坏；但 `3B` 活跃参数跨 `504K` 窗口心算累加 120 个整数时漏算了总和（`16,042` vs `26,831`）。改用本目录的 `v0.5.1` 规则（强制写代码计算 + `< 15K` 短窗口分批）处理同一批文件，仅用 **`26s`（快 `8.1` 倍）**、峰值上下文 **`6,085` Token（缩小 `83` 倍）**，结果 **零误差**。
2. **重复执行阶段开高思考导致改坏代码（Over-Reasoning Code Churn）：** 实验表明，已经写好辅助脚本后，如果在后续几十批次里继续开启高思考，模型会忍不住“优化”原本能用的脚本并引入新 Bug（遵守率掉到 `92.85%`）。把本地子代理拆成 **`high`（只占约 `12%` 轮次，负责写第一版 `< 90` 行脚本和排错）** 与 **`off / none`（占约 `88%` 轮次，关思考高速跑批处理）** 后，遵守率回到 **`100.0%`**，同时省下 **`43%–90%` 输出 Token**。
3. **同模型盲审的代码注释锚定效应（`v0.5.1` 强制先读文档反锚定）：** 同一个会话自己审自己会顺着原思路找借口；即便新开空白会话做盲审，如果盲审员**先读了工人代码里的英文注释，后写自己的验算脚本**，也会被工人脑补的过滤条件带偏。`v0.5.1` 的盲审代理强制执行 **先读文档反锚定顺序（Spec-First Anti-Anchoring）**：必须先读需求文档和原始样本、写出独立验算脚本，最后才读工人代码，把工人注释一律视为待质疑的宣称。
4. **零污染主会话：** `harness/pi/` 和 `harness/hermes/` 里的所有文件都不会改动你日常主会话的云端旗舰模型默认配置，只在派发本地 `Qwen4-35B-A3B` 子代理或调用 `local-qwen-long-jobs` 技能时按需生效。

---

## 2. 真机实测表现汇总（单台 `DGX Spark GB10` + `Surgical V2.31 Golden`）

- **`3.8` 小时四赛道基线长跑与两轮 `4×4` 拉丁方对照实验（`1,419` 项任务、约 `9,500` 次工具调用，`c=4`）：** 原生工具调用 JSON 合法率 `100.0%`，混合思考 + 短窗口 + 盲审架构实现 `100.0%` 零违规，`0` 次 `O1 W8A16` 算子回退，全程 `0.0 MiB` Swap。
- **`34` 分钟三端 `c=16` 同时满载并发风暴（Pi `c=8` 八路并发 + 本地 Hermes 6 模块交叉 Bug 修复 + NAS Hermes `c=4` 四路并发）：** GB10 持续稳定在 `94%–96%` GPU 利用率，**最高温度 `62 °C`**，**峰值功耗 `42.45 W`**，**最低剩余可用内存 `22.3 GiB`**，**全程 `0.0 MiB` Swap**，`0` 次通信或工具解析报错；6 模块 Python 账务代码一次通过 `7/7` 公开测试与 `3/3` 隐藏边界测试；嵌套 `gzip+base64` 下毒数据审计 100% 对齐真值。

---

## 3. 安装步骤（不触碰主模型配置）

### 方案 A —— Pi Coding Agent (`~/.pi/agent/`)

1. 将 [`pi/models.qwen4.snippet.json`](pi/models.qwen4.snippet.json) 合并进 `~/.pi/agent/models.json`（设置 `maxTokens: 32768`，并将 `off -> none`、`low -> low`、`high -> high`、`xhigh -> xhigh`，同时把 `minimal`/`medium`/`max` 设为 `null`，避免 `/v1/responses` 返回 `HTTP 400`）。
2. 复制三个分角色子代理和按需调度技能：

```bash
mkdir -p ~/.pi/agent/agents ~/.pi/agent/skills/local-qwen-long-jobs
cp harness/pi/agents/worker-q4-*.md ~/.pi/agent/agents/
cp harness/pi/skills/local-qwen-long-jobs/SKILL.md ~/.pi/agent/skills/local-qwen-long-jobs/SKILL.md
```

*（如果你在 `models.json` 里的 provider 名称不是 `local-spark`，请把 `worker-q4-*.md` 里的 `local-spark/Qwen4-35B-A3B` 替换成 `<你的provider名>/Qwen4-35B-A3B`。）*

### 方案 B —— Hermes Agent（本地工作站或远程/NAS Docker 容器）

1. 将 [`hermes/config.model_map.snippet.yaml`](hermes/config.model_map.snippet.yaml) 合并进 `~/.hermes/config.yaml`（或容器内 `/opt/data/config.yaml`）。关键配置项：
   - `local-exec`（`reasoning_effort: none`）排在 `local`（`reasoning_effort: high`）前面，符合 `advanced-delegation:model-routing` 从快/省到强的路由顺序。
   - `delegation.oneshot_max_children: 64`，解除 Hermes 在定时任务（`cronjob`）与单次命令（`--oneshot`）下默认最多只允许派发 `2` 个子代理的限制。
2. 复制按需技能并检查路由表：

```bash
mkdir -p ~/.hermes/skills/autonomous-ai-agents/local-qwen-long-jobs
cp harness/hermes/skills/local-qwen-long-jobs/SKILL.md \
   ~/.hermes/skills/autonomous-ai-agents/local-qwen-long-jobs/SKILL.md
hermes delegation config --show
```

---

## 4. 目录结构

```text
harness/
├── README.md / README.zh-CN.md / README.zh-TW.md   # 中 / 繁 / 英三语 v0.5.1 使用说明
├── pi/
│   ├── models.qwen4.snippet.json                   # /v1/responses 接口与 thinkingLevelMap 配置片段
│   ├── agents/
│   │   ├── worker-q4-high.md                       # 阶段 1：写 <90 行短脚本与排错 (thinking: high)
│   │   ├── worker-q4-judge.md                      # 阶段 2：强制先读文档的只读盲审代理 (Spec-First)
│   │   └── worker-q4-exec.md                       # 阶段 3：关思考短上下文高速执行代理 (thinking: off)
│   └── skills/local-qwen-long-jobs/SKILL.md        # Pi 主模型四步分批派活技能
└── hermes/
    ├── config.model_map.snippet.yaml               # local-exec (none) + local (high) + oneshot_max_children: 64
    └── skills/local-qwen-long-jobs/SKILL.md        # Hermes 主模型四步派活技能与子代理硬规则片段
```
