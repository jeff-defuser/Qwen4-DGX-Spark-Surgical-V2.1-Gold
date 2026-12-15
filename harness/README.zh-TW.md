# 本地 `Qwen4-35B-A3B` 長週期智慧體調度組態 (`harness/`, `v0.5.1`)

<p align="center">
  <a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a> | <strong>繁體中文</strong>
</p>

> **完整壓測程式碼與原始實驗戰報：** [**`jeff-defuser/dgx-spark-agentic-harness` →**](https://github.com/jeff-defuser/dgx-spark-agentic-harness)（`1,419` 項長穩壓測與 8 組拉丁方對照實驗、`504K` 超長上下文破限測試、三端 `c=16` 並行風暴完整數據）

---

## 1. 為什麼有了 V2.31 推論引擎，還需要配套的調度組態 (`Harness`)

讓本地開源權重模型無人值守地連續工作幾小時，需要三層配合：**模型**（`Qwen4-35B-A3B-FP8`）、**客製化推論引擎**（`Surgical V2.31 Golden`）與 **外部調度組態 (`Harness`)**。

即便 V2.31 引擎在數值精度與記憶體管理上完全穩定，主流智慧體軟體（Pi、Hermes、Claude Code、Codex、Antigravity）的預設參數都是按「按量計費的雲端超大模型」設計的（例如滿 `50%` 上下文才壓縮、全程開啟高思考）。放到本地 `35B-A3B` 稀疏 MoE（`k=12`，每個詞僅喚醒約 `3B` 參數）上跑長週期繁重任務時，會遇到四個物理瓶頸：

1. **超長上下文下的注意力稀釋與心算誤差（`> 48K` Token）：** 在單代理破限測試中，我們停用 `bash` 強制單個 `Qwen4-35B-A3B` 工作階段連讀 `40` 份故障日誌，峰值上下文推到 **`504,117` Token**（`22` 輪 / `85` 次工具呼叫累計命中讀取 `603.8 萬` 快取 Token，耗時 `212s`）。**V2.31 引擎全程 `0` 報錯**，且 `23/23` 個故障節點 **100% 找對**，證明引擎與超長文本檢索都沒壞；但 `3B` 喚醒參數跨 `504K` 視窗心算累加 120 個整數時漏算了總和（`16,042` vs `26,831`）。改用本目錄的 `v0.5.1` 規則（強制寫程式運算 + `< 15K` 短視窗分批）處理同一批檔案，僅用 **`26s`（快 `8.1` 倍）**、峰值上下文 **`6,085` Token（縮小 `83` 倍）**，結果 **零誤差**。
2. **重複執行階段開高思考導致改壞程式碼（Over-Reasoning Code Churn）：** 實驗顯示，已經寫好輔助腳本後，如果在後續幾十批次裡繼續開啟高思考，模型會忍不住「最佳化」原本能用的腳本並引入新 Bug（遵守率掉到 `92.85%`）。把本地子代理拆成 **`high`（只佔約 `12%` 輪次，負責寫第一版 `< 90` 行腳本與除錯）** 與 **`off / none`（佔約 `88%` 輪次，關思考高速跑批次處理）** 後，遵守率回到 **`100.0%`**，同時省下 **`43%–90%` 輸出 Token**。
3. **同模型盲審的程式碼註解錨定效應（`v0.5.1` 強制先讀文件反錨定）：** 同一個工作階段自己審自己會順著原思路找藉口；即便新開空白工作階段做盲審，如果盲審員**先讀了工人程式碼裡的英文註解，後寫自己的驗算腳本**，也會被工人自創的過濾條件帶偏。`v0.5.1` 的盲審代理強制執行 **先讀文件反錨定順序（Spec-First Anti-Anchoring）**：必須先讀需求文件與原始樣本、寫出獨立驗算腳本，最後才讀工人程式碼，把工人註解一律視為待質疑的宣稱。
4. **零污染主對話：** `harness/pi/` 與 `harness/hermes/` 裡的所有檔案都不會改動你日常主對話的雲端旗艦模型預設組態，只在派發本地 `Qwen4-35B-A3B` 子代理或呼叫 `local-qwen-long-jobs` 技能時按需生效。

---

## 2. 實機實測表現彙整（單台 `DGX Spark GB10` + `Surgical V2.31 Golden`）

- **`3.8` 小時四賽道基線長跑與兩輪 `4×4` 拉丁方對照實驗（`1,419` 項任務、約 `9,500` 次工具呼叫，`c=4`）：** 原生工具呼叫 JSON 合法率 `100.0%`，混合思考 + 短視窗 + 盲審架構實現 `100.0%` 零違規，`0` 次 `O1 W8A16` 算子退回，全程 `0.0 MiB` Swap。
- **`34` 分鐘三端 `c=16` 同時滿載並行風暴（Pi `c=8` 八路並行 + 本機 Hermes 6 模組交叉 Bug 修復 + NAS Hermes `c=4` 四路並行）：** GB10 持續穩定在 `94%–96%` GPU 利用率，**最高溫度 `62 °C`**，**峰值功耗 `42.45 W`**，**最低剩餘可用記憶體 `22.3 GiB`**，**全程 `0.0 MiB` Swap**，`0` 次通訊或工具解析報錯；6 模組 Python 帳務程式碼一次通過 `7/7` 公開測試與 `3/3` 隱藏邊界測試；巢狀 `gzip+base64` 下毒資料稽核 100% 對齊真值。

---

## 3. 安裝步驟（不觸碰主模型組態）

### 方案 A —— Pi Coding Agent (`~/.pi/agent/`)

1. 將 [`pi/models.qwen4.snippet.json`](pi/models.qwen4.snippet.json) 合併進 `~/.pi/agent/models.json`（設定 `maxTokens: 32768`，並將 `off -> none`、`low -> low`、`high -> high`、`xhigh -> xhigh`，同時把 `minimal`/`medium`/`max` 設為 `null`，避免 `/v1/responses` 回傳 `HTTP 400`）。
2. 複製三個分角色子代理與按需調度技能：

```bash
mkdir -p ~/.pi/agent/agents ~/.pi/agent/skills/local-qwen-long-jobs
cp harness/pi/agents/worker-q4-*.md ~/.pi/agent/agents/
cp harness/pi/skills/local-qwen-long-jobs/SKILL.md ~/.pi/agent/skills/local-qwen-long-jobs/SKILL.md
```

*（如果你在 `models.json` 裡的 provider 名稱不是 `local-spark`，請把 `worker-q4-*.md` 裡的 `local-spark/Qwen4-35B-A3B` 替換成 `<你的provider名>/Qwen4-35B-A3B`。）*

### 方案 B —— Hermes Agent（本機工作站或遠端/NAS Docker 容器）

1. 將 [`hermes/config.model_map.snippet.yaml`](hermes/config.model_map.snippet.yaml) 合併進 `~/.hermes/config.yaml`（或容器內 `/opt/data/config.yaml`）。關鍵組態項：
   - `local-exec`（`reasoning_effort: none`）排在 `local`（`reasoning_effort: high`）前面，符合 `advanced-delegation:model-routing` 從快/省到強的路由順序。
   - `delegation.oneshot_max_children: 64`，解除 Hermes 在排程任務（`cronjob`）與單次指令（`--oneshot`）下預設最多只允許派發 `2` 個子代理的限制。
2. 複製按需技能並檢查路由表：

```bash
mkdir -p ~/.hermes/skills/autonomous-ai-agents/local-qwen-long-jobs
cp harness/hermes/skills/local-qwen-long-jobs/SKILL.md \
   ~/.hermes/skills/autonomous-ai-agents/local-qwen-long-jobs/SKILL.md
hermes delegation config --show
```

---

## 4. 目錄結構

```text
harness/
├── README.md / README.zh-CN.md / README.zh-TW.md   # 英 / 簡 / 繁三語 v0.5.1 使用說明
├── pi/
│   ├── models.qwen4.snippet.json                   # /v1/responses 介面與 thinkingLevelMap 組態片段
│   ├── agents/
│   │   ├── worker-q4-high.md                       # 階段 1：寫 <90 行短腳本與除錯 (thinking: high)
│   │   ├── worker-q4-judge.md                      # 階段 2：強制先讀文件的唯讀盲審代理 (Spec-First)
│   │   └── worker-q4-exec.md                       # 階段 3：關思考短上下文高速執行代理 (thinking: off)
│   └── skills/local-qwen-long-jobs/SKILL.md        # Pi 主模型四步分批派活技能
└── hermes/
    ├── config.model_map.snippet.yaml               # local-exec (none) + local (high) + oneshot_max_children: 64
    └── skills/local-qwen-long-jobs/SKILL.md        # Hermes 主模型四步派活技能與子代理硬規則片段
```
