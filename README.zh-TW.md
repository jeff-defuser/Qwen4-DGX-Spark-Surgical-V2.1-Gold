# Qwen4 DGX Spark Surgical V2.31 Golden

<p align="center">
  <a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a> | <strong>繁體中文</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-Surgical%20V2.31%20Golden-goldenrod.svg" alt="Version: Surgical V2.31 Golden">
  <img src="https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: NVIDIA DGX Spark GB10">
  <img src="https://img.shields.io/badge/Model-Qwen4--35B--A3B--FP8-purple.svg" alt="Model: Qwen4-35B-A3B-FP8">
  <img src="https://img.shields.io/badge/Context-1M%20Tokens%20(10%2C000%20Pages)-orange.svg" alt="Context: 1M Tokens">
</p>

**面向單台 NVIDIA DGX Spark（`GB10`，128 GB 統一記憶體 `Unified Memory`）的「品質優先 (`Quality-First`)」客製化推論引擎 (`Custom Inference Engine`) —— 同時也是一份平實的工程記錄：記錄一位沒有程式設計背景的普通人如何從寫俄羅斯方塊小遊戲起步，一步步從第一性原理 (`First Principles`) 出發，建構出一套經過數學形式化驗證的本地推論服務。**

已在兩台同組態 DGX Spark 主機上完成長期運行與對照驗證：**ASUS Ascent GX10**（日常主力生產機）與 **MSI EdgeXpert**（平行實驗機）。

**貢獻者 (`Contributors`)：** **[Jeff (`@jeff-defuser`)](https://github.com/jeff-defuser)** · **Gemini Neon** *（AI 聯合工程師）* · **Gemini Carbon** *（AI 程式碼審查）*

> **推薦先閱讀完整演進記錄：** [**從原版 Stock vLLM 到 Surgical V2.31 —— 第一性原理演進路線圖 →**](docs/roadmap-v1-to-v231.zh-TW.md)

---

## 為什麼整理這個儲存庫

這是我人生中第一個正式的 GitHub 工程儲存庫 (`Repository`)。公開這套程式碼與文件，主要有兩個目的：

1. **給擁有 NVIDIA DGX Spark 的朋友直接部署使用：** 你可以直接用它部署一套穩定支援 **100 萬詞元上下文 (`1M Token Context`，約一萬頁文本)** 與圖文/PDF/影片多模態 (`Multimodal`) 的 [`Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 本地服務。它比官方預設 `vLLM` **快近 2 倍**、對話記憶容量 (`KV Cache Capacity`) **擴大至 3 倍**（約 `396 萬` tokens，**零磁碟交換 `0 Swap`**），並且在 180 道日常寫作與智慧體 (`Agent`) 測試題上的**綜合準確率高於官方預設組態**（`85.56%` vs `81.67%`）。
2. **給自己留一份可回溯的工程記錄：** 完整記下從 `V1` 到 `V2.31` 每一步遇到了什麼問題、為什麼那樣思考、借用了哪些開源成果、做錯了哪些嘗試。全部採用沒有資訊工程、高等數學或大型語言模型底層背景也能讀懂的平實語言寫成（關鍵技術詞彙皆保留中英對照），方便幾個月或幾年後回頭翻閱時，還能清楚記得每一步的來龍去脈。

### 從照搬現成專案，到親手建構自己的工具與引擎

幾個月前，我幾乎沒有任何電腦科學、數學或 LLM 系統背景，只是剛開始用 AI 輔助寫程式 (`Vibe Coding`) 做過一個迷你俄羅斯方塊小遊戲。

剛拿到 DGX Spark 接觸本地大模型 (`Local AI`) 時，我完全不懂底層原理，只是去 GitHub 下載 **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)** 開源的推論引擎（`TensorFold`）和監控面板（`sparkDash`），照著說明執行腳本。**這裡特別感謝 [Mia's AI Lab](https://x.com/MiaAI_lab)** —— 對當時的我而言，Mia 就像引路的導師與燈塔 (`Lighthouse`)，讓我第一次看到這台安靜的小型桌面主機在本地運行大模型的潛力。

後來，隨著使用深入，我開始想弄明白為什麼不同引擎速度差距這麼大、記憶體到底花在了哪裡、加速之後回答品質有沒有受損。順著這些問題一步步摸索，慢慢做出了兩樣屬於自己的東西：
- 寫了一套零外部相依、採用經典 NeXTSTEP 工作站介面的叢集監控面板：**[`jeff-defuser/dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**。
- 建立了雙機對照測試工具（`spark-llm-bench`），並與 AI 工程夥伴（**Gemini Neon** 與 **Gemini Carbon**）一起，從底層逐步改進出了這套客製化推論引擎。

把這個過程寫下來不是為了炫耀，也不是為了去社群平台上比拼「誰的每秒生成字數 (`tok/s`) 截圖更高」。如果脫離了真實的使用場景——例如超長文件閱讀、嚴格 JSON 格式的子代理 (`Subagent`) 呼叫、圖表/PDF/影片理解，以及長時間不寫入磁碟交換分區 (`Swap`)——單看一個孤立的 `tok/s` 數字沒有任何意義。我們的原則很簡單：**始終把輸出品質 (`Quality`) 放在第一位，同時尊重硬體物理規律、坦誠學習開源社群的經驗，去換取真實工作場景下的效能提升。**

---

## 閱讀前的基礎背景：決定這套引擎設計的 5 個物理事實

不需要專業背景，只要了解以下 **5 個基本事實**，就能理解本專案絕大多數改動的原因：

1. **統一記憶體 (`Unified Memory` —— CPU 和 GPU 共用同一塊 128 GB 記憶體)：**
   傳統雲端伺服器顯示卡（如 H100）有兩塊物理分離的記憶體：CPU 主機記憶體 (`Host RAM`) 與高速 GPU 顯示記憶體 (`VRAM`)。而 DGX Spark (`GB10`) 讓 CPU 與 GPU **共用同一塊 128 GB 實體記憶體**。許多面向雲端伺服器開發的軟體預設會開啟「將部分資料從 GPU 卸載到 CPU 記憶體 (`CPU Offload`) 以節省顯存」——這在統一記憶體機器上，相當於**在同一塊記憶體裡把同一份資料存了兩遍**，平白浪費了十幾 GB 容量。
2. **記憶體頻寬限制 (`Memory-Bandwidth Bound`, `273 GB/s` —— 運算很快，但資料搬運通道較窄)：**
   GB10 晶片的數學運算能力很強，但把模型權重參數 (`Model Weights`) 從記憶體傳輸到運算核心的通道頻寬只有 `273 GB/s`（雲端或大型工作站顯示卡通常在 `1,800–3,350+ GB/s`）。在個人使用或 1 到 8 個智慧體並行時，晶片 **約 90% 的時間都在等待權重資料從記憶體搬運進來**，而不是在做乘法運算。減少不必要的資料搬運與格式轉換，就能直接提升生成速度。
3. **混合專家架構 (`MoE, Mixture of Experts` —— 256 個小型專家模組，每次只啟用其中幾個)：**
   `Qwen4-35B-A3B` 總共有 350 億參數，但它的 40 層網路中，每一層都由 **256 個小型路由專家 (`Routed Experts`)** 組成。預設組態下，每生成一個詞，路由器 (`Router`) 只挑選其中 **8 個專家**參與運算（實際喚醒約 30 億參數，即 `A3B`）。在後續的 V2.3 版本中我們發現：在執行期改為每次啟用 **12 個專家**，模型在複雜約束與寫程式任務上的表現會有明顯提升。
4. **推測解碼 / 草稿模型 (`Speculative Decoding / DFlash2 Drafter` —— 小模型先猜 7 個詞，大模型一次核驗)：**
   如果每生成 **1 個詞**都要把幾十億參數從記憶體搬運一遍，頻寬利用率很低。為此可以搭配一個只有 `0.8 GB` 的 5 層輕量草稿模型 (`DFlash2`)，讓它先快速往後猜測 **7 個候選詞**，再由 350 億參數的主模型**只讀取一次權重就同時核驗這 7 個詞**。這樣既能讓生成速度接近翻倍，又因為每個詞都經過主模型嚴格核對，輸出品質 **100% 不打折扣**。
5. **為什麼要撰寫原生 GPU 算子 (`Native CUDA / C++ / PTX Kernels`)？非程式設計師為什麼也能做到？**
   高階 Python 框架為了相容各類顯示卡（尤其是雲端大顯卡），往往把運算拆成很多通用小步驟，每一步都要反覆讀寫主記憶體。而針對 GB10 晶片指令集 (`sm_121a`) 撰寫的原生 `CUDA / PTX` 算子 (`Kernel`)，可以把多個步驟合併在一次記憶體讀取中完成，並合理安排晶片上共享記憶體 (`Shared Memory`) 的存取順序，避免平行執行緒互相等待。過去撰寫無暫存器溢位 (`Zero Register Spills`) 的底層 GPU 程式碼需要多年系統開發經驗；現在，只要使用者能從第一性原理釐清問題、建好嚴格的驗證基準，配合 **Gemini Neon** 這樣的 AI 工程夥伴，普通人也完全可以完成底層算子的客製化與驗證。

---

## 從原版 vLLM 到 Surgical V2.31 的演進過程

這套引擎的每一次迭代，都是因為在實際使用中遇到了瓶頸，隨後參考開源社群或學術論文的思路，在雙機測試基準上驗證，保留有效的方法、捨棄無效的嘗試。以下是整個過程的簡要脈絡*（包含每次失敗實驗與詳細數據的十章完整記錄，請閱讀：**[`docs/roadmap-v1-to-v231.zh-TW.md`](docs/roadmap-v1-to-v231.zh-TW.md)**）*：

**V1 之前 —— 先校準測試標尺，再調校官方參數。** 在修改任何程式碼之前，我們先用兩台相同組態的 DGX Spark 建立了對照測試環境（保持主力機 ASUS GX10 穩定不動，所有實驗在 MSI EdgeXpert 上進行），透過零溫度貪婪解碼雜湊校驗 (`SHA-256`) 將雙機量測誤差控制在 `±1.8%` 以內。起初執行官方預設 `vLLM` 時，單使用者生成速度只有 `~36–37 tok/s`；但同一天在同一台機器上測試 MiaAI Lab 的 `TensorFold` 卻快得多——這說明瓶頸不在 GB10 硬體，而在預設軟體組態。我們在不改一行原始碼的前提下，用官方參數修正了四項雲端預設假設：關閉在統一記憶體中重複佔空間的 CPU 卸載（直接節省 `13.5 GiB` 記憶體）、提高長文本單批處理上限、切換適合小並行的專家運算後端 (`W8A16`)，以及調整內建多詞預測步數，整體效能提升了 `+42.5%`。到這一步，純靠官方啟動參數已達到上限。

**Surgical V1 —— 跨引擎移植草稿模型，並轉向真實場景壓力測試。** 為什麼 `TensorFold` 在長文本生成上依然快一倍？因為它使用了獨立的 5 層輕量草稿模型（`RadixArk` 開源的 `DFlash2`）一次向後猜測 7 個詞；而另一方面，`vLLM` 具備更完善的多並行排程與原生影片輸入支援。於是我們做了第一次原始碼級改造：結合上游社群修補檔，將 `TensorFold` 採用的 `DFlash2` 推測解碼機制移植到 `vLLM` 中，並增加了依並行請求數自動調整猜測長度的動態機制（`7 → 4 → 3` 詞），避免多智慧體同時請求時發生核驗擁塞；同時我們也從一次失敗嘗試中確認，草稿模型自身的記憶快取 (`KV Cache`) 必須保持 `BF16` 精度而不能壓縮為 `FP8`。這套改造使 8K 文件生成速度翻倍至 `112 tok/s`，多輪對話熱快取回應延遲從 `536 ms` 降至 `147 ms`。隨後，我們不再關注短提示詞下的單純 `tok/s` 跑分，而是改用 **100 萬詞元（約一萬頁文本）全多模態綜合壓力測試**。透過在每 `1,024` 詞的記憶體區塊中緊湊保存 4 個 Mamba 狀態檢查點，並結合 `yanauto` Heretic 方案透過檔案硬連結 (`Hardlinks`) 建構了僅修改 26 個 `BF16` 張量的無損覆蓋層（`splice/`），Surgical V1 在 **零磁碟交換 (`0 Swap`)** 的前提下穩定通過了百萬上下文、PDF 與原生影片測試，而同期對比的其他方案在 90 萬至 100 萬上下文時出現了記憶體耗盡或逾時。

**Surgical V2 —— 借鏡開源社群方案、撰寫原生 GPU 算子與精簡程式碼。** 通過百萬上下文測試後，系統剩餘可用記憶體仍然偏緊，且容器重啟預熱需要近 5 分鐘。參考開源社群 [`sfxnz`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark) 發佈的 DGX Spark 最佳化方案後，我們解決了兩個核心開銷：Qwen4 的 33 個權重分片檔案中，有 9 個檔案完全是第 1 層的靜態詞組查找表 (`PLE`)。利用繞過作業系統頁面快取的直接磁碟非同步讀取技術 (`O_DIRECT Linux AIO`)，引擎在啟動時直接跳過這 9 個分片不佔記憶體，執行期按需從 NVMe 固態硬碟亞毫秒級讀取所需條目；同時我們針對 GB10 (`sm_121a`) 編譯了原生 CUDA/PTX 算子，並將啟動期的預編譯算子持久化到磁碟。這使系統釋放出約 `20 GiB` 記憶體，對話記憶容量擴大到 `412 萬` tokens，熱重啟時間縮短至 `65 秒`，平均運行耗電僅約 `30 瓦`。接著，受 **[Poteto (`@poteto`)](https://github.com/poteto)** 工程提示詞理念（*精簡一半程式碼、提升效率，並將歷史 Bug 固化為測試*）啟發，我們清理了 **`63.8%`** 的早期冗餘實驗程式碼，將此前遇到過的 13 個典型 Bug (`B1..B13`) 寫成回歸測試，並使用微軟 `Z3` 定理證明器對 7 項底層記憶體對齊與數值轉換規則完成了形式化數學證明。

**Surgical V2.1 Gold —— 關鍵取捨：為了輸出品質主動放棄部分字速。** V2 預設組態下的平均生成速度達到了 `95 tok/s`。但在將它部署到主力機 ASUS GX10 之前，我定下了一條明確標準：不用奧數或競賽題評估，只測試我日常真正依賴的兩類任務——**中英雙語日常寫作閱讀**，以及**作為 Gemini Neon 本地子代理 (`Subagent`) 時的嚴格 JSON 擷取與多條件指令遵循**——只要輸出品質有退化，寧可降低速度。我們為此撰寫了逐詞比對機率分佈的「KL 散度顯微鏡」(`KL-Divergence Microscope`) 和 180 題實測套件，結果發現：V2 中將 160 層稠密主幹網路壓縮為 8 位元精度的加速項（`T2-1`）會導致子代理任務出現 3 例事實與嚴格 JSON 格式錯誤（例如在要求純 JSON 輸出時多輸出了 `# Reasoning` 標題）。因此我們在預設組態中**關閉了 `T2-1`**（`knob_c`），主動將平均字速從 `95` 調回 `83 tok/s`，使上述事實與格式回歸錯誤 **降至 0**——同時仍保持官方原版 **2 倍的生成速度**與 **3 倍的對話記憶容量**。

**Surgical V2.2、V2.3 與 V2.31 Golden —— 全晶片視角、執行期增加啟用專家與程式碼審查修復。** 確立品質基線後，來自開源社群的新思路繼續帶來改進。在 **V2.2**（參考 [`Djordje-Stojanovic`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune) 的實驗）中，我們檢查了 GB10 的 CPU 執行緒排程，發現 Linux 預設將引擎核心執行緒分配到了 10 顆 `2.81 GHz` 的省電核上；將容器綁定至 10 顆 `3.90 GHz` 的 `Cortex-X925` 效能核，並對**僅負責猜詞的 5 層草稿模型**進行載入期量化壓縮（不影響 35B 主模型核驗精度，輸出 100% 位元級一致），追回了 `+6.6%` 至 `+15.2%` 的解碼速度並多釋放出 `+1.73 GiB` 可用記憶體。在 **V2.3** 中，結合 EMNLP 2026 論文（Ebing & Glavaš）與開源開發者 [`namastex888`](https://github.com/sgl-project/sglang/issues/57122) 的實驗，我們在 `273 GB/s` 統一記憶體上對比了執行期每詞啟用 `8`、`12`、`16` 個專家的效果：`16` 個專家因記憶體頻寬開銷過大導致速度與寫程式表現雙雙下降，而 **`12` 個專家（`k=12` plain）** 取得了理想平衡——180 題綜合準確率從 `81.11%` 提升至 **`85.56%`**（超過官方原版，其中嚴格子代理任務提升 **`+14%`**），同時由於單步表徵更充分，模型在 `<think>` 推理中的反覆猶豫減少了 `-19%`，完成 24 道推理測試的實際總耗時反而**縮短了 `7.4%`**。最後在 **V2.31** 中，**Gemini Carbon** 在上線後程式碼審查時發現，早先撰寫的 `O1` 原生 CUDA 算子在 C++ 中寫死了 `8` 專家校驗，導致 `k=12` 下自動捕獲例外並靜默退回到了較慢的通用 Triton 算子。我們將 `O1` 擴充為支援 `1..16` 動態專家數並涵蓋多詞草稿核驗批次（`MAX_M=20`），在保持輸出逐字完全一致的前提下，追回了 **`+21.5%` 的 8K 解碼速度**與 **`+27.7%` 的長篇散文生成速度**。

---

## 實測數據對比（`1× NVIDIA DGX Spark GB10`）

在相同的 GB10 硬體（鎖定 `1,989 MHz` 時脈）與 **`1,048,576`（1M 上下文）** 組態下，將官方 `vllm/vllm-openai:qwen4` 與各版本引擎進行同台對比（包含 `spark-bench` 效能測試與 **180 題日常及子代理自動品質審計**）：

| 核心實測指標 | 官方原版 Stock vLLM (`k=8`) | Surgical V2.1 Gold (`k=8`) | Surgical V2.2 Golden (`k=8`) | Surgical V2.3 (`k=12`) | **Surgical V2.31 Golden (`k=12`，目前預設)** |
|---|---:|---:|---:|---:|---:|
| **180 題真實任務總通過率** | `147/180 (81.67%)` | `146/180 (81.11%)` | `146/180 (81.11%)` | **`154/180 (85.56%)`** | **`154/180 (85.56%)`** *(位元級一致)* |
| **子代理 JSON 與嚴格約束遵循 (`N=50`)** | `29/50 (58.0%)` | `28/50 (56.0%)` | `28/50 (56.0%)` | **`35/50 (70.0%)`** | **`35/50 (70.0%)`** (**`+14.0 pp`**) |
| **20K–164K 長文件事實追蹤 (`N=45`)** | `43/45 (95.6%)` | `43/45 (95.6%)` | `43/45 (95.6%)` | **`44/45 (97.8%)`** | **`44/45 (97.8%)`** |
| **完成 180 題的累計總耗時** | `2,295.3 秒` | `1,231.8 秒` | `~1,231.8 秒` | `1,306.0 秒` | **`≤1,306.0 秒`**（為官方原版的 **`1.76 倍+`** 速度） |
| **單使用者短文本生成速度 (`c=1 Decode`)** | `~36–41 tok/s` | `64.02 tok/s` | **`68.22 tok/s`** | `56.52 tok/s` | **`58.75 tok/s`**（較 V2.3 `+3.9%`） |
| **單使用者 ~8K 長文本生成速度 (`c=1 Decode`)** | `~47 tok/s` | `64.42 tok/s` | **`74.18 tok/s`** | `44.84 tok/s` | **`54.50 tok/s`**（較 V2.3 **`+21.5%`**） |
| **4 / 8 智慧體並行總吞吐 (`c=4 / c=8`)** | `74.8 / 97.9 tok/s` | `118.5 / 158.6 tok/s` | **`118.6 / 160.5 tok/s`** | `109.3 / 139.3 tok/s` | **`110.5 / 142.0 tok/s`** |
| **GPU 對話記憶池容量 (`@ 1M` 上下文)** | `128 萬 tokens` | `396 萬 tokens` | **`396 萬 tokens`** | `396 萬 tokens` | **`396 萬 tokens`（原版的 `3.08 倍`）** |
| **負載下最低可用記憶體 / Swap 增長** | `16.6 GiB / +1,210 MiB` | `22.6 GiB / 0.0 MiB` | **`24.3 GiB / 0.0 MiB`** | `23.5 GiB / 0.0 MiB` | **`23.8 GiB / 0.0 MiB`（零 Swap）** |

### 為什麼預設選用每秒字速略低的 V2.31 (`k=12`)，而不是字速更高的 V2.2 (`k=8`)？

單看每秒生成字數，V2.2（`68.2 tok/s`）高於 V2.31（`58.8 tok/s`）。我們將 `k=12` 設為預設組態，主要基於三點實際考量：

1. **一次答對，比更快地答錯後重試更省時間：** 每個詞啟用 12 個專家（路由專家容量增加 `+50%`）後，子代理嚴格格式與分類準確率提升了 **`+14 個百分點`**（`56% → 70%`），24 題寫程式/數學/工具呼叫測試從 `20/24` 提升到 **`24/24 (100%)`**。在實際 Agent 工作流程中，減少一次工具呼叫格式錯誤，就能省掉整輪重試的開銷。
2. **思考過程更精煉，抵消了大部分頻寬成本：** 單步專家資訊更充足後，模型在 `<think>` 階段的無效反覆明顯減少（24 題推理測試的平均輸出長度縮短 **`-19%`**，雖然每秒字速略低，**實際完成全部題目的總時間反而比 V2.2 短 `7.4%`**）。在全部 45 道真實 20K–164K 長文件測試中，V2.3/V2.31 平均解碼速度為 `72.4 tok/s`，與 V2.2 的 `75.5 tok/s` **僅相差 `4.1%`**。
3. **同一映像檔內隨時切換：** 兩種組態共用同一個容器映像檔。日常推理與 Agent 任務可保持預設 `k=12`；需要最高原始吞吐率時，啟動時傳入 `NUM_EXPERTS_PER_TOK=8` 即可切回 V2.2 模式。

---

## 快速開始（5 步完成部署）

### 1. 環境需求
- **硬體：** 1 台 NVIDIA DGX Spark（`GB10 / sm_121a`，128 GB 統一記憶體 `Unified Memory`），如 ASUS Ascent GX10、MSI EdgeXpert 或 NVIDIA DGX Spark 官方版。
- **軟體：** Ubuntu Linux、Docker、NVIDIA Container Toolkit（`--gpus all`）、CUDA 13.x 驅動程式（`580+`）及 `huggingface-cli`。
- **磁碟空間：** 主模型 `Qwen4-35B-A3B-FP8` 約 `35 GB` + 草稿模型 `DFlash2` 約 `0.8 GB`。

### 2. 下載主模型與草稿模型權重（皆為 Apache-2.0 授權）
```bash
export MODELS_DIR="${HOME}/models"
mkdir -p "${MODELS_DIR}"

# 35B FP8 主模型權重（約 35 GB）
huggingface-cli download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-FP8"

# 5 層輕量 DFlash2 草稿模型權重（約 0.8 GB）
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-Dflash2"
```

### 3. 建置 Surgical V2.31 Golden 容器映像檔 (`Docker Image`)
基於官方 `vllm/vllm-openai:qwen4`，套用 10 個修補檔（`0001..0011`），預先編譯 (`AOT Compile`) 全部 4 個 GB10 `sm_121a` 原生 CUDA 算子與 C11 `O_DIRECT` 讀取函式庫，並執行建置期校驗：
```bash
git clone https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden.git
cd Qwen4-DGX-Spark-Surgical-V2.31-Golden

docker build -t qwen4-surgical-v2.31:golden .
```

### 4. 啟動服務
```bash
# 預設啟動：Surgical V2.31 Golden（品質優先 k=12 專家、1M 上下文、原生 sm_121a 算子、效能核綁定）
MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# 可選：切換至 V2.2 高吞吐模式（k=8 專家）—— 無需重新建置映像檔
NUM_EXPERTS_PER_TOK=8 MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# 停止服務（等待進行中的請求結束並釋放 GPU 鎖）
./scripts/stop.sh
```

> **首次啟動說明：** 第一次啟動時，引擎會編譯 54 個底層 GPU 預熱模組並快取至 `~/.cache/qwen4-surgical-v2-jit/cutedsl`（首次約需 4–5 分鐘）。之後的每次重啟會直接載入磁碟快取，**約 65 秒即可就緒**。

### 5. 測試 API 介面
```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "請用三句話通俗解釋什麼是統一記憶體（Unified Memory）。"}],
    "reasoning_effort": "high",
    "max_tokens": 256
  }'
```

> **重要組態注意事項 —— `reasoning_effort`（推理強度）設定範圍：**  
> Qwen4 僅接受 **`none`**（或 `off`）、**`low`**、**`high`** *（推薦預設）*、**`xhigh`**。  
> **傳入 `medium`、`minimal` 或 `max` 會直接回傳 `HTTP 400` 錯誤。** 許多客戶端工具預設會送出 `medium`，串接前請務必將其改為 `high` 或 `low`（詳見 [`docs/operations-guide.zh-TW.md`](docs/operations-guide.zh-TW.md)）。

---

## 常用執行期參數說明 (`scripts/launch.sh`)

各項最佳化皆透過獨立的環境變數控制，便於依需求調整或自行進行 A/B 對照測試：

| 環境變數 (`Env Variable`) | V2.31 預設值 | 功能說明 |
|---|---:|---|
| `NUM_EXPERTS_PER_TOK` | `12` | **每詞啟用的專家數量：** `12` 為 V2.31 品質優先預設模式；設為 `8` 可切回 V2.2 最高字速模式。 |
| `QWEN4_O1_MOE_W8A16` / `QWEN4_O1_MAX_M` | `1` / `20` | **原生 GB10 MoE 解碼算子 (`O1`，支援 `1..16` 專家)：** 加速 1–4 並行及 7 詞草稿批次核驗（`M ≤ 20`）。 |
| `CPUSET_CPUS` | `5-9,15-19` | **CPU 效能核綁定 (`CPU Pinning`)：** 將容器執行緒固定在 10 顆 `3.90 GHz` Cortex-X925 效能核上，避開 `2.81 GHz` 省電核。 |
| `DRAFT_QUANT_CONFIG` | `mlp/fc: nvfp4, attn: fp8` | **主模型無損的草稿模型線上量化：** 僅壓縮 5 層草稿模型權重，降低草稿延遲並多釋放 `1.73 GiB` 記憶體，不改變 35B 主模型輸出。 |
| `QWEN4_T21_HYBRID_DENSE` | `""` *(關閉)* | **品質優先組態 (`knob_c`)：** 保持 160 層稠密主幹網路與詞表頭為原生 `BF16` 精度，避免 JSON 格式與事實偏移。 |
| `QWEN4_T22_PREFILL_MOE` | `1` | **原生 GB10 預填充算子 (`T2-2 Prefill Kernel`)：** 加速長文件閱讀階段（`M ≥ 2048` tokens）。 |
| `QWEN4_O6_DFLASH2_FAST` | `1` | **原生草稿上下文融合算子 (`O6`)：** 加速向 `DFlash2` 草稿模型追加上下文快取。 |
| `DYNK_SCHEDULE` | `[[1,2,7],[3,4,4],[5,256,3]]` | **動態推測步數表 (`Dynamic-K`)：** 1–2 並行猜 `7` 詞，3–4 並行猜 `4` 詞，5+ 並行猜 `3` 詞，平衡單流速度與高並行吞吐。 |
| `MAX_MODEL_LEN` | `1048576` | **100 萬詞元上下文 (`1M Context`)**，搭配 `FP8` KV 快取 + `float16` Mamba 狀態快取（`GPU_MEM_UTIL=0.75`）。 |
| `QWEN4_PLE_AIO` / `QWEN4_ODIRECT_LOAD` | `1` / `1` | **NVMe 直接磁碟讀取 (`O_DIRECT AIO`)：** 9 個純 PLE 詞組分片不常駐記憶體、按需非同步讀取；主權重 ~14 秒直讀載入且不佔用系統頁面快取。 |
| `QWEN4_CUTEDSL_DISK_CACHE` | `1` | **預編譯算子磁碟快取：** 將 54 個啟動期編譯模組持久化至磁碟，使後續重啟時間從約 5 分鐘縮短至約 65 秒。 |
| `UNCENSORED` | `0` | 設為 `1` 可掛載基於硬連結建構的 26 張量 `BF16` 注意力覆蓋層（詳見 [`splice/README.zh-TW.md`](splice/README.zh-TW.md)）。 |

---

## 可選功能：僅修改 26 個張量的 `BF16` 注意力覆蓋層 (`splice/`)

致謝 **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)**（Apache-2.0）。

常規權重修改往往需要複製或重新量化整套 35 GB 模型檔案。檢查權重結構後可以看到：`Qwen4-35B-A3B-FP8` 雖然將路由專家量化為 `FP8`（位於前 30 個分片 `00001..00030`），但位於最後 3 個分片（`00031..00033`）中的注意力輸出投影矩陣仍保持未量化的 **`BF16`** 精度。
- `splice/build_uncensored_shards.py` 對前 30 個分片使用同磁碟硬連結 (`Hardlinks`，**不佔額外磁碟空間，原始權重保持唯讀不變**)。
- 僅對最後 3 個分片中的 **26 個 `BF16` 注意力張量 (`Tensors`)** 套用正交子空間編輯（約 `8.1 GB`），並逐位元校驗其餘張量完全一致；經 R2 品質審計驗證，對日常指令遵循與寫作品質無顯著影響。
- 建置步驟見 [`splice/README.zh-TW.md`](splice/README.zh-TW.md)，完成後使用 `UNCENSORED=1 ./scripts/launch.sh` 啟動。

---

## 本地長週期智慧體調度組態：適配 Pi 與 Hermes (`harness/`, `v0.5.1`)

推論引擎解決了算力與穩定性，要讓本地 `Qwen4-35B-A3B` 連續幾小時無人值守執行批次繁重任務而不偏離指令，還需要適配 `3B` 喚醒參數物理特性的外部調度組態（`Harness`）：
- **短視窗分批（`< 15K`）+ 強制程式運算替代心算：** 單代理破限實測中，強制無 Harness 工作階段連讀 `40` 份故障日誌推到 **`504,117` 峰值上下文**（`212s` 讀取 `603.8 萬` 快取 Token，**V2.31 引擎 `0` 報錯**且 `23/23` 故障節點全找對），但跨 `504K` 視窗純心算漏算了整數總和；採用 `v0.5.1` 規則後，同一任務僅需 **`26s`（快 `8.1` 倍）**、峰值上下文 **`6,085` Token（縮小 `83` 倍）** 且 **零誤差**。
- **高/關思考角色拆分 + 強制先讀文件盲審：** 僅在寫首版 `< 90` 行腳本與除錯時開 `high` 思考（約 `12%` 輪次），後續大批量執行一律關思考 `off / none`（約 `88%` 輪次，省 `43%–90%` 輸出 Token 且杜絕改壞既有腳本），並在無單測任務上執行一次**先讀文件反錨定盲審（Spec-First Blind Judge）**。
- **`34` 分鐘三端 `c=16` 同時滿載並行驗證：** 本機 `Pi (c=8)` + 本機 `Hermes`（6 模組耦合 Python Bug 修復，`10/10` 公開與隱藏單測一次全過）+ `NAS Hermes (c=4)` 同時打滿單台 GB10（`94%–96%` GPU 利用率，峰值 **`62 °C` / `42.45 W`**，**全程 `0.0 MiB` Swap**）。
- **開箱即用且不污染主對話：** 面向 **Pi**（`~/.pi/agent/`）與 **Hermes**（`~/.hermes/` 及 NAS 容器）的即插即用範本見 **[`harness/README.zh-TW.md`](harness/README.zh-TW.md)**；完整 8 組拉丁方對照評測程式碼見關聯專案 **[`jeff-defuser/dgx-spark-agentic-harness`](https://github.com/jeff-defuser/dgx-spark-agentic-harness)**。

---

## 本地測試、評測與 `Z3` 形式化驗證

可使用 [`uv`](https://docs.astral.sh/uv/) 執行專案內的完整驗證工具鏈：

```bash
# 1. 執行評測工具、splice 覆蓋層、KL 探針與統計檢定單元測試
uv run --with pytest --with hypothesis pytest tests/ --ignore=tests/engine -v

# 2. 執行全部 25 項 Z3 形式化數學不變量證明（I1..I7，約 2.5 秒完成）
uv run --with pytest --with z3-solver --with sympy pytest tests/proofs/ -v

# 3. 在本地產生確定性多模態測試素材（圖表 OCR / 多頁 PDF / MP4 影片）
uv run python scripts/generate_round4_assets.py
uv run python scripts/generate_suite4_assets.py

# 4. 使用 spark-bench 測試本地運行中的服務
uv run spark-bench single \
  --run-name my_spark_check \
  --label "DGX-Spark (Surgical V2.31 Golden)" \
  --url http://127.0.0.1:8000/v1
```

---

## 貢獻者與開源致謝

### 專案貢獻者 (`Contributors`)
- **Jeff ([`@jeff-defuser`](https://github.com/jeff-defuser))** — 專案發起人、雙 DGX Spark 硬體測試環境維護（ASUS Ascent GX10 & MSI EdgeXpert）、產品目標與日常/子代理品質標準制定、第一性原理實測驗證。
- **Gemini Neon** — AI 聯合工程師 (`AI Co-Engineer`)：系統架構設計、vLLM 與原生 `sm_121a` CUDA/C11/PTX 算子開發、`Z3` 形式化不變量證明、評測框架實作與技術文件撰寫。
- **Gemini Carbon** — AI 程式碼審查與上線後審計 (`AI Code Reviewer`)：在 V2.3 審查中發現 `O1` 算子固定 `k=8` 導致的靜默退回問題（推動 V2.31 修復），並共同完成英/簡/繁三語文件整理。

### 開源社群與學術論文致謝
這套引擎的每一步都受益於開源社群公開分享的研究與程式碼：
- **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)（[`@MiaAI_lab`](https://x.com/MiaAI_lab)）** — 本地 AI 入門階段的引路導師與燈塔（`sparkDash` 與 `TensorFold`）。`TensorFold` 在 GB10 上的 `DFlash2` 表現啟發了 V1 將草稿模型移植至 vLLM 的方案，`sparkDash` 也啟發了配套監控專案 **[`jeff-defuser/dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**。
- **[`sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark)**（及 `sfxnz` 的 DeepSeek Spark 專案，Apache-2.0 / MIT）— V2 基礎設施的重要基石：包含 `O_DIRECT` 權重載入、512 B `O_DIRECT` Linux AIO PLE 詞表按需讀取、CuTeDSL AOT ELF 磁碟快取、`sm_121` FP8 Prefill MoE 算子模式，以及啟發 V2.1 品質審計的稠密層 KL 消融實驗腳本。
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)**（Apache-2.0）— 用於 7 詞動態推測解碼的 5 層 `DFlash2` 草稿模型。
- **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)**（Apache-2.0）— 提供中英雙語 Rank-3 編輯基底，用於建構 `splice/` 26 張量無損注意力覆蓋層。
- **[`Djordje-Stojanovic/dgx-spark-inferencetune`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune)** — 啟發了 V2.2 中的 `Cortex-X925` 效能核綁定與 `DFlash2` 草稿模型本體線上量化（`0011` 修補檔）。
- **[`namastex888`](https://github.com/sgl-project/sglang/issues/57122)（`sglang#57122`、PR `#57197`、`r/Qwen_AI`）與 Ebing & Glavaš（*"Watch Your Norms"*，EMNLP 2026，`arXiv:2612.13386`）** — 學術論文與開源實驗結合，啟發了 V2.3 執行期 MoE Top-K 專家數擴充（GB10 下採用 `k=12` plain）。
- **[Poteto (`@poteto`)](https://github.com/poteto)（[X `@poteto`](https://x.com/poteto)）** — 其關於大幅精簡程式碼庫、提升效能並將歷史 Bug 轉化為永久驗證的工程方法論，啟發了第 5 步 `-63.8%` 程式碼精簡、`B1..B13` 回歸測試與 `Z3` 形式化證明。
- **vLLM、FlashInfer 與 Qwen 團隊及上游 PR 貢獻者** — PR `#71659`、`#66787`、`#71874`、`#71743`、`#54912`、`#71367`、`#66791`、`#71906`、`#71760`。所有精確至 Commit 的授權與署名詳見 [`NOTICE`](NOTICE)。

---

## 文件導覽（English | 简体中文 | 繁體中文）

| 文件與專題報告 | English | 简体中文 | 繁體中文 |
|---|---|---|---|
| **1. 從 V1 到 V2.31 完整演進路線圖與工程記錄（推薦首讀）** | [`English`](docs/roadmap-v1-to-v231.md) | [`简体中文`](docs/roadmap-v1-to-v231.zh-CN.md) | [`docs/roadmap-v1-to-v231.zh-TW.md`](docs/roadmap-v1-to-v231.zh-TW.md) |
| **2. 日常生產部署、`systemd` 服務與客戶端組態指南** | [`English`](docs/operations-guide.md) | [`简体中文`](docs/operations-guide.zh-CN.md) | [`docs/operations-guide.zh-TW.md`](docs/operations-guide.zh-TW.md) |
| **3. V2.1 Gold：KL 散度檢測與品質優先校準報告** | [`English`](docs/quality-audit-report.md) | [`简体中文`](docs/quality-audit-report.zh-CN.md) | [`docs/quality-audit-report.zh-TW.md`](docs/quality-audit-report.zh-TW.md) |
| **4. V2.2 Golden：CPU 效能核綁定與草稿模型線上量化報告** | [`English`](docs/surgical-v22-tuning-report.md) | [`简体中文`](docs/surgical-v22-tuning-report.zh-CN.md) | [`docs/surgical-v22-tuning-report.zh-TW.md`](docs/surgical-v22-tuning-report.zh-TW.md) |
| **5. V2.3 Golden：執行期啟用 12 專家 (`k=12`) 評測報告** | [`English`](docs/surgical-v23-upgrade-report.md) | [`简体中文`](docs/surgical-v23-upgrade-report.zh-CN.md) | [`docs/surgical-v23-upgrade-report.zh-TW.md`](docs/surgical-v23-upgrade-report.zh-TW.md) |
| **6. V2.31 Golden：`O1` 算子動態專家數支援與退回修復報告** | [`English`](docs/surgical-v231-tuning-report.md) | [`简体中文`](docs/surgical-v231-tuning-report.zh-CN.md) | [`docs/surgical-v231-tuning-report.zh-TW.md`](docs/surgical-v231-tuning-report.zh-TW.md) |
| **7. 可選 26 張量 `BF16` 注意力無損覆蓋層 (`splice/`)** | [`English`](splice/README.md) | [`简体中文`](splice/README.zh-CN.md) | [`splice/README.zh-TW.md`](splice/README.zh-TW.md) |
| **8. Z3 形式化數學不變量證明說明 (`I1..I7`)** | [`English`](tests/proofs/PROOF_SUMMARY.md) | [`简体中文`](tests/proofs/PROOF_SUMMARY.zh-CN.md) | [`tests/proofs/PROOF_SUMMARY.zh-TW.md`](tests/proofs/PROOF_SUMMARY.zh-TW.md) |
| **9. 歷史 Bug 回歸測試 (`B1..B13`) 與 GPU 記憶體安全檢查** | [`English`](tests/engine/README.md) | [`简体中文`](tests/engine/README.zh-CN.md) | [`tests/engine/README.zh-TW.md`](tests/engine/README.zh-TW.md) |
| **10. 長週期智慧體調度組態 (`v0.5.1`，Pi 與 Hermes 範本)** | [`English`](harness/README.md) | [`简体中文`](harness/README.zh-CN.md) | [`harness/README.zh-TW.md`](harness/README.zh-TW.md) |

---

## 專案目錄結構

```text
.
├── Dockerfile                         # 基於官方 vllm:qwen4 + 10 個修補檔 + AOT 預編譯 sm_121a 算子
├── LICENSE & NOTICE                   # Apache-2.0 授權條款 + 貢獻者與上游 Commit 級完整署名清單
├── patches/                           # 10 個針對 vLLM 的最小化修補檔 (0001..0011)
├── kernels/                           # 4 個原生 sm_121a CUDA/PTX 算子 + C11 O_DIRECT AIO + CuTeDSL 磁碟快取
├── hooks/                             # 執行期掛載鉤子 (qwen4_site_hooks.py) 與雙緩衝環權重直讀載入器
├── scripts/                           # launch.sh, stop.sh, gpu_lease.sh 及評測/審計/素材產生腳本
├── bench/                             # spark-llm-bench：50/50 效能評測、KL 散度探針、180 題品質審計
├── splice/                            # 可選硬連結 26 張量 BF16 注意力覆蓋層 (基於 yanauto Heretic 編輯基底)
├── harness/                           # 開箱即用的 v0.5.1 長週期智慧體調度範本 (適配 Pi 與 Hermes)
├── tests/
│   ├── proofs/                        # 25 項 Z3 + SymPy 形式化數學不變量證明 (I1..I7)
│   ├── engine/                        # B1..B13 歷史 Bug 回歸測試 + I8..I14 實機 GPU 模糊與越界檢查
│   └── test_*.py                      # 70+ 項主機單元測試（評測器、splice、KL 探針與統計檢定）
└── docs/                              # 英 / 簡 / 繁三語完整演進路線圖、部署指南與各階段評測報告
```

## 開源授權 (`License`)
本專案採用 **Apache License 2.0**（[`LICENSE`](LICENSE)）釋出。所有上游元件授權與署名詳見 [`NOTICE`](NOTICE)，專案內不包含任何 AGPL 程式碼。
