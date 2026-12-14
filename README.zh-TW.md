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

**專為單台 NVIDIA DGX Spark（`GB10`，128 GB 統一記憶體 `Unified Memory`）打造的「品質優先 (`Quality-First`)」客製化推論引擎 (`Custom Inference Engine`) —— 同時也是一份寫給普通人的工程筆記：記錄一位非程式設計師如何從靠直覺寫程式 (`Vibe Coding`) 做俄羅斯方塊小遊戲起步，一步步從第一性原理 (`First Principles`) 出發，親手打造出經過數學形式化驗證的專屬推論引擎。**

已在兩台同構 DGX Spark 雙胞胎主機上完成實戰檢驗：**ASUS Ascent GX10**（日常主力生產機）與 **MSI EdgeXpert**（平行對照實驗機）。

> **強烈建議先讀這篇完整故事：** [**從原版 Stock vLLM 到 Surgical V2.31 —— 第一性原理演進路線圖 →**](docs/roadmap-v1-to-v231.zh-TW.md)

---

## 為什麼會有這個專案？（寫給未來的自己，也寫給剛起步的 Vibe Coder）

這是我人生中第一個真正意義上的 GitHub 工程儲存庫 (`Repository`)。將這套引擎開源分享，有兩個初衷：

1. **如果你手邊也有一台 NVIDIA DGX Spark：** 你可以直接複製部署一套穩如磐石、支援 **100 萬詞元上下文 (`1M Token Context`，約一萬頁書籍)** 與圖文/PDF/影片多模態 (`Multimodal`) 的 [`Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 本地服務。它比開箱即用的官方原版 `vLLM` **快近 2 倍**、對話記憶容量 (`KV Cache Capacity`) **大 3 倍**（約 `396 萬` tokens，**零磁碟交換 `0 Swap`**），而且在 180 道真實日常與智慧體 (`Agent`) 任務上**回答得比官方預設更準確**（`85.56%` vs `81.67%`）。
2. **如果你好奇「我們是怎麼一步步走到這裡的」：** 這個專案完整記錄了從 `V1` 到 `V2.31` 的每一次推演、每一次方向轉折 (`Pivot`)、每一次失敗證偽與背後的**第一性原理工程思維 (`First-Principles Engineering Mindset`)**。全文刻意避開艱澀的學術黑話，用沒有資訊工程、高等數學或大型語言模型背景的普通人也能輕鬆讀懂的語言寫成（關鍵技術詞彙皆附中英對照）——好讓幾個月或幾年後回頭翻閱時，依然能清楚記起當初每一步為什麼這樣選擇。

### 從「不帶腦袋照抄開源專案」到親手打造自己的工具與引擎

幾個月前，我幾乎沒有任何電腦科學、數學或 LLM 系統背景，只是剛開始嘗試用 AI 靠直覺寫程式 (`Vibe Coding`) 做點迷你俄羅斯方塊小遊戲。

剛拿到 DGX Spark 想跑本地 AI (`Local AI`) 時，我的做法完全是「不帶腦袋直接套用」：打開 GitHub，抓下 **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)** 的推論引擎（`TensorFold`）和監控面板（`sparkDash`），跑起腳本能動就好。**在這裡必須特別致敬 [Mia's AI Lab](https://x.com/MiaAI_lab)** —— 對當時的我而言，Mia 就像遠方的導師與燈塔 (`Lighthouse`)，讓我第一次看見這台安靜的小型桌面超級電腦究竟有多大的潛能。

走到今天，順著那份好奇心，我開始一步步試著自己造儀表、改引擎：
- 不再黑盒子般套用現成監控，而是親手打造了零外部相依、經典 NeXTSTEP 工作站風格的叢集監控面板：**[`jeff-defuser/dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**。
- 建立了雙機對照測試標尺（`spark-llm-bench`），並與 AI 工程搭檔（**Gemini Neon** 與 **Gemini Carbon**）一起，從底層一刀一刀改出了這套客製化推論引擎。

公開這個專案不是為了炫耀，更不是為了去 X 或 Reddit 參加那種「誰的 `tok/s`（每秒生成字數）截圖數字比較大」的虛榮比賽。脫離了真實工作場景——萬頁長書、嚴格 JSON 格式的寫程式子代理 (`Subagent`)、圖表/PDF/影片理解，以及零固態硬碟卡頓——單看一個孤零零的 `tok/s` 數字毫無意義。我們的原則非常清楚：**永遠把回答品質 (`Quality`) 放在第一位，同時順應硬體物理天性、坦誠向整個開源社群學習，去換取真正經得起實戰考驗的效能提升。**

---

## 兩分鐘白話科普：讀懂這套引擎只需 5 個物理常識

不需要任何資工學位，只要理解以下 **5 個物理事實**，你就看懂了本專案 **95%** 的設計決策：

1. **統一記憶體 (`Unified Memory` —— CPU 和 GPU 住在同一間 128 GB 大客廳裡)：**
   雲端大型伺服器顯示卡（如 H100）有兩個物理隔離的房間：CPU 主機記憶體 (`Host RAM`) 與超高速 GPU 顯示記憶體 (`VRAM`)。而你的 DGX Spark (`GB10`) 把 CPU 與 GPU 放進了**同一間共享的 128 GB 房間**。許多為雲端伺服器設計的軟體習慣「把資料從 GPU 卸載到 CPU 記憶體 (`CPU Offload`) 來省顯存」——這在 DGX Spark 上等於**在同一間客廳裡把同一個大行李箱複製成兩份擺在左右兩邊**，白白浪費十幾 GB 空間。
2. **記憶體頻寬受限 (`Memory-Bandwidth Bound`, `273 GB/s` —— 腦袋算得飛快，但門口走廊很窄)：**
   GB10 晶片做數學運算的速度極快，但負責把模型權重參數 (`Model Weights`) 從記憶體搬進運算核心的那條走廊，每秒只能通過 `273 GB` 資料（而高階工作站或雲端大卡高達 `1,800–3,350+ GB/s`）。在 1 到 8 個使用者/智慧體日常對話時，晶片 **90% 的時間根本不是在算數，而是在等搬運工把參數從走廊搬進來**。少搬一個位元組、少跑一趟冤枉路，吐字就快一分。
3. **混合專家模型 (`MoE, Mixture of Experts` —— 256 位專科醫師，每寫一個字只叫醒幾位)：**
   `Qwen4-35B-A3B` 總共有 350 億參數，但它的 40 層網路裡，每層其實坐著 **256 位小型專科專家 (`Routed Experts`)**。預設情況下，每寫一個詞，路由器 (`Router`) 只挑出 **8 位專家**發言（僅喚醒約 30 億參數，`A3B`）。到了 V2.3 版本我們發現：在執行期改成每寫一個詞叫醒 **12 位專家**，會讓模型在複雜指令與寫程式任務上明顯更聰明。
4. **推測解碼 / 快速草稿員 (`Speculative Decoding / DFlash2 Drafter` —— 小助手先猜 7 個詞，大腦一次批改)：**
   為了吐出 **1 個詞**就把幾十億參數從窄走廊搬運一趟太不划算了。如果我們配一個只有 `0.8 GB` 的超輕量「速記小助手」(`DFlash2`)，讓它一口氣先往後猜 **7 個詞**，再讓 350 億參數的主腦**只跑一趟走廊就同時批改完這 7 個詞**——寫字速度直接翻倍，而且主腦批改標準一絲不苟，最終品質 **100% 無損**。
5. **為什麼要寫原生 GPU 核心算子 (`Native CUDA / C++ / PTX Kernels`)？一位非程式設計師怎麼可能寫得出來？**
   高階 Python 框架就像隔著三個翻譯點菜，用的還是給雲端巨型廚房寫的通用食譜，每做一步都要多跑好幾趟冰箱（讀寫主記憶體）。而原生 `CUDA / PTX` 核心算子 (`Kernel`) 是直接用 GB10 晶片的母語方言 (`sm_121a`) 對硬體說話：跑一趟冰箱就把整盤菜端齊，排好共享工作台 (`Shared Memory`) 讓 32 隻手絕不撞在一起。兩年前，撰寫零暫存器溢位 (`Zero Register Spills`) 的底層 GPU 組合語言只能靠資深系統工程師；但今天，只要人類守住第一性原理、提出正確的質疑並握緊嚴格的測試標尺，像 **Gemini Neon** 這樣的智慧 AI 工程搭檔就能讓底層算子手術變得完全觸手可及——這也是這趟 DIY 之旅最大的收穫之一。

---

## 從原版 vLLM 到 Surgical V2.31 的演進故事

這套引擎的每一次升級，都源於我們在實機上撞到了一堵實實在在的牆、坦誠向開源前輩或學術論文借來火種、在自己的標尺上驗證，並果斷捨棄那些水土不服的點子。下面用幾段白話文講清楚我們是怎麼一路走過來的*（包含所有失敗實驗與完整細節的十章手記，請讀：**[`docs/roadmap-v1-to-v231.zh-TW.md`](docs/roadmap-v1-to-v231.zh-TW.md)**）*：

**V1 之前 —— 先造準確的尺，再轉對官方旋鈕。** 在改任何一行引擎原始碼之前，我們先用兩台完全同構的 DGX Spark 搭起雙胞胎對照實驗室（保護日常工作的 ASUS GX10，在 MSI EdgeXpert 上做實驗），用答案雜湊指紋 (`SHA-256`) 把量測誤差鎖死在 `±1.8%` 以內。第一天跑開箱即用的官方 vLLM，單聊只有 `~36–37 tok/s`；但同一天在同一台機器上跑 MiaAI Lab 的 `TensorFold` 卻飛快——這一下點醒了我們：慢的根本不是 GB10 硬體，而是照搬雲端伺服器的預設參數鎖死了它。我們一行程式碼沒改，只是用官方開關修正了四個雲端假設——關掉統一記憶體裡存雙份的「CPU 卸載」（當場白省 `13.5 GiB` 記憶體！）、放開長文閱讀批次、換用小批次省頻寬的專家演算法 (`W8A16`)、把原廠猜詞調到最划算的步數——綜合效能立刻漲了 `+42.5%`。但也就到這裡為止，官方命令列參數撞上了硬天花板。

**Surgical V1 —— 第一台跨引擎移植手術，以及告別 `tok/s` 虛榮跑分。** 為什麼 `TensorFold` 寫長文還是能快一倍？因為它外掛了一個僅 5 層的輕量草稿小助手（`RadixArk` 開源的 `DFlash2`）一口氣往後猜 7 個詞；而反過來，vLLM 擁有更強的多智慧體並行排程與原生影片理解能力。於是我們動了第一台真正的外科移植手術：把 `TensorFold` 的 `DFlash2` 草稿器思路嫁接進 vLLM，加裝了依在線人數自動降檔的「變速箱」（`7 → 4 → 3` 詞）防止 8 個 Agent 同時說話時塞車，還從一次失敗實驗裡學到了鐵律（*絕不能壓縮草稿小助手自己的記憶快取*）。8K 長文吐字速度瞬間翻倍到 `112 tok/s`，多輪熱追問延遲從 `536 ms` 驟降到 `147 ms`。緊接著，我們徹底退出了 X 和 Reddit 上的「短提示詞 `tok/s` 截圖比賽」，換上了真正的 **100 萬詞元（約一萬頁書）全多模態實戰大考**。靠著把 4 個 Mamba 記憶存檔點緊湊打包進每 `1,024` 詞的記憶體頁裡，以及基於 `yanauto` Heretic 製作、利用硬連結 (`Hardlinks`) 只改 26 個 `BF16` 張量的無損覆蓋層（`splice/`），Surgical V1 全程**零固態硬碟交換 (`0 Swap`)** 跑通了百萬字、PDF 和原生影片，而同台測試的其他方案要麼爆記憶體卡死主機，要麼直接逾時。

**Surgical V2 —— 開源互助的力量、原生 GPU 算子與 Poteto 程式碼大掃除。** 扛過百萬字大考後，可用記憶體依然偏緊，重啟一次還要預熱編譯近 5 分鐘。這時，學習開源社群 [`sfxnz`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark) 的 DGX Spark 方案讓我們豁然開朗：Qwen4 的 33 個權重檔案裡，有整整 9 個檔案全都是第 1 層的巨型詞組字典 (`PLE`)。透過繞過 Linux 重複快取的核心級直讀技術 (`O_DIRECT AIO`)，我們在開機時直接跳過這 9 個字典檔案不佔記憶體，執行期按需從 NVMe 固態硬碟亞毫秒直取；同時撰寫了專為 GB10 (`sm_121a`) 客製化的原生 CUDA/PTX 算子，並把啟動預編譯模組落盤快取。這一套組合拳憑空騰出了 `~20 GiB` 記憶體，把對話記憶池擴充到 `412 萬` tokens，熱重啟縮短到 `65 秒`，滿載耗電僅 `30 瓦`。隨後，我借用了 **[Poteto (`@poteto`)](https://github.com/poteto)** 經典的工程提示詞思路（*「砍掉 50% 的程式碼，讓它更快，並把歷史舊 Bug 鎖死」*），狠心刪掉了 **`63.8%`** 的早期實驗冗餘程式碼，把踩過的 13 個老坑 (`B1..B13`) 寫成回歸鐵鎖，並用微軟 `Z3` 定理證明器在數學上嚴格證明了 7 條底層記憶體與對齊規則。

**Surgical V2.1 Gold —— 最重要的一次轉折：寧可放棄字速，絕不犧牲智商。** 跑到 `95 tok/s` 的 V2 在跑分表上漂亮極了。但在把它裝進我的日常主力機 ASUS GX10 之前，我定下了一條死規矩：別拿奧數題自嗨，只測我作為非程式設計師每天真實依賴它的兩份工作——**中英雙語日常寫作閱讀**，以及**替 Gemini Neon 當本地打工子代理 (`Subagent`) 時的嚴格 JSON 擷取與複雜規則遵循**——只要品質有一絲受損，再快也不要。我們專門造了一台逐詞比對機率偏移的「大腦顯微鏡」(`KL Divergence`) 和 180 道真題大考，當場抓出 V2 裡壓縮 160 層稠密主幹網路的加速項（`T2-1`）會導致 3 例事實與嚴格 JSON 格式錯誤（例如在嚴禁廢話的工具呼叫裡漏出 `# Reasoning` 標題）。我們毫不猶豫地在預設組態中**關掉了 `T2-1`**（`knob_c`），主動把均速從 `95` 讓回到 `83 tok/s`，換來了事實與格式錯誤 **100% 清零**——同時依然比官方原版**快 2 倍**、記憶容量**大 3 倍**。

**Surgical V2.2、V2.3 與 V2.31 Golden —— 看向整顆晶片、執行期喚醒更多專家、審查到底。** 守住品質底線後，開源社群的智慧繼續推著我們往前走。在 **V2.2**（受 [`Djordje-Stojanovic`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune) 啟發），我們跳出 GPU 檢查整顆晶片，驚訝地發現 Linux 省電排程竟然把引擎核心執行緒扔到了 GB10 的 10 顆 `2.81 GHz` 慢核上！把執行緒綁回 10 顆 `3.90 GHz` `Cortex-X925` 效能大核，再**只替 5 層草稿小助手瘦身**（對 35B 主腦輸出 100% 位元級無損），白賺回 `+6.6%` 至 `+15.2%` 的速度和 `+1.73 GiB` 可用記憶體。到了 **V2.3**，結合 EMNLP 2026 論文（Ebing & Glavaš）與開源玩家 [`namastex888`](https://github.com/sgl-project/sglang/issues/57122) 的反向實驗，我們在 `273 GB/s` 統一記憶體上實測執行期多叫醒幾位專家：`16` 位專家擠爆了窄走廊頻寬，而 **`12` 位專家（`k=12` plain）** 正中黃金甜蜜點——180 題真實工作準確率從 `81.11%` 躍升到 **`85.56%`**（反超官方原版，其中嚴格子代理任務暴漲 **`+14%`**！），而且因為腦袋更清醒，思考過程裡的猶豫繞路減少了 `-19%`，做完 24 道推理題的真實碼錶耗時反而**更快了 `7.4%`**。最後在 **V2.31**，**Gemini Carbon** 的上線後程式碼審查揪出了一個深藏不露的細節：我們早先寫的 `O1` 原生 CUDA 算子裡寫死了 `8` 專家，在 `k=12` 下正靜默報錯並退回慢速通用程式碼！將 `O1` 擴充支援 `1..16` 動態專家並涵蓋多詞草稿批次核驗（`MAX_M=20`）後，在逐字答案 100% 不變的前提下，一舉追回了 **`+21.5%` 的 8K 解碼**與 **`+27.7%` 的長篇散文生成速度**。

---

## 實機實測成績單（`1× NVIDIA DGX Spark GB10`）

在完全相同的 GB10 硬體（鎖定 `1,989 MHz` 時脈）與 **`1,048,576`（1M 百萬詞元上下文）** 組態下，將官方原版 `vllm/vllm-openai:qwen4` 與我們各代引擎同台實測（涵蓋 `spark-bench` 速度測試與 **180 道真實日常 + 子代理自動品質審計**）：

| 日常真正關心的指標 | 官方原版 Stock vLLM (`k=8`) | Surgical V2.1 Gold (`k=8`) | Surgical V2.2 Golden (`k=8`) | Surgical V2.3 (`k=12`) | **Surgical V2.31 Golden (`k=12`，目前預設)** |
|---|---:|---:|---:|---:|---:|
| **180 題真實工作總準確率** | `147/180 (81.67%)` | `146/180 (81.11%)` | `146/180 (81.11%)` | **`154/180 (85.56%)`** | **`154/180 (85.56%)`** *(逐字位元級一致)* |
| **子代理 JSON 與嚴格指令遵循 (`N=50`)** | `29/50 (58.0%)` | `28/50 (56.0%)` | `28/50 (56.0%)` | **`35/50 (70.0%)`** | **`35/50 (70.0%)`** (**大漲 `+14.0 pp`**) |
| **20K–164K 長文件事實追蹤 (`N=45`)** | `43/45 (95.6%)` | `43/45 (95.6%)` | `43/45 (95.6%)` | **`44/45 (97.8%)`** | **`44/45 (97.8%)`** |
| **跑完 180 道真題的真實總耗時** | `2,295.3 秒` | `1,231.8 秒` | `~1,231.8 秒` | `1,306.0 秒` | **`≤1,306.0 秒`**（比官方原版**快 `1.76 倍+`**） |
| **單人短對話吐字速度 (`c=1 Decode`)** | `~36–41 tok/s` | `64.02 tok/s` | **`68.22 tok/s`** | `56.52 tok/s` | **`58.75 tok/s`**（較 V2.3 `+3.9%`） |
| **單人 ~8K 長文吐字速度 (`c=1 Decode`)** | `~47 tok/s` | `64.42 tok/s` | **`74.18 tok/s`** | `44.84 tok/s` | **`54.50 tok/s`**（較 V2.3 **`+21.5%`**） |
| **4 / 8 智慧體團隊並行總吞吐 (`c=4 / c=8`)** | `74.8 / 97.9 tok/s` | `118.5 / 158.6 tok/s` | **`118.6 / 160.5 tok/s`** | `109.3 / 139.3 tok/s` | **`110.5 / 142.0 tok/s`** |
| **活躍對話記憶池容量 (`@ 1M` 上下文)** | `128 萬 tokens` | `396 萬 tokens` | **`396 萬 tokens`** | `396 萬 tokens` | **`396 萬 tokens`（原版的 `3.08 倍`）** |
| **高負載剩餘可用記憶體 / Swap 磁碟溢位** | `16.6 GiB / +1,210 MiB` | `22.6 GiB / 0.0 MiB` | **`24.3 GiB / 0.0 MiB`** | `23.5 GiB / 0.0 MiB` | **`23.8 GiB / 0.0 MiB`（零 Swap）** |

### 為什麼 V2.31 (`k=12`) 帳面 `tok/s` 比 V2.2 (`k=8`) 慢一點，卻反而更值得作為預設組態？

如果只盯著每秒吐字數，V2.2（`68.2 tok/s`）看起來比 V2.31（`58.8 tok/s`）更「快」。但我們刻意將 `k=12` 設為預設，理由非常務實：

1. **一次做對，遠勝於飛快地答錯重來：** 每寫一個詞多請 4 位專家會診（`8 → 12`，專家容量 `+50%`），讓子代理嚴格格式與分類準確率暴漲 **`+14 個百分點`**（`56% → 70%`），24 題寫程式/數學/工具呼叫測試從 `20/24` 直接拉滿到 **`24/24 (100%)`**。在真實寫程式或跑 Agent 時，少一次工具呼叫格式報錯，省下的重試時間遠超每秒幾個 token 的差距。
2. **腦袋更清楚，廢話和猶豫就更少：** 單步拿到的專家知識更充足後，模型在 `<think>` 思考過程裡的反覆糾結明顯減少（在 24 題推理測試中平均輸出縮短 **`-19%`**，雖然每秒字速略慢，**按碼錶算總完成時間反而比 V2.2 快了 `7.4%`！**）。而在全部 45 道真實 20K–164K 超長文件任務中，V2.3/V2.31 平均吐字速度達 `72.4 tok/s`，相比 V2.2 的 `75.5 tok/s` **僅差 `4.1%`**。
3. **一行指令隨時切換，零鎖定：** 兩種模式都在同一個容器映像檔裡。日常主力思考與 Agent 協作保持預設 `k=12`；需要極致原始吐字速度時，加個環境變數 `NUM_EXPERTS_PER_TOK=8` 就能秒切回 V2.2 模式。

---

## 快速上手（5 步跑起來）

### 1. 環境需求
- **硬體：** 1 台 NVIDIA DGX Spark（`GB10 / sm_121a`，128 GB 統一記憶體 `Unified Memory`）—— 如 ASUS Ascent GX10、MSI EdgeXpert 或 NVIDIA DGX Spark 官方版。
- **軟體：** Ubuntu Linux + Docker + NVIDIA Container Toolkit（`--gpus all`）、CUDA 13.x 驅動程式（`580+`）及 `huggingface-cli`。
- **磁碟空間：** 主模型 `Qwen4-35B-A3B-FP8` 約 `35 GB` + 快速草稿模型 `DFlash2` 約 `0.8 GB`。

### 2. 下載主模型與快速草稿模型權重（皆為 Apache-2.0 開源授權）
```bash
export MODELS_DIR="${HOME}/models"
mkdir -p "${MODELS_DIR}"

# 35B FP8 主模型權重（約 35 GB）
huggingface-cli download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-FP8"

# 5 層輕量 DFlash2 草稿助手權重（約 0.8 GB）
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir "${MODELS_DIR}/Qwen4-35B-A3B-Dflash2"
```

### 3. 建置 Surgical V2.31 Golden 容器映像檔 (`Docker Image`)
基於官方 `vllm/vllm-openai:qwen4`，套用 10 個外科手術修補檔（`0001..0011`），預先編譯 (`AOT Compile`) 全部 4 個 GB10 `sm_121a` 原生 CUDA 算子與 C11 `O_DIRECT` 快閃記憶體讀取函式庫，並執行建置期安全自檢：
```bash
git clone https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden.git
cd Qwen4-DGX-Spark-Surgical-V2.31-Golden

docker build -t qwen4-surgical-v2.31:golden .
```

### 4. 一鍵啟動引擎
```bash
# 預設啟動：Surgical V2.31 Golden（品質優先 k=12 專家、1M 上下文、原生 sm_121a 算子、大核綁定）
MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# 可選：一鍵切換 V2.2 極速模式（k=8 專家）—— 無需重新建置映像檔！
NUM_EXPERTS_PER_TOK=8 MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# 優雅停止（等待進行中的請求完成並釋放 GPU 租約鎖）
./scripts/stop.sh
```

> **首次啟動提示：** 第一次啟動時，引擎會編譯 54 個底層 GPU 預熱模組並自動儲存至 `~/.cache/qwen4-surgical-v2-jit/cutedsl`（僅首次需約 4–5 分鐘）。之後每次重啟直接重用磁碟快取，**約 65 秒即可就緒**。

### 5. 發送測試請求
```bash
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "請用三句白話文解釋什麼是統一記憶體（Unified Memory）。"}],
    "reasoning_effort": "high",
    "max_tokens": 256
  }'
```

> **新手必看防坑指南 —— `reasoning_effort`（思考強度）設定值：**  
> Qwen4 僅接受 **`none`**（或 `off`）、**`low`**、**`high`** *（推薦預設）*、**`xhigh`**。  
> **傳入 `medium`、`minimal` 或 `max` 會直接報錯 `HTTP 400`！** 許多第三方寫程式工具預設會送出 `medium`，串接客戶端前請務必改為 `high` 或 `low`（詳見 [`docs/operations-guide.zh-TW.md`](docs/operations-guide.zh-TW.md)）。

---

## 常用執行期開關說明 (`scripts/launch.sh`)

每一項最佳化都設計為獨立環境變數，方便你隨時開關進行自己的 A/B 對照實驗：

| 環境變數 (`Env Variable`) | V2.31 預設值 | 白話作用說明 |
|---|---:|---|
| `NUM_EXPERTS_PER_TOK` | `12` | **每寫一詞喚醒幾位專家：** `12` = V2.31 高智商預設模式；`8` = V2.2 最高原始字速模式。 |
| `QWEN4_O1_MOE_W8A16` / `QWEN4_O1_MAX_M` | `1` / `20` | **自研 GB10 MoE 解碼算子 (`O1`，支援 `1..16` 專家)：** 加速 1–4 並行及 7 詞草稿批次核驗（`M ≤ 20`）。 |
| `CPUSET_CPUS` | `5-9,15-19` | **CPU 大核綁定 (`CPU Pinning`)：** 鎖定在 GB10 的 10 顆 `3.90 GHz` Cortex-X925 效能大核上，避開 `2.81 GHz` 慢核。 |
| `DRAFT_QUANT_CONFIG` | `mlp/fc: nvfp4, attn: fp8` | **主腦無損的草稿助手瘦身：** 只壓縮 5 層小草稿助手的體積，每輪省時並多騰出 `1.73 GiB` 記憶體，主腦回答 100% 不變。 |
| `QWEN4_T21_HYBRID_DENSE` | `""` *(關閉)* | **品質優先護盾 (`knob_c`)：** 讓 160 層稠密主幹網路與詞表頭保持原生 `BF16` 高精度，杜絕 JSON 格式與事實漂移。 |
| `QWEN4_T22_PREFILL_MOE` | `1` | **自研 GB10 長文閱讀算子 (`T2-2 Prefill Kernel`)：** 加速大段文件預填充閱讀（`M ≥ 2048` tokens）。 |
| `QWEN4_O6_DFLASH2_FAST` | `1` | **自研草稿上下文融合算子 (`O6`)：** 加速向 `DFlash2` 草稿助手寫入歷史上下文記憶。 |
| `DYNK_SCHEDULE` | `[[1,2,7],[3,4,4],[5,256,3]]` | **推測解碼自動變速箱 (`Dynamic-K`)：** 1–2 人並行猜 `7` 詞，3–4 人降檔猜 `4` 詞，5+ 人猜 `3` 詞，防止人多塞車。 |
| `MAX_MODEL_LEN` | `1048576` | **100 萬詞元上下文 (`1M Context`)**，搭配 `FP8` 對話快取 + `float16` Mamba 狀態記憶（`GPU_MEM_UTIL=0.75`）。 |
| `QWEN4_PLE_AIO` / `QWEN4_ODIRECT_LOAD` | `1` / `1` | **NVMe 快閃記憶體直通讀取 (`O_DIRECT AIO`)：** 9 分片巨型詞組字典不佔記憶體按需直讀，38 GB 主權重 ~14 秒載入且不污染系統快取。 |
| `QWEN4_CUTEDSL_DISK_CACHE` | `1` | **極速熱啟動磁碟快取：** 把 54 個預熱編譯好的 GPU 算子存盤（重啟從約 5 分鐘縮短至約 65 秒）。 |
| `UNCENSORED` | `0` | 設為 `1` 即可掛載可選的零拷貝 26 張量 `BF16` 注意力無損覆蓋層（詳見 [`splice/README.zh-TW.md`](splice/README.zh-TW.md)）。 |

---

## 可選元件：只改 26 個張量的無損 `BF16` 注意力嫁接層 (`splice/`)

致謝 **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)**（Apache-2.0）。

傳統模型微調或合併往往得把 35 GB 權重全部複製或重新量化一遍。我們逐分片檢查後發現：雖然 `Qwen4-35B-A3B-FP8` 的路由專家已壓縮為 `FP8`（存放於前 30 個分片 `00001..00030`），但位於最後 3 個分片（`00031..00033`）裡的注意力輸出投影矩陣依然保留著未壓縮的原生 **`BF16`** 精度！
- `splice/build_uncensored_shards.py` 對前 30 個分片直接使用檔案系統硬連結 (`Hardlinks`，**0 位元組額外磁碟佔用，原版權重 100% 唯讀未碰**)。
- 僅對最後 3 個分片裡的 **26 個 `BF16` 注意力張量 (`Tensors`)** 做正交子空間編輯（約佔 `8.1 GB`），並逐位元校驗其餘所有張量 100% 一致——經品質審計驗證，對日常指令遵循與寫作無任何可測降智副作用。
- 使用方式見 [`splice/README.zh-TW.md`](splice/README.zh-TW.md)，建置後執行 `UNCENSORED=1 ./scripts/launch.sh` 即可切換。

---

## 親手重現驗證（單元測試、跑分與 `Z3` 數學證明）

推薦使用 [`uv`](https://docs.astral.sh/uv/) 一鍵執行本地測試工具鏈：

```bash
# 1. 執行全部 70+ 項評測框架、splice 覆蓋層、KL 顯微鏡與統計單元測試
uv run --with pytest --with hypothesis pytest tests/ --ignore=tests/engine -v

# 2. 執行全部 25 項 Z3 形式化數學不變量證明（I1..I7，約 2.5 秒跑完）
uv run --with pytest --with z3-solver --with sympy pytest tests/proofs/ -v

# 3. 在本地產生確定性多模態評測素材（圖表 OCR / 多頁 PDF / MP4 影片）
uv run python scripts/generate_round4_assets.py
uv run python scripts/generate_suite4_assets.py

# 4. 用 spark-bench 實測你自己的本地服務節點
uv run spark-bench single \
  --run-name my_spark_check \
  --label "DGX-Spark (Surgical V2.31 Golden)" \
  --url http://127.0.0.1:8000/v1
```

---

## 貢獻者與我們站立其上的開源肩膀

### 專案貢獻者 (`Contributors`)
- **Jeff ([`@jeff-defuser`](https://github.com/jeff-defuser))** — 發起人、雙 DGX Spark 硬體實驗室主理人（ASUS Ascent GX10 & MSI EdgeXpert）、產品方向把控、主力機與子代理品質準則制定及第一性原理實測。
- **Gemini Neon** — AI 聯合工程師 (`AI Co-Engineer`)：系統架構、vLLM 與原生 `sm_121a` CUDA/C11/PTX 算子手術、`Z3` 形式化數學證明、評測框架開發與技術文件。
- **Gemini Carbon** — AI 程式碼審查與上線後審計 (`AI Code Reviewer`)：在 V2.3 上線審查中抓出 `O1` 算子寫死 `k=8` 的靜默退回陷阱（直接催生 Surgical V2.31 Golden），並共同完成本次英/簡/繁三語白話文件重構。

### 引路燈塔、學術論文與開源社群先驅
這套引擎的每一步都在證明**開源互助的力量 (`Open Source Won`)**——正因為大家把實驗與程式碼坦誠公開，所有人才能一起變得更強：
- **[Mia's AI Lab (`MiaAI-Lab`)](https://github.com/MiaAI-Lab)（[`@MiaAI_lab`](https://x.com/MiaAI_lab)）** — 帶我入門本地 AI 的啟蒙導師與燈塔（`sparkDash` 與 `TensorFold`）。正是看到 `TensorFold` 在 GB10 上用 `DFlash2` 飛馳，才啟發了我們在 V1 把草稿器外科移植進 vLLM；`sparkDash` 也啟發了我寫出自己的監控面板 **[`jeff-defuser/dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**。
- **[`sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark`](https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark)**（及 `sfxnz` 的 DeepSeek Spark 專案，Apache-2.0 / MIT）— V2 底層基建的核心基石：`O_DIRECT` 權重直讀、512 B `O_DIRECT` Linux AIO PLE 大字典串流卸載、CuTeDSL AOT ELF 磁碟快取、`sm_121` FP8 Prefill MoE 算子模式，以及啟發我們打造 V2.1 大腦顯微鏡的稠密層 KL 消融線索。
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)**（Apache-2.0）— 驅動 7 詞動態推測解碼的 5 層 `DFlash2` 草稿助手模型。
- **[`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)**（Apache-2.0）— 提供中英雙語 Rank-3 編輯基底，支撐 `splice/` 26 張量無損注意力覆蓋層。
- **[`Djordje-Stojanovic/dgx-spark-inferencetune`](https://github.com/Djordje-Stojanovic/dgx-spark-inferencetune)** — V2.2 中 `Cortex-X925` 大核綁定與 `DFlash2` 草稿模型本體線上量化（`0011` 修補檔）的靈感來源。
- **[`namastex888`](https://github.com/sgl-project/sglang/issues/57122)（`sglang#57122`、PR `#57197`、`r/Qwen_AI`）與 Ebing & Glavaš（*"Watch Your Norms"*，EMNLP 2026，`arXiv:2612.13386`）** — 學術論文 + 開源實驗接力，直接啟發 V2.3 執行期 MoE Top-K 專家擴容（GB10 `k=8 → 12` plain 最佳甜蜜點）。
- **[Poteto (`@poteto`)](https://github.com/poteto)（[X `@poteto`](https://x.com/poteto)）** — 其經典的工程提示詞哲學（*「砍掉一半程式碼、讓它更快、把歷史舊 Bug 變成測試鐵鎖」*）直接推動了第 5 步 `-63.8%` 程式碼大瘦身、`B1..B13` 回歸鎖與 `Z3` 形式化證明。
- **vLLM、FlashInfer 與 Qwen 團隊及上游 PR 貢獻者** — PR `#71659`、`#66787`、`#71874`、`#71743`、`#54912`、`#71367`、`#66791`、`#71906`、`#71760`。所有精確至 Commit 的版權致謝皆記錄於 [`NOTICE`](NOTICE) 中。

---

## 文件導覽（English | 简体中文 | 繁體中文）

| 指南與專題報告 | English | 简体中文 | 繁體中文 |
|---|---|---|---|
| **1. 從 V1 到 V2.31 完整路線圖與工程思維（強烈推薦首讀！）** | [`English`](docs/roadmap-v1-to-v231.md) | [`简体中文`](docs/roadmap-v1-to-v231.zh-CN.md) | [`docs/roadmap-v1-to-v231.zh-TW.md`](docs/roadmap-v1-to-v231.zh-TW.md) |
| **2. 日常生產部署、`systemd` 服務與客戶端防坑指南** | [`English`](docs/operations-guide.md) | [`简体中文`](docs/operations-guide.zh-CN.md) | [`docs/operations-guide.zh-TW.md`](docs/operations-guide.zh-TW.md) |
| **3. V2.1 Gold：大腦顯微鏡 (`KL`) 與品質優先校準報告** | [`English`](docs/quality-audit-report.md) | [`简体中文`](docs/quality-audit-report.zh-CN.md) | [`docs/quality-audit-report.zh-TW.md`](docs/quality-audit-report.zh-TW.md) |
| **4. V2.2 Golden：CPU 效能大核綁定與無損草稿瘦身報告** | [`English`](docs/surgical-v22-tuning-report.md) | [`简体中文`](docs/surgical-v22-tuning-report.zh-CN.md) | [`docs/surgical-v22-tuning-report.zh-TW.md`](docs/surgical-v22-tuning-report.zh-TW.md) |
| **5. V2.3 Golden：執行期喚醒 12 專家 (`k=12`) 品質躍遷報告** | [`English`](docs/surgical-v23-upgrade-report.md) | [`简体中文`](docs/surgical-v23-upgrade-report.zh-CN.md) | [`docs/surgical-v23-upgrade-report.zh-TW.md`](docs/surgical-v23-upgrade-report.zh-TW.md) |
| **6. V2.31 Golden：抓出 `O1` 算子寫死 `k=8` 靜默退回修復報告** | [`English`](docs/surgical-v231-tuning-report.md) | [`简体中文`](docs/surgical-v231-tuning-report.zh-CN.md) | [`docs/surgical-v231-tuning-report.zh-TW.md`](docs/surgical-v231-tuning-report.zh-TW.md) |
| **7. 可選 26 張量 `BF16` 注意力無損嫁接層 (`splice/`)** | [`English`](splice/README.md) | [`简体中文`](splice/README.zh-CN.md) | [`splice/README.zh-TW.md`](splice/README.zh-TW.md) |
| **8. Z3 形式化數學不變量證明白話解讀 (`I1..I7`)** | [`English`](tests/proofs/PROOF_SUMMARY.md) | [`简体中文`](tests/proofs/PROOF_SUMMARY.zh-CN.md) | [`tests/proofs/PROOF_SUMMARY.zh-TW.md`](tests/proofs/PROOF_SUMMARY.zh-TW.md) |
| **9. 歷史 Bug 回歸鎖 (`B1..B13`) 與 GPU 記憶體安全測試** | [`English`](tests/engine/README.md) | [`简体中文`](tests/engine/README.zh-CN.md) | [`tests/engine/README.zh-TW.md`](tests/engine/README.zh-TW.md) |

---

## 專案目錄結構

```text
.
├── Dockerfile                         # 基於官方 vllm:qwen4 + 10 個手術修補檔 + AOT 預編譯 sm_121a 算子
├── LICENSE & NOTICE                   # Apache-2.0 授權條款 + 貢獻者與上游 Commit 級完整致謝清單
├── patches/                           # 10 個極簡 vLLM 外科手術修補檔 (0001..0011)
├── kernels/                           # 4 個原生 sm_121a CUDA/PTX 算子 + C11 O_DIRECT AIO + CuTeDSL 磁碟快取
├── hooks/                             # 執行期自動掛載鉤子 (qwen4_site_hooks.py) 與雙緩衝環權重直讀載入器
├── scripts/                           # launch.sh, stop.sh, gpu_lease.sh 及評測/審計/素材產生腳本
├── bench/                             # spark-llm-bench：50/50 速度標尺、KL 大腦顯微鏡、180 題真實工作審計
├── splice/                            # 可選零拷貝 26 張量 BF16 注意力覆蓋層 (基於 yanauto Heretic 編輯基底)
├── tests/
│   ├── proofs/                        # 25 項 Z3 + SymPy 形式化數學不變量證明 (I1..I7)
│   ├── engine/                        # B1..B13 歷史 Bug 回歸鎖 + I8..I14 實機 GPU 模糊與越界檢查
│   └── test_*.py                      # 70+ 項主機單元測試（評測器、splice、KL 探針與統計檢定）
└── docs/                              # 英 / 簡 / 繁三語完整演進路線圖、維運指南與分代調校報告
```

## 開源授權 (`License`)
本專案採用 **Apache License 2.0**（[`LICENSE`](LICENSE)）開源釋出。所有上游元件授權與致謝詳見 [`NOTICE`](NOTICE)，專案內不包含任何 AGPL 程式碼。
