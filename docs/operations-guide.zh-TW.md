# Qwen4-35B-A3B-FP8 — Surgical V2.31 Golden 日常生產部署與客戶端防坑指南

<p><a href="operations-guide.md">English</a> | <a href="operations-guide.zh-CN.md">简体中文</a> | <strong>繁體中文</strong> | <a href="../README.zh-TW.md">← 返回 README</a> | <a href="roadmap-v1-to-v231.zh-TW.md">完整 V1→V2.31 路線圖</a></p>

- **正式釋出版本：** `Surgical V2.31 Golden` *（融合 V2.1 `knob_c` 全 `BF16` 主幹護盾 + V2.2 `Cortex-X925` 效能大核綁定與無損 `DFlash2` 草稿瘦身 + V2.3 `k=12` 專家擴容 + V2.31 通用 `O1` `top_k=1..16` / `MAX_M=20` 核心算子）*
- **Docker 容器映像檔標籤 (`Image Tag`)：** `qwen4-surgical-v2.31:golden`
- **目標硬體：** 單台 NVIDIA DGX Spark（`GB10 / sm_121a`，`121.6 GiB` 可用統一記憶體 `Unified Memory` —— 如 ASUS Ascent GX10、MSI EdgeXpert 或 NVIDIA DGX Spark 官方版）
- **配套審計與調校報告：** [`quality-audit-report.zh-TW.md`](quality-audit-report.zh-TW.md) (V2.1) | [`surgical-v22-tuning-report.zh-TW.md`](surgical-v22-tuning-report.zh-TW.md) (V2.2) | [`surgical-v23-upgrade-report.zh-TW.md`](surgical-v23-upgrade-report.zh-TW.md) (V2.3) | [`surgical-v231-tuning-report.zh-TW.md`](surgical-v231-tuning-report.zh-TW.md) (V2.31)

---

## 為什麼需要這份指南？（把實驗室引擎變成省心的 24 小時桌面家電）

在終端機裡臨時敲一行指令跑個分很容易；但要把一個支援 **100 萬詞元上下文 (`1M Context`)** 的多模態大型語言模型，變成一台**開機自動就緒、連續運作數週都不觸發固態硬碟交換空間 (`0 Swap`)、而且能穩穩接住 Pi / OpenCode / Hermes 等嚴苛寫程式智慧體 (`Coding Agents`)** 的安靜桌面主力機，中間藏著幾個新手極易踩坑的眉角。

這份指南不走「先丟一整頁天書參數叫你照抄」的老路。我們會先從硬體物理常識講清楚**每一組設定為什麼要這樣開**，再提供一份可直接啟用的 `systemd --user` 開機自啟服務範本，最後把串接第三方客戶端最常見的兩個 `HTTP 400` 報錯一次幫你徹底排雷。

---

## 1. 一眼看懂 `Surgical V2.31 Golden` 的五層物理設計

如果直接打開啟動腳本看那一長串環境變數，很容易眼花撩亂。其實它們全部圍繞著 GB10 的「**128 GB 共享大客廳 (`Unified Memory`)**」與「**`273 GB/s` 窄走廊 (`Memory Bandwidth`)**」，各司其職地負責 **5 件白話文的事**：

1. **守住 35B 主腦的思考精準度（V2.1 `knob_c` 品質優先護盾）：**
   - `QWEN4_T21_HYBRID_DENSE=""`（留空即關閉有損 `T2-1`）：讓模型最敏感的 **160 層稠密主幹網路 (`Dense Layers`: `shared_expert`、`gdn`、`qsa`)** 與 **24.8 萬詞表輸出頭 (`lm_head`)** 維持未壓縮的原生 **`BF16`** 高精度。
   - 正如我們在 [V2.1 品質審計報告](quality-audit-report.zh-TW.md) 中用「大腦顯微鏡」證實的：關掉 `T2-1` 後，事實漂移與嚴格 JSON 格式崩壞 **100% 清零**（`0` 格式錯誤、`0` 事實錯誤、`0` 重複死迴圈）。
2. **每寫一詞喚醒 12 位專家會診，並跑在專屬 GPU 快車道上（V2.3 `k=12` + V2.31 `O1` 核心算子）：**
   - `--hf-overrides '{"text_config":{"num_experts_per_tok": 12}}'`：在執行期將每詞喚醒的專家數從預設 8 位擴充至 **12 位**（活躍專家知識容量 `+50%`），讓 180 題真實工作準確率從 `81.11%` 躍升至 **`85.56%`**（子代理嚴格 JSON 與規則遵循暴漲 `+14.0 pp`）。
   - `QWEN4_O1_MOE_W8A16=1` 搭配 `QWEN4_O1_MAX_M=20`：啟用 V2.31 升級後的原生 `sm_121a` TensorCore MoE 解碼算子 (`O1`)，動態支援 `1..16` 位專家，穩穩涵蓋單人及雙人 7 詞草稿批次核驗（`M=8` 與 `M=16`）。
3. **讓速記小助手輕裝快跑，讓效能大核全力運作（V2.2 100% 主腦無損提速）：**
   - `--cpuset-cpus=5-9,15-19`：將引擎執行緒鎖定在 GB10 的 10 顆 **`3.90 GHz` `Cortex-X925` 效能大核 (`Big Cores`)** 上，防止 Linux 排程器誤將其停靠到 `2.81 GHz` 省電小核上打瞌睡。
   - `DFlash2` 動態推測解碼 (`Dynamic Speculative Decoding`)：小草稿助手一口氣先猜 **7 個詞**，並依並行人數自動換檔（`DYNK_SCHEDULE=[[1,2,7],[3,4,4],[5,256,3]]`）；載入時僅替草稿助手本體做線上瘦身（草稿 `lm_head` 與 `mlp/fc` 用 `nvfp4`，草稿 `self_attn` 用 `fp8`），同時保留草稿自身記憶為 `bfloat16`——既省下 `1.73 GiB` 記憶體，又對 35B 主腦輸出 **100% 位元級無損**。
   - `QWEN4_T22_PREFILL_MOE=1`（`T2-2` 長文件閱讀預填充算子，`M ≥ 2048`）與 `QWEN4_O6_DFLASH2_FAST=1`（`O6` 草稿上下文融合追加算子）協同加速長文閱讀。
4. **在一間 128 GB 客廳裡裝進 100 萬詞元上下文，且零固態硬碟卡頓 (`0 Swap`)：**
   - `--max-model-len 1048576`（約一萬頁書籍），搭配 `--gpu-memory-utilization 0.75`、`FP8` 對話記憶快取 (`KV Cache`)、`FP8` 索引器快取 (`Indexer KV`) 以及緊湊打包的 `float16` Mamba 狀態記憶（每 `1,024` 詞頁塞入 `4` 個 Mamba 檢查點）。
   - `QWEN4_PLE_AIO=1` 與 `QWEN4_ODIRECT_LOAD=1`：把佔 9 個分片的超大詞組字典 (`PLE`) 留在 NVMe 固態硬碟上按需非同步直讀 (`O_DIRECT` Linux AIO)，主模型載入也繞過系統頁快取 (`Page Cache`) 重複拷貝——高負載下依然留出 **約 23–24 GiB 可用統一記憶體**。
5. **約 65 秒熱啟動就緒（告別每次重啟乾等 5 分鐘）：**
   - `QWEN4_CUTEDSL_DISK_CACHE=1` 搭配持久化的 `/cache/jit` 掛載目錄，在首次啟動時將 **54 個預熱編譯好的 GPU 算子模組**存盤快取，之後每次重啟只需約一分鐘即可對外提供服務。

### 主力生產機實測基線（ASUS Ascent GX10 / DGX Spark）

| 生產核心指標 | V2.1 Gold 審計基線 (`knob_c`, `k=8`) | V2.31 Golden 目前預設 (`knob_c`, `k=12`) |
|---|---|---|
| **GPU 對話記憶池容量 (`KV Cache` @ 1M 上下文)** | **3,925,166 – 3,960,858 tokens**（`1M` 下 `3.74×–3.78×` 並行） | **~3,960,000 tokens**（官方原版的 `3.08 倍`） |
| **180 題真實工作總準確率** | `146/180 (81.11%)` | **`154/180 (85.56%)`** *（子代理 JSON 大漲 `+14.0 pp`）* |
| **單人吐字解碼速度 (`Decode Throughput`)** | R2 全套件潔淨均值 **83.07 tok/s** *（日常寫作：**58.11 tok/s**，TTFT P50 **153.5 ms**；長文：**75.49 tok/s**）* | `spark-bench` 短對話 **58.75 tok/s** / ~8K **54.50 tok/s** *（R2 20K–164K 長文均值 **72.4 tok/s**）* |
| **穩態剩餘可用統一記憶體 (`MemAvailable`)** | **~23 GiB**（R2 高壓最低 `MemAvailable_min = 21.71 GiB`） | `spark-bench` 高壓最低 **23.8 GiB** |
| **Swap 磁碟交換佔用 / 增長量** | **0 B / 0.00 MiB** | **0 B / 0.00 MiB** |
| **全範圍預熱壓力掃描**（`1K–240K`、`2×32K`/`4×8K` 並行、思考模式、800-tok 解碼） | **PASS**（`107 s`） | **PASS** |

---

## 2. 生產級開機自啟組態（`systemd --user` 使用者服務範本）

平時手動體驗或做實驗，直接執行 `./scripts/launch.sh` 就已經涵蓋全部 V2.31 Golden 預設最佳化。如果你想讓 DGX Spark **開機自動在背景拉起模型服務**、異常退出自動重啟，同時又不需要動用高風險的 `root` 系統級服務，推薦使用 Linux 原生的使用者級服務 (`systemd --user`)。

### 貼上前先看懂這 4 個貼心細節
- **`ExecStartPre` 預先建立編譯快取目錄：** 在 `~/.cache/qwen4-surgical-v21-golden-jit/` 下替 Triton、FlashInfer、CuTeDSL、Inductor、DeepGEMM 等建立獨立資料夾，容器銷毀重建也不會遺失編譯成果。
- **`--cpuset-cpus=5-9,15-19` 與 `--shm-size=16g`：** 鎖定 10 顆 `3.90 GHz` 效能大核，並替行程間共享記憶體 (`Shared Memory`) 預留充足的 16 GB 空間。
- **預設僅綁定本機 `127.0.0.1:8000`：** 防止未經身分驗證的推論連接埠直接暴露在區域網路或公網上。
- **`systemd` 正規表示式跳脫小撇步（為什麼寫 `[.]` 而不寫 `\.`）：** 在 `systemd` 的 `.service` 單元檔裡，反斜線 `\` 會先被 `systemd` 自己的語法解析器吃掉一層，很容易把正規表示式改壞。在 `--speculative-config` 的 `quantization_config` 裡用字元集 **`[.]`** 比對小數點，完全不需要反斜線，乾淨又零失誤！

先開啟當前使用者的背景常駐權限（這樣登出 SSH 後服務也不會被系統關閉）：
```bash
loginctl enable-linger "$USER"
mkdir -p ~/.config/systemd/user
```

建立 `~/.config/systemd/user/qwen4-surgical-v231.service`*（如果你先前已設定過 `qwen4-surgical-v23.service`，直接更新該檔案內容即可）*：

```ini
[Unit]
Description=Qwen4-35B-A3B-FP8 Surgical V2.31 Golden (k=12 plain, O1 top_k=1..16 MAX_M=20, 1M ctx, Full BF16 dense+lm_head, X925 pinned, DFlash2 quant)
After=network-online.target docker.service

[Service]
Type=simple
Restart=on-failure
RestartSec=10
ExecStartPre=-/usr/bin/docker rm -f qwen4-35b-fp8
ExecStartPre=/usr/bin/mkdir -p %h/.cache/qwen4-surgical-v21-golden-jit/triton \
  %h/.cache/qwen4-surgical-v21-golden-jit/vllm \
  %h/.cache/qwen4-surgical-v21-golden-jit/flashinfer \
  %h/.cache/qwen4-surgical-v21-golden-jit/inductor \
  %h/.cache/qwen4-surgical-v21-golden-jit/cuda \
  %h/.cache/qwen4-surgical-v21-golden-jit/deepgemm \
  %h/.cache/qwen4-surgical-v21-golden-jit/torch_extensions \
  %h/.cache/qwen4-surgical-v21-golden-jit/cutedsl \
  %h/.cache/qwen4-surgical-v21-golden-jit/b12x \
  %h/.cache/qwen4-surgical-v21-golden-jit/xdg
ExecStart=/usr/bin/docker run --rm --name qwen4-35b-fp8 \
  --cpuset-cpus=5-9,15-19 \
  --gpus all --ipc=host --network host --shm-size=16g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v %h/models/Qwen4-35B-A3B-FP8:/model:ro \
  -v %h/models/Qwen4-35B-A3B-Dflash2:/drafter:ro \
  -v %h/.cache/qwen4-surgical-v21-golden-jit:/cache/jit \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e VLLM_USE_RUST_FRONTEND=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -e TRITON_CACHE_DIR=/cache/jit/triton -e VLLM_CACHE_ROOT=/cache/jit/vllm \
  -e FLASHINFER_WORKSPACE_BASE=/cache/jit/flashinfer \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/jit/inductor -e CUDA_CACHE_PATH=/cache/jit/cuda \
  -e DG_JIT_CACHE_DIR=/cache/jit/deepgemm -e TORCH_EXTENSIONS_DIR=/cache/jit/torch_extensions \
  -e CUTE_DSL_CACHE_DIR=/cache/jit/cutedsl -e B12X_COMPILE_CACHE_DIR=/cache/jit/b12x \
  -e XDG_CACHE_HOME=/cache/jit/xdg \
  -e VLLM_QWEN4_PACKED_BLOCK_SIZE=1024 -e VLLM_QWEN4_MIN_MAMBA_STATES_PER_BLOCK=4 \
  -e QWEN4_DFLASH_AUX_MODE=post_mix \
  -e QWEN4_PLE_AIO=1 -e QWEN4_PLE_AIO_ASYNC=1 -e QWEN4_PLE_AIO_ASYNC_MIN_TOKENS=257 \
  -e QWEN4_PLE_AIO_THREADS=4 -e QWEN4_PLE_AIO_QD=64 -e QWEN4_ODIRECT_LOAD=1 \
  -e QWEN4_CUTEDSL_DISK_CACHE=1 \
  -e QWEN4_O1_MOE_W8A16=1 -e QWEN4_O1_MAX_M=20 \
  -e QWEN4_T22_PREFILL_MOE=1 -e QWEN4_T22_MIN_M=2048 -e QWEN4_T22_BM_MODE=0 \
  -e QWEN4_T21_HYBRID_DENSE= -e QWEN4_O2_DENSE_TC=1 \
  -e QWEN4_O6_DFLASH2_FAST=1 -e QWEN4_O6_CONV_EDGE=0 \
  qwen4-surgical-v2.31:golden /model \
  --served-model-name Qwen4-35B-A3B Qwen4-35B-A3B-FP8 Qwen/Qwen4-35B-A3B-FP8 \
  --host 127.0.0.1 --port 8000 --trust-remote-code \
  --hf-overrides '{"text_config":{"num_experts_per_tok": 12}}' \
  --tensor-parallel-size 1 \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --mamba-ssm-cache-dtype float16 --gpu-memory-utilization 0.75 \
  --max-model-len 1048576 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --disable-flashinfer-autotune --moe-backend triton \
  --skip-mm-profiling --enable-auto-tool-choice \
  --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --engram-config '{"disk_offload": true}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,32,64,128,256],"decode_cudagraph_capture_request_sizes":[1,2,4,8,16]}' \
  --speculative-config '{"method":"dflash","model":"/drafter","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16","draft_lm_head_quantization":"nvfp4","num_speculative_tokens_per_batch_size":[[1,2,7],[3,4,4],[5,256,3]],"quantization_config":{"targets":{"re:.*[.]mlp[.](gate_up_proj|down_proj)$":"nvfp4_weight_only","re:.*[.]fc$":"nvfp4_weight_only","re:.*[.]self_attn[.](qkv_proj|o_proj)$":"fp8_per_block"}}}'
ExecStop=/usr/bin/docker stop -t 15 qwen4-35b-fp8

[Install]
WantedBy=default.target
```

啟動服務並進行日常健康巡檢：
```bash
systemctl --user daemon-reload
systemctl --user enable --now qwen4-surgical-v231.service
docker logs -f --tail 100 qwen4-35b-fp8
free -h && nvidia-smi --query-gpu=name,clocks.gr,temperature.gpu,power.draw --format=csv
```

> **常見執行期微調（無需重新建置映像檔）：**
> - **切換至 V2.2 極致吐字速度模式（`k=8`，短對話 `68.2 tok/s` / 8K `74.2 tok/s`）：** 將 `"num_experts_per_tok": 12` 改為 `"num_experts_per_tok": 8`（或使用腳本 `NUM_EXPERTS_PER_TOK=8 ./scripts/launch.sh`）。
> - **掛載可選的 26 張量 `BF16` 注意力無損覆蓋層（`U1`，詳見 [`../splice/README.zh-TW.md`](../splice/README.zh-TW.md)）：** 將模型掛載路徑改為 `-v %h/models/Qwen4-35B-A3B-FP8-uncensored:/model:ro`（或傳入 `UNCENSORED=1` 給 `scripts/launch.sh`）。
> - **切換全精度 `float32` Mamba 狀態（`knob_cb`，約 `377 萬` KV tokens）：** 將 `--mamba-ssm-cache-dtype float16` 改為 `--mamba-ssm-cache-dtype float32`。
> - **跨裝置遠端安全存取（Tailscale）：** 請維持 vLLM 僅監聽 `127.0.0.1`，外層透過具備身分驗證的反向代理伺服器 (`Reverse Proxy`) 或 `tailscale serve` 暴露加密 HTTPS 入口，切勿將裸 `8000` 連接埠直接暴露至公網。

---

## 3. 串接寫程式智慧體 (`Coding Agents`) 與兩個必看 `HTTP 400` 防坑指南

服務就緒後，會在 `http://127.0.0.1:8000/v1` 提供標準 OpenAI 相容介面：
- **支援的 API 端點 (`Endpoints`)：** `/v1/responses`*（最推薦用於現代寫程式 Agent）*、`/v1/chat/completions`、`/v1/completions`、`/v1/models`
- **同時註冊的三個模型別名：** `Qwen4-35B-A3B`、`Qwen4-35B-A3B-FP8`、`Qwen/Qwen4-35B-A3B-FP8`（填哪一個都能通，徹底避免客戶端因名稱差個後綴而報錯）
- **上下文與單次輸出上限：** `contextWindow = 1,048,576`（`1M`），客戶端推薦設定 `maxTokens = 32,768`
- **支援模態 (`Modalities`)：** `text`、`image`（多模態視覺已開啟，`--skip-mm-profiling` 只是跳過啟動期冗餘的記憶體探測以加快啟動速度）

### 第一大坑（90% 的人第一次都會踩！）：`reasoning_effort` 思考強度設定值限制

許多第三方 AI 客戶端與寫程式助手（如 Pi、Hermes、OpenCode、Kimi Code 等）照搬了 OpenAI 的預設習慣，在背景悄悄送出 `"reasoning_effort": "medium"`。**但 Qwen4 官方對話範本裡根本沒有定義 `"medium"` 這一檔——只要傳進來，伺服器就會當場拒絕並回傳 `HTTP 400`！**

- **合法設定值（正常放行）：** `none`（或 `off`，不思考秒回）、`low`、**`high`** *（強烈推薦設為日常預設值）*、`xhigh`
- **非法設定值（直接報 `HTTP 400`）：** `minimal`、**`medium`**、`max` —— 在設定任何客戶端前，請務必檢查並把預設的 `medium` 改成 **`high`**！

### 第二大坑：讓 Pi 等多模態寫程式 Agent 順暢串接高速 Rust 前端 (`/v1/responses`)

為了把閘道層的 CPU 開銷壓到最低，我們開啟了 vLLM 的高效能 Rust 前端（`VLLM_USE_RUST_FRONTEND=1`，底層為 `vllm-rs`）。它速度極快，但對 `/v1/responses` 請求格式的校驗比雲端 OpenAI 更嚴格。像 **Pi (`pi-ai`)** 這類深度依賴多輪工具呼叫與網頁截圖的寫程式 Agent，送出的兩種請求結構會撞上 `HTTP 400`：

1. **請求加密思考欄位（非空 `include`，如 `["reasoning.encrypted_content"]`）：** 雲端 OpenAI 不公開原始思維鏈，只給一串加密密文，因此 Agent 會在請求裡帶上 `include` 索取這串密文以便下一輪續寫。但我們本地的 Qwen4 本來就大方地直接回傳明文 `<think>` 思考區塊，`vllm-rs` 看到非空 `include` 反而不認得並報錯 `400`。**解決方式：** 在轉發前直接移除頂層的 `include` 欄位即可。
2. **工具回傳結果裡直接塞了截圖（`function_call_output.output` 中包含 `input_image`）：** 當 Agent 呼叫瀏覽器截圖或繪圖工具時，往往會把圖片直接裝進工具回傳值裡送回來。但目前 `vllm-rs` 規定工具輸出裡只能放純文字（否則報錯 `function_call_output only supports text content parts; got part type 'input_image'`）。**解決方式：** 把工具輸出裡的文字留下（若只有圖片沒文字，就填一句佔位提示），再把裡面的 `input_image` 圖片標上對應的呼叫編號 (`call_id`)，「拎」到緊接著這批工具輸出後面的下一條 `user` 使用者訊息裡。如此一來，不僅模型能清清楚楚看見截圖，而且前面的歷史對話一字未改，**前綴快取 (`Prefix Caching`) 依然 100% 命中！**

只需在你本機的輕量反向代理伺服器（攔截 `POST /v1/responses`）裡放上以下這段經過實戰檢驗的 Python 正規化函式，所有現代寫程式 Agent 就能零報錯順暢運作：

```python
import json
from typing import Any

def normalize_responses_body(body: bytes | None) -> bytes | None:
    if not body:
        return body
    try:
        doc = json.loads(body)
    except ValueError:
        return body
    if not isinstance(doc, dict):
        return body

    changed = doc.pop("include", None) is not None
    items = doc.get("input")
    if isinstance(items, list):
        new_items: list[Any] = []
        pending_images: list[dict[str, Any]] = []
        input_changed = False

        def flush_images() -> None:
            if pending_images:
                new_items.append({"role": "user", "content": list(pending_images)})
                pending_images.clear()

        for item in items:
            if isinstance(item, dict) and item.get("type") == "function_call_output":
                output = item.get("output")
                if isinstance(output, list):
                    kept = [p for p in output if not (isinstance(p, dict) and p.get("type") == "input_image")]
                    images = [p for p in output if isinstance(p, dict) and p.get("type") == "input_image"]
                    if images:
                        input_changed = True
                        rewritten = dict(item)
                        rewritten["output"] = kept if kept else "[image attached in following user message]"
                        new_items.append(rewritten)
                        call_id = item.get("call_id")
                        label = f"Attached image(s) from tool output ({call_id}):" if call_id else "Attached image(s) from tool output:"
                        pending_images.append({"type": "input_text", "text": label})
                        pending_images.extend(images)
                        continue
                new_items.append(item)
            else:
                flush_images()
                new_items.append(item)
        flush_images()
        if input_changed:
            doc["input"] = new_items
            changed = True

    return json.dumps(doc).encode() if changed else body
```

### 兩秒快速健康自檢 (`Quick Health Check`)
隨時在終端機貼上這段指令，確認引擎在線且回應正常：

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
curl -sS "$OPENAI_BASE_URL/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "reasoning_effort": "none",
    "max_tokens": 16
  }'
```
