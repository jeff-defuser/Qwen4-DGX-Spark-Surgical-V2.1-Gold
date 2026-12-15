# Qwen4-35B-A3B-FP8 — Surgical V2.31 Golden 日常生產部署與客戶端串接指南

<p><a href="operations-guide.md">English</a> | <a href="operations-guide.zh-CN.md">简体中文</a> | <strong>繁體中文</strong> | <a href="../README.zh-TW.md">← 返回 README</a> | <a href="roadmap-v1-to-v231.zh-TW.md">完整 V1→V2.31 路線圖</a></p>

- **正式釋出版本：** `Surgical V2.31 Golden` *（融合 V2.1 `knob_c` 全 `BF16` 稠密主幹組態 + V2.2 `Cortex-X925` 效能大核綁定與無損 `DFlash2` 草稿模型量化壓縮 + V2.3 `k=12` 專家擴容 + V2.31 通用 `O1` `top_k=1..16` / `MAX_M=20` 核心算子）*
- **Docker 容器映像檔標籤 (`Image Tag`)：** `qwen4-surgical-v2.31:golden`
- **目標硬體：** 單台 NVIDIA DGX Spark（`GB10 / sm_121a`，`121.6 GiB` 可用統一記憶體 `Unified Memory` —— 如 ASUS Ascent GX10、MSI EdgeXpert 或 NVIDIA DGX Spark 官方版）
- **配套審計與調校報告：** [`quality-audit-report.zh-TW.md`](quality-audit-report.zh-TW.md) (V2.1) | [`surgical-v22-tuning-report.zh-TW.md`](surgical-v22-tuning-report.zh-TW.md) (V2.2) | [`surgical-v23-upgrade-report.zh-TW.md`](surgical-v23-upgrade-report.zh-TW.md) (V2.3) | [`surgical-v231-tuning-report.zh-TW.md`](surgical-v231-tuning-report.zh-TW.md) (V2.31)

---

## 為什麼需要這份指南？

在終端機裡臨時執行一行指令測試模型並不複雜；但如果要將一個支援 **100 萬詞元上下文 (`1M Context`)** 的多模態大型語言模型，部署為一台**開機自動就緒、連續運作數週都不觸發固態硬碟交換空間 (`0 Swap`)、而且能穩定服務 Pi / OpenCode / Hermes 等寫程式智慧體 (`Coding Agents`)** 的日常主力機，有幾處關鍵設定需要事先處理妥當。

這份指南不會直接羅列參數請你照抄。我們會先結合硬體物理結構說明**每一組設定的作用**，再提供一份可直接啟用的 `systemd --user` 開機自啟服務範本，最後說明串接第三方客戶端時最常見的兩類 `HTTP 400` 相容性問題與解決方式。

---

## 1. `Surgical V2.31 Golden` 的五層物理設計說明

啟動腳本中的環境變數看起來較多，其實全部圍繞著 GB10 的兩項核心硬體特徵——**CPU 與 GPU 共享的 128 GB 統一記憶體池 (`Unified Memory`)**，以及 **`273 GB/s` 的記憶體頻寬上限 (`Memory Bandwidth`)**，分別解決 **5 個具體問題**：

1. **維持 35B 主模型核心層的運算精準度（V2.1 `knob_c` 品質優先組態）：**
   - `QWEN4_T21_HYBRID_DENSE=""`（留空即關閉有損壓縮 `T2-1`）：讓模型對精度最敏感的 **160 層稠密主幹網路 (`Dense Layers`: `shared_expert`、`gdn`、`qsa`)** 與 **24.8 萬詞表輸出頭 (`lm_head`)** 維持未壓縮的原生 **`BF16`** 精度。
   - 如 [V2.1 品質審計報告](quality-audit-report.zh-TW.md) 中的 `KL` 散度逐詞機率檢測所示：關閉 `T2-1` 後，事實偏移與嚴格 JSON 格式錯誤全部消除（`0` 格式錯誤、`0` 事實錯誤、`0` 重複死迴圈）。
2. **每生成一個詞元喚醒 12 位專家，並由原生 GPU 算子加速（V2.3 `k=12` + V2.31 `O1` 核心算子）：**
   - `--hf-overrides '{"text_config":{"num_experts_per_tok": 12}}'`：在執行期將每詞喚醒的專家數從預設 8 位擴充至 **12 位**（活躍專家參數容量增加 `+50%`），使 180 題真實工作評測總準確率從 `81.11%` 提升至 **`85.56%`**（其中本地子代理嚴格 JSON 與規則遵循準確率提升 `+14.0 pp`）。
   - `QWEN4_O1_MOE_W8A16=1` 搭配 `QWEN4_O1_MAX_M=20`：啟用 V2.31 升級後的原生 `sm_121a` TensorCore MoE 解碼算子 (`O1`)，動態支援 `1..16` 位專家，完整涵蓋單並行及雙並行下的 7 詞草稿批次核驗（`M=8` 與 `M=16`）。
3. **壓縮草稿模型體積，並將推論執行緒固定在高效能 CPU 核心上（V2.2 主模型 100% 無損提速）：**
   - `--cpuset-cpus=5-9,15-19`：將推論引擎執行緒固定在 GB10 的 10 顆 **`3.90 GHz` `Cortex-X925` 效能大核 (`Big Cores`)** 上，避免被 Linux 排程器分配至 `2.81 GHz` 的省電效率小核而拖慢算子派發。
   - `DFlash2` 動態推測解碼 (`Dynamic Speculative Decoding`)：由輕量草稿模型每次預先猜測 **7 個候選詞**，再由 35B 主模型一次性核驗，並依並行請求數自動調整步數（`DYNK_SCHEDULE=[[1,2,7],[3,4,4],[5,256,3]]`）。啟動載入時僅對草稿模型的靜態權重做線上量化壓縮（草稿 `lm_head` 與 `mlp/fc` 使用 `nvfp4`，草稿 `self_attn` 使用 `fp8`），同時保留草稿模型自身的對話快取為 `bfloat16`——既節省了 `1.73 GiB` 記憶體，又確保 35B 主模型輸出 **100% 位元級無損**。
   - `QWEN4_T22_PREFILL_MOE=1`（`T2-2` 長文件閱讀預填充算子，`M ≥ 2048`）與 `QWEN4_O6_DFLASH2_FAST=1`（`O6` 草稿上下文融合追加算子）協同加速長文本預填充。
4. **在 128 GB 統一記憶體中容納 100 萬詞元上下文，並維持零磁碟交換 (`0 Swap`)：**
   - `--max-model-len 1048576`（約一萬頁文件的容量），搭配 `--gpu-memory-utilization 0.75`、`FP8` 對話記憶快取 (`KV Cache`)、`FP8` 索引器快取 (`Indexer KV`) 以及緊湊打包的 `float16` Mamba 狀態快取（每 `1,024` 詞元區塊存放 `4` 個 Mamba 檢查點）。
   - `QWEN4_PLE_AIO=1` 與 `QWEN4_ODIRECT_LOAD=1`：將佔 9 個分片的詞組嵌入表 (`PLE`) 留在 NVMe 固態硬碟上按需非同步直讀 (`O_DIRECT` Linux AIO)，主模型載入時也繞過作業系統頁快取 (`Page Cache`) 的重複拷貝——在高負載下依然保留 **約 23–24 GiB 可用統一記憶體**。
5. **持久化算子編譯快取，熱啟動約 65 秒就緒：**
   - `QWEN4_CUTEDSL_DISK_CACHE=1` 搭配持久化的 `/cache/jit` 掛載目錄，在首次啟動時將 **54 個預熱編譯完成的 GPU 算子模組**寫入磁碟保存，之後每次重啟無需重新編譯約 5 分鐘，只需約一分鐘即可對外提供服務。

### 主力生產機實測基線（ASUS Ascent GX10 / DGX Spark）

| 生產核心指標 | V2.1 Gold 審計基線 (`knob_c`, `k=8`) | V2.31 Golden 目前預設 (`knob_c`, `k=12`) |
|---|---|---|
| **GPU 對話記憶池容量 (`KV Cache` @ 1M 上下文)** | **3,925,166 – 3,960,858 tokens**（`1M` 下 `3.74×–3.78×` 並行） | **~3,960,000 tokens**（官方原版的 `3.08 倍`） |
| **180 題真實工作總準確率** | `146/180 (81.11%)` | **`154/180 (85.56%)`** *（本地子代理 JSON 提升 `+14.0 pp`）* |
| **單流解碼生成速度 (`Decode Throughput`)** | R2 全套件潔淨均值 **83.07 tok/s** *（日常寫作：**58.11 tok/s**，TTFT P50 **153.5 ms**；長文：**75.49 tok/s**）* | `spark-bench` 短對話 **58.75 tok/s** / ~8K **54.50 tok/s** *（R2 20K–164K 長文均值 **72.4 tok/s**）* |
| **穩態剩餘可用統一記憶體 (`MemAvailable`)** | **~23 GiB**（R2 高壓最低 `MemAvailable_min = 21.71 GiB`） | `spark-bench` 高壓最低 **23.8 GiB** |
| **Swap 磁碟交換佔用 / 增長量** | **0 B / 0.00 MiB** | **0 B / 0.00 MiB** |
| **全範圍預熱壓力掃描**（`1K–240K`、`2×32K`/`4×8K` 並行、思考模式、800-tok 解碼） | **PASS**（`107 s`） | **PASS** |

---

## 2. 生產級開機自啟組態（`systemd --user` 使用者服務範本）

平時手動測試或除錯時，直接執行 `./scripts/launch.sh` 就已經涵蓋全部 V2.31 Golden 預設最佳化。如果希望 DGX Spark **開機自動在背景啟動模型服務**、異常退出時自動重啟，同時避免使用高權限的 `root` 系統級服務，推薦使用 Linux 原生的使用者級服務 (`systemd --user`)。

### 服務組態中的 4 項實用細節
- **`ExecStartPre` 預先建立編譯快取目錄：** 在 `~/.cache/qwen4-surgical-v21-golden-jit/` 下為 Triton、FlashInfer、CuTeDSL、Inductor、DeepGEMM 等建立獨立子資料夾，容器銷毀重建後也不會遺失編譯快取。
- **`--cpuset-cpus=5-9,15-19` 與 `--shm-size=16g`：** 綁定 10 顆 `3.90 GHz` 效能大核，並為行程間共享記憶體 (`Shared Memory`) 配置 16 GB 空間。
- **預設僅綁定本機 `127.0.0.1:8000`：** 避免未開啟身分驗證的推論連接埠直接暴露在區域網路或公網中。
- **`systemd` 正規表示式跳脫注意事項（使用 `[.]` 取代 `\.`）：** 在 `systemd` 的 `.service` 單元檔中，反斜線 `\` 會先被 `systemd` 自身的語法解析器消耗一層，容易破壞正規表示式。在 `--speculative-config` 的 `quantization_config` 中使用字元集 **`[.]`** 比對小數點，無需撰寫反斜線，更為穩妥。

先開啟目前使用者的背景常駐權限（登出 SSH 連線後服務仍可持續運作）：
```bash
loginctl enable-linger "$USER"
mkdir -p ~/.config/systemd/user
```

建立 `~/.config/systemd/user/qwen4-surgical-v231.service`*（若先前已設定過 `qwen4-surgical-v23.service`，直接更新該檔案內容即可）*：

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

啟動服務並檢查運作狀態：
```bash
systemctl --user daemon-reload
systemctl --user enable --now qwen4-surgical-v231.service
docker logs -f --tail 100 qwen4-35b-fp8
free -h && nvidia-smi --query-gpu=name,clocks.gr,temperature.gpu,power.draw --format=csv
```

> **常見執行期參數調整（無需重新建置映像檔）：**
> - **切換至 V2.2 高解碼速度模式（`k=8`，短對話 `68.2 tok/s` / 8K `74.2 tok/s`）：** 將 `"num_experts_per_tok": 12` 改為 `"num_experts_per_tok": 8`（或執行 `NUM_EXPERTS_PER_TOK=8 ./scripts/launch.sh`）。
> - **掛載可選的 26 張量 `BF16` 注意力無損覆蓋層（`U1`，詳見 [`../splice/README.zh-TW.md`](../splice/README.zh-TW.md)）：** 將模型掛載路徑改為 `-v %h/models/Qwen4-35B-A3B-FP8-uncensored:/model:ro`（或傳入 `UNCENSORED=1` 給 `scripts/launch.sh`）。
> - **切換全精度 `float32` Mamba 狀態（`knob_cb`，約 `377 萬` KV tokens）：** 將 `--mamba-ssm-cache-dtype float16` 改為 `--mamba-ssm-cache-dtype float32`。
> - **跨裝置遠端安全存取（Tailscale）：** 請維持 vLLM 僅監聽 `127.0.0.1`，外層透過具備身分驗證的反向代理伺服器 (`Reverse Proxy`) 或 `tailscale serve` 提供加密 HTTPS 存取入口，不要將無驗證的 `8000` 連接埠直接暴露至公網。

---

## 3. 串接寫程式智慧體 (`Coding Agents`) 與常見 `HTTP 400` 相容性注意事項

服務就緒後，會在 `http://127.0.0.1:8000/v1` 提供標準 OpenAI 相容介面：
- **支援的 API 端點 (`Endpoints`)：** `/v1/responses`*（推薦用於現代寫程式 Agent）*、`/v1/chat/completions`、`/v1/completions`、`/v1/models`
- **同時註冊的三個模型名稱：** `Qwen4-35B-A3B`、`Qwen4-35B-A3B-FP8`、`Qwen/Qwen4-35B-A3B-FP8`（填寫任一個皆可識別，避免客戶端因後綴差異而報錯）
- **上下文與單次輸出上限：** `contextWindow = 1,048,576`（`1M`），客戶端推薦設定 `maxTokens = 32,768`
- **支援模態 (`Modalities`)：** `text`、`image`（多模態視覺輸入已開啟，`--skip-mm-profiling` 僅跳過啟動期冗餘的記憶體探測以縮短啟動時間）

### 注意事項一：`reasoning_effort` 思考強度設定值範圍

不少第三方 AI 客戶端與寫程式工具（如 Pi、Hermes、OpenCode、Kimi Code 等）沿用了 OpenAI 的預設參數，在請求中預設送出 `"reasoning_effort": "medium"`。**而 Qwen4 官方對話範本並未定義 `"medium"` 這一檔位——一旦傳入該值，伺服器會拒絕請求並回傳 `HTTP 400`。**

- **支援設定值（正常處理）：** `none`（或 `off`，關閉思考直接輸出）、`low`、**`high`** *（推薦設為日常預設值）*、`xhigh`
- **不支援設定值（回傳 `HTTP 400`）：** `minimal`、**`medium`**、`max` —— 設定客戶端時，請先檢查並將預設的 `medium` 改為 **`high`**。

### 注意事項二：多模態寫程式 Agent 串接 Rust 前端 (`/v1/responses`) 的請求正規化

為了降低閘道層的 CPU 開銷，我們啟用了 vLLM 的高效能 Rust 前端（`VLLM_USE_RUST_FRONTEND=1`，底層為 `vllm-rs`）。它的轉發效率高，但對 `/v1/responses` 請求結構的校驗比雲端 OpenAI 介面更嚴格。像 **Pi (`pi-ai`)** 這類依賴多輪工具呼叫與網頁截圖的寫程式 Agent，送出的以下兩類欄位結構會觸發 `HTTP 400`：

1. **包含加密思考請求欄位（非空 `include`，如 `["reasoning.encrypted_content"]`）：** 雲端 OpenAI 介面不回傳明文思維鏈，而是透過加密欄位供下一輪續寫，因此客戶端會附帶 `include` 索取該欄位。本地 Qwen4 預設直接回傳明文 `<think>` 思考區塊，`vllm-rs` 遇到非空 `include` 欄位會報 `400` 錯誤。**處理方式：** 在轉發前移除頂層的 `include` 欄位即可。
2. **工具回傳結果中直接內嵌圖片（`function_call_output.output` 中包含 `input_image`）：** 當 Agent 呼叫瀏覽器截圖或繪圖工具時，常會將圖片直接放在工具回傳值中送回。目前 `vllm-rs` 要求 `function_call_output` 內僅包含純文字（否則報錯 `function_call_output only supports text content parts; got part type 'input_image'`）。**處理方式：** 保留工具輸出中的文字內容（若僅有圖片無文字，則填入一句簡短的文字佔位說明），並將其中攜帶的 `input_image` 標註對應的呼叫編號 (`call_id`)，移至緊接在該批工具輸出之後的下一條 `user` 使用者訊息中。如此一來，模型既能正常讀取圖片，先前歷史訊息的內容也無需更動，**前綴快取 (`Prefix Caching`) 依然可以 100% 命中**。

在本機的輕量反向代理伺服器（攔截 `POST /v1/responses`）中加入以下 Python 請求正規化函式，即可解決上述兩類相容性報錯：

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

### 快速健康自檢 (`Quick Health Check`)
隨時可在終端機執行以下指令，確認推論服務在線且回應正常：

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

### 下一步：安裝面向 Pi 與 Hermes 的長週期子代理調度範本 (`harness/`, `v0.5.1`)
如果你需要讓本地 `Qwen4-35B-A3B` 連續數小時自主執行批次處理、髒資料清洗、多模組修 Bug 或故障鑑識（已通過 `1,460+` 項任務與三端 `c=16` 滿載並行驗證，且不觸碰日常主對話雲端模型組態），可直接複製 **[`../harness/README.zh-TW.md`](../harness/README.zh-TW.md)** 中的分角色子代理與盲審範本。
