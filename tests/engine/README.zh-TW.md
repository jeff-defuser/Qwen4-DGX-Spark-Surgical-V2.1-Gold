# Surgical V2.31 Golden —— 歷史 Bug 回歸測試 (`B1..B13`) 與實機 GPU 記憶體安全測試 (`I8..I14`)

<p><a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a> | <strong>繁體中文</strong> | <a href="../../README.zh-TW.md">← 返回主 README</a> | <a href="../../docs/roadmap-v1-to-v231.zh-TW.md">V1→V2.31 完整演進路線圖</a></p>

## 測試設計目的：以自動化回歸測試防止歷史故障復發

在演進路線圖的**第 5 步**中，參考 **[Poteto (`@poteto`)](https://github.com/poteto)**（[X `@poteto`](https://x.com/poteto)）關於程式碼精簡與測試強化的工程實踐（精簡 50% 的冗餘程式碼以提升效率，並將過去遇到的每一個故障轉化為長期保留的回歸測試保護），我們確立了一條第一性原理 (`First-Principles`) 工程準則：

> **從 `V1` 到 `V2.31` 演進過程中遇到的每一個真實故障 (`Bug`)，在修復程式碼之外都必須撰寫對應的自動化回歸測試，防止未來的迭代、社群提交或輔助寫程式工具再次引入同類問題。**

如果說 [`tests/proofs/PROOF_SUMMARY.zh-TW.md`](../proofs/PROOF_SUMMARY.zh-TW.md) 是使用微軟 `Z3` 求解器在離線環境下證明底層數學不變量（`I1..I7`），那麼本目錄（`tests/engine/`）中的測試則是**直接執行於 NVIDIA DGX Spark（`GB10`, `sm_121a`）的 `qwen4-surgical-v2.31:golden` 生產容器映像檔內部**，實際檢驗 `/work/hooks`、`/work/kernels`、`/work/scripts/launch.sh` 以及套用修補檔後的 vLLM 核心模組。

---

## 回歸測試涵蓋範圍（通俗說明對照表）

### 1. 歷史 Bug 回歸與屬性測試 (`B1..B13`)

其中 `B1..B12` 直接在 DGX Spark 的 GPU 容器內實機執行（`tests/engine/test_historical_bugs_msi.py`），`B13` 在主機端執行（[`tests/test_historical_bugs.py`](../test_historical_bugs.py)）並維護統一的 `B1..B13` 編號映射表：

| 編號 | 對應元件 / 修補檔 | 所防止的歷史問題（通俗說明） |
|---|---|---|
| **`B1`** | `0002`（`DFlash2` 上下文槽位） | 防止對話長度達到 `1M`（百萬詞元）上限（`query_pos >= max_model_len`）時，`DFlash2` 草稿查詢位置回繞並覆寫前面正常對話的快取槽位 (`Slot Aliasing`)。 |
| **`B2`** | `0004`（`qsa_indexer.py`） | 確保 QSA 注意力環形緩衝區擴容函式（`qsa_ring_capacity`）在單步預測 7 個詞（`K=5..8`）時始終嚴格對齊區塊邊界，不再觸發整除斷言錯誤。 |
| **`B3`** | `0008`（`ops/qsa.py`） | 修復僅比對桌上型顯示卡 `(12, 0)` 的固定版本號判斷，確保 DGX Spark 的 `GB10` 晶片（運算能力 `(12, 1)` / `sm_121a`）正確啟用 Blackwell 原生加速路徑。 |
| **`B4`** | `0006`（`low_latency_gemm.py`, `hyperconnection.py`） | 確保單卡（`TP=1`）下的小批次窄矩陣乘法（`N × 2048`）、未量化 `BF16` 詞表頭 `ParallelLMHead` 與超連接層 `hc_up_gate_mix` 皆正確呼叫 `sm_121` 高速算子。 |
| **`B5`** | `0003` + `0007` + `hooks/` | 驗證 `DFlash2` 組態選項解析，並確保草稿模型在主模型執行任何載入後量化**之前**先複製未壓縮的原生 `BF16` 詞表輸出頭（`lm_head`），避免草稿預測失真。 |
| **`B6`** | `0001`（`DFlash2` 輔助特徵探針） | 確保 5 層 `DFlash2` 從主模型第 `[19, 23, 27, 31, 35]` 層擷取中間特徵（對應 `[20, 24, 28, 32, 36]` 層入口）時，準確取得經過超連接 (`HC`) 與 `PLE` 混合後的張量。 |
| **`B7`** | `0009`（Packed Mamba 緊湊狀態快取） | 保證每 1,024 詞頁內打包的 4 個 Mamba 檢查點偏移嚴格遞增、互不重疊，且在稀疏清理快取時不會誤刪尾部的檢查點區塊。 |
| **`B8`** | `0010`（非同步前瞻排程器） | 防止非同步推測解碼在草稿佔位達到 `max_tokens` 時多排程一步無效的孤兒 GPU 任務，避免阻塞後續排隊請求。 |
| **`B9`** | `scripts/launch.sh` | 防止 Bash 大括號參數展開破壞 JSON 環境變數（`SPEC_CONFIG`、`DYNK_SCHEDULE`、`ENGRAM_CONFIG`），確保所有啟動組態皆產生合法的 JSON。 |
| **`B10`** | `hooks/qwen4_odirect_loader.py` | 隨機產生多種邊界結構的 `safetensors` 檔案標頭（`<1 MiB` 小張量、`>128 MiB` 大張量、非對齊偏移、`PLE` 分片、`mtp.*`），驗證雙緩衝環 `O_DIRECT` 載入器逐位元組無損且無緩衝區資料混疊。 |
| **`B11`** | `kernels/ple_aio_offload.py` & `ple_aio_native.c` | 使用狀態機隨機測試 CUDA Graph 錄製與非錄製狀態切換，並透過 `ctypes` 直接對 C11 `512 B` `O_DIRECT` 非同步詞組字典讀取器做邊界模糊測試，逐位元比對 `preadv` 結果。 |
| **`B12`** | `kernels/hybrid_fp8_dense.py` & `moe_fp8_prefill_sm121.py` | 驗證矩陣分發門檻、`128` 倍數對齊的 CuDNN 分桶，並確保 `O1` 與 `T2-2` MoE CUDA 核心算子遇到預熱期的負數哨兵專家編號（`topk_ids < 0`）時安全遮罩而不崩潰。 |
| **`B13`** | `splice/` & `bench/` *（主機端測試）* | 驗證僅允許修改 26 個 `BF16` 張量的安全邊界（觸及其他張量立即中止報錯）、`max_tokens=128` 下 `<think>` 截斷判定，以及中英雙語拒絕偵測邊界（位於 `tests/test_historical_bugs.py`）。 |

### 2. GB10 實機 GPU 屬性模糊測試與硬體級記憶體越界檢查 (`I8..I14`)

在 `tests/engine/test_gpu_invariants_msi.py` 中，我們使用 **Hypothesis** 屬性測試 / 模糊測試 (`Property-Based / Fuzz Testing`) 自動產生大量隨機批次維度、動態專家數（`k=8`、`k=12` 直至 `16`）、非對齊快閃記憶體切片以及負數預熱哨兵索引（`I12`），直接測試編譯後的 `sm_121a` 原生 CUDA 核心算子（`O1` 解碼 MoE、`T2-2` 長文預填充 MoE、`O6` `DFlash2` 上下文拼接）與 C11 掛載鉤子。

此外，我們也使用 NVIDIA 官方硬體級記憶體檢查工具 **`compute-sanitizer --tool memcheck`** 對 `I12` 進行逐指標掃描，逐一核查 GPU 上的記憶體讀寫操作，確保**零非法記憶體存取、零單一位元組越界讀寫 (`Zero Out-of-Bounds Memory Access`)**。

---

## 執行前準備（為什麼要先取得 `gpu_lease.sh` 租約鎖？）

如主 README 所述，DGX Spark 的 CPU 與 GPU **共用同一塊 128 GB 統一記憶體 (`Unified Memory`)**。如果背景已經執行著一個佔用約 96 GB 記憶體的 `1M` 上下文生產服務，此時再同時啟動佔用較多記憶體的 GPU 測試，兩者就會發生記憶體資源爭用甚至引起系統記憶體抖動。

1. **執行 GPU 測試前，請先申請 `gpu_lease.sh` 協同租約鎖（`/tmp/spark-gpu.lease`）**——它用於標記目前 GPU 正在執行任務，並會在腳本結束時自動釋放：
   ```bash
   ./scripts/gpu_lease.sh acquire "$(whoami)-tests" "GPU test run" 1800 1
   trap './scripts/gpu_lease.sh release "$(whoami)-tests"' EXIT
   ```

2. **（可選）準備主機端暫存 `pytest` + `hypothesis` 掛載目錄**——無需修改或重新建置生產容器映像檔 `Dockerfile`，即可執行完整隨機模糊測試：
   ```bash
   mkdir -p /tmp/spark_test_pydeps
   docker run --rm -v /tmp/spark_test_pydeps:/tmp/spark_test_pydeps --entrypoint bash qwen4-surgical-v2.31:golden \
     -c "python3 -m pip install --no-cache-dir --target=/tmp/spark_test_pydeps pytest hypothesis"
   ```

---

## 執行實機引擎與 GPU 安全測試

### 1. 標準函式庫 `unittest` 模式（無額外相依套件，直接執行）
僅使用生產容器映像檔內建的 Python 標準函式庫 `unittest`，執行全部確定性 `B1..B12` 歷史回歸測試與 `I8..I14` GPU 自檢：
```bash
docker run --rm --gpus all -v "$PWD:/work" -w /work --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "python3 -m unittest discover -s tests/engine -v"
```

### 2. 完整 `pytest` + `hypothesis` 隨機屬性與 GPU 模糊測試套件
在 GB10 實機晶片上自動產生數百組隨機張量尺寸、safetensors 佈局、AIO 偏移與狀態機切換序列：
```bash
docker run --rm --gpus all \
  -v "$PWD:/work" -v /tmp/spark_test_pydeps:/tmp/spark_test_pydeps:ro \
  -w /work -e PYTHONPATH=/tmp/spark_test_pydeps --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "python3 -m pytest tests/engine/ -v"
```

### 3. NVIDIA `compute-sanitizer --tool memcheck` 硬體級記憶體越界檢查（針對 `I12`）
在 NVIDIA 官方記憶體檢查工具下直接執行 `O1` 解碼 MoE 與 `T2-2` 預填充 MoE 原生 CUDA 核心算子，嚴格驗證即使輸入負數預熱哨兵 `topk_ids` 或越界專家編號，GPU 算子也**不會發生任何位元組的越界讀寫**：
```bash
docker run --rm --gpus all \
  -v "$PWD:/work" -v /usr/local/cuda-13.0/compute-sanitizer:/opt/compute-sanitizer:ro \
  -w /work --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "/opt/compute-sanitizer/compute-sanitizer --tool memcheck python3 tests/engine/test_gpu_invariants_msi.py --i12-memcheck"
```
