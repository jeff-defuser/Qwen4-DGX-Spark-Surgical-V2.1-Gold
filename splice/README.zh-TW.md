# 外科手術式 26 張量 `BF16` 注意力無損覆蓋層 (`splice/`)

<p><a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a> | <strong>繁體中文</strong> | <a href="../README.zh-TW.md">← 返回主 README</a> | <a href="../docs/roadmap-v1-to-v231.zh-TW.md">V1→V2.31 完整演進路線圖</a></p>

這是一個專為 [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 設計的可選零拷貝權重覆蓋層 (`Zero-Copy Weight Overlay`)，基於 [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)（Apache-2.0 開源授權）建置。你只需透過一個環境變數，即可在 **100% 官方原版權重 (`UNCENSORED=0`)** 與 **無損權重覆蓋層 (`UNCENSORED=1`)** 之間切換——**無需複製整份 35 GB 模型檔案，也不會引入任何 `FP8` 二次量化精準度損失**。

---

## 為什麼要做「局部權重覆蓋層」？（通俗原理說明）

在常規做法中，如果要對一個已經壓縮成 `FP8` 的 `35 GB` 大型語言模型做權重子空間編輯（例如去拒絕 `Abliteration` 或微調權重合併），通常需要經過體積較大且有精準度損失的流程：
1. 先將整個 `35 GB` 的 `FP8` 模型反量化回約 `70 GB` 的 `BF16` 浮點數；
2. 對數百個權重矩陣統一完成數學修改；
3. 再將所有權重重新量化回 `FP8`（二次量化會引入額外的捨入誤差），並在硬碟上**額外保存一份完整的 `35 GB` 副本**。

我們從第一性原理 (`First Principles`) 出發，逐一檢查了 `Qwen/Qwen4-35B-A3B-FP8` 的 33 個 `.safetensors` 權重分片，發現其儲存結構有明確劃分：

- **前 30 個分片 `00001..00030`（`FP8` 壓縮專家層）：** 每層 256 位混合專家 (`Routed MoE Experts`, `mlp.experts.down_proj`) 已被量化成緊湊的 `FP8`（`float8_e4m3fn` + 縮放係數 `scales`）。修改這些分片既需要額外佔用約 27 GB 磁碟空間，又會引入重新量化的誤差。
- **最後 3 個分片 `00031..00033`（原生未壓縮 `BF16` 注意力層）：** 全模型全部 41 個注意力輸出投影矩陣（`linear_attn.out_proj.weight` 與 `self_attn.o_proj.weight`，維度皆為 `[2048, 4096]`）**並未被量化壓縮**，依然保持原生 **`BF16`** 精準度，全部集中保存在最後 3 個分片檔案中。

基於這一檔案結構，我們無需重新壓縮整個模型，只需將**檔案系統硬連結 (`Hardlink`)** 與**僅修改 26 個張量的局部替換**結合起來：

> **通俗說明：什麼是硬連結 (`Hardlink`)？**  
> 硬連結可以讓兩個不同資料夾中的檔案名稱同時指向磁碟上**同一份唯讀實體檔案**。它佔用 **0 位元組 (`0 Bytes`)** 的額外硬碟空間，也不會更動或損毀原版模型權重。

---

## `build_uncensored_shards.py` 的運作方式（對比上游 `apply_edit_basis.py`）

### 上游開源來源 (`Provenance`, Apache-2.0)
- **上游儲存庫：** [`yanauto/Qwen4-35B-A3B-Heretic`](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)（Apache-2.0，`reproduce/` 與 `yanauto/qwen4-heretic`）
- **隨專案保留的上游資產：**
  - `edit_basis.safetensors`（`655 KB`）：涵蓋第 `8..33` 層的中英雙語三階正交拒絕子空間編輯基底 (`Rank-3 Bilingual EN+ZH Refusal Subspace`)，參數為 `alpha_attn=1.6`、`alpha_shared=0.0`、`norm_mode="col"`、`layer_taper=0.18`。
  - `apply_edit_basis.py`（`7.5 KB`）：上游原版 `BF16` 全量重建參考腳本，完整保留用於溯源與數學契約對照測試。

### 建置腳本 (`build_uncensored_shards.py`) 的安全邊界
不同於針對全量 `BF16` 模型的 `apply_edit_basis.py`，`build_uncensored_shards.py` 設置了嚴格的修改範圍限制：

1. **僅修改指定的 26 個 `BF16` 張量 (`Tensors`)：** 嚴格過濾並僅修改最後 3 個分片（`model-00031-of-00033.safetensors` 至 `model-00033-of-00033.safetensors`）中第 `8..33` 層的二維 `BF16` 注意力輸出矩陣（`*.linear_attn.out_proj.weight` 與 `*.self_attn.o_proj.weight`）。全碟僅需寫入約 **`8.14 GB`** 獨立檔案，而非 `35 GB`。
2. **其餘權重保持不變：** **不觸碰**任何 `FP8` 權重張量、`FP8` 縮放係數 (`Scales`)、路由專家與共享專家 (`Routed / Shared Experts`)、`visual.*` 多模態視覺編碼器、詞嵌入層 (`Embeddings`)、正規化層 (`Norms`)、詞表輸出頭 (`lm_head`) 或 `mtp.*` 預測頭。
3. **位元組級標頭保留與逐位元一致性校驗 (`Bit-Exact Verification`)：** 原樣保留 `safetensors` 的 JSON 檔案標頭（`__metadata__`、資料型別 `dtypes`、形狀 `shapes` 與位元組偏移量 `data_offsets`），並在寫入磁碟後對每一個未編輯張量進行**逐位元 (`Bit-Exact`) 一致性校驗**。若遇到非二維或非 `BF16` 注意力張量，腳本會立即中止並報錯（此約束已納入歷史回歸測試 `B13`）。

### 保守一階備選腳本 (`fallback_biproject_ablation.py`)
在執行品質審計前，我們也準備了一份備選腳本 `fallback_biproject_ablation.py`。它實作了修改幅度較溫和、保持矩陣行範數的**一階雙投影消融 (`Rank-1 Norm-Preserving Biprojected Ablation`)**（`alpha=1.0`，並支援對可選的正常能力方向做正交保護），同樣僅作用於分片 `00031..00033` 中的 26 個 `BF16` 注意力投影張量，作為主選三階方案（`Rank-3`, `alpha_attn=1.6`）萬一出現品質下降時的備援方案。

---

## 「品質優先」實測審計結果（原版 `U0` vs 覆蓋層 `U1`）

遵循本專案**品質優先 (`Quality-First`)** 的工程原則，任何涉及模型權重的修改都必須通過實測品質評估。

在 DGX Spark 上的第二輪（`R2`）品質審計中，我們將原版權重（`U0`, `UNCENSORED=0`）與這套 26 張量三階覆蓋層（`U1`, `UNCENSORED=1`）在中英雙語日常推理、長文事實追蹤與嚴格格式遵循任務上進行了成對盲測對照：
- **日常準確率與指令遵循能力：** `U0` 與 `U1` 之間**無顯著品質差異**（成對麥克尼馬爾統計檢定 `Paired McNemar Test`：**`p = 1.0`**，統計學上無差異）。
- 由於主選三階方案（`Rank-3`, `alpha_attn=1.6`）在評測中未出現能力受損或品質下降，日常生產無需退回一階備選腳本；儲存庫中仍保留 `fallback_biproject_ablation.py`，供需要自行研究子空間的開發者測試使用。

---

## DGX Spark 上的磁碟目錄結構

下載的官方原版模型目錄始終保持原樣，且在 Docker 容器內以唯讀模式（`:ro`）掛載：

```text
${MODELS_DIR:-$HOME/models}/
├── Qwen4-35B-A3B-FP8/                      # 官方原版權重（約 35 GB，保持原樣，容器內唯讀 :ro）
└── Qwen4-35B-A3B-FP8-uncensored/           # 外科手術覆蓋層（實際僅額外佔用約 8.14 GB 磁碟空間）
    ├── model-00001..00030-of-00033.safetensors   # 指向原版檔案的硬連結 Hardlinks（0 位元組額外空間）
    ├── config.json, tokenizer*, tokenizer-compat # 指向原版檔案的硬連結 Hardlinks（0 位元組額外空間）
    └── model-00031..00033-of-00033.safetensors   # 獨立副本：僅修改其中 26 個 BF16 張量（共約 8.14 GB）
```

> **同分割區注意事項：** 由於檔案系統硬連結 (`Hardlink`) 需要共用底層磁碟索引節點 (`inode`)，請確保原版目錄 `Qwen4-35B-A3B-FP8` 與覆蓋層目錄 `Qwen4-35B-A3B-FP8-uncensored` 位於**同一個檔案系統/磁碟分割區**下（例如皆存放於 `${HOME}/models` 內）。

---

## 建置、啟動與自檢指令

### 1. 建置 26 張量無損覆蓋層
只需在主機上執行一次 `build_uncensored_shards.py`（若模型存放於自訂路徑，可先用 `--help` 查看參數）：

```bash
export MODELS_DIR="${HOME}/models"

# 查看命令列參數說明（預設從 ${MODELS_DIR}/Qwen4-35B-A3B-FP8 建置至 ${MODELS_DIR}/Qwen4-35B-A3B-FP8-uncensored）
uv run python splice/build_uncensored_shards.py --help

# 建立硬連結並完成 26 個 BF16 張量修改與逐位元校驗（僅寫入約 8.14 GB）
MODELS_DIR="${MODELS_DIR}" uv run python splice/build_uncensored_shards.py
```

### 2. 使用 `UNCENSORED=1` 啟動（可隨時切回原版）
無需重新建置 Docker 容器映像檔——`scripts/launch.sh` 會在啟動時自動切換唯讀掛載的模型目錄：

```bash
# 掛載 26 張量無損覆蓋層啟動 Surgical V2.31 Golden
UNCENSORED=1 MODELS_DIR="${HOME}/models" ./scripts/launch.sh

# 切回 100% 官方原版 Qwen4 權重（預設即為 UNCENSORED=0）
MODELS_DIR="${HOME}/models" ./scripts/launch.sh
```

### 3. 執行自動化覆蓋層與 `B13` 回歸測試
```bash
uv run --with pytest --with hypothesis pytest tests/test_splice.py tests/test_historical_bugs.py -v
```
