# `Z3` 形式化數學不變量證明彙整 (`I1..I7`)

<p><a href="PROOF_SUMMARY.md">English</a> | <a href="PROOF_SUMMARY.zh-CN.md">简体中文</a> | <strong>繁體中文</strong> | <a href="../../README.zh-TW.md">← 返回主 README</a> | <a href="../../docs/roadmap-v1-to-v231.zh-TW.md">V1→V2.31 完整演進路線圖</a></p>

## 什麼是形式化證明 (`Z3` Formal Proof)？為什麼一般單元測試還不夠？

平時開發軟體做一般單元測試 (`Unit Testing`) 時，我們通常是挑 5 組、50 組或 100 組範例輸入餵給程式，看它會不會報錯。這能抓出明顯的低級筆誤——但在一套支援 **100 萬詞元上下文 (`1M Context`)**、直接操作底層 GPU 組合語言與快閃記憶體磁區的客製化推論引擎裡，某個極其隱蔽的記憶體對齊偏差、浮點數位元運算邊界或非同步排程競爭，很可能輕鬆躲過 10,000 次隨機抽查，偏偏在你跑了三小時重度任務、遇到第 10,001 種刁鑽組合時突然當機。

使用微軟 **`Z3` 定理證明器 (`Theorem Prover`)**（搭配符號數學函式庫 `SymPy`）所做的**形式化驗證 (`Formal Verification`)**，走的是完全不同的降維打擊路線：
- 它根本不是在「抽查幾個例子」，而是把我們的底層程式碼規則翻譯成純粹的數學邏輯方程式，然後窮舉追問：**「在全宇宙所有可能的整數、64 位元記憶體偏移量、GPU 執行緒通道 (`Warp Lane`) 或位元組組合裡，存不存在哪怕 1 種情況能讓這條安全鐵律失效？」**
- 打個比方：一般測試就像從口袋裡掏出 20 把鑰匙試了試沒卡住，就覺得鎖沒問題；而 `Z3` 形式化證明則是**直接從幾何結構上嚴格證明：無論世上打造出什麼形狀的鑰匙，這把鎖在物理上就絕對不可能卡死**。
- 更棒的是，如果某條性質只有在特定組態約束下才成立（例如下文的 `I2`、`I3` 突發提前結束符號、或 `I5` 早期旁系算子），`Z3` 絕不含糊其辭——它會瞬間算出並列印出一組**精確到具體數字的數學反例見證 (`Concrete Counterexample Witness`)**，明確告訴我們哪一組參數會踩雷、以及為什麼我們的生產環境護欄能徹底封死它。

這套證明體系誕生於我們演進路線圖的**第 5 步**——源自 **[Poteto (`@poteto`)](https://github.com/poteto)**（[X `@poteto`](https://x.com/poteto)）經典的工程提示詞清理行動（*「狠心砍掉一半冗餘程式碼，同時用最硬核的手段把底層教訓鎖死，絕不重蹈覆轍」*）。橫跨 7 大核心不變量（`I1..I7`）的全部 **25 項數學證明**，在本地只需 **`2.56 秒`** 即可全部證畢。

---

## 一鍵重現驗證指令

無需 GPU 硬體——在任何筆記型電腦或 DGX Spark 主機上，不到 3 秒即可跑完 25 項 `Z3` + `SymPy` 數學證明：

```bash
uv run --with pytest --with z3-solver --with sympy pytest tests/proofs/ -v
```

- **實測結果：** **`25 passed in 2.56s`**（涵蓋 `tests/proofs/test_i1_*.py .. test_i7_*.py`），同時全量主機單元測試 `uv run python -m unittest discover -s tests -v` 保持零回歸通過。

---

## 七大數學證明一表速覽 (`I1..I7`)

| 編號 | 核心元件與程式碼來源 | 證明結論 | 一句話白話安全保證 (`Plain-Human Guarantee`) |
|---|---|---|---|
| **I1** | **QSA 環形緩衝區擴容** (`patches/0004`, `qsa_indexer.py`) | **已嚴格證明 (`PROVED`)** | 無論草稿小助手一次往後猜幾個詞（`K`），注意力環形槽位公式永遠能算出既能整除區塊、又不越界且最多只放大 2 倍的安全容量。 |
| **I2** | **Mamba 多重檢查點打包** (`patches/0009`, `checkpoint.py`) | **耦合組態已證 (`PROVED`)** / *非耦合給出精確反例* | 當 Mamba 頁面大小能被前綴雜湊區塊整除（如生產環境 `1024 / 16`）時，每頁打包的 4 個記憶存檔點永遠嚴絲合縫對齊快取邊界，絕不誤刪尾部歷史。 |
| **I3** | **非同步推測排程防卡死** (`patches/0010`, `scheduler.py`) | **無提前結束符已證 (`PROVED`)** / *突發 EOS 與舊版給出反例* | 非同步猜詞撞上最大長度上限 `max_tokens` 時，套用修補檔後的排程器絕不超發字數、絕不死結，且正常跑滿時零孤兒空轉步（僅當模型半途突發不可預知的停止符時最多丟棄 1 步在途草稿）。 |
| **I4** | **PTX 組合語言 `FP8 -> BF16/FP16` 逐位元無損** (`gemm_internal.cuh`, `qsa.py`) | **已嚴格證明 (`PROVED`)** | 窮舉全部 `256` 種 8 位元位元組狀態證明：我們的底層 GPU 組合語言加速指令在全部 `254` 個非 `NaN` 數值（含 `-0.0` 與極小次正規數）上與教科書標準浮點轉換 **100% 逐位元一致**。 |
| **I5** | **共享記憶體 XOR 位址交錯零衝突** (`moe_fp8_prefill_sm121.cu`, `norms_hc_ple.cu`) | **主力算子已證 (`PROVED`)** / *旁系算子給出最佳化反例* | 在主力長文閱讀（`T2-2`）與 PLE 核心算子中，同一執行緒束 (`Warp`) 的 32 條平行通道同時從 GPU 共享記憶體的 32 個獨立抽屜取資料，**零排隊撞車（零儲存體衝突）**。 |
| **I6** | **`O_DIRECT` 與 `512B/4096B` 快閃記憶體直讀對齊** (`qwen4_odirect_loader.py`, `ple_aio_native.c`) | **已嚴格證明 (`PROVED`)** | 無論是啟動載入 38 GB 權重還是執行期直讀大詞組字典，每一次 NVMe 固態硬碟直通讀取視窗都嚴格對齊 `512 B / 4096 B` 物理磁區，絕不漏讀 1 個位元組，也絕不撐爆 C 緩衝區。 |
| **I7** | **MoE 分塊上界與 CuDNN 分桶對齊** (`moe_fp8_prefill_sm121.py`, `hybrid_fp8_dense.py`) | **已嚴格證明 (`PROVED`)** | 哪怕成千上萬個詞在 256 位專家之間分佈得再極端不均，GPU 預先配置的運算分塊工作區在數學上也絕對不會溢位；同時 CuDNN 批次分桶永遠單調遞增且嚴格對齊 `128` 倍數。 |

---

## 雙層詳解：白話安全保證 + 完整技術見證 (`Technical Witness & Resolution`)

為了讓不同背景的讀者都能一目了然，以下每一項證明都分為兩層：**第一層**用一句白話文講清楚它保護了什麼；**第二層**完整保留 `Z3` 的形式化約束方程式、位元組編碼、反例軌跡與工程處置方案，不遺漏任何一處技術嚴謹性。

### `I1` — QSA 注意力環形緩衝區擴容 (`patches/0004-pr54912-qsa-ring-widening.patch`, `qsa_indexer.py::qsa_ring_capacity`)
- **白話安全保證：** 無論我們的 `DFlash2` 草稿助手一次往後猜多少個詞（`K`，例如預設猜 7 詞），QSA 環形緩衝區容量計算函式在數學上保證一定能在有限步數內找到合法、對齊且不浪費空間的槽位大小；若遇到物理上無法整除的非法組態，也會乾淨俐落地拋出 `ValueError` 而絕不靜默踩壞記憶體。
- **技術見證與處置結論 (`PROVED`)：**
  - `Z3` 整數域（`Int`）無界反證法（對 `r >= 1`、`K >= 0`、`b >= r` 且 `b % r == 0` 下命題取反求得 `UNSAT` 不可滿足）嚴格證明每一個回傳值 `C` 皆同時滿足：
    `(C >= r + K) /\ (C % r == 0) /\ (b % C == 0) /\ (C <= min(b, 2 * minimal))`
    且迴圈迭代次數嚴格受限於上界 `cdiv(r + K, r)`。
  - 進一步與 `Z3` 最佳化求解器（`Optimize`）在 `(r, K, b)` 參數網格上求出的理論最小值 `C` 交叉比對完全一致（涵蓋 `K=5..8, r=4, b=16 -> C=16`，以及在 `r=4, K=16, b=848` 處的明確 `ValueError` 攔截保護）。

### `I2` — 緊湊打包 Mamba 多重檢查點 (`patches/0009-surgical-packed-mamba-prefix-cache.patch`, `checkpoint.py`, `single_type_kv_cache_manager.py`)
- **白話安全保證：** 在每 `1,024` 個詞元的頁面裡緊湊塞入最多 4 個 Mamba 狀態存檔點時，只要 Mamba 頁面大小是前綴快取雜湊區塊大小的整數倍（我們的生產組態 `1024 / 16` 天然滿足），所有存檔點就一定嚴格遞增、互不重疊、精準踩在雜湊快取對齊線上，且稀疏清理時絕不會丟失尾部存檔區塊。
- **技術見證與處置結論 (`PROVED [耦合組態] / COUNTEREXAMPLE [非耦合組態]`)：**
  - **已證性質 (`Proved`)：**
    1. `0 < off < query_len`、`off % checkpoint_alignment == 0`、合法的行邊界（column bounds）以及嚴格遞增的偏移量 `off`；
    2. 當 `query_start % hash_block_size != 0` 時，兩個分支皆安全輸出 `0` 個檢查點；
    3. `reachable_block_mask` 完整保留全部 `num_ckpt_blocks` 個尾部區塊 `last_col - k`；
    4. 當 `cache_hit_alignment_tokens % hash_block_size == 0` 且 `mamba_block_size % hash_block_size == 0` 時，對齊條件 `(query_start + off) % hash_block_size == 0` 恆成立。
  - **非耦合反例見證 (`Uncoupled Counterexample`)：** 若解除整除耦合令 `mamba_block_size % hash_block_size != 0`（具體反例：`seq_len=200, query_len=200, hbs=64, mbs=32, align=16, hit_align=64, max_ckpts=4`），`compute_mamba_prefill_multi_checkpoints` 會輸出 `offs=[96, 128, 160, 192]`，其中 `off=96`（`k=3`）與 `off=160`（`k=1`）違反了 `(query_start + off) % 64 == 0`（因為 `96 % 64 == 32`）。
  - **工程處置 (`Resolution`)：** 強制約束 `mamba_block_size % hash_block_size == 0`（我們的 Packed Mamba 生產參數 `hash_block_size=16`、`mamba_block_size=1024` 已天然滿足），或在分支 2 中附加 `(pos - 0) % hash_block_size == 0` 校驗。

### `I3` — 排程器非同步前瞻防孤兒步與防死結 (`patches/0010-surgical-scheduler-async-lookahead.patch`, `scheduler.py::_needs_no_more_steps`)
- **白話安全保證：** 在非同步推測解碼管線中，`0010` 修補檔在數學上徹底消滅了舊版「明明字數已達 `max_tokens`，卻多發一步幽靈 GPU 任務卡住下個請求」的頑疾，證明輸出字數絕不超標、草稿全數被退回時也絕不死結（同時誠實證明了一項物理極限：由於 GPU 算完前沒人能預知模型會不會突然吐出提前結束符號 `EOS`，遇到突發 `EOS` 時最多會有 1 步已在途中的非同步草稿在回收時被安全丟棄）。
- **技術見證與處置結論 (`PROVED [無 EOS] / COUNTEREXAMPLE [突發提前 EOS 與修補前舊版]`)：**
  - **套用 `0010` 修補檔前的反例見證（`Z3` 自動重現歷史 Bug）：** `Z3` 有界模型檢驗 (`Bounded Model Checking, BMC`，`horizon=5, max_tokens=8, K=6`，無 EOS) 抓出故障軌跡：
    `t=0:(out=0,ph=0) -> t=1:(0,5) -> t=2:(4,5) -> t=3:(4,11,q=(5,6)) -> t=4:(8,6,fin=True) -> t=5:(8,0,orphaned=1)` —— 即便沒有任何提前結束符號，舊排程器仍會多發射 1 個孤兒推測步 (`orphaned=1`)。
  - **套用 `0010` 修補檔後（無 EOS 場景，`PROVED`）：** 在有界步長 `H=6` 全狀態空間內，證明具有 **`0` 個孤兒推測步**、嚴格滿足 `out <= max_tokens`（即便中途草稿佔位超調 `out + ph > max_tokens` 也能精確截斷），且 **`0` 死結 / `0` 停滯**（滿足 `ph > 0 => q0 > 0`；即便遭遇草稿 100% 全數退回，`ph` 也能排空歸零並乾淨恢復排程，至多產生 `1` 個同步氣泡）。
  - **套用 `0010` 修補檔後遇突發提前 `EOS`（記錄在案的物理固有反例）：** 在 `max_tokens=10, K=6` 下，`Z3` 給出軌跡 `t=1:(out=0,ph=7) -> t=2:(0,13,q=(7,6)) -> t=3:(6,6,fin=True via EOS) -> t=4:(6,0,orphaned=1)`：由於停止詞 (`EOS`) 在 GPU 執行完當前批次前不可能被提前預知，當提前遇到 `EOS` 時，已提前排入佇列的 `1` 個在途非同步步會在 `update_from_output`（`request.is_finished()`）中被安全丟棄。

### `I4` — PTX 底層組合語言 `FP8 -> BF16 / FP16` 逐位元等價 (`gemm_internal.cuh::fp8x4_to_bf16x4`, `qsa.py::_maybe_dequant`)
- **白話安全保證：** 對單一 32 位元暫存器裡打包的 4 個 8 位元通道、每個通道全部 `256` 種位元組組合做窮舉位元向量證明，確認我們手寫的超高速 PTX 組合語言解壓指令，在全部 `254` 個有效數字（包含極易出錯的負零 `-0.0` 與全部 `14` 個極小次正規數 `Subnormals`）上與標準 IEEE 浮點逐步轉換結果**連 1 個位元都不差**。
- **技術見證與處置結論 (`PROVED`)：**
  - `Z3` 32 位元向量（`BitVec(32)`）跨全部 4 條打包位元組通道（每通道 `256` 種位元組狀態）窮舉等價證明：
  - `fp8x4_to_bf16x4`（`prmt.b32` 位元組重排 + 遮罩移位 + `2^120` `BF16` 乘法）在全部 **254 個非 `NaN` 位元組**（含 `-0.0 = 0x80` 及全部 14 個次正規數）上與參考標準 `E4M3 -> F32 -> BF16` **逐位元精確一致 (`Bit-Exact`)**；僅有的 2 個 `E4M3` `NaN` 編碼（`0x7F`、`0xFF`）則確定性地解碼為有限值 `+480.0`（`0x43F0`）與 `-480.0`（`0xC3F0`）。
  - `qsa.py::_maybe_dequant` 內聯 PTX（`shf.r.wrap.b32` + `lop3` `0xE4` + `prmt` + `& 0xBF80BF80`）被嚴格證明在全部 254 個非 `NaN` 位元組上與 `exact_e4m3(b) * 2^-8` 的 `FP16` 結果**逐位元精確一致**（`0x7F`/`0xFF` 對應 `+-480 * 2^-8`）。

### `I5` — 共享記憶體 (`SMEM`) XOR 位址交錯免儲存體衝突證明 (`moe_fp8_prefill_sm121.cu::swiz64`, `gemm_internal.cuh::swiz128_col`, `norms_hc_ple.cu`)
- **白話安全保證：** GPU 晶片上的共享記憶體 (`Shared Memory`) 分為 32 個平行小抽屜（稱為儲存體或銀行 / `Memory Banks`），如果多條執行緒同時搶同一個抽屜就會被迫排隊變慢；`Z3` 證明我們在主力長文預填充（`T2-2`）與 `norms_hc_ple` 核心算子裡的 XOR 位址交錯公式讓 32 條執行緒精準分散到 32 個不同抽屜（**零共享記憶體儲存體衝突 / 銀行衝突 `Zero Shared Memory Bank Conflict`**），同時也順手揪出了兩個旁系輔助算子裡的輕微 2 路碰撞並給出了精確改進公式。
- **技術見證與處置結論 (`PROVED [主力算子] / COUNTEREXAMPLE [旁系輔助算子]`)：**
  - **已證主力算子（對 `lane 0..31` 全稱量詞 `ForAll` 證明）：**
    1. `moe_fp8_prefill_sm121.cu::swiz64`（`col ^ (((row >> 1) & 3) << 4)`）將 MMA `uint32_t` 載入的全部 32 條執行緒通道映射至 **32 個互不重複的 SMEM Bank** `(addr >> 2) & 31`（且滿足 `addr % 4 == 0`），同時非同步拷貝 `cp.async16` 滿足 16 位元組對齊且在每個 8 通道（`128B`）相位內 **0 衝突**；
    2. `gemm_internal.cuh::swiz128_col`（`(col16 ^ (row & 7)) << 4`）滿足 16 位元組對齊，在 `norms_hc_ple.cu`（`sU`, `sW`）的每個 8 通道 `ldmatrix.m8n8.x4` 相位以及 `moe_w8a16.cu` / `linear_bf16.cu` 的 `cp.async16` 階段皆實現 **0 衝突**。
  - **旁系算子反例見證 (`Sibling Counterexamples`)：**
    - *(a)* `linear_fp8.cu` 的 `ldmatrix.x4` 所呼叫的 `gemm_internal.cuh::swiz64`（`(row * 64) + ((col16 ^ (row & 3)) << 4)`）存在 2 路儲存體衝突（`lane 0` 存取 `addr=0, bank=0`，與 `lane 4` 存取 `addr=256, bank=0` 撞在同一 Bank）；
    - *(b)* `moe_w8a16.cu` / `linear_bf16.cu` 使用 `swiz128_col`（`group_id = lane >> 2, tid = lane & 3`）執行 `uint4` 16B SMEM 讀取時，在 8 通道相位內存在碰撞（`lane 1` 與 `lane 4` 同時存取 16B Bank 群組 `1`，形成 8 通道內 2 路衝突）。
  - **最佳化建議 (`Recommendation`)：** 將 `gemm_internal.cuh::swiz64` 替換為 `((row >> 1) & 3)`，並將 `moe_w8a16`/`linear_bf16` 的 SMEM 讀取改為 `ldmatrix.x4` 或採用每相位 8 行索引的 `(row * 128) + ((col16 ^ (row & 7)) << 4)`。

### `I6` — `O_DIRECT` 權重載入與 `512B / 4096B` Linux AIO 磁區對齊 (`qwen4_odirect_loader.py`, `ple_aio_native.c`)
- **白話安全保證：** 繞過 Linux 系統記憶體快取直接從 NVMe 固態硬碟讀資料（`O_DIRECT`）有條鐵律：起始位置與讀取長度只要偏了 1 個位元組，作業系統核心就會直接報錯崩潰；`Z3` 在 64 位元位址空間上全稱證明了我們的權重高速載入器與 C11 非同步詞組字典讀取器，永遠能切出嚴絲合縫對齊 `512 B` / `4096 B` 的讀取視窗，既 100% 包住目標資料，又絕不超出預先配置的 C 記憶體槽位。
- **技術見證與處置結論 (`PROVED`)：**
  - `Z3` `Int` + 64 位元向量 `BitVec(64)` 全稱證明：
    1. `qwen4_odirect_loader.py::_plan_chunks` 在 `ALIGN in {512, 4096}` 下的單一條目與合併視窗兩類步驟中，恆保持 `w_start % ALIGN == 0`、`w_end % ALIGN == 0`、區間包含 `[data_base+start, data_base+end) ⊆ [w_start, w_end)`，以及 `off + nbytes <= w_end - w_start <= win_size`；
    2. `ple_aio_native.c::execute_slice_aio` 中的位元遮罩運算 `off & ~amask` 與 `(off + rb + amask) & ~amask` 與歐幾里得向下/向上取整完全等價，確保 `a_off % align == 0`、`a_len % align == 0`、`[off, off+rb) ⊆ [a_off, a_off+a_len)`、`0 <= in_off < align < 65536`（使用 `uint16_t` 絕不溢位），且對所有 `rb <= 4096` 恆有 `a_len <= 8192 <= slot_bytes`（超過 `slot_bytes` 時觸發明確 `-EINVAL` 保護）。

### `I7` — MoE 專家分塊上界與 CuDNN 批次分桶單調性 (`moe_fp8_prefill_sm121.py`, `hybrid_fp8_dense.py`)
- **白話安全保證：** 哪怕在讀萬頁長書時成千上萬個詞以最刁鑽、最零散的方式分配給 256 位專家，需要的 GPU 運算區塊總數在數學上也絕對不會超過我們預留的安全上界公式 `min(n_pairs, (n_pairs // bm) + E)`（且遇到空批次 `0` 輸入時至少配置 `E + 1` 個安全槽位防零長度崩潰）；同時 CuDNN 矩陣分桶函式對任意批次 `m` 永遠回傳不少於 `m`、嚴格對齊 `128` 倍數且單調不減的桶尺寸。
- **技術見證與處置結論 (`PROVED`)：**
  - **(a) MoE 分塊總數上界：** `Z3` `Int` 不僅對生產實例 **`E=256, bm in {64, 128}` 做了精確證明**，更透過三條已證歸納引理（`ceil(c/bm) <= c`、`ceil(c/bm) <= c//bm + 1`、`a//bm + b//bm <= (a+b)//bm`）**對一切 `E >= 1, bm >= 1` 完成了全稱普遍證明**：
    `sum_{e=0}^{E-1} ceil(c_e / bm) <= min(n_pairs, (n_pairs // bm) + E)`
    同時證明邊界 `n_pairs == 0 => max_tiles == 0`（對應 `alloc_tiles = E + 1 >= 1`）。
  - **(b) CuDNN 批次分桶：** `Z3` `Int` 對一切 `m >= 1` 全稱證明：`select_cudnn_bucket(m) >= m`、`select_cudnn_bucket(m) % 128 == 0`，且 `select_cudnn_bucket` 全域單調非遞減。
