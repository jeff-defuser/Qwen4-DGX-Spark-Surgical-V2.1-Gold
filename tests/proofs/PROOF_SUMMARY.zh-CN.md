# `Z3` 形式化数学不变量证明汇总 (`I1..I7`)

<p><a href="PROOF_SUMMARY.md">English</a> | <strong>简体中文</strong> | <a href="PROOF_SUMMARY.zh-TW.md">繁體中文</a> | <a href="../../README.zh-CN.md">← 返回主 README</a> | <a href="../../docs/roadmap-v1-to-v231.zh-CN.md">V1→V2.31 完整演进路线图</a></p>

## 什么是形式化证明 (`Z3` Formal Proof)？为什么仅靠常规单元测试还不够？

在常规软件开发中，单元测试 (`Unit Testing`) 通常选取几组到几百组示例数据输入程序，检查运行结果是否报错。这能发现明显的编码错误，但在一套支持 **100 万词元上下文 (`1M Context`)**、直接操作底层 GPU 汇编与闪存扇区的推理引擎中，某些隐蔽的内存对齐边界、浮点位运算特例或异步调度时序，可能在上万次随机抽样中都不会出现，却在长时间高负载运行遇到特定边界组合时引发异常。

使用微软 **`Z3` 定理证明器 (`Theorem Prover`)**（配合符号数学库 `SymPy`）进行的**形式化验证 (`Formal Verification`)**，采用了基于数学穷举与逻辑推导的验证方式：
- 它不再只抽样测试有限的几个例子，而是将底层代码规则转化为数学逻辑约束方程，直接验证：**「在所有合法的整数、64 位内存偏移量、GPU 线程通道 (`Warp Lane`) 或字节取值组合中，是否存在任何一种情况会导致该安全条件失效？」**
- 通俗地说：常规单元测试相当于用 20 把钥匙逐一试锁，确认没有卡住；而 `Z3` 形式化证明则是**直接从结构上证明：对于任意符合规格的输入，该逻辑在数学上都不可能越界或卡死**。
- 此外，如果某项性质只有在特定配置约束下才成立（例如下文的 `I2`、`I3` 遇到提前结束符 `EOS`、或 `I5` 中的辅助算子），`Z3` 会直接求出一组**精确到具体数值的反例见证 (`Concrete Counterexample Witness`)**，明确指出哪组参数会触发边界问题，以及生产环境的配置约束如何避免该情况。

这套验证体系建立于演进路线图的**第 5 步**——参考了 **[Poteto (`@poteto`)](https://github.com/poteto)**（[X `@poteto`](https://x.com/poteto)）的工程精简与验证思路（精简冗余代码，并通过自动化数学证明与回归测试保护底层关键约束，防止历史问题复发）。覆盖 7 项核心不变量（`I1..I7`）的全部 **25 项数学证明**，在本地只需 **`2.56 秒`** 即可运行完毕。

---

## 本地复现验证命令

无需 GPU 硬件——在普通笔记本电脑或 DGX Spark 主机上，不到 3 秒即可运行完 25 项 `Z3` + `SymPy` 数学证明：

```bash
uv run --with pytest --with z3-solver --with sympy pytest tests/proofs/ -v
```

- **实测结果：** **`25 passed in 2.56s`**（覆盖 `tests/proofs/test_i1_*.py .. test_i7_*.py`），同时全量主机单元测试 `uv run python -m unittest discover -s tests -v` 全部无回归通过。

---

## 七项数学证明汇总表 (`I1..I7`)

| 编号 | 核心组件与代码来源 | 证明结论 | 通俗安全说明 (`Plain-Human Guarantee`) |
|---|---|---|---|
| **I1** | **QSA 环形缓冲区扩容** (`patches/0004`, `qsa_indexer.py`) | **已严格证明 (`PROVED`)** | 无论草稿模型单步向后预测几个候选词（`K`），注意力环形槽位公式都能算出既能整除分块、又不越界且最多只放大 2 倍的安全容量。 |
| **I2** | **Mamba 多重检查点打包** (`patches/0009`, `checkpoint.py`) | **耦合配置已证 (`PROVED`)** / *非耦合给出精确反例* | 当 Mamba 页大小能被前缀哈希块整除（如生产环境 `1024 / 16`）时，每页打包的 4 个状态检查点始终严格对齐缓存边界，不会误删尾部历史。 |
| **I3** | **异步推测调度防挂起** (`patches/0010`, `scheduler.py`) | **无提前结束符已证 (`PROVED`)** / *突发 EOS 与旧版给出反例* | 异步推测解码达到最大长度上限 `max_tokens` 时，修复后的调度器不会超额生成、不会死锁，且在正常达到上限时不产生多余的孤儿空转步（仅当模型半途输出无法预知的提前结束符时，最多安全丢弃 1 步在途草稿）。 |
| **I4** | **PTX 汇编 `FP8 -> BF16/FP16` 逐比特无损** (`gemm_internal.cuh`, `qsa.py`) | **已严格证明 (`PROVED`)** | 穷举全部 `256` 种 8 位字节状态证明：底层 GPU 汇编解压缩指令在全部 `254` 个非 `NaN` 数值（含 `-0.0` 与非规格化极小数）上与标准浮点转换 **100% 逐比特一致**。 |
| **I5** | **共享内存 XOR 地址交错零冲突** (`moe_fp8_prefill_sm121.cu`, `norms_hc_ple.cu`) | **主力算子已证 (`PROVED`)** / *辅助算子给出优化反例* | 在主力长文预填充（`T2-2`）与 PLE 算子中，同一线程束 (`Warp`) 的 32 条并行通道同时访问 GPU 共享内存的 32 个独立存储分区，**无同时访问同一内存分区导致的冲突（零存储体冲突）**。 |
| **I6** | **`O_DIRECT` 与 `512B/4096B` 闪存直读对齐** (`qwen4_odirect_loader.py`, `ple_aio_native.c`) | **已严格证明 (`PROVED`)** | 无论是启动加载 38 GB 权重还是运行期直读大词组字典，每一次 NVMe 固态盘直通读取窗口都严格对齐 `512 B / 4096 B` 物理扇区，不遗漏任何字节，也不超出 C 缓冲区边界。 |
| **I7** | **MoE 分块上界与 CuDNN 分桶对齐** (`moe_fp8_prefill_sm121.py`, `hybrid_fp8_dense.py`) | **已严格证明 (`PROVED`)** | 即使大量词元在 256 位专家之间分布极端不均，GPU 预分配的计算分块工作区在数学上也不会溢出；同时 CuDNN 批次分桶保持单调非递减且严格对齐 `128` 的倍数。 |

---

## 分层说明：通俗安全说明 + 完整技术见证 (`Technical Witness & Resolution`)

为了便于不同技术背景的读者查阅，以下每一项证明均分为两部分：**第一部分**用通俗语言说明该证明所保障的系统行为；**第二部分**完整保留 `Z3` 的形式化约束方程、字节编码、反例轨迹与工程处置方案。

### `I1` — QSA 注意力环形缓冲区扩容 (`patches/0004-pr54912-qsa-ring-widening.patch`, `qsa_indexer.py::qsa_ring_capacity`)
- **通俗安全说明：** 无论 `DFlash2` 草稿模型一次向后预测多少个候选词（`K`，默认预测 7 词），QSA 环形缓冲区容量计算函数在数学上保证能在有限步内求出合法、对齐且空间受控的槽位大小；如果传入物理上无法整除的非法配置，函数会明确抛出 `ValueError`，避免静默写坏内存。
- **技术见证与处置结论 (`PROVED`)：**
  - `Z3` 整数域（`Int`）无界反证法（对 `r >= 1`、`K >= 0`、`b >= r` 且 `b % r == 0` 下命题取反求得 `UNSAT` 不可满足）严格证明每一个返回值 `C` 均同时满足：
    `(C >= r + K) /\ (C % r == 0) /\ (b % C == 0) /\ (C <= min(b, 2 * minimal))`
    且循环迭代次数严格受限于上界 `cdiv(r + K, r)`。
  - 进一步与 `Z3` 最优化求解器（`Optimize`）在 `(r, K, b)` 参数网格上求出的理论最小值 `C` 交叉比对完全一致（涵盖 `K=5..8, r=4, b=16 -> C=16`，以及在 `r=4, K=16, b=848` 处的显式 `ValueError` 拦截保护）。

### `I2` — 紧凑打包 Mamba 多重检查点 (`patches/0009-surgical-packed-mamba-prefix-cache.patch`, `checkpoint.py`, `single_type_kv_cache_manager.py`)
- **通俗安全说明：** 在每 `1,024` 个词元的页面内紧凑存放最多 4 个 Mamba 状态检查点时，只要 Mamba 页面大小是前缀缓存哈希块大小的整数倍（生产配置 `1024 / 16` 已满足），所有检查点都会严格递增、互不重叠、严格对齐哈希缓存边界，且在稀疏清理缓存时不会误删尾部检查点分块。
- **技术见证与处置结论 (`PROVED [耦合配置] / COUNTEREXAMPLE [非耦合配置]`)：**
  - **已证性质 (`Proved`)：**
    1. `0 < off < query_len`、`off % checkpoint_alignment == 0`、合法的列边界（column bounds）以及严格递增的偏移量 `off`；
    2. 当 `query_start % hash_block_size != 0` 时，两个分支均安全输出 `0` 个检查点；
    3. `reachable_block_mask` 完整保留全部 `num_ckpt_blocks` 个尾部块 `last_col - k`；
    4. 当 `cache_hit_alignment_tokens % hash_block_size == 0` 且 `mamba_block_size % hash_block_size == 0` 时，对齐条件 `(query_start + off) % hash_block_size == 0` 恒成立。
  - **非耦合反例见证 (`Uncoupled Counterexample`)：** 若解除整除耦合令 `mamba_block_size % hash_block_size != 0`（具体反例：`seq_len=200, query_len=200, hbs=64, mbs=32, align=16, hit_align=64, max_ckpts=4`），`compute_mamba_prefill_multi_checkpoints` 会给出 `offs=[96, 128, 160, 192]`，其中 `off=96`（`k=3`）与 `off=160`（`k=1`）违反了 `(query_start + off) % 64 == 0`（因为 `96 % 64 == 32`）。
  - **工程处置 (`Resolution`)：** 强制约束 `mamba_block_size % hash_block_size == 0`（我们的 Packed Mamba 生产参数 `hash_block_size=16`、`mamba_block_size=1024` 已满足该条件），或在分支 2 中附加 `(pos - 0) % hash_block_size == 0` 校验。

### `I3` — 调度器异步前瞻防孤儿步与防死锁 (`patches/0010-surgical-scheduler-async-lookahead.patch`, `scheduler.py::_needs_no_more_steps`)
- **通俗安全说明：** 在异步推测解码流水线中，`0010` 补丁修复了旧版调度器「输出词数已达 `max_tokens`，却仍多调度一步无效的孤儿 GPU 任务而阻塞后续请求」的问题，证明输出词数不会超出上限、候选草稿全部被拒时也不会发生死锁（同时也明确了异步流水线的固有物理边界：由于在 GPU 完成当前批次计算前无法预知模型是否会输出提前结束符 `EOS`，当半途遇到 `EOS` 时，至多会有 1 步已在途的异步草稿在回收阶段被安全丢弃）。
- **技术见证与处置结论 (`PROVED [无 EOS] / COUNTEREXAMPLE [突发提前 EOS 与打补丁前旧版]`)：**
  - **打 `0010` 补丁前的反例见证（`Z3` 自动重现历史 Bug）：** `Z3` 有界模型检验 (`Bounded Model Checking, BMC`，`horizon=5, max_tokens=8, K=6`，无 EOS) 给出故障轨迹：
    `t=0:(out=0,ph=0) -> t=1:(0,5) -> t=2:(4,5) -> t=3:(4,11,q=(5,6)) -> t=4:(8,6,fin=True) -> t=5:(8,0,orphaned=1)` —— 即便没有任何提前结束符，旧调度器仍会多发射 1 个孤儿推测步 (`orphaned=1`)。
  - **打入 `0010` 补丁后（无 EOS 场景，`PROVED`）：** 在有界步长 `H=6` 全状态空间内，证明具有 **`0` 个孤儿推测步**、严格满足 `out <= max_tokens`（即便中途草稿占位超调 `out + ph > max_tokens` 也能精确截断），且 **`0` 死锁 / `0` 停滞**（满足 `ph > 0 => q0 > 0`；即便遭遇草稿 100% 全拒，`ph` 也能排空归零并干净恢复调度，至多产生 `1` 个同步气泡）。
  - **打入 `0010` 补丁后遇突发提前 `EOS`（记录在案的物理固有反例）：** 在 `max_tokens=10, K=6` 下，`Z3` 给出轨迹 `t=1:(out=0,ph=7) -> t=2:(0,13,q=(7,6)) -> t=3:(6,6,fin=True via EOS) -> t=4:(6,0,orphaned=1)`：由于停止词 (`EOS`) 在 GPU 执行完当前批次前无法提前获知，当提前遇到 `EOS` 时，已提前入队的 `1` 个在途异步步会在 `update_from_output`（`request.is_finished()`）中被安全丢弃。

### `I4` — PTX 底层汇编 `FP8 -> BF16 / FP16` 逐比特等价 (`gemm_internal.cuh::fp8x4_to_bf16x4`, `qsa.py::_maybe_dequant`)
- **通俗安全说明：** 对单个 32 位寄存器内打包的 4 个 8 位通道、每个通道全部 `256` 种字节取值做穷举位向量证明，确认定制 PTX 汇编解压缩指令在全部 `254` 个有效数值（包括容易出错的负零 `-0.0` 和全部 `14` 个非规格化极小数 `Subnormals`）上与标准 IEEE 浮点逐步转换结果**逐比特完全一致**。
- **技术见证与处置结论 (`PROVED`)：**
  - `Z3` 32 位位向量（`BitVec(32)`）跨全部 4 条打包字节通道（每通道 `256` 种字节状态）穷举等价证明：
  - `fp8x4_to_bf16x4`（`prmt.b32` 字节重排 + 掩码移位 + `2^120` `BF16` 乘法）在全部 **254 个非 `NaN` 字节**（含 `-0.0 = 0x80` 及全部 14 个非规格化数）上与参考标准 `E4M3 -> F32 -> BF16` **逐比特精确一致 (`Bit-Exact`)**；仅有的 2 个 `E4M3` `NaN` 编码（`0x7F`、`0xFF`）则确定性地解码为有限值 `+480.0`（`0x43F0`）与 `-480.0`（`0xC3F0`）。
  - `qsa.py::_maybe_dequant` 内联 PTX（`shf.r.wrap.b32` + `lop3` `0xE4` + `prmt` + `& 0xBF80BF80`）被严格证明在全部 254 个非 `NaN` 字节上与 `exact_e4m3(b) * 2^-8` 的 `FP16` 结果**逐比特精确一致**（`0x7F`/`0xFF` 对应 `+-480 * 2^-8`）。

### `I5` — 共享内存 (`SMEM`) XOR 地址交错无存储体冲突证明 (`moe_fp8_prefill_sm121.cu::swiz64`, `gemm_internal.cuh::swiz128_col`, `norms_hc_ple.cu`)
- **通俗安全说明：** GPU 片上共享内存 (`Shared Memory`) 划分为 32 个并行存储分区（称为存储体 / `Memory Banks`）。如果多条线程在同一时刻访问同一个存储分区，硬件就必须串行排队处理；`Z3` 证明在主力长文预填充（`T2-2`）和 `norms_hc_ple` 算子中，XOR 地址交错公式能将 32 条线程均匀分散到 32 个不同的存储分区（**零共享内存存储体冲突 `Zero Shared Memory Bank Conflict`**），同时也排查出两个辅助算子中存在的 2 路访问冲突并给出了改进公式。
- **技术见证与处置结论 (`PROVED [主力算子] / COUNTEREXAMPLE [辅助算子]`)：**
  - **已证主力算子（对 `lane 0..31` 全称量词 `ForAll` 证明）：**
    1. `moe_fp8_prefill_sm121.cu::swiz64`（`col ^ (((row >> 1) & 3) << 4)`）将 MMA `uint32_t` 加载的全部 32 条线程通道映射至 **32 个互不重复的 SMEM Bank** `(addr >> 2) & 31`（且满足 `addr % 4 == 0`），同时异步拷贝 `cp.async16` 满足 16 字节对齐且在每个 8 通道（`128B`）相位内 **0 冲突**；
    2. `gemm_internal.cuh::swiz128_col`（`(col16 ^ (row & 7)) << 4`）满足 16 字节对齐，在 `norms_hc_ple.cu`（`sU`, `sW`）的每个 8 通道 `ldmatrix.m8n8.x4` 相位以及 `moe_w8a16.cu` / `linear_bf16.cu` 的 `cp.async16` 阶段均实现 **0 冲突**。
  - **辅助算子反例见证 (`Sibling Counterexamples`)：**
    - *(a)* `linear_fp8.cu` 的 `ldmatrix.x4` 所调用的 `gemm_internal.cuh::swiz64`（`(row * 64) + ((col16 ^ (row & 3)) << 4)`）存在 2 路存储体冲突（`lane 0` 访问 `addr=0, bank=0`，与 `lane 4` 访问 `addr=256, bank=0` 落在同一 Bank）；
    - *(b)* `moe_w8a16.cu` / `linear_bf16.cu` 使用 `swiz128_col`（`group_id = lane >> 2, tid = lane & 3`）执行 `uint4` 16B SMEM 读取时，在 8 通道相位内存在访问冲突（`lane 1` 与 `lane 4` 同时访问 16B Bank 组 `1`，形成 8 通道内 2 路冲突）。
  - **优化建议 (`Recommendation`)：** 将 `gemm_internal.cuh::swiz64` 替换为 `((row >> 1) & 3)`，并将 `moe_w8a16`/`linear_bf16` 的 SMEM 读取改为 `ldmatrix.x4` 或采用每相位 8 列索引的 `(row * 128) + ((col16 ^ (row & 7)) << 4)`。

### `I6` — `O_DIRECT` 权重加载与 `512B / 4096B` Linux AIO 扇区对齐 (`qwen4_odirect_loader.py`, `ple_aio_native.c`)
- **通俗安全说明：** 绕过 Linux 系统页缓存、直接从 NVMe 固态盘读取数据（`O_DIRECT`）有一项严格约束：读取起始偏移与长度必须对齐物理扇区大小，哪怕偏差 1 个字节，操作系统内核也会直接返回错误。`Z3` 在 64 位地址空间上全称证明了权重高速加载器与 C11 异步词组字典读取器计算出的读取窗口始终严格对齐 `512 B` / `4096 B` 边界，完整覆盖目标数据区间，且不会超出预分配的 C 缓冲区大小。
- **技术见证与处置结论 (`PROVED`)：**
  - `Z3` `Int` + 64 位位向量 `BitVec(64)` 全称证明：
    1. `qwen4_odirect_loader.py::_plan_chunks` 在 `ALIGN in {512, 4096}` 下的单条目与合并窗口两类步骤中，恒保持 `w_start % ALIGN == 0`、`w_end % ALIGN == 0`、区间包含 `[data_base+start, data_base+end) ⊆ [w_start, w_end)`，以及 `off + nbytes <= w_end - w_start <= win_size`；
    2. `ple_aio_native.c::execute_slice_aio` 中的位掩码运算 `off & ~amask` 与 `(off + rb + amask) & ~amask` 与欧几里得向下/向上取整完全等价，确保 `a_off % align == 0`、`a_len % align == 0`、`[off, off+rb) ⊆ [a_off, a_off+a_len)`、`0 <= in_off < align < 65536`（使用 `uint16_t` 不会溢出），且对所有 `rb <= 4096` 恒有 `a_len <= 8192 <= slot_bytes`（超过 `slot_bytes` 时触发显式 `-EINVAL` 保护）。

### `I7` — MoE 专家分块上界与 CuDNN 批次分桶单调性 (`moe_fp8_prefill_sm121.py`, `hybrid_fp8_dense.py`)
- **通俗安全说明：** 在长文预填充阶段，即使成千上万个词元以极端零散、不均匀的方式分配给 256 位专家，所需的 GPU 计算分块总数在数学上也不会超过预留的安全上界公式 `min(n_pairs, (n_pairs // bm) + E)`（当遇到空批次 `0` 输入时至少分配 `E + 1` 个槽位，防止零长度分配错误）；同时 CuDNN 矩阵分桶函数对任意批量 `m` 始终返回不小于 `m`、严格对齐 `128` 倍数且单调非递减的分桶尺寸。
- **技术见证与处置结论 (`PROVED`)：**
  - **(a) MoE 分块总数上界：** `Z3` `Int` 不仅对生产实例 **`E=256, bm in {64, 128}` 做了精确证明**，更通过三条已证归纳引理（`ceil(c/bm) <= c`、`ceil(c/bm) <= c//bm + 1`、`a//bm + b//bm <= (a+b)//bm`）**对一切 `E >= 1, bm >= 1` 完成了全称普遍证明**：
    `sum_{e=0}^{E-1} ceil(c_e / bm) <= min(n_pairs, (n_pairs // bm) + E)`
    同时证明边界 `n_pairs == 0 => max_tiles == 0`（对应 `alloc_tiles = E + 1 >= 1`）。
  - **(b) CuDNN 批次分桶：** `Z3` `Int` 对一切 `m >= 1` 全称证明：`select_cudnn_bucket(m) >= m`、`select_cudnn_bucket(m) % 128 == 0`，且 `select_cudnn_bucket` 全局单调非递减。
