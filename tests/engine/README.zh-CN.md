# Surgical V2.31 Golden —— 历史 Bug 回归锁 (`B1..B13`) 与真机 GPU 内存安全测试 (`I8..I14`)

<p><a href="README.md">English</a> | <strong>简体中文</strong> | <a href="README.zh-TW.md">繁體中文</a> | <a href="../../README.zh-CN.md">← 返回主 README</a> | <a href="../../docs/roadmap-v1-to-v231.zh-CN.md">V1→V2.31 完整演进路线图</a></p>

## 为什么要有这套测试？——「吃过的亏，绝不在同一个坑里摔第二次」

在演进路线图的**第 5 步**中，受 **[Poteto (`@poteto`)](https://github.com/poteto)**（[X `@poteto`](https://x.com/poteto)）经典工程提示词哲学（*「砍掉 50% 的冗余代码，让系统更快，并把历史上踩过的每一个坑变成永久铁锁」*）启发，我们立下了一条简单直接的第一性原理 (`First-Principles`) 规矩：

> **从 `V1` 到 `V2.31` 这一路踩过的每一个让人头疼的真实故障，都不能只是「改完代码就算了」——必须全部写成自动化陷阱锁死，让未来的自己、社区贡献者或任何 AI 编程助手永远不可能把旧 Bug 重新带回来。**

如果说 [`tests/proofs/PROOF_SUMMARY.zh-CN.md`](../proofs/PROOF_SUMMARY.zh-CN.md) 是用微软 `Z3` 求解器在离线状态下证明纯粹的数学真理（`I1..I7`），那么本目录（`tests/engine/`）里的测试则是**真刀真枪地跑在 NVIDIA DGX Spark（`GB10`, `sm_121a`）的 `qwen4-surgical-v2.31:golden` 生产容器内部**，直接锤炼 `/work/hooks`、`/work/kernels`、`/work/scripts/launch.sh` 以及打好补丁的 vLLM 核心模块。

---

## 这些自动化铁锁到底在防什么？（大白话对照表）

### 1. 历史 Bug 回归与属性测试铁锁 (`B1..B13`)

其中 `B1..B12` 直接在 DGX Spark 的 GPU 容器内实机运行（`tests/engine/test_historical_bugs_msi.py`），`B13` 在宿主机端运行（[`tests/test_historical_bugs.py`](../test_historical_bugs.py)）并维护统一的 `B1..B13` 映射注册表：

| 编号 | 对应组件 / 补丁 | 它永久锁死了哪一个真实踩过的坑？（白话说明） |
|---|---|---|
| **`B1`** | `0002`（`DFlash2` 上下文槽位） | 防止对话刚好顶到 `1M`（百万词元）上限（`query_pos >= max_model_len`）时，`DFlash2` 草稿查询位置回绕覆盖掉前面正常对话的记忆槽位 (`Slot Aliasing`)。 |
| **`B2`** | `0004`（`qsa_indexer.py`） | 确保 QSA 注意力环形缓冲区扩容函数（`qsa_ring_capacity`）在一次猜 7 个词（`K=5..8`）时总能严丝合缝对齐分块，不再触发整除断言崩溃。 |
| **`B3`** | `0008`（`ops/qsa.py`） | 修复只认桌面卡 `(12, 0)` 的死板版本号检查，确保 DGX Spark 的 `GB10` 芯片（计算能力 `(12, 1)` / `sm_121a`）正确走上 Blackwell 原生加速路径。 |
| **`B4`** | `0006`（`low_latency_gemm.py`, `hyperconnection.py`） | 确保单卡（`TP=1`）下的窄瘦矩阵乘法（`N × 2048`）、未量化 `BF16` 词表头 `ParallelLMHead` 与超连接层 `hc_up_gate_mix` 全部正确匹配 `sm_121` 高速算子。 |
| **`B5`** | `0003` + `0007` + `hooks/` | 保护 `DFlash2` 配置项解析，并强制草稿助手必须在主模型做任何加载后量化**之前**先拷走干净的原生 `BF16` 词表输出头（`lm_head`），防止草稿器失真。 |
| **`B6`** | `0001`（`DFlash2` 辅助特征探针） | 锁死 5 层 `DFlash2` 从主模型第 `[19, 23, 27, 31, 35]` 层提取中间特征（对应 `[20, 24, 28, 32, 36]` 层入口）时，必须精准捕获超连接 (`HC`) 与 `PLE` 混合后的张量。 |
| **`B7`** | `0009`（Packed Mamba 紧凑记忆） | 保证每 1,024 词页内打包的 4 个 Mamba 检查点偏移严格递增、互不重叠，且稀疏清理缓存时绝不误删尾部的存档分块。 |
| **`B8`** | `0010`（异步前瞻调度器） | 杜绝异步推测解码在草稿占位顶到 `max_tokens` 时多发射一步「孤儿幽灵 GPU 任务」，避免卡住后续排队请求。 |
| **`B9`** | `scripts/launch.sh` | 防止 Bash 花括号参数展开冲突弄坏 JSON 环境变量（`SPEC_CONFIG`、`DYNK_SCHEDULE`、`ENGRAM_CONFIG`），确保所有启动模式输出 100% 合法的 JSON。 |
| **`B10`** | `hooks/qwen4_odirect_loader.py` | 随机生成各种刁钻 `safetensors` 文件头（`<1 MiB` 极小张量、`>128 MiB` 超大张量、非对齐偏移、`PLE` 分片、`mtp.*`），验证双缓冲环 `O_DIRECT` 加载器逐字节无损且零缓冲区串味。 |
| **`B11`** | `kernels/ple_aio_offload.py` & `ple_aio_native.c` | 用状态机随机轰炸 CUDA Graph 录制/非录制切换，并用 `ctypes` 直接对 C11 `512 B` `O_DIRECT` 异步词组字典读取器做边界模糊测试，逐比特比对 `preadv` 结果。 |
| **`B12`** | `kernels/hybrid_fp8_dense.py` & `moe_fp8_prefill_sm121.py` | 锁死矩阵分发阈值、`128` 倍数对齐的 CuDNN 分桶，并确保 `O1` 与 `T2-2` MoE CUDA 算子遇到预热期的负数哨兵专家号（`topk_ids < 0`）时安全屏蔽而绝不崩溃。 |
| **`B13`** | `splice/` & `bench/` *（宿主机测试）* | 锁死 26 张量 `BF16` 专属手术禁区（碰其他张量立即熔断）、`max_tokens=128` 下 `<think>` 截断判定，以及中英双语拒绝检测边界（位于 `tests/test_historical_bugs.py`）。 |

### 2. GB10 真机 GPU 属性模糊测试与硬件级内存越界检查 (`I8..I14`)

在 `tests/engine/test_gpu_invariants_msi.py` 中，我们利用 **Hypothesis** 属性测试 / 模糊测试 (`Property-Based / Fuzz Testing`) 自动生成海量随机批次维度、动态专家数（`k=8`、`k=12` 直至 `16`）、非对齐闪存切片以及负数预热哨兵索引（`I12`），直接轰炸真实编译好的 `sm_121a` 原生 CUDA 算子（`O1` 解码 MoE、`T2-2` 长文预填充 MoE、`O6` `DFlash2` 上下文拼接）与 C11 钩子。

最后，我们还动用了 NVIDIA 官方硬件级内存消毒器 **`compute-sanitizer --tool memcheck`** 对 `I12` 进行逐指针扫描——就像拿着显微镜盯住 GPU 上的每一次字节读写——确保**零非法内存访问、零单字节越界读写 (`Zero Out-of-Bounds Memory Access`)**。

---

## 运行前准备（为什么要先拿 `gpu_lease.sh` 租约锁？）

请回想主 README 里的第 1 条物理常识：DGX Spark 的 CPU 和 GPU **同住在一间共享的 128 GB 统一内存 (`Unified Memory`) 大房间里**。如果后台已经跑着一个占了约 96 GB 内存的 `1M` 上下文生产服务，此时你又在同一颗芯片上突然拉起吃内存的 GPU 压力测试，两边就会撞车甚至触发系统内存抖动。

1. **跑 GPU 测试前，请务必先申请 `gpu_lease.sh` 协同租约锁（`/tmp/spark-gpu.lease`）**——它就像挂在实验室门上的「正在使用中」安全牌，并会在脚本退出时自动归还：
   ```bash
   ./scripts/gpu_lease.sh acquire "$(whoami)-tests" "GPU test run" 1800 1
   trap './scripts/gpu_lease.sh release "$(whoami)-tests"' EXIT
   ```

2. **（可选）准备宿主机临时 `pytest` + `hypothesis` 挂载目录**——无需污染或重新构建干净的生产镜像 `Dockerfile`，即可开启全量随机模糊测试：
   ```bash
   mkdir -p /tmp/spark_test_pydeps
   docker run --rm -v /tmp/spark_test_pydeps:/tmp/spark_test_pydeps --entrypoint bash qwen4-surgical-v2.31:golden \
     -c "python3 -m pip install --no-cache-dir --target=/tmp/spark_test_pydeps pytest hypothesis"
   ```

---

## 执行真机引擎与 GPU 安全测试

### 1. 标准库 `unittest` 模式（零额外依赖，开箱即跑）
仅使用生产镜像自带的 Python 标准库 `unittest`，运行全部确定性 `B1..B12` 历史回归锁与 `I8..I14` GPU 自检：
```bash
docker run --rm --gpus all -v "$PWD:/work" -w /work --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "python3 -m unittest discover -s tests/engine -v"
```

### 2. 完整 `pytest` + `hypothesis` 随机属性与 GPU 模糊测试套件
在真实 GB10 芯片上自动生成数百组随机张量尺寸、safetensors 布局、AIO 偏移与状态机切换序列：
```bash
docker run --rm --gpus all \
  -v "$PWD:/work" -v /tmp/spark_test_pydeps:/tmp/spark_test_pydeps:ro \
  -w /work -e PYTHONPATH=/tmp/spark_test_pydeps --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "python3 -m pytest tests/engine/ -v"
```

### 3. NVIDIA `compute-sanitizer --tool memcheck` 硬件级内存越界检查（针对 `I12`）
在 NVIDIA 官方内存检查器下直接运行 `O1` 解码 MoE 与 `T2-2` 预填充 MoE 原生 CUDA 算子，严格验证即便喂入负数预热哨兵 `topk_ids` 或越界专家编号，GPU 算子也**绝无哪怕 1 个字节的越界读写**：
```bash
docker run --rm --gpus all \
  -v "$PWD:/work" -v /usr/local/cuda-13.0/compute-sanitizer:/opt/compute-sanitizer:ro \
  -w /work --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "/opt/compute-sanitizer/compute-sanitizer --tool memcheck python3 tests/engine/test_gpu_invariants_msi.py --i12-memcheck"
```
