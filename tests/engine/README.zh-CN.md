# Surgical V2.31 Golden —— 历史 Bug 回归测试 (`B1..B13`) 与真机 GPU 内存安全测试 (`I8..I14`)

<p><a href="README.md">English</a> | <strong>简体中文</strong> | <a href="README.zh-CN.md">繁體中文</a> | <a href="../../README.zh-CN.md">← 返回主 README</a> | <a href="../../docs/roadmap-v1-to-v231.zh-CN.md">V1→V2.31 完整演进路线图</a></p>

## 测试设计目的：用自动化回归测试防止历史故障复发

在演进路线图的**第 5 步**中，参考 **[Poteto (`@poteto`)](https://github.com/poteto)**（[X `@poteto`](https://x.com/poteto)）关于代码精简与测试加固的工程实践（精简 50% 的冗余代码以提升效率，并将过去遇到的每一个故障转化为长期保留的回归测试保护），我们确立了一条第一性原理 (`First-Principles`) 工程准则：

> **从 `V1` 到 `V2.31` 演进过程中遇到的每一个真实故障，在修复代码之外都必须编写对应的自动化回归测试，防止未来的迭代、社区提交或辅助编码工具再次引入同类 Bug。**

如果说 [`tests/proofs/PROOF_SUMMARY.zh-CN.md`](../proofs/PROOF_SUMMARY.zh-CN.md) 是使用微软 `Z3` 求解器在离线环境下证明底层数学不变量（`I1..I7`），那么本目录（`tests/engine/`）中的测试则是**直接运行在 NVIDIA DGX Spark（`GB10`, `sm_121a`）的 `qwen4-surgical-v2.31:golden` 生产容器内部**，实际检验 `/work/hooks`、`/work/kernels`、`/work/scripts/launch.sh` 以及打好补丁的 vLLM 核心模块。

---

## 回归测试覆盖范围（通俗说明对照表）

### 1. 历史 Bug 回归与属性测试 (`B1..B13`)

其中 `B1..B12` 直接在 DGX Spark 的 GPU 容器内真机运行（`tests/engine/test_historical_bugs_msi.py`），`B13` 在宿主机端运行（[`tests/test_historical_bugs.py`](../test_historical_bugs.py)）并维护统一的 `B1..B13` 编号映射表：

| 编号 | 对应组件 / 补丁 | 所防止的历史问题（通俗说明） |
|---|---|---|
| **`B1`** | `0002`（`DFlash2` 上下文槽位） | 防止对话长度达到 `1M`（百万词元）上限（`query_pos >= max_model_len`）时，`DFlash2` 草稿查询位置回绕并覆盖前面正常对话的缓存槽位 (`Slot Aliasing`)。 |
| **`B2`** | `0004`（`qsa_indexer.py`） | 确保 QSA 注意力环形缓冲区扩容函数（`qsa_ring_capacity`）在单步预测 7 个词（`K=5..8`）时始终严格对齐分块边界，不再触发整除断言错误。 |
| **`B3`** | `0008`（`ops/qsa.py`） | 修复仅匹配桌面显卡 `(12, 0)` 的固定版本号判断，确保 DGX Spark 的 `GB10` 芯片（计算能力 `(12, 1)` / `sm_121a`）正确启用 Blackwell 原生加速路径。 |
| **`B4`** | `0006`（`low_latency_gemm.py`, `hyperconnection.py`） | 确保单卡（`TP=1`）下的小批量窄矩阵乘法（`N × 2048`）、未量化 `BF16` 词表头 `ParallelLMHead` 与超连接层 `hc_up_gate_mix` 均正确调用 `sm_121` 高速算子。 |
| **`B5`** | `0003` + `0007` + `hooks/` | 验证 `DFlash2` 配置项解析，并确保草稿模型在主模型执行任何加载后量化**之前**先复制未压缩的原生 `BF16` 词表输出头（`lm_head`），避免草稿预测失真。 |
| **`B6`** | `0001`（`DFlash2` 辅助特征探针） | 确保 5 层 `DFlash2` 从主模型第 `[19, 23, 27, 31, 35]` 层提取中间特征（对应 `[20, 24, 28, 32, 36]` 层入口）时，准确获取经过超连接 (`HC`) 与 `PLE` 混合后的张量。 |
| **`B7`** | `0009`（Packed Mamba 紧凑状态缓存） | 保证每 1,024 词页内打包的 4 个 Mamba 检查点偏移严格递增、互不重叠，且在稀疏清理缓存时不会误删尾部的检查点分块。 |
| **`B8`** | `0010`（异步前瞻调度器） | 防止异步推测解码在草稿占位达到 `max_tokens` 时多调度一步无效的孤儿 GPU 任务，避免阻塞后续排队请求。 |
| **`B9`** | `scripts/launch.sh` | 防止 Bash 花括号参数展开破坏 JSON 环境变量（`SPEC_CONFIG`、`DYNK_SCHEDULE`、`ENGRAM_CONFIG`），确保所有启动配置均生成合法的 JSON。 |
| **`B10`** | `hooks/qwen4_odirect_loader.py` | 随机生成多种边界结构的 `safetensors` 文件头（`<1 MiB` 小张量、`>128 MiB` 大张量、非对齐偏移、`PLE` 分片、`mtp.*`），验证双缓冲环 `O_DIRECT` 加载器逐字节无损且无缓冲区数据混叠。 |
| **`B11`** | `kernels/ple_aio_offload.py` & `ple_aio_native.c` | 使用状态机随机测试 CUDA Graph 录制与非录制状态切换，并通过 `ctypes` 直接对 C11 `512 B` `O_DIRECT` 异步词组字典读取器做边界模糊测试，逐比特比对 `preadv` 结果。 |
| **`B12`** | `kernels/hybrid_fp8_dense.py` & `moe_fp8_prefill_sm121.py` | 验证矩阵分发阈值、`128` 倍数对齐的 CuDNN 分桶，并确保 `O1` 与 `T2-2` MoE CUDA 算子遇到预热期的负数哨兵专家编号（`topk_ids < 0`）时安全屏蔽而不崩溃。 |
| **`B13`** | `splice/` & `bench/` *（宿主机测试）* | 验证仅允许修改 26 个 `BF16` 张量的安全边界（触及其他张量立即中止报错）、`max_tokens=128` 下 `<think>` 截断判定，以及中英双语拒绝检测边界（位于 `tests/test_historical_bugs.py`）。 |

### 2. GB10 真机 GPU 属性模糊测试与硬件级内存越界检查 (`I8..I14`)

在 `tests/engine/test_gpu_invariants_msi.py` 中，我们使用 **Hypothesis** 属性测试 / 模糊测试 (`Property-Based / Fuzz Testing`) 自动生成大量随机批次维度、动态专家数（`k=8`、`k=12` 直至 `16`）、非对齐闪存切片以及负数预热哨兵索引（`I12`），直接测试编译后的 `sm_121a` 原生 CUDA 算子（`O1` 解码 MoE、`T2-2` 长文预填充 MoE、`O6` `DFlash2` 上下文拼接）与 C11 钩子。

此外，我们还使用 NVIDIA 官方硬件级内存检查工具 **`compute-sanitizer --tool memcheck`** 对 `I12` 进行逐指针扫描，逐一核查 GPU 上的内存读写操作，确保**零非法内存访问、零单字节越界读写 (`Zero Out-of-Bounds Memory Access`)**。

---

## 运行前准备（为什么要先获取 `gpu_lease.sh` 租约锁？）

如主 README 所述，DGX Spark 的 CPU 和 GPU **共用同一块 128 GB 统一内存 (`Unified Memory`)**。如果后台已经运行着一个占用约 96 GB 内存的 `1M` 上下文生产服务，此时再同时启动占用较多内存的 GPU 测试，两者就会发生内存资源争用甚至引起系统内存抖动。

1. **运行 GPU 测试前，请先申请 `gpu_lease.sh` 协同租约锁（`/tmp/spark-gpu.lease`）**——它用于标记当前 GPU 正在执行任务，并会在脚本退出时自动释放：
   ```bash
   ./scripts/gpu_lease.sh acquire "$(whoami)-tests" "GPU test run" 1800 1
   trap './scripts/gpu_lease.sh release "$(whoami)-tests"' EXIT
   ```

2. **（可选）准备宿主机临时 `pytest` + `hypothesis` 挂载目录**——无需修改或重新构建生产镜像 `Dockerfile`，即可运行完整随机模糊测试：
   ```bash
   mkdir -p /tmp/spark_test_pydeps
   docker run --rm -v /tmp/spark_test_pydeps:/tmp/spark_test_pydeps --entrypoint bash qwen4-surgical-v2.31:golden \
     -c "python3 -m pip install --no-cache-dir --target=/tmp/spark_test_pydeps pytest hypothesis"
   ```

---

## 执行真机引擎与 GPU 安全测试

### 1. 标准库 `unittest` 模式（无额外依赖，直接运行）
仅使用生产镜像自带的 Python 标准库 `unittest`，运行全部确定性 `B1..B12` 历史回归测试与 `I8..I14` GPU 自检：
```bash
docker run --rm --gpus all -v "$PWD:/work" -w /work --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "python3 -m unittest discover -s tests/engine -v"
```

### 2. 完整 `pytest` + `hypothesis` 随机属性与 GPU 模糊测试套件
在 GB10 真机芯片上自动生成数百组随机张量尺寸、safetensors 布局、AIO 偏移与状态机切换序列：
```bash
docker run --rm --gpus all \
  -v "$PWD:/work" -v /tmp/spark_test_pydeps:/tmp/spark_test_pydeps:ro \
  -w /work -e PYTHONPATH=/tmp/spark_test_pydeps --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "python3 -m pytest tests/engine/ -v"
```

### 3. NVIDIA `compute-sanitizer --tool memcheck` 硬件级内存越界检查（针对 `I12`）
在 NVIDIA 官方内存检查器下直接运行 `O1` 解码 MoE 与 `T2-2` 预填充 MoE 原生 CUDA 算子，严格验证即使输入负数预热哨兵 `topk_ids` 或越界专家编号，GPU 算子也**不会发生任何字节的越界读写**：
```bash
docker run --rm --gpus all \
  -v "$PWD:/work" -v /usr/local/cuda-13.0/compute-sanitizer:/opt/compute-sanitizer:ro \
  -w /work --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "/opt/compute-sanitizer/compute-sanitizer --tool memcheck python3 tests/engine/test_gpu_invariants_msi.py --i12-memcheck"
```
