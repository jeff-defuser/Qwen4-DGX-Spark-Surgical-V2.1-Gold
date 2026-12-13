# Qwen4 Surgical V2.31 Golden — Engine & GPU Tests

Black-box historical bug regression/property tests (`B1..B12`) and GPU/runtime invariant fuzz suites (`I8..I14`) running against live `qwen4-surgical-v2.31:golden`, `/work/hooks`, `/work/kernels`, and `/work/scripts/launch.sh` on NVIDIA DGX Spark (GB10, `sm_121a`).

## Prerequisites

1. Acquire `/tmp/spark-gpu.lease` before running GPU tests:
   ```bash
   ./scripts/gpu_lease.sh acquire "$(whoami)-tests" "GPU test run" 1800 1
   trap './scripts/gpu_lease.sh release "$(whoami)-tests"' EXIT
   ```
2. Optional transient `pytest` + `hypothesis` host mount (without modifying `Dockerfile`):
   ```bash
   mkdir -p /tmp/spark_test_pydeps
   docker run --rm -v /tmp/spark_test_pydeps:/tmp/spark_test_pydeps --entrypoint bash qwen4-surgical-v2.31:golden \
     -c "python3 -m pip install --no-cache-dir --target=/tmp/spark_test_pydeps pytest hypothesis"
   ```

## Running Tests

### 1. Standard `unittest` (no extra dependencies)
```bash
docker run --rm --gpus all -v "$PWD:/work" -w /work --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "python3 -m unittest discover -s tests/engine -v"
```

### 2. Full `pytest` + `hypothesis` property & fuzz suite
```bash
docker run --rm --gpus all \
  -v "$PWD:/work" -v /tmp/spark_test_pydeps:/tmp/spark_test_pydeps:ro \
  -w /work -e PYTHONPATH=/tmp/spark_test_pydeps --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "python3 -m pytest tests/engine/ -v"
```

### 3. `compute-sanitizer --tool memcheck` on `I12` (`O1` & `T2-2` `topk_ids` bounds safety)
```bash
docker run --rm --gpus all \
  -v "$PWD:/work" -v /usr/local/cuda-13.0/compute-sanitizer:/opt/compute-sanitizer:ro \
  -w /work --entrypoint bash qwen4-surgical-v2.31:golden \
  -c "/opt/compute-sanitizer/compute-sanitizer --tool memcheck python3 tests/engine/test_gpu_invariants_msi.py --i12-memcheck"
```
