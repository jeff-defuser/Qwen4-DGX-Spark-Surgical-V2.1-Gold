# SPDX-License-Identifier: Apache-2.0
# Surgical v2: Hybrid Qwen4-35B-A3B-FP8 vLLM serving stack for 1x NVIDIA DGX Spark (GB10, sm_121)
# Fuses Surgical v1 (qwen4-surgical-upgrade) with sfxnz Tier 1/Tier 2 + M2 native sm_121a kernels.
# Pinned base image: vllm/vllm-openai:qwen4 (b20a53a612d5, vLLM 0.1.dev26393+gf247de72b)
FROM vllm/vllm-openai:qwen4

COPY patches/*.patch /tmp/v2_patches/
COPY hooks/qwen4_odirect_loader.py hooks/qwen4_site_hooks.py /opt/qwen4/hooks/
COPY kernels/ /opt/qwen4/kernels/

RUN set -eu \
    && if ! command -v patch >/dev/null 2>&1; then \
         apt-get update && apt-get install -y --no-install-recommends patch && rm -rf /var/lib/apt/lists/*; \
       fi \
    && VLLM_PKG_PARENT="$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')" \
    && SITE_DIR="$(python3 -c 'import site; print(site.getsitepackages()[0])')" \
    && cd "$VLLM_PKG_PARENT" \
    && for p in /tmp/v2_patches/*.patch; do \
         echo "Applying $p ..." && patch -p1 --batch --forward -i "$p"; \
       done \
    && rm -rf /tmp/v2_patches \
    && gcc -O3 -std=c11 -pthread -shared -fPIC \
         /opt/qwen4/kernels/ple_aio_native.c -o /opt/qwen4/kernels/ple_aio_native.so \
    && TORCH_CUDA_ARCH_LIST="12.1a" python3 -c '\
import shutil; \
from concurrent.futures import ThreadPoolExecutor; \
from pathlib import Path; \
from torch.utils.cpp_extension import load; \
kdir = Path("/opt/qwen4/kernels"); \
broot = Path("/tmp/aot_build"); \
stems = ["hybrid_fp8_dense", "moe_fp8_prefill_sm121", "moe_w8a16_sm121", "dflash2_sm121"]; \
cflags = ["-std=c++20", "-O3", "--use_fast_math", "--ptxas-options=-v", "-diag-suppress=20013,20015", f"-I{kdir}"]; \
[Path(broot / s).mkdir(parents=True, exist_ok=True) for s in stems]; \
compile_one = lambda s: ( \
    load(name=f"{s}_ext", sources=[str(kdir / f"{s}.cu")], build_directory=str(broot / s), extra_cuda_cflags=cflags, verbose=True), \
    shutil.copy2(broot / s / f"{s}_ext.so", kdir / f"{s}_ext.so"), \
)[1]; \
list(ThreadPoolExecutor(max_workers=4).map(compile_one, stems)); \
shutil.rmtree(broot, ignore_errors=True); \
print("AOT compiled sm_121a extensions:", [str(kdir / f"{s}_ext.so") for s in stems], flush=True)' \
    && printf '/opt/qwen4/hooks\nimport qwen4_site_hooks; qwen4_site_hooks.bootstrap()\n' \
         > "${SITE_DIR}/qwen4_site_hooks.pth" \
    && test -f /usr/local/lib/python3.14/dist-packages/qwen4_site_hooks.pth \
    && python3 -c '\
import sys, ctypes, inspect, vllm, qwen4_site_hooks, qwen4_odirect_loader; \
sys.path.insert(0, "/opt/qwen4/kernels"); \
import hybrid_fp8_dense, moe_fp8_prefill_sm121, moe_w8a16_sm121, dflash2_sm121; \
from vllm.models.qwen4_exp.nvidia.ops import qsa; \
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpModel, Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration; \
from vllm.models.qwen4_exp.nvidia.low_latency_gemm import QWEN4_EXP_SM121_GEMM_PLANS; \
from vllm.model_executor.models.interfaces import supports_eagle3, EagleModelMixin; \
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig; \
from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig; \
qsa_src = inspect.getsource(qsa._is_sm120); \
assert callable(qsa._is_sm120) and "is_device_capability_family(120)" in qsa_src, f"qsa._is_sm120 mismatch: {qsa_src}"; \
assert hasattr(Qwen4ExpForCausalLM, "get_packed_hybrid_block_size"), "CausalLM missing get_packed_hybrid_block_size"; \
assert hasattr(Qwen4ExpForConditionalGeneration, "get_packed_hybrid_block_size"), "ConditionalGen missing get_packed_hybrid_block_size"; \
assert (248320, 2048) in QWEN4_EXP_SM121_GEMM_PLANS, "2048-width SM121 skinny GEMM plan missing"; \
assert (12288, 2048) in QWEN4_EXP_SM121_GEMM_PLANS, "GDN QKVZ SM121 skinny GEMM plan missing"; \
assert issubclass(Qwen4ExpModel, EagleModelMixin), "Qwen4ExpModel must inherit EagleModelMixin"; \
assert supports_eagle3(Qwen4ExpForCausalLM), "Qwen4ExpForCausalLM must support eagle3"; \
assert supports_eagle3(Qwen4ExpForConditionalGeneration), "Qwen4ExpForConditionalGeneration must support eagle3"; \
from vllm.config.speculative import SpeculativeConfig; \
assert "draft_lm_head_quantization" in DFlashSpeculatorConfig.supported_options, "DFlashSpeculatorConfig missing draft_lm_head_quantization"; \
assert "draft_lm_head_quantization" in DFlash2SpeculatorConfig.supported_options, "DFlash2SpeculatorConfig missing draft_lm_head_quantization"; \
assert "quantization_config" in SpeculativeConfig.__dataclass_fields__, "SpeculativeConfig missing quantization_config (patch 0011)"; \
qwen4_site_hooks._register_t21_custom_ops(); \
qwen4_site_hooks._register_o1_custom_ops(); \
\
assert hybrid_fp8_dense.load_hybrid_fp8_ext() is not None; \
assert moe_fp8_prefill_sm121.load_moe_prefill_ext() is not None; \
assert moe_w8a16_sm121.load_moe_w8a16_ext() is not None; \
\
\
\
assert dflash2_sm121.load_dflash2_ext() is not None; \
lib = ctypes.CDLL("/opt/qwen4/kernels/ple_aio_native.so"); \
lib.ple_abi_version.restype = ctypes.c_int; \
abi = lib.ple_abi_version(); \
assert abi == 1, f"Unexpected ple_abi_version: {abi}"; \
print("BUILD ASSERTIONS PASSED (all checks + 4 AOT sm_121a extensions):", {"vllm_version": vllm.__version__, "ple_abi_version": abi, "gemm_plans_2048": sum(1 for _, k in QWEN4_EXP_SM121_GEMM_PLANS if k == 2048 or _ == 2048)})'
