#!/usr/bin/env bash
# Parameterized Docker launcher for Surgical v2 on 1x NVIDIA DGX Spark (GB10, sm_121).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LEASE_MGR="${SCRIPT_DIR}/gpu_lease.sh"
LEASE_FILE="${SPARK_GPU_LEASE:-/tmp/spark-gpu.lease}"

IMAGE="${IMAGE:-qwen4-surgical-v2.31:golden}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-surgical-v2}"
PORT="${PORT:-8000}"
CPUSET_CPUS="${CPUSET_CPUS-5-9,15-19}"
LEASE_OWNER="${LEASE_OWNER:-$(whoami)-${CONTAINER_NAME}}"

# Model & weights (:ro)
MODELS_DIR="${MODELS_DIR:-${HOME}/models}"
UNCENSORED="${UNCENSORED:-0}"
if [ -z "${MODEL_DIR:-}" ]; then
  if [ "$UNCENSORED" = "1" ]; then
    MODEL_DIR="${MODELS_DIR}/Qwen4-35B-A3B-FP8-uncensored"
  elif [ "$UNCENSORED" = "0" ]; then
    MODEL_DIR="${MODELS_DIR}/Qwen4-35B-A3B-FP8"
  else
    echo "[launch.sh] ERROR: UNCENSORED must be 0 or 1 (got: $UNCENSORED)" >&2
    exit 2
  fi
fi
DRAFTER_DIR="${DRAFTER_DIR:-${MODELS_DIR}/Qwen4-35B-A3B-Dflash2}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B-FP8}"

# Surgical V2.3 Golden: Test-time MoE Top-K expansion (k=12 plain; set 8 for V2.2 baseline)
NUM_EXPERTS_PER_TOK="${NUM_EXPERTS_PER_TOK:-12}"
HF_OVERRIDES="${HF_OVERRIDES-}"
if [ -z "$HF_OVERRIDES" ] && [ -n "$NUM_EXPERTS_PER_TOK" ] && [ "$NUM_EXPERTS_PER_TOK" != "8" ]; then
  HF_OVERRIDES="{\"text_config\":{\"num_experts_per_tok\": ${NUM_EXPERTS_PER_TOK}}}"
fi

# Speculative decoding toggles: dflash2 | mtp | none
SPEC_MODE="${SPEC_MODE:-dflash2}"
if [ -z "${NUM_SPEC_TOKENS+x}" ]; then
  if [ "$SPEC_MODE" = "mtp" ]; then
    NUM_SPEC_TOKENS=1
  else
    NUM_SPEC_TOKENS=7
  fi
fi
DRAFT_MODEL="${DRAFT_MODEL:-/drafter}"
DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-bfloat16}"
DRAFT_LM_HEAD_QUANT="${DRAFT_LM_HEAD_QUANT-nvfp4}"
DRAFT_QUANT="${DRAFT_QUANT-}"
DRAFT_QUANT_CONFIG="${DRAFT_QUANT_CONFIG-{\"targets\":{\"re:.*[.]mlp[.](gate_up_proj|down_proj)$\":\"nvfp4_weight_only\",\"re:.*[.]fc$\":\"nvfp4_weight_only\",\"re:.*[.]self_attn[.](qkv_proj|o_proj)$\":\"fp8_per_block\"}}}"
DYNK_SCHEDULE="${DYNK_SCHEDULE-[[1,2,7],[3,4,4],[5,256,3]]}"
DRAFT_ATTN_BACKEND="${DRAFT_ATTN_BACKEND-}"
ENABLE_ADAPTIVE_VERIFICATION="${ENABLE_ADAPTIVE_VERIFICATION:-0}"
QWEN4_DFLASH_AUX_MODE="${QWEN4_DFLASH_AUX_MODE:-post_mix}"

# Tier 1 always-on serving defaults
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
MAX_NUM_SEQS="${MAX_NUM_SEQS-}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.75}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"
MAMBA_SSM_CACHE_DTYPE="${MAMBA_SSM_CACHE_DTYPE:-float16}"
if [ -z "${ENGRAM_CONFIG+x}" ]; then
  ENGRAM_CONFIG='{"disk_offload": true}'
fi
if [ -z "${COMPILATION_CONFIG+x}" ]; then
  COMPILATION_CONFIG='{"cudagraph_mode":"FULL_AND_PIECEWISE","prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,32,64,128,256],"decode_cudagraph_capture_request_sizes":[1,2,4,8,16]}'
fi
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
SKIP_MM_PROFILING="${SKIP_MM_PROFILING:-1}"
DISABLE_FI_AUTOTUNE="${DISABLE_FI_AUTOTUNE:-1}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}"
ENABLE_TOOL_CALLING="${ENABLE_TOOL_CALLING:-1}"
ENABLE_REASONING="${ENABLE_REASONING:-1}"
PACKED_BLOCK_SIZE="${PACKED_BLOCK_SIZE:-1024}"
MIN_MAMBA_STATES="${MIN_MAMBA_STATES:-4}"

# Tier 1 runtime hooks
QWEN4_PLE_AIO="${QWEN4_PLE_AIO:-1}"
QWEN4_PLE_AIO_ASYNC="${QWEN4_PLE_AIO_ASYNC:-1}"
QWEN4_PLE_AIO_ASYNC_MIN_TOKENS="${QWEN4_PLE_AIO_ASYNC_MIN_TOKENS:-257}"
QWEN4_PLE_AIO_THREADS="${QWEN4_PLE_AIO_THREADS:-4}"
QWEN4_PLE_AIO_QD="${QWEN4_PLE_AIO_QD:-64}"
QWEN4_ODIRECT_LOAD="${QWEN4_ODIRECT_LOAD:-1}"
QWEN4_CUTEDSL_DISK_CACHE="${QWEN4_CUTEDSL_DISK_CACHE:-1}"

# Tier 2 + M2 native sm_121a kernel toggles (each independently A/B toggleable to 0)
MOE_BACKEND="${MOE_BACKEND:-triton}"
QWEN4_O1_MOE_W8A16="${QWEN4_O1_MOE_W8A16:-1}"
QWEN4_O1_MAX_M="${QWEN4_O1_MAX_M:-20}"
QWEN4_T22_PREFILL_MOE="${QWEN4_T22_PREFILL_MOE:-1}"
QWEN4_T22_MIN_M="${QWEN4_T22_MIN_M:-2048}"
QWEN4_T22_BM_MODE="${QWEN4_T22_BM_MODE:-0}"
QWEN4_T21_HYBRID_DENSE="${QWEN4_T21_HYBRID_DENSE-}"
QWEN4_O2_DENSE_TC="${QWEN4_O2_DENSE_TC:-1}"
QWEN4_T21_SMALL_M_MAX="${QWEN4_T21_SMALL_M_MAX:-32}"
QWEN4_O2_SHAPE_SPLIT="${QWEN4_O2_SHAPE_SPLIT:-1}"
QWEN4_T21_PREFILL_MIN_M="${QWEN4_T21_PREFILL_MIN_M:-128}"
QWEN4_T21_LM_HEAD_W8A16_MAX_M="${QWEN4_T21_LM_HEAD_W8A16_MAX_M:-32}"
QWEN4_T21_PREWARM_BUCKETS="${QWEN4_T21_PREWARM_BUCKETS:-4096,8192}"
QWEN4_O6_DFLASH2_FAST="${QWEN4_O6_DFLASH2_FAST:-1}"
QWEN4_O6_CONV_EDGE="${QWEN4_O6_CONV_EDGE:-0}"

EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS-}"
EXTRA_DOCKER_ENV="${EXTRA_DOCKER_ENV-}"
READY_TIMEOUT_S="${READY_TIMEOUT_S:-1800}"
WAIT_READY="${WAIT_READY:-1}"
WARMUP_CHAT="${WARMUP_CHAT:-1}"
DRY_RUN="${DRY_RUN:-0}"
REQUIRE_CLOCK_CAP="${REQUIRE_CLOCK_CAP:-0}"

if [ "$DRY_RUN" != "1" ]; then
  [ -f "$MODEL_DIR/config.json" ] || { echo "[launch.sh] ERROR: Missing model weights in $MODEL_DIR" >&2; exit 1; }
  if [ "$SPEC_MODE" = "dflash2" ]; then
    [ -f "$DRAFTER_DIR/config.json" ] || { echo "[launch.sh] ERROR: Missing drafter weights in $DRAFTER_DIR" >&2; exit 1; }
  fi
fi

# Resolve 12-char Docker image ID for persistent JIT caches
IMAGE_ID="$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null | sed 's/^sha256://' | cut -c1-12 || true)"
if [ -z "$IMAGE_ID" ]; then
  echo "[launch.sh] ERROR: Docker image '$IMAGE' not found locally (build $ROOT first)." >&2
  exit 1
fi

JIT_ROOT="${JIT_ROOT:-$HOME/.cache/qwen4-surgical-v2-jit/${IMAGE_ID}}"
RUN_STATE_DIR="${RUN_STATE_DIR:-$ROOT/.run-state}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"
mkdir -p \
  "$JIT_ROOT/triton" \
  "$JIT_ROOT/vllm" \
  "$JIT_ROOT/flashinfer" \
  "$JIT_ROOT/inductor" \
  "$JIT_ROOT/cuda" \
  "$JIT_ROOT/deepgemm" \
  "$JIT_ROOT/torch_extensions" \
  "$JIT_ROOT/cutedsl" \
  "$JIT_ROOT/b12x" \
  "$JIT_ROOT/xdg" \
  "$RUN_STATE_DIR" \
  "$LOG_DIR"

VLLM_ARGS=(
  /model
  --served-model-name "$SERVED_MODEL_NAME"
  --host 0.0.0.0
  --port 8000
  --trust-remote-code
  --tensor-parallel-size 1
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --max-model-len "$MAX_MODEL_LEN"
)

if [ -n "$HF_OVERRIDES" ]; then
  VLLM_ARGS+=(--hf-overrides "$HF_OVERRIDES")
fi

if [ "$ENABLE_PREFIX_CACHING" = "1" ]; then
  VLLM_ARGS+=(--enable-prefix-caching)
else
  VLLM_ARGS+=(--no-enable-prefix-caching)
fi

if [ "$DISABLE_FI_AUTOTUNE" = "1" ]; then
  VLLM_ARGS+=(--disable-flashinfer-autotune)
fi

if [ "$MOE_BACKEND" != "auto" ]; then
  VLLM_ARGS+=(--moe-backend "$MOE_BACKEND")
fi

if [ "$LANGUAGE_MODEL_ONLY" = "1" ]; then
  VLLM_ARGS+=(--language-model-only)
fi

if [ "$SKIP_MM_PROFILING" = "1" ]; then
  VLLM_ARGS+=(--skip-mm-profiling)
fi

if [ "$ENABLE_TOOL_CALLING" = "1" ]; then
  VLLM_ARGS+=(--enable-auto-tool-choice --tool-call-parser qwen4)
fi

if [ "$ENABLE_REASONING" = "1" ]; then
  VLLM_ARGS+=(--reasoning-parser qwen4)
fi

if [ -n "$ENGRAM_CONFIG" ]; then
  VLLM_ARGS+=(--engram-config "$ENGRAM_CONFIG")
fi

if [ -n "$MAX_NUM_SEQS" ]; then
  VLLM_ARGS+=(--max-num-seqs "$MAX_NUM_SEQS")
fi

if [ -n "$MAX_NUM_BATCHED_TOKENS" ]; then
  VLLM_ARGS+=(--max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS")
fi

if [ -n "$MAMBA_SSM_CACHE_DTYPE" ]; then
  VLLM_ARGS+=(--mamba-ssm-cache-dtype "$MAMBA_SSM_CACHE_DTYPE")
fi

if [ -n "$COMPILATION_CONFIG" ]; then
  VLLM_ARGS+=(--compilation-config "$COMPILATION_CONFIG")
fi

DOCKER_MOUNTS=(
  -v "${MODEL_DIR}:/model:ro"
  -v "${JIT_ROOT}:/cache/jit"
)

SPEC_JSON=""
if [ "$SPEC_MODE" = "dflash2" ]; then
  DOCKER_MOUNTS+=(-v "${DRAFTER_DIR}:/drafter:ro")
  SPEC_JSON="$(python3 - "$DRAFT_MODEL" "$NUM_SPEC_TOKENS" "$DRAFT_KV_DTYPE" "$DRAFT_LM_HEAD_QUANT" "$DRAFT_QUANT" "$DYNK_SCHEDULE" "$DRAFT_ATTN_BACKEND" "$ENABLE_ADAPTIVE_VERIFICATION" "$DRAFT_QUANT_CONFIG" <<'PY'
import json, sys
model, nspec, kv_dt, lm_q, d_q, dynk, attn_be, adapt_v, dq_cfg = sys.argv[1:10]
d = {
    "method": "dflash",
    "model": model,
    "num_speculative_tokens": int(nspec),
}
if kv_dt:
    d["kv_cache_dtype"] = kv_dt
if lm_q:
    d["draft_lm_head_quantization"] = lm_q
if d_q:
    d["quantization"] = d_q
if dq_cfg:
    d["quantization_config"] = json.loads(dq_cfg)
if dynk:
    d["num_speculative_tokens_per_batch_size"] = json.loads(dynk)
if attn_be:
    d["attention_backend"] = attn_be
if adapt_v == "1":
    d["enable_adaptive_verification"] = True
print(json.dumps(d))
PY
)"
  VLLM_ARGS+=(--speculative-config "$SPEC_JSON")
elif [ "$SPEC_MODE" = "mtp" ]; then
  SPEC_JSON="$(python3 - "$NUM_SPEC_TOKENS" <<'PY'
import json, sys
nspec = sys.argv[1]
d = {
    "method": "mtp",
    "num_speculative_tokens": int(nspec),
    "index_share_for_mtp_iteration": True,
}
print(json.dumps(d))
PY
)"
  VLLM_ARGS+=(--speculative-config "$SPEC_JSON")
elif [ "$SPEC_MODE" != "none" ]; then
  echo "[launch.sh] ERROR: Unknown SPEC_MODE='$SPEC_MODE' (expected dflash2|mtp|none)" >&2
  exit 2
fi

if [ -n "$EXTRA_VLLM_ARGS" ]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=($EXTRA_VLLM_ARGS)
  VLLM_ARGS+=("${EXTRA_ARR[@]}")
fi
if [ "$#" -gt 0 ]; then
  VLLM_ARGS+=("$@")
fi

DOCKER_ENV_ARGS=(
  -e "HF_HUB_OFFLINE=1"
  -e "TRANSFORMERS_OFFLINE=1"
  -e "VLLM_USE_RUST_FRONTEND=1"
  -e "VLLM_ENGINE_READY_TIMEOUT_S=${READY_TIMEOUT_S}"
  -e "TRITON_CACHE_DIR=/cache/jit/triton"
  -e "VLLM_CACHE_ROOT=/cache/jit/vllm"
  -e "FLASHINFER_WORKSPACE_BASE=/cache/jit/flashinfer"
  -e "TORCHINDUCTOR_CACHE_DIR=/cache/jit/inductor"
  -e "CUDA_CACHE_PATH=/cache/jit/cuda"
  -e "DG_JIT_CACHE_DIR=/cache/jit/deepgemm"
  -e "TORCH_EXTENSIONS_DIR=/cache/jit/torch_extensions"
  -e "CUTE_DSL_CACHE_DIR=/cache/jit/cutedsl"
  -e "B12X_COMPILE_CACHE_DIR=/cache/jit/b12x"
  -e "XDG_CACHE_HOME=/cache/jit/xdg"
  -e "VLLM_QWEN4_PACKED_BLOCK_SIZE=${PACKED_BLOCK_SIZE}"
  -e "VLLM_QWEN4_MIN_MAMBA_STATES_PER_BLOCK=${MIN_MAMBA_STATES}"
  -e "QWEN4_DFLASH_AUX_MODE=${QWEN4_DFLASH_AUX_MODE}"
  -e "QWEN4_PLE_AIO=${QWEN4_PLE_AIO}"
  -e "QWEN4_PLE_AIO_ASYNC=${QWEN4_PLE_AIO_ASYNC}"
  -e "QWEN4_PLE_AIO_ASYNC_MIN_TOKENS=${QWEN4_PLE_AIO_ASYNC_MIN_TOKENS}"
  -e "QWEN4_PLE_AIO_THREADS=${QWEN4_PLE_AIO_THREADS}"
  -e "QWEN4_PLE_AIO_QD=${QWEN4_PLE_AIO_QD}"
  -e "QWEN4_ODIRECT_LOAD=${QWEN4_ODIRECT_LOAD}"
  -e "QWEN4_CUTEDSL_DISK_CACHE=${QWEN4_CUTEDSL_DISK_CACHE}"
  -e "QWEN4_O1_MOE_W8A16=${QWEN4_O1_MOE_W8A16}"
  -e "QWEN4_O1_MAX_M=${QWEN4_O1_MAX_M}"
  -e "QWEN4_T22_PREFILL_MOE=${QWEN4_T22_PREFILL_MOE}"
  -e "QWEN4_T22_MIN_M=${QWEN4_T22_MIN_M}"
  -e "QWEN4_T22_BM_MODE=${QWEN4_T22_BM_MODE}"
  -e "QWEN4_T21_HYBRID_DENSE=${QWEN4_T21_HYBRID_DENSE}"
  -e "QWEN4_O2_DENSE_TC=${QWEN4_O2_DENSE_TC}"
  -e "QWEN4_T21_SMALL_M_MAX=${QWEN4_T21_SMALL_M_MAX}"
  -e "QWEN4_O2_SHAPE_SPLIT=${QWEN4_O2_SHAPE_SPLIT}"
  -e "QWEN4_T21_PREFILL_MIN_M=${QWEN4_T21_PREFILL_MIN_M}"
  -e "QWEN4_T21_LM_HEAD_W8A16_MAX_M=${QWEN4_T21_LM_HEAD_W8A16_MAX_M}"
  -e "QWEN4_T21_PREWARM_BUCKETS=${QWEN4_T21_PREWARM_BUCKETS}"
        -e "QWEN4_O6_DFLASH2_FAST=${QWEN4_O6_DFLASH2_FAST}"
  -e "QWEN4_O6_CONV_EDGE=${QWEN4_O6_CONV_EDGE}"
)

if [ -n "$EXTRA_DOCKER_ENV" ]; then
  for kv in $EXTRA_DOCKER_ENV; do
    DOCKER_ENV_ARGS+=(-e "$kv")
  done
fi

if [ "$DRY_RUN" = "1" ]; then
  echo "[dry-run] image=$IMAGE ($IMAGE_ID) uncensored=$UNCENSORED topk=$NUM_EXPERTS_PER_TOK cpuset='$CPUSET_CPUS' spec=$SPEC_MODE moe=$MOE_BACKEND t21='$QWEN4_T21_HYBRID_DENSE' t22=$QWEN4_T22_PREFILL_MOE"
  printf 'docker run -d --name %q ' "$CONTAINER_NAME"
  if [ -n "$CPUSET_CPUS" ]; then
    printf -- '--cpuset-cpus=%q ' "$CPUSET_CPUS"
  fi
  printf -- '--gpus all --ipc=host --shm-size=16g --ulimit memlock=-1 --ulimit stack=67108864 -p %q ' \
    "0.0.0.0:${PORT}:8000"
  printf '%q ' "${DOCKER_MOUNTS[@]}" "${DOCKER_ENV_ARGS[@]}" "$IMAGE" "${VLLM_ARGS[@]}"
  echo
  exit 0
fi

# Optional benchmark GPU clock-cap check (set REQUIRE_CLOCK_CAP=1 for strict A/B runs)
CLOCK_CAP_STATE="$(systemctl is-active gpu-clock-cap.service 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
CLOCK_CAP_STATE="${CLOCK_CAP_STATE:-unknown}"
if [ "$CLOCK_CAP_STATE" != "active" ]; then
  if [ "$REQUIRE_CLOCK_CAP" = "1" ]; then
    echo "[launch.sh] ERROR: gpu-clock-cap.service is '$CLOCK_CAP_STATE' (expected 'active' when REQUIRE_CLOCK_CAP=1)" >&2
    exit 1
  fi
  echo "[launch.sh] NOTE: gpu-clock-cap.service is '$CLOCK_CAP_STATE' (continuing without benchmark clock lock; set REQUIRE_CLOCK_CAP=1 to enforce)" >&2
fi

# Lease-before-stop ordering: check/acquire lease FIRST so we never clobber another owner
AUTO_ACQUIRED_LEASE=0
if [ ! -f "$LEASE_FILE" ]; then
  AUTO_ACQUIRED_LEASE=1
fi
"$LEASE_MGR" acquire "$LEASE_OWNER" "surgical-v2 (SPEC=$SPEC_MODE, MOE=$MOE_BACKEND, U=$UNCENSORED)" 7200 1

cleanup_on_failure() {
  local rc=$?
  echo "[launch.sh] Failure cleanup for '$CONTAINER_NAME' (rc=$rc)..." >&2
  CONTAINER_NAME="$CONTAINER_NAME" PORT="$PORT" LEASE_OWNER="$LEASE_OWNER" \
    RELEASE_LEASE="$AUTO_ACQUIRED_LEASE" "$SCRIPT_DIR/stop.sh" || true
  exit "$rc"
}

# Now stop any prior instance of OUR container (keeping lease), then enforce GPU idle + set target
RELEASE_LEASE=0 CONTAINER_NAME="$CONTAINER_NAME" PORT="$PORT" LEASE_OWNER="$LEASE_OWNER" "$SCRIPT_DIR/stop.sh"
"$LEASE_MGR" guard-launch "$LEASE_OWNER" "surgical-v2 (SPEC=$SPEC_MODE, MOE=$MOE_BACKEND, U=$UNCENSORED)" "container:$CONTAINER_NAME"

trap cleanup_on_failure ERR

# Capture host telemetry before launch
GPU_TELEM_PRE="$(nvidia-smi --query-gpu=clocks.gr,temperature.gpu,power.draw --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
GPU_CLK_PRE="${GPU_TELEM_PRE%%,*}"
REST_PRE="${GPU_TELEM_PRE#*,}"
GPU_TEMP_PRE="${REST_PRE%%,*}"
GPU_PWR_PRE="${REST_PRE#*,}"
MEM_AVAIL_PRE_KB="$(awk '/MemAvailable:/{print $2}' /proc/meminfo)"
PSWPOUT_PRE="$(awk '/^pswpout /{print $2}' /proc/vmstat)"
LOAD_PRE="$(awk '{print $1","$2","$3}' /proc/loadavg)"

LOG_FILE="$LOG_DIR/${CONTAINER_NAME}_$(date +%Y%m%d-%H%M%S).log"

echo "[launch.sh] Launching container='$CONTAINER_NAME' image='$IMAGE' ($IMAGE_ID) uncensored=$UNCENSORED spec='$SPEC_MODE' moe='$MOE_BACKEND' t21='${QWEN4_T21_HYBRID_DENSE}' t22='${QWEN4_T22_PREFILL_MOE}'"
echo "[launch.sh] Host pre-launch: gpu-clock-cap=$CLOCK_CAP_STATE clk=${GPU_CLK_PRE}MHz temp=${GPU_TEMP_PRE}C pwr=${GPU_PWR_PRE}W load=$LOAD_PRE mem_avail=$((MEM_AVAIL_PRE_KB/1024))MiB pswpout=$PSWPOUT_PRE"
echo "[launch.sh] JIT cache: $JIT_ROOT | log: $LOG_FILE"

T0_NS="$(date +%s%N)"

DOCKER_CPUSET_ARGS=()
if [ -n "$CPUSET_CPUS" ]; then
  DOCKER_CPUSET_ARGS+=(--cpuset-cpus="$CPUSET_CPUS")
fi

docker run -d \
  --name "$CONTAINER_NAME" \
  "${DOCKER_CPUSET_ARGS[@]}" \
  --gpus all \
  --ipc=host \
  --shm-size=16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p "0.0.0.0:${PORT}:8000" \
  "${DOCKER_MOUNTS[@]}" \
  "${DOCKER_ENV_ARGS[@]}" \
  "$IMAGE" \
  "${VLLM_ARGS[@]}" >/dev/null

if [ "$WAIT_READY" != "1" ]; then
  trap - ERR
  echo "[launch.sh] Started '$CONTAINER_NAME' (WAIT_READY=0)."
  exit 0
fi

DEADLINE=$(( $(date +%s) + READY_TIMEOUT_S ))
READY=0
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  state="$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo false)"
  if [ "$state" != "true" ]; then
    echo "[launch.sh] ERROR: Container '$CONTAINER_NAME' exited before becoming ready. Last 60 log lines:" >&2
    docker logs "$CONTAINER_NAME" 2>&1 | tee "$LOG_FILE" | tail -n 60 >&2 || true
    false
  fi
  if curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 && \
     curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null | grep -q "$SERVED_MODEL_NAME"; then
    READY=1
    break
  fi
  sleep 0.5
done

if [ "$READY" != "1" ]; then
  echo "[launch.sh] ERROR: Timed out after ${READY_TIMEOUT_S}s waiting for /v1/models." >&2
  docker logs "$CONTAINER_NAME" 2>&1 | tee "$LOG_FILE" | tail -n 60 >&2 || true
  false
fi

T_READY_NS="$(date +%s%N)"
READY_S="$(python3 -c "print(f'{($T_READY_NS - $T0_NS)/1e9:.2f}')")"

FIRST_TOK_STATUS='{"skipped": true}'
FIRST_TOK_S="$READY_S"
if [ "$WARMUP_CHAT" = "1" ]; then
  FIRST_TOK_STATUS="$(python3 - "$PORT" "$SERVED_MODEL_NAME" <<'PY'
import json, sys, urllib.request
port, model = sys.argv[1], sys.argv[2]
body = {
    "model": model,
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "max_tokens": 4,
    "temperature": 0.0,
    "reasoning_effort": "none",
}
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(req, timeout=180) as r:
    resp = json.loads(r.read())
txt = resp["choices"][0]["message"].get("content", "")
print(json.dumps({"ok": True, "text": txt[:60], "usage": resp.get("usage", {})}))
PY
)"
  T_FIRST_NS="$(date +%s%N)"
  FIRST_TOK_S="$(python3 -c "print(f'{($T_FIRST_NS - $T0_NS)/1e9:.2f}')")"
fi

trap - ERR

docker logs "$CONTAINER_NAME" > "$LOG_FILE" 2>&1 || true

MEM_AVAIL_POST_KB="$(awk '/MemAvailable:/{print $2}' /proc/meminfo)"
PSWPOUT_POST="$(awk '/^pswpout /{print $2}' /proc/vmstat)"
PSWPOUT_DELTA=$((PSWPOUT_POST - PSWPOUT_PRE))
GPU_TELEM_POST="$(nvidia-smi --query-gpu=clocks.gr,temperature.gpu,power.draw --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
GPU_CLK_POST="${GPU_TELEM_POST%%,*}"
REST_POST="${GPU_TELEM_POST#*,}"
GPU_TEMP_POST="${REST_POST%%,*}"
GPU_PWR_POST="${REST_POST#*,}"

KV_LINE="$(grep -E "GPU KV cache size:|Maximum concurrency for" "$LOG_FILE" | tail -n 4 || true)"
KV_TOKENS="$(grep -Eo "GPU KV cache size: [0-9,]+ tokens" "$LOG_FILE" | tail -n 1 | grep -Eo "[0-9,]+" | tr -d ',' || echo 0)"
CUTEDSL_LINE="$(grep -E "CuTeDSL AOT disk cache summary:" "$LOG_FILE" | tail -n 1 || true)"
PLE_SELF_CHECK="$(grep -E "PLE O_DIRECT AIO bitwise self-check" "$LOG_FILE" | tail -n 1 || true)"

cat > "$RUN_STATE_DIR/last_launch.json" <<JSON_EOF
{
  "container": "$CONTAINER_NAME",
  "image": "$IMAGE",
  "image_id": "$IMAGE_ID",
  "uncensored": $UNCENSORED,
  "num_experts_per_tok": ${NUM_EXPERTS_PER_TOK:-8},
  "cpuset_cpus": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$CPUSET_CPUS"),
  "spec_mode": "$SPEC_MODE",
  "num_spec_tokens": $NUM_SPEC_TOKENS,
  "dynk_schedule": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$DYNK_SCHEDULE"),
  "draft_lm_head_quant": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$DRAFT_LM_HEAD_QUANT"),
  "aux_mode": "$QWEN4_DFLASH_AUX_MODE",
  "moe_backend": "$MOE_BACKEND",
  "o1_moe_w8a16": "$QWEN4_O1_MOE_W8A16",
  "o2_dense_tc": "$QWEN4_O2_DENSE_TC",
  "o6_dflash2_fast": "$QWEN4_O6_DFLASH2_FAST",
  "t22_prefill_moe": "$QWEN4_T22_PREFILL_MOE",
  "t21_hybrid_dense": $(python3 -c 'import json,sys; print(json.dumps(sys.argv[1]))' "$QWEN4_T21_HYBRID_DENSE"),
  "packed_block_size": $PACKED_BLOCK_SIZE,
  "min_mamba_states": $MIN_MAMBA_STATES,
  "gpu_mem_util": $GPU_MEM_UTIL,
  "kv_cache_dtype": "$KV_CACHE_DTYPE",
  "indexer_kv_dtype": "$INDEXER_KV_DTYPE",
  "mamba_ssm_cache_dtype": "$MAMBA_SSM_CACHE_DTYPE",
  "ple_aio": "$QWEN4_PLE_AIO",
  "ple_aio_async": "$QWEN4_PLE_AIO_ASYNC",
  "odirect_load": "$QWEN4_ODIRECT_LOAD",
  "cutedsl_disk_cache": "$QWEN4_CUTEDSL_DISK_CACHE",
  "ready_s": $READY_S,
  "first_token_s": $FIRST_TOK_S,
  "gpu_kv_cache_tokens": ${KV_TOKENS:-0},
  "mem_avail_pre_gib": $(python3 -c "print(round($MEM_AVAIL_PRE_KB / 1048576, 3))"),
  "mem_avail_post_gib": $(python3 -c "print(round($MEM_AVAIL_POST_KB / 1048576, 3))"),
  "pswpout_delta": $PSWPOUT_DELTA,
  "gpu_clk_pre_mhz": $GPU_CLK_PRE,
  "gpu_clk_post_mhz": $GPU_CLK_POST,
  "gpu_temp_post_c": $GPU_TEMP_POST,
  "gpu_power_post_w": $GPU_PWR_POST,
  "gpu_clock_cap_service": "$CLOCK_CAP_STATE",
  "log_file": "$LOG_FILE"
}
JSON_EOF

echo "[launch.sh] READY: /v1/models=${READY_S}s | first_token=${FIRST_TOK_S}s | first_resp=${FIRST_TOK_STATUS}"
echo "[launch.sh] Host post-launch: clk=${GPU_CLK_POST}MHz temp=${GPU_TEMP_POST}C pwr=${GPU_PWR_POST}W mem_avail=$((MEM_AVAIL_POST_KB/1024))MiB ($(python3 -c "print(round($MEM_AVAIL_POST_KB / 1048576, 2))") GiB) pswpout_delta=${PSWPOUT_DELTA}"
[ -n "$PLE_SELF_CHECK" ] && echo "[launch.sh] PLE: $PLE_SELF_CHECK"
[ -n "$CUTEDSL_LINE" ] && echo "[launch.sh] CuTeDSL: $CUTEDSL_LINE"
if [ -n "$KV_LINE" ]; then
  echo "[launch.sh] KV summary:"
  echo "$KV_LINE"
fi
