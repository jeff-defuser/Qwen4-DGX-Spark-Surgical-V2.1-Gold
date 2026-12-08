#!/usr/bin/env bash
# Launch identical official vLLM baseline container for Qwen4-35B-A3B-FP8 on a DGX Spark (GB10 / sm_121).
# Usage:
#   ./scripts/launch_vllm_baseline.sh <ssh-host> [container-name] [port]
# Example:
#   ./scripts/launch_vllm_baseline.sh spark-a vllm-qwen4-baseline 8000
#   ./scripts/launch_vllm_baseline.sh spark-b vllm-qwen4-baseline 8000

set -euo pipefail

HOST="${1:?Usage: $0 <ssh-host> [container-name] [port]}"
CTR_NAME="${2:-vllm-qwen4-baseline}"
PORT="${3:-8000}"

IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:qwen4}"
MODEL_HOST_DIR="${MODEL_HOST_DIR:-${HOME}/models/Qwen4-35B-A3B-FP8}"
SERVED_NAME="${SERVED_NAME:-Qwen4-35B-A3B-FP8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.75}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
MTP_TOKENS="${MTP_TOKENS:-3}"

SPEC_ARGS=""
if [[ "${MTP_TOKENS}" != "0" ]]; then
  SPEC_ARGS="--speculative-config '{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS},\"index_share_for_mtp_iteration\":true}'"
fi

echo "[$HOST] Launching ${CTR_NAME} (${IMAGE}) on port ${PORT} (MTP=${MTP_TOKENS}, kv=${KV_CACHE_DTYPE}, util=${GPU_MEM_UTIL}, max_len=${MAX_MODEL_LEN})..."

ssh "$HOST" bash -s <<EOF
set -euo pipefail
docker rm -f "${CTR_NAME}" >/dev/null 2>&1 || true

# Drop page cache cleanly if sudo-less not available, skip silently
docker run -d \
  --name "${CTR_NAME}" \
  --gpus all \
  --ipc=host \
  --shm-size=16g \
  -p "0.0.0.0:${PORT}:8000" \
  -v "${MODEL_HOST_DIR}:/model:ro" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  "${IMAGE}" \
  /model \
  --served-model-name "${SERVED_NAME}" \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --kv-cache-dtype "${KV_CACHE_DTYPE}" \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  ${SPEC_ARGS}
EOF

echo "[$HOST] Container started. Waiting for /v1/models readiness..."
EOF_READY=0
for i in $(seq 1 120); do
  if ssh "$HOST" "curl -sf http://127.0.0.1:${PORT}/v1/models >/dev/null 2>&1"; then
    echo "[$HOST] READY on port ${PORT}!"
    EOF_READY=1
    break
  fi
  if ! ssh "$HOST" "docker ps --filter name=^/${CTR_NAME}$ --format '{{.Names}}' | grep -q '^${CTR_NAME}$'"; then
    echo "[$HOST] ERROR: container ${CTR_NAME} exited unexpectedly! Last 40 log lines:"
    ssh "$HOST" "docker logs --tail 40 ${CTR_NAME}" || true
    exit 1
  fi
  sleep 5
done

if [[ "${EOF_READY}" -ne 1 ]]; then
  echo "[$HOST] Timed out waiting for readiness. Last 40 log lines:"
  ssh "$HOST" "docker logs --tail 40 ${CTR_NAME}" || true
  exit 1
fi
