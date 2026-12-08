#!/usr/bin/env bash
# Graceful stop for qwen4-surgical-v2 container with PID drain before lease release.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
LEASE_MGR="${SCRIPT_DIR}/gpu_lease.sh"

CONTAINER_NAME="${CONTAINER_NAME:-qwen4-surgical-v2}"
PORT="${PORT:-8000}"
STOP_TIMEOUT="${STOP_TIMEOUT:-15}"
DRAIN_WAIT_S="${DRAIN_WAIT_S:-15}"
LEASE_OWNER="${LEASE_OWNER:-$(whoami)-${CONTAINER_NAME}}"
RELEASE_LEASE="${RELEASE_LEASE:-1}"

if docker ps -a --format '{{.Names}}' | grep -Fxq "$CONTAINER_NAME"; then
  running="$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo "false")"
  if [[ "$running" == "true" ]]; then
    deadline=$(( $(date +%s) + DRAIN_WAIT_S ))
    while [[ "$(date +%s)" -lt "$deadline" ]]; do
      active="$(curl -fsS --max-time 2 "http://127.0.0.1:${PORT}/metrics" 2>/dev/null \
        | awk '/^vllm:num_requests_running\{/ { s += $2 } END { printf "%d", s+0 }' || echo 0)"
      if [[ "${active:-0}" -eq 0 ]]; then
        break
      fi
      echo "[stop.sh] Waiting for ${active} active request(s) to drain..."
      sleep 1
    done
    echo "[stop.sh] Stopping '$CONTAINER_NAME' (docker stop -t ${STOP_TIMEOUT})..."
    docker stop -t "$STOP_TIMEOUT" "$CONTAINER_NAME" >/dev/null 2>&1 || true
  fi
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  echo "[stop.sh] Stopped and removed '$CONTAINER_NAME'."
else
  echo "[stop.sh] Container '$CONTAINER_NAME' does not exist."
fi

# Wait for GPU compute PIDs and container teardown to drain completely before lease release
for _ in $(seq 1 30); do
  gpu_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)"
  running_ctr="$(docker ps --filter "name=^/${CONTAINER_NAME}$" --format '{{.Names}}' 2>/dev/null || true)"
  if [[ -z "$gpu_pids" && -z "$running_ctr" ]]; then
    break
  fi
  sleep 0.5
done

if [[ "$RELEASE_LEASE" == "1" ]]; then
  "$LEASE_MGR" release "$LEASE_OWNER"
fi
