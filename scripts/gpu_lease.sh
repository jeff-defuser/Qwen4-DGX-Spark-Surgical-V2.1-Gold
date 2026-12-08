#!/usr/bin/env bash
# Atomic /tmp/spark-gpu.lock + persistent /tmp/spark-gpu.lease manager (SPEC.md §1.2)
set -euo pipefail

LOCK_FILE="${SPARK_GPU_LOCK:-/tmp/spark-gpu.lock}"
LEASE_FILE="${SPARK_GPU_LEASE:-/tmp/spark-gpu.lease}"

cmd="${1:-status}"
shift || true

now_utc() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
now_epoch() { date -u +%s; }

read_lease_field() {
  local key="$1"
  [[ -f "$LEASE_FILE" ]] || return 1
  awk -F= -v k="$key" '$1 == k { sub(/^[^=]*=/, ""); print; exit }' "$LEASE_FILE"
}

check_gpu_idle() {
  local gpu_pids
  gpu_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)"
  if [[ -n "$gpu_pids" ]]; then
    echo "ERROR: GPU compute processes active: $gpu_pids" >&2
    nvidia-smi >&2 || true
    return 1
  fi
  local running_ctrs
  running_ctrs="$(docker ps --format '{{.Names}} ({{.Image}})' 2>/dev/null || true)"
  if [[ -n "$running_ctrs" ]]; then
    echo "ERROR: Running Docker containers detected:" >&2
    echo "$running_ctrs" >&2
    return 1
  fi
  local native_pids
  native_pids="$(ps -eo pid=,comm= | awk '$2 ~ /^spark-qwen4-ser/ { print $1 }' | tr '\n' ' ' | sed 's/ *$//' || true)"
  if [[ -n "$native_pids" ]]; then
    echo "ERROR: Running spark-qwen4-server process detected: $native_pids" >&2
    return 1
  fi
  return 0
}

mem_snapshot() {
  awk '
    /^MemAvailable:/ { avail=$2 }
    /^SwapTotal:/    { stot=$2 }
    /^SwapFree:/     { sfree=$2 }
    END {
      sused = (stot > sfree) ? (stot - sfree) : 0
      printf "mem_avail_mib=%.1f mem_avail_gib=%.2f swap_used_mib=%.1f\n", avail/1024.0, avail/1048576.0, sused/1024.0
    }
  ' /proc/meminfo
}

check_lease_conflict() {
  local owner="$1"
  if [[ -f "$LEASE_FILE" ]]; then
    local cur_owner cur_exp now
    cur_owner="$(read_lease_field owner || true)"
    cur_exp="$(read_lease_field expires_epoch || echo 0)"
    now="$(now_epoch)"
    if [[ -n "$cur_owner" && "$cur_owner" != "$owner" && "$cur_exp" -gt "$now" ]]; then
      echo "ERROR: GPU lease held by \"$cur_owner\" (expires $(read_lease_field expires_at_utc || true)); refusing \"$owner\"." >&2
      return 1
    fi
  fi
  return 0
}

write_lease() {
  local owner="$1" purpose="$2" target="$3" ttl="$4"
  local acq_utc exp_epoch exp_utc snap
  acq_utc="$(now_utc)"
  exp_epoch=$(( $(now_epoch) + ttl ))
  exp_utc="$(date -u -d "@${exp_epoch}" +"%Y-%m-%dT%H:%M:%SZ")"
  snap="$(mem_snapshot)"
  cat <<LEASE > "$LEASE_FILE"
owner=$owner
purpose=$purpose
container_or_pid=$target
acquired_at_utc=$acq_utc
expires_at_utc=$exp_utc
expires_epoch=$exp_epoch
$snap
LEASE
  echo "$snap"
}

exec 9>"$LOCK_FILE"
flock -x 9

case "$cmd" in
  status)
    if [[ -f "$LEASE_FILE" ]]; then
      echo "LEASE ACTIVE:"
      cat "$LEASE_FILE"
    else
      echo "NO ACTIVE LEASE"
    fi
    mem_snapshot
    ;;

  check-idle)
    check_gpu_idle
    echo "GPU IDLE ($(mem_snapshot))"
    ;;

  acquire)
    owner="${1:?Usage: $0 acquire <owner> [purpose] [ttl_sec] [allow_existing]}"
    purpose="${2:-surgical-v2}"
    ttl="${3:-7200}"
    allow_existing="${4:-0}"
    check_lease_conflict "$owner"
    if [[ "$allow_existing" != "1" ]] || [[ ! -f "$LEASE_FILE" ]] || [[ "$(read_lease_field owner || true)" != "$owner" ]]; then
      check_gpu_idle
    fi
    snap="$(write_lease "$owner" "$purpose" "pending" "$ttl")"
    echo "Acquired GPU lease for owner=$owner ($snap)"
    ;;

  guard-launch)
    owner="${1:?Usage: $0 guard-launch <owner> [purpose] [target] [ttl_sec]}"
    purpose="${2:-surgical-v2}"
    target="${3:-pending}"
    ttl="${4:-7200}"
    check_lease_conflict "$owner"
    check_gpu_idle
    snap="$(write_lease "$owner" "$purpose" "$target" "$ttl")"
    echo "Lease guard OK for owner=$owner target=$target ($snap)"
    ;;

  set-target)
    owner="${1:?Usage: $0 set-target <owner> <container_or_pid>}"
    target="${2:?Usage: $0 set-target <owner> <container_or_pid>}"
    [[ -f "$LEASE_FILE" ]] || { echo "ERROR: No active lease" >&2; exit 1; }
    cur_owner="$(read_lease_field owner || true)"
    [[ "$cur_owner" == "$owner" ]] || { echo "ERROR: Lease owned by $cur_owner, not $owner" >&2; exit 1; }
    sed -i "s|^container_or_pid=.*|container_or_pid=$target|" "$LEASE_FILE"
    ;;

  release)
    owner="${1:?Usage: $0 release <owner>}"
    if [[ -f "$LEASE_FILE" ]]; then
      cur_owner="$(read_lease_field owner || true)"
      if [[ -n "$cur_owner" && "$cur_owner" != "$owner" ]]; then
        echo "ERROR: Cannot release lease owned by \"$cur_owner\" as \"$owner\"" >&2
        exit 1
      fi
    fi
    check_gpu_idle
    rm -f "$LEASE_FILE"
    echo "Released GPU lease for owner=$owner ($(mem_snapshot))"
    ;;

  *)
    echo "Usage: $0 {status|check-idle|acquire|guard-launch|set-target|release} ..." >&2
    exit 2
    ;;
esac
