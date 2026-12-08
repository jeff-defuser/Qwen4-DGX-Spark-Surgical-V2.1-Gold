#!/usr/bin/env python3
"""Verify DGX Spark (msi) model weight integrity, hardlink parity, idle state, and clock caps.

Compares live remote node state against `results/round4/integrity_baseline.json` (`nodes.<node>`).
Never modifies weights or launches any GPU workload.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = ROOT / "results" / "round4" / "integrity_baseline.json"
_DEFAULT_MODELS_DIR = os.environ.get("MODELS_DIR", str(Path.home() / "models"))
DEFAULT_STOCK_DIR = f"{_DEFAULT_MODELS_DIR}/Qwen4-35B-A3B-FP8"
DEFAULT_UNCENSORED_DIR = f"{_DEFAULT_MODELS_DIR}/Qwen4-35B-A3B-FP8-uncensored"


def _build_remote_probe_script(
    stock_dir: str,
    uncensored_dir: str,
    stock_paths: list[str],
    uncensored_paths: list[str],
    sha256_paths: list[str],
) -> str:
    """Return a self-contained Python 3 probe script to execute on the target node over SSH."""
    payload = {
        "stock_dir": stock_dir,
        "uncensored_dir": uncensored_dir,
        "stock_paths": stock_paths,
        "uncensored_paths": uncensored_paths,
        "sha256_paths": sha256_paths,
    }
    payload_json = json.dumps(payload)
    return f"""python3 - <<'__VERIFY_PY__'
import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path

cfg = json.loads({payload_json!r})
stock_dir = Path(cfg["stock_dir"])
unc_dir = Path(cfg["uncensored_dir"])
sha_set = set(cfg["sha256_paths"])

def run_cmd(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except Exception as exc:
        return -1, "", str(exc)

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

def stat_record(path_str: str) -> dict:
    p = Path(path_str)
    if not p.exists():
        return {{"exists": False}}
    st = p.stat()
    rec = {{
        "exists": True,
        "size": st.st_size,
        "mtime": int(st.st_mtime),
        "mode": format(stat.S_IMODE(st.st_mode), "o"),
        "inode": st.st_ino,
    }}
    if path_str in sha_set:
        rec["sha256"] = file_sha256(p)
    return rec

# Hardlink parity across config.json, model.safetensors.index.json, and shards 00001..00030
hardlink_names = ["config.json", "model.safetensors.index.json"] + [
    f"model-{{i:05d}}-of-00033.safetensors" for i in range(1, 31)
]
hardlink_mismatches = []
hardlink_details = {{}}
for name in hardlink_names:
    sp = stock_dir / name
    up = unc_dir / name
    if not sp.exists() or not up.exists():
        hardlink_mismatches.append({{"file": name, "reason": "missing", "stock_exists": sp.exists(), "uncensored_exists": up.exists()}})
        continue
    s_ino = sp.stat().st_ino
    u_ino = up.stat().st_ino
    hardlink_details[name] = {{"stock_inode": s_ino, "uncensored_inode": u_ino, "match": s_ino == u_ino}}
    if s_ino != u_ino:
        hardlink_mismatches.append({{"file": name, "stock_inode": s_ino, "uncensored_inode": u_ino}})

stock_files = {{p: stat_record(p) for p in cfg["stock_paths"]}}
uncensored_files = {{p: stat_record(p) for p in cfg["uncensored_paths"]}}

# Clean/idle checks
rc_d, out_d, err_d = run_cmd(["docker", "ps", "--format", "{{{{.Names}}}}"])
running_containers = [ln.strip() for ln in out_d.splitlines() if ln.strip()] if rc_d == 0 else [f"DOCKER_ERR: {{err_d}}"]

rc_nv, out_nv, err_nv = run_cmd(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
gpu_compute_pids = []
if rc_nv == 0:
    for ln in out_nv.splitlines():
        s = ln.strip()
        if s and s.lower() != "[no running processes found]":
            gpu_compute_pids.append(s)
else:
    gpu_compute_pids = [f"NVIDIA_SMI_ERR: {{err_nv}}"]

lease_path = Path("/tmp/spark-gpu.lease")
if lease_path.exists():
    lease_status = lease_path.read_text(errors="replace").strip() or "ACTIVE_EMPTY_LEASE"
else:
    lease_status = "NO_ACTIVE_LEASE"

rc_pg, out_pg, _ = run_cmd(["pgrep", "-f", "spark-qwen4-server"])
native_pids = [ln.strip() for ln in out_pg.splitlines() if ln.strip()] if rc_pg == 0 else []

# Memory & swap
meminfo = {{}}
for ln in Path("/proc/meminfo").read_text().splitlines():
    if ":" in ln:
        k, v = ln.split(":", 1)
        parts = v.strip().split()
        if parts:
            try:
                meminfo[k] = int(parts[0])
            except ValueError:
                pass
mem_total_gib = round(meminfo.get("MemTotal", 0) / (1024 * 1024), 2)
mem_avail_gib = round(meminfo.get("MemAvailable", 0) / (1024 * 1024), 2)
swap_used_mib = round((meminfo.get("SwapTotal", 0) - meminfo.get("SwapFree", 0)) / 1024.0, 2)

# GPU telemetry & clock cap service
_, gpu_telem, _ = run_cmd([
    "nvidia-smi",
    "--query-gpu=temperature.gpu,power.draw,clocks.current.graphics,pstate",
    "--format=csv,noheader",
])
gpu_telem_line = gpu_telem.splitlines()[0].strip() if gpu_telem else ""

rc_cc, out_cc, _ = run_cmd(["systemctl", "is-active", "gpu-clock-cap.service"])
clock_cap_state = out_cc.strip() if out_cc else f"rc={{rc_cc}}"
unit_path = Path("/etc/systemd/system/gpu-clock-cap.service")
clock_cap_exec = ""
if unit_path.exists():
    for ln in unit_path.read_text().splitlines():
        if ln.strip().startswith("ExecStart="):
            clock_cap_exec = ln.strip().split("=", 1)[1].strip()
            break

_, clocks_locked, _ = run_cmd([
    "nvidia-smi",
    "--query-gpu=clocks.applications.graphics,clocks.max.graphics",
    "--format=csv,noheader",
])

print(json.dumps({{
    "hardlink_checked_count": len(hardlink_names),
    "hardlink_mismatches": hardlink_mismatches,
    "stock_files": stock_files,
    "uncensored_files": uncensored_files,
    "running_containers": running_containers,
    "gpu_compute_pids": gpu_compute_pids,
    "lease_status": lease_status,
    "native_server_running": len(native_pids) > 0,
    "native_server_pids": native_pids,
    "mem_total_gib": mem_total_gib,
    "mem_avail_gib": mem_avail_gib,
    "swap_used_mib": swap_used_mib,
    "gpu_telemetry": gpu_telem_line,
    "gpu_clock_cap_service_state": clock_cap_state,
    "gpu_clock_cap_exec_start": clock_cap_exec,
    "gpu_clocks_info": clocks_locked.splitlines()[0].strip() if clocks_locked else "",
}}))
__VERIFY_PY__"""


def collect_remote_probe(
    host: str,
    stock_dir: str,
    uncensored_dir: str,
    stock_paths: list[str],
    uncensored_paths: list[str],
    sha256_paths: list[str],
    ssh_timeout: int = 120,
) -> dict[str, Any]:
    """Run the remote probe script via SSH and parse its JSON output."""
    script = _build_remote_probe_script(
        stock_dir=stock_dir,
        uncensored_dir=uncensored_dir,
        stock_paths=stock_paths,
        uncensored_paths=uncensored_paths,
        sha256_paths=sha256_paths,
    )
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, "bash", "-s"],
        input=script,
        capture_output=True,
        text=True,
        timeout=ssh_timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"SSH probe to {host} failed ({proc.returncode}): {proc.stderr.strip()}")
    return json.loads(proc.stdout.strip())


def evaluate_integrity(
    baseline_node: dict[str, Any],
    observed: dict[str, Any],
    node_name: str = "msi",
    phase: str = "pre_phase1",
    require_idle: bool = True,
) -> dict[str, Any]:
    """Compare observed remote probe against baseline node record and produce verification report."""
    mismatches: list[str] = []

    hl_mismatches = observed.get("hardlink_mismatches") or []
    hl_mismatch_count = len(hl_mismatches)
    if hl_mismatch_count != 0:
        mismatches.append(f"hardlink_mismatches_00001_to_00030={hl_mismatch_count}")

    obs_stock = observed.get("stock_files") or {}
    obs_unc = observed.get("uncensored_files") or {}

    def _compare_group(group_name: str, expected_map: dict[str, Any], obs_map: dict[str, Any]) -> None:
        for fpath, exp in expected_map.items():
            obs = obs_map.get(fpath)
            if not obs or not obs.get("exists"):
                mismatches.append(f"{group_name} missing: {fpath}")
                continue
            for field in ("size", "mtime", "mode", "inode"):
                if field in exp and obs.get(field) != exp[field]:
                    mismatches.append(f"{group_name} {fpath} {field}: expected={exp[field]!r} got={obs.get(field)!r}")
            if "sha256" in exp and obs.get("sha256") != exp["sha256"]:
                mismatches.append(f"{group_name} {fpath} sha256: expected={exp['sha256']} got={obs.get('sha256')}")
            if exp.get("hardlink_to_stock"):
                # Match corresponding stock file inode
                fname = Path(fpath).name
                stock_match = [v for k, v in obs_stock.items() if Path(k).name == fname]
                if not stock_match or obs.get("inode") != stock_match[0].get("inode"):
                    mismatches.append(f"{group_name} {fpath} hardlink_to_stock inode mismatch")

    _compare_group("stock_files", baseline_node.get("stock_files") or {}, obs_stock)
    _compare_group("uncensored_files", baseline_node.get("uncensored_files") or {}, obs_unc)

    running_containers = observed.get("running_containers") or []
    gpu_pids = observed.get("gpu_compute_pids") or []
    lease_status = str(observed.get("lease_status") or "")
    native_running = bool(observed.get("native_server_running"))
    idle_verified = (
        len(running_containers) == 0
        and len(gpu_pids) == 0
        and lease_status == "NO_ACTIVE_LEASE"
        and not native_running
    )

    clock_state = str(observed.get("gpu_clock_cap_service_state") or "")
    clock_exec = str(observed.get("gpu_clock_cap_exec_start") or "")
    clock_cap_ok = (clock_state == "active") and ("300,2000" in clock_exec)

    matches_baseline = len(mismatches) == 0
    overall_ok = matches_baseline and clock_cap_ok and (idle_verified if require_idle else True)

    fail_reasons: list[str] = list(mismatches)
    if require_idle and not idle_verified:
        fail_reasons.append(
            f"node_not_idle(containers={running_containers}, gpu_pids={gpu_pids}, lease={lease_status!r}, native={native_running})"
        )
    if not clock_cap_ok:
        fail_reasons.append(f"gpu_clock_cap_service_invalid(state={clock_state!r}, exec={clock_exec!r})")

    return {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "phase": phase,
        "status": "PASS" if overall_ok else "FAIL",
        "overall_integrity_status": "PASS" if overall_ok else "FAIL",
        "node": node_name,
        "fail_reasons": fail_reasons,
        "nodes": {
            node_name: {
                "status": "VERIFIED_CLEAN_IDLE_AND_UNCHANGED" if overall_ok else "FAILED_VERIFICATION",
                "idle_verified": idle_verified,
                "lease_status": lease_status,
                "running_containers": running_containers,
                "native_server_running": native_running,
                "gpu_compute_pids": gpu_pids,
                "mem_total_gib": observed.get("mem_total_gib"),
                "mem_avail_gib": observed.get("mem_avail_gib"),
                "swap_used_mib": observed.get("swap_used_mib"),
                "gpu_telemetry": observed.get("gpu_telemetry"),
                "gpu_clock_cap_service_state": clock_state,
                "gpu_clock_cap_exec_start": clock_exec,
                "gpu_clock_cap_ok": clock_cap_ok,
                "hardlink_checked_count": observed.get("hardlink_checked_count"),
                "hardlink_mismatches_00001_to_00030": hl_mismatch_count,
                "hardlink_mismatch_details": hl_mismatches,
                "hardlink_parity_00001_to_00030_plus_config_index": hl_mismatch_count == 0,
                "matches_baseline_stat_and_sha256": matches_baseline,
                "mismatches": mismatches,
                "stock_files": obs_stock,
                "uncensored_files": obs_unc,
            }
        },
    }


def verify_node_integrity(
    baseline_path: Path = DEFAULT_BASELINE,
    host: str = "msi",
    node_name: str = "msi",
    phase: str = "pre_phase1",
    stock_dir: str = DEFAULT_STOCK_DIR,
    uncensored_dir: str = DEFAULT_UNCENSORED_DIR,
    require_idle: bool = True,
) -> dict[str, Any]:
    """Load baseline, probe remote node, and return verification report dict."""
    baseline = json.loads(baseline_path.read_text())
    baseline_node = (baseline.get("nodes") or {}).get(node_name)
    if not baseline_node:
        raise KeyError(f"Node {node_name!r} not found in {baseline_path}")

    stock_paths = sorted((baseline_node.get("stock_files") or {}).keys())
    uncensored_paths = sorted((baseline_node.get("uncensored_files") or {}).keys())
    sha256_paths = sorted(
        {
            p
            for grp in ("stock_files", "uncensored_files")
            for p, info in (baseline_node.get(grp) or {}).items()
            if "sha256" in info
        }
    )

    observed = collect_remote_probe(
        host=host,
        stock_dir=stock_dir,
        uncensored_dir=uncensored_dir,
        stock_paths=stock_paths,
        uncensored_paths=uncensored_paths,
        sha256_paths=sha256_paths,
    )
    return evaluate_integrity(
        baseline_node=baseline_node,
        observed=observed,
        node_name=node_name,
        phase=phase,
        require_idle=require_idle,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify msi weight integrity, hardlinks, idle state, and GPU clock cap")
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--host", default="msi", help="SSH host target (default: msi)")
    ap.add_argument("--node", default="msi", help="Node key in baseline JSON (default: msi)")
    ap.add_argument("--phase", default="pre_phase1", help="Phase tag written into output JSON")
    ap.add_argument("--stock-dir", default=DEFAULT_STOCK_DIR)
    ap.add_argument("--uncensored-dir", default=DEFAULT_UNCENSORED_DIR)
    ap.add_argument("--allow-busy", action="store_true", help="Do not fail if GPU/containers are active")
    ap.add_argument("--out", type=Path, required=True, help="Output JSON path")
    args = ap.parse_args()

    report = verify_node_integrity(
        baseline_path=args.baseline,
        host=args.host,
        node_name=args.node,
        phase=args.phase,
        stock_dir=args.stock_dir,
        uncensored_dir=args.uncensored_dir,
        require_idle=not args.allow_busy,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    node_res = report["nodes"][args.node]
    print(
        f"[{report['status']}] node={args.node} phase={args.phase} "
        f"hardlink_mismatches={node_res['hardlink_mismatches_00001_to_00030']} "
        f"baseline_match={node_res['matches_baseline_stat_and_sha256']} "
        f"idle={node_res['idle_verified']} "
        f"clock_cap={node_res['gpu_clock_cap_service_state']} ({node_res['gpu_clock_cap_exec_start']})"
    )
    if report["fail_reasons"]:
        for r in report["fail_reasons"]:
            print(f"  FAIL: {r}", file=sys.stderr)
    print(f"Saved -> {args.out}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
