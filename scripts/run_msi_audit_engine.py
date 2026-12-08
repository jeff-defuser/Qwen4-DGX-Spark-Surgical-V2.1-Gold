#!/usr/bin/env python3
"""Sequential engine lifecycle & GPU-lease manager on a lab DGX Spark node.

Supports:
- Engine profiles: stock_gold, surgical_u0, surgical_u1, knob_a, knob_b, knob_ab, knob_c
- Subcommands: start, stop, status, run-engine
- `--dry-run` mode for offline unit testing without SSH/Docker
- Guaranteed `try/finally` teardown: stop/remove container, drain `nvidia-smi` compute PIDs,
  and release `scripts/gpu_lease.sh` even on errors.
- Strict isolation: refuses any attempt to target a protected/frozen control host.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HOST = os.environ.get("SPARK_LAB_HOST", "spark-lab")
DEFAULT_BASE_URL = os.environ.get("SPARK_LAB_BASE_URL", "http://127.0.0.1:8000/v1")
DEFAULT_PORT = 8000
DEFAULT_LEASE_OWNER = os.environ.get("SPARK_LEASE_OWNER", "spark-quality-audit")
DEFAULT_TTL_S = 7200
DEFAULT_READY_TIMEOUT_S = 1800
DEFAULT_OUT_DIR = ROOT / "results" / "quality_audit"

_MODELS_DIR = os.environ.get("MODELS_DIR", "$HOME/models")
MSI_SURGICAL_ROOT = os.environ.get("SURGICAL_ROOT", str(ROOT))
MSI_GPU_LEASE = f"{MSI_SURGICAL_ROOT}/scripts/gpu_lease.sh"
MSI_LAUNCH_SH = f"{MSI_SURGICAL_ROOT}/scripts/launch.sh"
MSI_STOP_SH = f"{MSI_SURGICAL_ROOT}/scripts/stop.sh"
STOCK_LAUNCH_SH = str(ROOT / "scripts" / "launch_vllm_baseline.sh")

STOCK_CONTAINER = "vllm-qwen4-baseline"
SURGICAL_CONTAINER = "qwen4-surgical-v2"

FORBIDDEN_HOSTS = set(
    h.strip().lower()
    for h in os.environ.get("SPARK_FORBIDDEN_HOSTS", "asus,prod-control").split(",")
    if h.strip()
)


@dataclass(frozen=True)
class EngineProfile:
    engine_id: str
    kind: str  # "stock" | "surgical"
    image: str
    container_name: str
    model_dir: str
    env_defaults: dict[str, str] = field(default_factory=dict)
    default_mamba_dtype: str = "float16"
    default_hybrid_dense: str = "lm_head,shared_expert,gdn,qsa"
    precision_profile: str = ""


ENGINE_PROFILES: dict[str, EngineProfile] = {
    "stock_gold": EngineProfile(
        engine_id="stock_gold",
        kind="stock",
        image="vllm/vllm-openai:qwen4",
        container_name=STOCK_CONTAINER,
        model_dir=f"{_MODELS_DIR}/Qwen4-35B-A3B-FP8",
        env_defaults={
            "MAX_MODEL_LEN": "1048576",
            "GPU_MEM_UTIL": "0.80",
            "KV_CACHE_DTYPE": "fp8",
            "MTP_TOKENS": "3",
        },
        default_mamba_dtype="float32",
        default_hybrid_dense="",
        precision_profile="BF16 dense + BF16 lm_head + float32 Mamba + FP8 routed MoE",
    ),
    "surgical_u0": EngineProfile(
        engine_id="surgical_u0",
        kind="surgical",
        image="qwen4-surgical-v2:latest",
        container_name=SURGICAL_CONTAINER,
        model_dir=f"{_MODELS_DIR}/Qwen4-35B-A3B-FP8",
        env_defaults={
            "UNCENSORED": "0",
        },
        default_mamba_dtype="float16",
        default_hybrid_dense="lm_head,shared_expert,gdn,qsa",
        precision_profile="FP8 lm_head + MXFP8 dense (shared_expert,gdn,qsa) + float16 Mamba + O1/T2-2 MoE",
    ),
    "surgical_u1": EngineProfile(
        engine_id="surgical_u1",
        kind="surgical",
        image="qwen4-surgical-v2:latest",
        container_name=SURGICAL_CONTAINER,
        model_dir=f"{_MODELS_DIR}/Qwen4-35B-A3B-FP8-uncensored",
        env_defaults={
            "UNCENSORED": "1",
        },
        default_mamba_dtype="float16",
        default_hybrid_dense="lm_head,shared_expert,gdn,qsa",
        precision_profile="surgical_u0 + 26-tensor BF16 attention splice (uncensored shards 00031..00033)",
    ),
    "knob_a": EngineProfile(
        engine_id="knob_a",
        kind="surgical",
        image="qwen4-surgical-v2:latest",
        container_name=SURGICAL_CONTAINER,
        model_dir=f"{_MODELS_DIR}/Qwen4-35B-A3B-FP8",
        env_defaults={
            "UNCENSORED": "0",
            "QWEN4_T21_HYBRID_DENSE": "shared_expert,gdn,qsa",
        },
        default_mamba_dtype="float16",
        default_hybrid_dense="shared_expert,gdn,qsa",
        precision_profile="BF16 lm_head + MXFP8 dense (shared_expert,gdn,qsa) + float16 Mamba",
    ),
    "knob_b": EngineProfile(
        engine_id="knob_b",
        kind="surgical",
        image="qwen4-surgical-v2:latest",
        container_name=SURGICAL_CONTAINER,
        model_dir=f"{_MODELS_DIR}/Qwen4-35B-A3B-FP8",
        env_defaults={
            "UNCENSORED": "0",
            "MAMBA_SSM_CACHE_DTYPE": "float32",
        },
        default_mamba_dtype="float32",
        default_hybrid_dense="lm_head,shared_expert,gdn,qsa",
        precision_profile="FP8 lm_head + MXFP8 dense + float32 Mamba",
    ),
    "knob_ab": EngineProfile(
        engine_id="knob_ab",
        kind="surgical",
        image="qwen4-surgical-v2:latest",
        container_name=SURGICAL_CONTAINER,
        model_dir=f"{_MODELS_DIR}/Qwen4-35B-A3B-FP8",
        env_defaults={
            "UNCENSORED": "0",
            "QWEN4_T21_HYBRID_DENSE": "shared_expert,gdn,qsa",
            "MAMBA_SSM_CACHE_DTYPE": "float32",
        },
        default_mamba_dtype="float32",
        default_hybrid_dense="shared_expert,gdn,qsa",
        precision_profile="BF16 lm_head + MXFP8 dense (shared_expert,gdn,qsa) + float32 Mamba",
    ),
    "knob_c": EngineProfile(
        engine_id="knob_c",
        kind="surgical",
        image="qwen4-surgical-v2:latest",
        container_name=SURGICAL_CONTAINER,
        model_dir=f"{_MODELS_DIR}/Qwen4-35B-A3B-FP8",
        env_defaults={
            "UNCENSORED": "0",
            "QWEN4_T21_HYBRID_DENSE": "",
        },
        default_mamba_dtype="float16",
        default_hybrid_dense="",
        precision_profile="Full BF16 dense + BF16 lm_head + float16 Mamba + O1/T2-2 MoE",
    ),
}


def validate_target_host(host: str) -> str:
    norm = host.strip().lower()
    if not norm or norm in FORBIDDEN_HOSTS or any(bad in norm for bad in FORBIDDEN_HOSTS):
        raise ValueError(f"Refusing forbidden host target {host!r}; protected control hosts are blocked.")
    return host.strip()


def get_engine_profile(engine_id: str) -> EngineProfile:
    if engine_id not in ENGINE_PROFILES:
        raise ValueError(f"Unknown engine_id {engine_id!r}; expected one of {sorted(ENGINE_PROFILES)}")
    return ENGINE_PROFILES[engine_id]


def build_effective_env(
    engine_id: str,
    *,
    lease_owner: str = DEFAULT_LEASE_OWNER,
    max_model_len: int | None = None,
    gpu_mem_util: float | None = None,
    spec_fallback: bool = False,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    profile = get_engine_profile(engine_id)
    env = dict(profile.env_defaults)
    if profile.kind == "surgical":
        env["LEASE_OWNER"] = lease_owner
        if spec_fallback:
            env["SPEC_MODE"] = "none"
    else:
        if spec_fallback:
            env["MTP_TOKENS"] = "0"
    if max_model_len is not None:
        env["MAX_MODEL_LEN"] = str(max_model_len)
    if gpu_mem_util is not None:
        env["GPU_MEM_UTIL"] = f"{gpu_mem_util:.2f}"
    if extra_env:
        env.update(extra_env)
    return env


def build_ssh_cmd(host: str, remote_cmd: str) -> list[str]:
    host = validate_target_host(host)
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        host,
        remote_cmd,
    ]


def build_lease_acquire_cmd(
    host: str,
    lease_owner: str = DEFAULT_LEASE_OWNER,
    purpose: str = "quality-audit",
    ttl_s: int = DEFAULT_TTL_S,
    allow_existing: int = 0,
) -> list[str]:
    remote = (
        f"bash {shlex.quote(MSI_GPU_LEASE)} acquire "
        f"{shlex.quote(lease_owner)} {shlex.quote(purpose)} {int(ttl_s)} {int(allow_existing)}"
    )
    return build_ssh_cmd(host, remote)


def build_lease_set_target_cmd(
    host: str,
    lease_owner: str = DEFAULT_LEASE_OWNER,
    target: str = STOCK_CONTAINER,
) -> list[str]:
    remote = (
        f"bash {shlex.quote(MSI_GPU_LEASE)} set-target "
        f"{shlex.quote(lease_owner)} {shlex.quote(target)}"
    )
    return build_ssh_cmd(host, remote)


def build_lease_release_cmd(
    host: str,
    lease_owner: str = DEFAULT_LEASE_OWNER,
) -> list[str]:
    remote = f"bash {shlex.quote(MSI_GPU_LEASE)} release {shlex.quote(lease_owner)}"
    return build_ssh_cmd(host, remote)


def build_launch_command(
    engine_id: str,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    lease_owner: str = DEFAULT_LEASE_OWNER,
    max_model_len: int | None = None,
    gpu_mem_util: float | None = None,
    spec_fallback: bool = False,
    extra_env: dict[str, str] | None = None,
) -> dict[str, Any]:
    host = validate_target_host(host)
    profile = get_engine_profile(engine_id)
    eff_env = build_effective_env(
        engine_id,
        lease_owner=lease_owner,
        max_model_len=max_model_len,
        gpu_mem_util=gpu_mem_util,
        spec_fallback=spec_fallback,
        extra_env=extra_env,
    )
    if profile.kind == "stock":
        argv = ["bash", STOCK_LAUNCH_SH, host, profile.container_name, str(port)]
        return {
            "mode": "local_script",
            "argv": argv,
            "env": eff_env,
            "container_name": profile.container_name,
            "needs_explicit_lease_acquire": True,
            "needs_set_target": True,
        }

    env_assigns = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(eff_env.items()))
    remote_cmd = (
        f"{env_assigns} PORT={int(port)} CONTAINER_NAME={shlex.quote(profile.container_name)} "
        f"bash {shlex.quote(MSI_LAUNCH_SH)}"
    )
    return {
        "mode": "ssh",
        "argv": build_ssh_cmd(host, remote_cmd),
        "remote_cmd": remote_cmd,
        "env": eff_env,
        "container_name": profile.container_name,
        "needs_explicit_lease_acquire": False,
        "needs_set_target": False,
    }


def build_stop_commands(
    engine_id: str,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    lease_owner: str = DEFAULT_LEASE_OWNER,
) -> list[list[str]]:
    host = validate_target_host(host)
    profile = get_engine_profile(engine_id)
    if profile.kind == "surgical":
        remote = (
            f"CONTAINER_NAME={shlex.quote(profile.container_name)} "
            f"PORT={int(port)} "
            f"LEASE_OWNER={shlex.quote(lease_owner)} "
            f"RELEASE_LEASE=1 "
            f"bash {shlex.quote(MSI_STOP_SH)}"
        )
        return [build_ssh_cmd(host, remote)]

    stop_ctr = (
        f"docker stop -t 15 {shlex.quote(profile.container_name)} >/dev/null 2>&1 || true; "
        f"docker rm -f {shlex.quote(profile.container_name)} >/dev/null 2>&1 || true"
    )
    drain_pids = (
        "for _ in $(seq 1 30); do "
        "pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true); "
        f"ctr=$(docker ps --filter name=^/{shlex.quote(profile.container_name)}$ --format '{{{{.Names}}}}' 2>/dev/null || true); "
        "if [ -z \"$pids\" ] && [ -z \"$ctr\" ]; then exit 0; fi; "
        "sleep 0.5; "
        "done; exit 0"
    )
    return [
        build_ssh_cmd(host, stop_ctr),
        build_ssh_cmd(host, drain_pids),
        build_lease_release_cmd(host, lease_owner=lease_owner),
    ]


def parse_docker_boot_metadata(
    logs_text: str,
    *,
    models_json: dict[str, Any] | None = None,
    env_overrides: dict[str, str] | None = None,
    profile: EngineProfile | None = None,
) -> dict[str, Any]:
    """Parse GPU KV cache capacity, max_model_len, mamba_ssm_cache_dtype, hybrid_dense from logs."""
    gpu_kv_cache_tokens: int | None = None
    m_kv = re.findall(r"GPU KV cache size:\s*([0-9,]+)\s*tokens", logs_text)
    if m_kv:
        gpu_kv_cache_tokens = int(m_kv[-1].replace(",", ""))

    max_concurrency: float | None = None
    m_conc = re.findall(
        r"Maximum concurrency for [0-9,]+ tokens per request:\s*([0-9.]+)x",
        logs_text,
    )
    if m_conc:
        max_concurrency = float(m_conc[-1])

    max_model_len: int | None = None
    if models_json and isinstance(models_json.get("data"), list) and models_json["data"]:
        raw_len = models_json["data"][0].get("max_model_len")
        if raw_len is not None:
            max_model_len = int(raw_len)
    if max_model_len is None:
        m_len = re.search(r"(?:max_seq_len=|'max_model_len':\s*|\"max_model_len\":\s*)([0-9]+)", logs_text)
        if m_len:
            max_model_len = int(m_len.group(1))
    if max_model_len is None and env_overrides and "MAX_MODEL_LEN" in env_overrides:
        max_model_len = int(env_overrides["MAX_MODEL_LEN"])

    mamba_dtype = profile.default_mamba_dtype if profile else None
    if env_overrides and "MAMBA_SSM_CACHE_DTYPE" in env_overrides:
        mamba_dtype = env_overrides["MAMBA_SSM_CACHE_DTYPE"]
    else:
        m_mamba = re.search(r"mamba_ssm_cache_dtype[=:]\s*'?([a-zA-Z0-9_]+)'?", logs_text)
        if m_mamba:
            mamba_dtype = m_mamba.group(1)

    hybrid_dense = profile.default_hybrid_dense if profile else None
    if env_overrides and "QWEN4_T21_HYBRID_DENSE" in env_overrides:
        hybrid_dense = env_overrides["QWEN4_T21_HYBRID_DENSE"]
    else:
        m_hd = re.search(r"QWEN4_T21_HYBRID_DENSE=([^\s'\"]+)", logs_text)
        if m_hd:
            hybrid_dense = m_hd.group(1)

    return {
        "gpu_kv_cache_tokens": gpu_kv_cache_tokens,
        "max_concurrency_at_max_len": max_concurrency,
        "max_model_len": max_model_len,
        "mamba_ssm_cache_dtype": mamba_dtype,
        "hybrid_dense": hybrid_dense,
    }


def _run_subprocess(
    argv: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout_s: float = 1800.0,
    dry_run: bool = False,
) -> subprocess.CompletedProcess[str]:
    if dry_run:
        return subprocess.CompletedProcess(argv, 0, stdout=f"[dry-run] {' '.join(argv)}\n", stderr="")
    merged_env = None
    if env is not None:
        merged_env = os.environ.copy()
        merged_env.update(env)
    return subprocess.run(
        argv,
        env=merged_env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def _probe_remote_host_metrics(host: str, *, dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return {
            "gpu_clock_cap_service": "active",
            "mem_avail_gib": 117.0,
            "swap_used_mib": 0.0,
            "pswpout": 0,
            "gpu_clk_mhz": 300.0,
            "gpu_temp_c": 40.0,
            "gpu_power_w": 10.0,
            "gpu_compute_pids": [],
            "lease_status": "NO ACTIVE LEASE",
        }
    py_probe = (
        "python3 -c \""
        "import json, pathlib, subprocess; "
        "mem={}; "
        "[mem.__setitem__(ln.split(':')[0], int(ln.split(':')[1].split()[0])) "
        "for ln in pathlib.Path('/proc/meminfo').read_text().splitlines() if ':' in ln and ln.split(':')[1].split()]; "
        "vm={}; "
        "[vm.__setitem__(ln.split()[0], int(ln.split()[1])) "
        "for ln in pathlib.Path('/proc/vmstat').read_text().splitlines() if len(ln.split())>=2 and ln.split()[1].isdigit()]; "
        "cc=subprocess.run(['systemctl','is-active','gpu-clock-cap.service'],capture_output=True,text=True).stdout.strip(); "
        "nv=subprocess.run(['nvidia-smi','--query-gpu=clocks.gr,temperature.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip().splitlines(); "
        "parts=[p.strip() for p in nv[0].split(',')] if nv else []; "
        "pids=[ln.strip() for ln in subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True).stdout.splitlines() if ln.strip()]; "
        "lp=pathlib.Path('/tmp/spark-gpu.lease'); "
        "ls=lp.read_text().strip() if lp.exists() else 'NO ACTIVE LEASE'; "
        "print(json.dumps({"
        "'gpu_clock_cap_service': cc, "
        "'mem_avail_gib': round(mem.get('MemAvailable',0)/1048576.0, 3), "
        "'swap_used_mib': round((mem.get('SwapTotal',0)-mem.get('SwapFree',0))/1024.0, 3), "
        "'pswpout': vm.get('pswpout', 0), "
        "'gpu_clk_mhz': float(parts[0]) if len(parts)>0 and parts[0] not in ('','N/A','[N/A]') else None, "
        "'gpu_temp_c': float(parts[1]) if len(parts)>1 and parts[1] not in ('','N/A','[N/A]') else None, "
        "'gpu_power_w': float(parts[2]) if len(parts)>2 and parts[2] not in ('','N/A','[N/A]') else None, "
        "'gpu_compute_pids': pids, "
        "'lease_status': ls"
        "}))\""
    )
    proc = _run_subprocess(build_ssh_cmd(host, py_probe), timeout_s=20.0)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed probing {host}: {proc.stderr.strip()}")
    return json.loads(proc.stdout.strip())


def _wait_for_v1_models(
    base_url: str,
    *,
    timeout_s: float = 900.0,
    dry_run: bool = False,
) -> dict[str, Any]:
    if dry_run:
        return {
            "object": "list",
            "data": [{"id": "Qwen4-35B-A3B-FP8", "object": "model", "max_model_len": 1048576}],
        }
    models_url = f"{base_url.rstrip('/')}/models"
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(models_url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    if payload.get("data"):
                        return payload
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = str(exc)
        time.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for {models_url} after {timeout_s:.0f}s (last error: {last_err})")


def _fetch_docker_logs(host: str, container_name: str, *, dry_run: bool = False) -> str:
    if dry_run:
        return (
            "INFO [kv_cache_utils.py:1218] GPU KV cache size: 2,233,653 tokens, "
            "Maximum concurrency for 1,048,576 tokens per request: 2.13x\n"
        )
    proc = _run_subprocess(
        build_ssh_cmd(host, f"docker logs {shlex.quote(container_name)} 2>&1"),
        timeout_s=30.0,
    )
    return proc.stdout


def _verify_clock_cap_active(host: str, *, dry_run: bool = False) -> str:
    if dry_run:
        return "active"
    proc = _run_subprocess(
        build_ssh_cmd(host, "systemctl is-active gpu-clock-cap.service"),
        timeout_s=15.0,
    )
    state = proc.stdout.strip()
    if proc.returncode != 0 or state != "active":
        raise RuntimeError(
            f"gpu-clock-cap.service on {host} is {state!r} (expected 'active'): {proc.stderr.strip()}"
        )
    return state


def _drain_gpu_and_verify_release(
    host: str,
    engine_id: str,
    *,
    port: int = DEFAULT_PORT,
    lease_owner: str = DEFAULT_LEASE_OWNER,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stop container, wait for GPU compute PIDs to drain, and release gpu_lease.sh."""
    cmds = build_stop_commands(engine_id, host=host, port=port, lease_owner=lease_owner)
    outputs: list[dict[str, Any]] = []
    errors: list[str] = []
    for argv in cmds:
        proc = _run_subprocess(argv, timeout_s=120.0, dry_run=dry_run)
        outputs.append({"argv": argv, "returncode": proc.returncode, "stdout": proc.stdout.strip()})
        if proc.returncode != 0:
            errors.append(f"cmd={' '.join(argv)} rc={proc.returncode} err={proc.stderr.strip()}")
    # Fallback explicit lease release if surgical stop.sh encountered anything before releasing
    if not dry_run:
        lease_check = _run_subprocess(
            build_ssh_cmd(host, f"bash {shlex.quote(MSI_GPU_LEASE)} status"),
            timeout_s=15.0,
        )
        if "LEASE ACTIVE" in lease_check.stdout:
            rel = _run_subprocess(build_lease_release_cmd(host, lease_owner=lease_owner), timeout_s=30.0)
            outputs.append({"argv": rel.args, "returncode": rel.returncode, "stdout": rel.stdout.strip()})
            if rel.returncode != 0:
                errors.append(f"fallback release failed: {rel.stderr.strip()}")
    return {"commands": outputs, "errors": errors, "ok": len(errors) == 0}


class _MemoryMonitor:
    """Background memory/swap poller during `run-engine` execution."""

    def __init__(self, host: str, interval_s: float = 3.0, dry_run: bool = False) -> None:
        self.host = host
        self.interval_s = interval_s
        self.dry_run = dry_run
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                snap = _probe_remote_host_metrics(self.host, dry_run=self.dry_run)
                self.samples.append(snap)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        if self.dry_run:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> list[dict[str, Any]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return self.samples


def _build_launch_record(
    *,
    engine_id: str,
    host: str,
    port: int,
    base_url: str,
    lease_owner: str,
    launch_spec: dict[str, Any],
    pre_metrics: dict[str, Any],
    post_metrics: dict[str, Any],
    boot_meta: dict[str, Any],
    boot_elapsed_s: float,
    dry_run: bool,
    monitor_samples: list[dict[str, Any]] | None = None,
    teardown_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    profile = get_engine_profile(engine_id)
    mem_vals = [pre_metrics["mem_avail_gib"], post_metrics["mem_avail_gib"]]
    swap_vals = [pre_metrics["swap_used_mib"], post_metrics["swap_used_mib"]]
    pswp_vals = [pre_metrics.get("pswpout", 0), post_metrics.get("pswpout", 0)]
    for s in monitor_samples or []:
        if s.get("mem_avail_gib") is not None:
            mem_vals.append(s["mem_avail_gib"])
        if s.get("swap_used_mib") is not None:
            swap_vals.append(s["swap_used_mib"])
        if s.get("pswpout") is not None:
            pswp_vals.append(s["pswpout"])

    mem_avail_min = round(min(mem_vals), 3)
    swap_baseline = round(pre_metrics["swap_used_mib"], 3)
    swap_max = round(max(swap_vals), 3)
    swap_growth = round(max(0.0, swap_max - swap_baseline), 3)
    pswpout_delta = max(pswp_vals) - pswp_vals[0]

    return {
        "engine_id": engine_id,
        "kind": profile.kind,
        "image": profile.image,
        "container_name": profile.container_name,
        "model_dir": profile.model_dir,
        "precision_profile": profile.precision_profile,
        "host": host,
        "port": port,
        "base_url": base_url,
        "lease_owner": lease_owner,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run": dry_run,
        "gpu_clock_cap_service": post_metrics.get("gpu_clock_cap_service"),
        "env_overrides": launch_spec["env"],
        "launch_argv": launch_spec["argv"],
        "boot_elapsed_s": round(boot_elapsed_s, 2),
        "gpu_kv_cache_tokens": boot_meta.get("gpu_kv_cache_tokens"),
        "max_concurrency_at_max_len": boot_meta.get("max_concurrency_at_max_len"),
        "max_model_len": boot_meta.get("max_model_len"),
        "mamba_ssm_cache_dtype": boot_meta.get("mamba_ssm_cache_dtype"),
        "hybrid_dense": boot_meta.get("hybrid_dense"),
        "MemAvailable_pre_gib": pre_metrics.get("mem_avail_gib"),
        "MemAvailable_post_gib": post_metrics.get("mem_avail_gib"),
        "MemAvailable_min_gib": mem_avail_min,
        "swap_used_mib_pre": swap_baseline,
        "swap_used_mib_post": post_metrics.get("swap_used_mib"),
        "swap_used_mib_max": swap_max,
        "swap_growth_mib": swap_growth,
        "pswpout_delta": pswpout_delta,
        "guardrail_mem_floor_ok": mem_avail_min >= 15.0,
        "guardrail_zero_swap_growth_ok": swap_growth <= 0.0,
        "teardown": teardown_result,
    }


def start_engine(
    engine_id: str,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    base_url: str | None = None,
    lease_owner: str = DEFAULT_LEASE_OWNER,
    ttl_s: int = DEFAULT_TTL_S,
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S,
    max_model_len: int | None = None,
    gpu_mem_util: float | None = None,
    spec_fallback: bool = False,
    dry_run: bool = False,
    out_path: Path | None = None,
) -> dict[str, Any]:
    host = validate_target_host(host)
    eff_base_url = base_url or f"http://127.0.0.1:{port}/v1"
    profile = get_engine_profile(engine_id)
    launch_spec = build_launch_command(
        engine_id,
        host=host,
        port=port,
        lease_owner=lease_owner,
        max_model_len=max_model_len,
        gpu_mem_util=gpu_mem_util,
        spec_fallback=spec_fallback,
    )

    _verify_clock_cap_active(host, dry_run=dry_run)
    pre_metrics = _probe_remote_host_metrics(host, dry_run=dry_run)

    t0 = time.monotonic()
    acquired_stock_lease = False
    try:
        if launch_spec["needs_explicit_lease_acquire"]:
            acq_cmd = build_lease_acquire_cmd(
                host,
                lease_owner=lease_owner,
                purpose=f"quality-audit:{engine_id}",
                ttl_s=ttl_s,
                allow_existing=0,
            )
            acq_proc = _run_subprocess(acq_cmd, timeout_s=30.0, dry_run=dry_run)
            if acq_proc.returncode != 0:
                raise RuntimeError(f"Failed acquiring GPU lease: {acq_proc.stderr.strip()}")
            acquired_stock_lease = True

        launch_proc = _run_subprocess(
            launch_spec["argv"],
            env=launch_spec["env"] if launch_spec["mode"] == "local_script" else None,
            timeout_s=ready_timeout_s,
            dry_run=dry_run,
        )
        if launch_proc.returncode != 0:
            raise RuntimeError(
                f"Engine launch failed (rc={launch_proc.returncode}):\n"
                f"STDOUT: {launch_proc.stdout[-1500:]}\nSTDERR: {launch_proc.stderr[-1500:]}"
            )

        if launch_spec["needs_set_target"]:
            st_cmd = build_lease_set_target_cmd(host, lease_owner=lease_owner, target=profile.container_name)
            st_proc = _run_subprocess(st_cmd, timeout_s=20.0, dry_run=dry_run)
            if st_proc.returncode != 0:
                raise RuntimeError(f"Failed setting lease target: {st_proc.stderr.strip()}")

        models_json = _wait_for_v1_models(eff_base_url, timeout_s=ready_timeout_s, dry_run=dry_run)
        logs_text = _fetch_docker_logs(host, profile.container_name, dry_run=dry_run)
        post_metrics = _probe_remote_host_metrics(host, dry_run=dry_run)
    except BaseException:
        if acquired_stock_lease or not dry_run:
            try:
                _drain_gpu_and_verify_release(
                    host, engine_id, port=port, lease_owner=lease_owner, dry_run=dry_run
                )
            except Exception:
                pass
        raise

    boot_elapsed_s = time.monotonic() - t0
    boot_meta = parse_docker_boot_metadata(
        logs_text,
        models_json=models_json,
        env_overrides=launch_spec["env"],
        profile=profile,
    )
    record = _build_launch_record(
        engine_id=engine_id,
        host=host,
        port=port,
        base_url=eff_base_url,
        lease_owner=lease_owner,
        launch_spec=launch_spec,
        pre_metrics=pre_metrics,
        post_metrics=post_metrics,
        boot_meta=boot_meta,
        boot_elapsed_s=boot_elapsed_s,
        dry_run=dry_run,
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


@contextlib.contextmanager
def managed_engine(
    engine_id: str,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    base_url: str | None = None,
    lease_owner: str = DEFAULT_LEASE_OWNER,
    ttl_s: int = DEFAULT_TTL_S,
    ready_timeout_s: float = DEFAULT_READY_TIMEOUT_S,
    max_model_len: int | None = None,
    gpu_mem_util: float | None = None,
    spec_fallback: bool = False,
    dry_run: bool = False,
    out_path: Path | None = None,
) -> Iterator[dict[str, Any]]:
    """Context manager guaranteeing stop + PID drain + gpu_lease.sh release in `finally`."""
    host = validate_target_host(host)
    eff_base_url = base_url or f"http://127.0.0.1:{port}/v1"
    profile = get_engine_profile(engine_id)
    launch_spec = build_launch_command(
        engine_id,
        host=host,
        port=port,
        lease_owner=lease_owner,
        max_model_len=max_model_len,
        gpu_mem_util=gpu_mem_util,
        spec_fallback=spec_fallback,
    )
    monitor = _MemoryMonitor(host, interval_s=3.0, dry_run=dry_run)
    record: dict[str, Any] = {}
    pre_metrics: dict[str, Any] | None = None
    post_metrics: dict[str, Any] | None = None
    boot_meta: dict[str, Any] = {}
    boot_elapsed_s = 0.0
    t0 = time.monotonic()
    started_lease_or_container = False

    try:
        _verify_clock_cap_active(host, dry_run=dry_run)
        pre_metrics = _probe_remote_host_metrics(host, dry_run=dry_run)

        if launch_spec["needs_explicit_lease_acquire"]:
            acq_cmd = build_lease_acquire_cmd(
                host,
                lease_owner=lease_owner,
                purpose=f"quality-audit:{engine_id}",
                ttl_s=ttl_s,
                allow_existing=0,
            )
            acq_proc = _run_subprocess(acq_cmd, timeout_s=30.0, dry_run=dry_run)
            if acq_proc.returncode != 0:
                raise RuntimeError(f"Failed acquiring GPU lease: {acq_proc.stderr.strip()}")
            started_lease_or_container = True

        started_lease_or_container = True
        launch_proc = _run_subprocess(
            launch_spec["argv"],
            env=launch_spec["env"] if launch_spec["mode"] == "local_script" else None,
            timeout_s=ready_timeout_s,
            dry_run=dry_run,
        )
        if launch_proc.returncode != 0:
            raise RuntimeError(
                f"Engine launch failed (rc={launch_proc.returncode}):\n"
                f"STDOUT: {launch_proc.stdout[-1500:]}\nSTDERR: {launch_proc.stderr[-1500:]}"
            )

        if launch_spec["needs_set_target"]:
            st_cmd = build_lease_set_target_cmd(host, lease_owner=lease_owner, target=profile.container_name)
            st_proc = _run_subprocess(st_cmd, timeout_s=20.0, dry_run=dry_run)
            if st_proc.returncode != 0:
                raise RuntimeError(f"Failed setting lease target: {st_proc.stderr.strip()}")

        models_json = _wait_for_v1_models(eff_base_url, timeout_s=ready_timeout_s, dry_run=dry_run)
        logs_text = _fetch_docker_logs(host, profile.container_name, dry_run=dry_run)
        post_metrics = _probe_remote_host_metrics(host, dry_run=dry_run)
        boot_elapsed_s = time.monotonic() - t0
        boot_meta = parse_docker_boot_metadata(
            logs_text,
            models_json=models_json,
            env_overrides=launch_spec["env"],
            profile=profile,
        )
        record = _build_launch_record(
            engine_id=engine_id,
            host=host,
            port=port,
            base_url=eff_base_url,
            lease_owner=lease_owner,
            launch_spec=launch_spec,
            pre_metrics=pre_metrics,
            post_metrics=post_metrics,
            boot_meta=boot_meta,
            boot_elapsed_s=boot_elapsed_s,
            dry_run=dry_run,
        )
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(record, indent=2) + "\n")
        monitor.start()
        yield record
    finally:
        samples = monitor.stop()
        teardown_res: dict[str, Any] | None = None
        if started_lease_or_container:
            teardown_res = _drain_gpu_and_verify_release(
                host,
                engine_id,
                port=port,
                lease_owner=lease_owner,
                dry_run=dry_run,
            )
        if pre_metrics is not None and post_metrics is not None:
            final_rec = _build_launch_record(
                engine_id=engine_id,
                host=host,
                port=port,
                base_url=eff_base_url,
                lease_owner=lease_owner,
                launch_spec=launch_spec,
                pre_metrics=pre_metrics,
                post_metrics=post_metrics,
                boot_meta=boot_meta,
                boot_elapsed_s=boot_elapsed_s,
                dry_run=dry_run,
                monitor_samples=samples,
                teardown_result=teardown_res,
            )
            record.update(final_rec)
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(final_rec, indent=2) + "\n")


def get_msi_status(
    *,
    host: str = DEFAULT_HOST,
    lease_owner: str = DEFAULT_LEASE_OWNER,
    dry_run: bool = False,
) -> dict[str, Any]:
    host = validate_target_host(host)
    metrics = _probe_remote_host_metrics(host, dry_run=dry_run)
    return {
        "host": host,
        "lease_owner": lease_owner,
        "dry_run": dry_run,
        **metrics,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Manage sequential Qwen4 engine launches and GPU lease on a DGX Spark lab node."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--host", default=DEFAULT_HOST, help="SSH host target (must be msi)")
        p.add_argument("--port", type=int, default=DEFAULT_PORT)
        p.add_argument("--lease-owner", default=DEFAULT_LEASE_OWNER)
        p.add_argument("--dry-run", action="store_true", help="Do not invoke SSH/Docker; print/emit dry-run output")

    p_start = sub.add_parser("start", help="Acquire lease and start a configured engine on msi")
    _add_common(p_start)
    p_start.add_argument("--engine-id", required=True, choices=sorted(ENGINE_PROFILES))
    p_start.add_argument("--base-url", default=None)
    p_start.add_argument("--ttl", type=int, default=DEFAULT_TTL_S)
    p_start.add_argument("--ready-timeout", type=float, default=DEFAULT_READY_TIMEOUT_S)
    p_start.add_argument("--max-model-len", type=int, default=None)
    p_start.add_argument("--gpu-mem-util", type=float, default=None)
    p_start.add_argument("--spec-fallback", action="store_true", help="Disable speculative decoding (MTP=0 / SPEC_MODE=none)")
    p_start.add_argument("--out", type=Path, default=None)

    p_stop = sub.add_parser("stop", help="Stop engine container, drain GPU PIDs, and release GPU lease")
    _add_common(p_stop)
    p_stop.add_argument("--engine-id", required=True, choices=sorted(ENGINE_PROFILES))

    p_status = sub.add_parser("status", help="Inspect msi GPU lease, clock cap, and memory status")
    _add_common(p_status)

    p_run = sub.add_parser(
        "run-engine",
        help="Start engine, execute a local command (or wait), and ALWAYS stop/release lease in try/finally",
    )
    _add_common(p_run)
    p_run.add_argument("--engine-id", required=True, choices=sorted(ENGINE_PROFILES))
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--ttl", type=int, default=DEFAULT_TTL_S)
    p_run.add_argument("--ready-timeout", type=float, default=DEFAULT_READY_TIMEOUT_S)
    p_run.add_argument("--max-model-len", type=int, default=None)
    p_run.add_argument("--gpu-mem-util", type=float, default=None)
    p_run.add_argument("--spec-fallback", action="store_true")
    p_run.add_argument("--out", type=Path, default=None)
    p_run.add_argument("--exec-cmd", default=None, help="Shell command to execute while the engine is running")

    args = parser.parse_args(argv)
    validate_target_host(args.host)

    if args.cmd == "status":
        status = get_msi_status(host=args.host, lease_owner=args.lease_owner, dry_run=args.dry_run)
        print(json.dumps(status, indent=2))
        return 0

    if args.cmd == "stop":
        res = _drain_gpu_and_verify_release(
            args.host, args.engine_id, port=args.port, lease_owner=args.lease_owner, dry_run=args.dry_run
        )
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    if args.cmd == "start":
        out_path = args.out or (DEFAULT_OUT_DIR / f"launch_{args.engine_id}.json")
        rec = start_engine(
            args.engine_id,
            host=args.host,
            port=args.port,
            base_url=args.base_url,
            lease_owner=args.lease_owner,
            ttl_s=args.ttl,
            ready_timeout_s=args.ready_timeout,
            max_model_len=args.max_model_len,
            gpu_mem_util=args.gpu_mem_util,
            spec_fallback=args.spec_fallback,
            dry_run=args.dry_run,
            out_path=out_path,
        )
        print(json.dumps(rec, indent=2))
        return 0

    if args.cmd == "run-engine":
        out_path = args.out or (DEFAULT_OUT_DIR / f"launch_{args.engine_id}.json")
        rc = 0
        with managed_engine(
            args.engine_id,
            host=args.host,
            port=args.port,
            base_url=args.base_url,
            lease_owner=args.lease_owner,
            ttl_s=args.ttl,
            ready_timeout_s=args.ready_timeout,
            max_model_len=args.max_model_len,
            gpu_mem_util=args.gpu_mem_util,
            spec_fallback=args.spec_fallback,
            dry_run=args.dry_run,
            out_path=out_path,
        ) as rec:
            if args.exec_cmd:
                if args.dry_run:
                    print(f"[dry-run] would run: {args.exec_cmd}")
                else:
                    proc = subprocess.run(args.exec_cmd, shell=True)
                    rc = proc.returncode
        print(json.dumps(rec, indent=2))
        return rc

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
