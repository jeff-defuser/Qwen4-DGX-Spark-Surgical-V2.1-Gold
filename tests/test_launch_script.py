from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCH_SH = REPO_ROOT / "scripts" / "launch.sh"


def _write_exec(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _setup_stub_env(tmp_path: Path, *, systemctl_state: str, systemctl_rc: int) -> dict[str, str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    models_dir = tmp_path / "models"
    (models_dir / "Qwen4-35B-A3B-FP8").mkdir(parents=True)
    (models_dir / "Qwen4-35B-A3B-FP8" / "config.json").write_text("{}", encoding="utf-8")
    (models_dir / "Qwen4-35B-A3B-Dflash2").mkdir(parents=True)
    (models_dir / "Qwen4-35B-A3B-Dflash2" / "config.json").write_text("{}", encoding="utf-8")

    _write_exec(
        bin_dir / "systemctl",
        f"#!/usr/bin/env bash\necho '{systemctl_state}'\nexit {systemctl_rc}\n",
    )
    _write_exec(
        bin_dir / "nvidia-smi",
        "#!/usr/bin/env bash\n"
        'if [[ "$*" == *"compute-apps"* ]]; then\n'
        "  exit 0\n"
        "fi\n"
        "echo '1989, 42, 31.5'\n",
    )
    _write_exec(
        bin_dir / "docker",
        "#!/usr/bin/env bash\n"
        'case "$1" in\n'
        "  image)\n"
        "    echo 'sha256:abcdef0123456789abcdef0123456789'\n"
        "    ;;\n"
        "  ps)\n"
        "    exit 0\n"
        "    ;;\n"
        "  run)\n"
        "    echo 'stub-container-id'\n"
        "    ;;\n"
        "  inspect)\n"
        "    echo 'true'\n"
        "    ;;\n"
        "  logs|stop|rm)\n"
        "    exit 0\n"
        "    ;;\n"
        "esac\n",
    )
    _write_exec(
        bin_dir / "curl",
        "#!/usr/bin/env bash\n"
        'if [[ "$*" == *"/v1/models"* ]]; then\n'
        '  echo \'{"data":[{"id":"Qwen4-35B-A3B-FP8"}]}\'\n'
        "fi\n"
        "exit 0\n",
    )

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}:{env.get('PATH', '')}",
            "MODELS_DIR": str(models_dir),
            "JIT_ROOT": str(tmp_path / "jit"),
            "RUN_STATE_DIR": str(tmp_path / "run-state"),
            "LOG_DIR": str(tmp_path / "logs"),
            "SPARK_GPU_LEASE": str(tmp_path / "spark-gpu.lease"),
            "WARMUP_CHAT": "0",
            "WAIT_READY": "1",
        }
    )
    return env


def test_launch_allows_missing_clock_cap_service_by_default(tmp_path: Path) -> None:
    # Real `systemctl is-active` prints "inactive" to stdout AND exits 3 when absent/stopped.
    env = _setup_stub_env(tmp_path, systemctl_state="inactive", systemctl_rc=3)
    proc = subprocess.run([str(LAUNCH_SH)], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "NOTE: gpu-clock-cap.service is 'inactive'" in proc.stderr

    last_launch = json.loads((tmp_path / "run-state" / "last_launch.json").read_text(encoding="utf-8"))
    assert last_launch["gpu_clock_cap_service"] == "inactive"


def test_launch_enforces_clock_cap_when_require_clock_cap_set(tmp_path: Path) -> None:
    env = _setup_stub_env(tmp_path, systemctl_state="inactive", systemctl_rc=3)
    env["REQUIRE_CLOCK_CAP"] = "1"
    proc = subprocess.run([str(LAUNCH_SH)], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 1
    assert "ERROR: gpu-clock-cap.service is 'inactive'" in proc.stderr
