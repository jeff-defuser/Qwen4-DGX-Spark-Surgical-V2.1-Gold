from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_DIR = REPO_ROOT / "harness"

PRIVACY_PATTERNS = [
    re.compile(r"\b192\.168\.\d+\.\d+\b"),
    re.compile(r"\b10\.\d+\.\d+\.\d+\b"),
    re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"),
    re.compile(r"\.ts\.net\b", re.IGNORECASE),
    re.compile(r"/home/jeff\b"),
    re.compile(r"/volume1/agents\b"),
    re.compile(r"\bair2jeff\b", re.IGNORECASE),
    re.compile(r"\baj-local\b", re.IGNORECASE),
    re.compile(r"\bpj11ad\b", re.IGNORECASE),
]


def test_harness_v051_bundle_and_trilingual_docs() -> None:
    for doc in ("README.md", "README.zh-CN.md", "README.zh-TW.md"):
        assert (HARNESS_DIR / doc).is_file(), doc
        assert "v0.5.1" in (HARNESS_DIR / doc).read_text(encoding="utf-8")

    pi_snippet = json.loads((HARNESS_DIR / "pi" / "models.qwen4.snippet.json").read_text(encoding="utf-8"))
    model_cfg = pi_snippet["providers"]["local-spark"]["models"][0]
    assert model_cfg["id"] == "Qwen4-35B-A3B"
    assert model_cfg["maxTokens"] == 32768
    assert model_cfg["thinkingLevelMap"]["off"] == "none"
    assert model_cfg["thinkingLevelMap"]["medium"] is None

    for agent_file, level in (
        ("worker-q4-high.md", "high"),
        ("worker-q4-exec.md", "off"),
        ("worker-q4-judge.md", "high"),
    ):
        txt = (HARNESS_DIR / "pi" / "agents" / agent_file).read_text(encoding="utf-8")
        assert f"thinking: {level}" in txt
        assert "v0.5.1" in txt

    hermes_cfg = (HARNESS_DIR / "hermes" / "config.model_map.snippet.yaml").read_text(encoding="utf-8")
    assert "oneshot_max_children: 64" in hermes_cfg
    assert "name: local-exec" in hermes_cfg
    assert "reasoning_effort: none" in hermes_cfg

    for p in HARNESS_DIR.rglob("*"):
        if p.is_file():
            txt = p.read_text(encoding="utf-8")
            for pat in PRIVACY_PATTERNS:
                assert pat.search(txt) is None, f"Privacy leak in {p}"
