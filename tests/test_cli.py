"""Black-box CLI tests for spark-bench subcommands and backward-compatible Round 3 compare."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestSparkBenchCLI(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "bench.cli", *args],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )

    def test_all_subcommands_help(self) -> None:
        top = self._run_cli("--help")
        for subcmd in ("ab", "single", "compare", "round4", "preflight"):
            self.assertIn(subcmd, top.stdout)
            sub_help = self._run_cli(subcmd, "--help")
            self.assertEqual(sub_help.returncode, 0)

        r4_help = self._run_cli("round4", "--help")
        for flag in ("--pillars", "--ladder-steps", "--stress-tokens", "--video-mode", "--no-vision", "--uncensored"):
            self.assertIn(flag, r4_help.stdout)

        pre_help = self._run_cli("preflight", "--help")
        for flag in ("--video-mode", "--no-vision", "--uncensored", "--check-refusal", "--cold-boot-min"):
            self.assertIn(flag, pre_help.stdout)

    def test_compare_backward_compatible_with_round3_json_pair(self) -> None:
        json_a = REPO_ROOT / "results" / "round3_surgical_asus_baseline_r2b_a.json"
        json_b = REPO_ROOT / "results" / "round3_surgical_asus_step_epp_champion_p2_20261206-220224.json"
        if not (json_a.is_file() and json_b.is_file()):
            self.skipTest("Local historical results/ JSON artifacts not present in clean checkout")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_md = Path(tmpdir) / "compare_out.md"
            proc = self._run_cli(
                "compare",
                str(json_a),
                str(json_b),
                "--title",
                "Regression Compare Test",
                "--out",
                str(out_md),
            )
            self.assertTrue(out_md.is_file())
            content = out_md.read_text()
            self.assertEqual(content.strip(), proc.stdout.strip())
            self.assertIn("# Regression Compare Test", content)
            self.assertIn("Weighted Composite Score", content)
            self.assertIn("Greedy Output Parity Check", content)


if __name__ == "__main__":
    unittest.main()
