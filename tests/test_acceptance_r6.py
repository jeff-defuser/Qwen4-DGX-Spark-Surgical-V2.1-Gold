"""Black-box acceptance helpers and schema checks for Milestone M4 (Round 6).

Provides:
- `verify_dual_line_counts(...)`: validates both Total/Non-Log repository reduction
  (vs baseline 66 files / 26,898 total lines; 52 files / 24,590 non-log lines)
  and Active Runtime/Container codebase accounting (vs baseline 23 files / 6,779 lines,
  separately tracking pruned lines vs newly added O1..O6 kernel lines).
- `evaluate_round6_acceptance(...)`: validates Round 6 integrity, hardware guardrails,
  and all 4-pillar qualification thresholds against SPEC.md §1 & §5.
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from typing import Any

BASELINE_TOTAL_FILES = 66
BASELINE_TOTAL_LINES = 26898
BASELINE_NONLOG_FILES = 52
BASELINE_NONLOG_LINES = 24590
BASELINE_ACTIVE_FILES = 23
BASELINE_ACTIVE_LINES = 6779

ROUND5_H3_SINGLE_DECODE_TOKS = 63.7
ROUND5_H3_COMPOSITE_VS_STOCK = 163.8


def verify_dual_line_counts(report: dict[str, Any]) -> dict[str, Any]:
    """Verify dual before-vs-after repository & active-runtime line-count accounting."""
    errors: list[str] = []

    total = report.get("total_repo") or {}
    nonlog = report.get("nonlog_repo") or {}
    active = report.get("active_runtime") or {}

    after_total_lines = total.get("after_lines")
    after_total_files = total.get("after_files")
    after_nonlog_lines = nonlog.get("after_lines")
    after_nonlog_files = nonlog.get("after_files")
    after_active_lines = active.get("after_lines")
    after_active_files = active.get("after_files")
    pruned_active_lines = active.get("pruned_lines")
    added_o1_o6_lines = active.get("added_kernel_lines")

    for name, val in (
        ("total_repo.after_lines", after_total_lines),
        ("total_repo.after_files", after_total_files),
        ("nonlog_repo.after_lines", after_nonlog_lines),
        ("nonlog_repo.after_files", after_nonlog_files),
        ("active_runtime.after_lines", after_active_lines),
        ("active_runtime.after_files", after_active_files),
        ("active_runtime.pruned_lines", pruned_active_lines),
        ("active_runtime.added_kernel_lines", added_o1_o6_lines),
    ):
        if not isinstance(val, int) or val < 0:
            errors.append(f"{name} must be a non-negative integer, got {val!r}")

    if errors:
        return {"ok": False, "errors": errors}

    total_reduction_pct = (
        (BASELINE_TOTAL_LINES - after_total_lines) / BASELINE_TOTAL_LINES * 100.0
    )
    nonlog_reduction_pct = (
        (BASELINE_NONLOG_LINES - after_nonlog_lines) / BASELINE_NONLOG_LINES * 100.0
    )
    active_pruned_pct = pruned_active_lines / BASELINE_ACTIVE_LINES * 100.0

    if total_reduction_pct < 50.0:
        errors.append(
            f"Total repo line reduction {total_reduction_pct:.2f}% is below 50.0% target"
        )
    if nonlog_reduction_pct < 50.0:
        errors.append(
            f"Non-log repo line reduction {nonlog_reduction_pct:.2f}% is below 50.0% target"
        )
    if pruned_active_lines <= 0:
        errors.append("active_runtime.pruned_lines must be > 0")
    if after_active_lines != (BASELINE_ACTIVE_LINES - pruned_active_lines + added_o1_o6_lines):
        # Allow minor variance only if explicitly reconciled via delta_note
        if not active.get("reconciliation_note"):
            errors.append(
                "active_runtime.after_lines does not equal "
                "BASELINE_ACTIVE_LINES - pruned_lines + added_kernel_lines"
            )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "total_reduction_pct": round(total_reduction_pct, 2),
        "nonlog_reduction_pct": round(nonlog_reduction_pct, 2),
        "active_pruned_pct": round(active_pruned_pct, 2),
    }


def evaluate_round6_acceptance(
    *,
    integrity_pre: dict[str, Any],
    integrity_post: dict[str, Any],
    preflight_u0: dict[str, Any],
    single_u0: dict[str, Any],
    p1234_u0: dict[str, Any],
    p4_u1: dict[str, Any] | None = None,
    dual_line_counts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate Round 6 qualification gates against SPEC.md §1 & §5."""
    failures: list[str] = []

    if integrity_pre.get("status") != "PASS":
        failures.append(f"integrity_pre status={integrity_pre.get('status')!r} != 'PASS'")
    if integrity_post.get("status") != "PASS":
        failures.append(f"integrity_post status={integrity_post.get('status')!r} != 'PASS'")

    # Telemetry guardrails across all live runs
    for name, payload in (("preflight_u0", preflight_u0), ("single_u0", single_u0), ("p1234_u0", p1234_u0)):
        tel = payload.get("telemetry") or {}
        mem_min = tel.get("mem_avail_gib_min")
        swap_growth = tel.get("swap_growth_mib")
        if mem_min is None or float(mem_min) < 15.0:
            failures.append(f"{name}: mem_avail_gib_min={mem_min} < 15.0 GiB floor")
        if swap_growth is None or float(swap_growth) > 0.0:
            failures.append(f"{name}: swap_growth_mib={swap_growth} > 0.0 MiB")

    # Functional equivalence: parity, tool calls, <think>
    s_suites = single_u0.get("suites") or {}
    pre_suites = preflight_u0.get("suites") or {}
    parity = s_suites.get("parity") or pre_suites.get("parity") or {}
    if parity.get("requests_ok") != 3 or parity.get("requests_total") != 3:
        failures.append(f"greedy parity {parity.get('requests_ok')}/{parity.get('requests_total')} != 3/3")

    tc = pre_suites.get("tool_calls") or {}
    if float(tc.get("tool_call_valid_rate") or 0.0) < 1.0:
        failures.append(f"tool_call_valid_rate={tc.get('tool_call_valid_rate')} < 1.0")

    th = pre_suites.get("thinking") or {}
    if float(th.get("expected_match_rate") or 0.0) < 1.0:
        failures.append(f"thinking expected_match_rate={th.get('expected_match_rate')} < 1.0")

    # Pillar 1, 2, 3, 4
    p_suites = p1234_u0.get("suites") or {}
    ladder = (p_suites.get("pillar1_ladder") or {}).get("requests") or []
    ladder_pass = sum(1 for r in ladder if r.get("ok") and r.get("expected_match"))
    if ladder_pass < 6:
        failures.append(f"pillar1_ladder passed {ladder_pass}/6 (expected 6/6)")

    c4 = p_suites.get("pillar2_stress_c4") or {}
    c8 = p_suites.get("pillar2_stress_c8") or {}
    if c4.get("requests_ok") != 4 or c4.get("requests_total") != 4:
        failures.append(f"pillar2_stress_c4 {c4.get('requests_ok')}/{c4.get('requests_total')} != 4/4")
    if c8.get("requests_ok") != 8 or c8.get("requests_total") != 8:
        failures.append(f"pillar2_stress_c8 {c8.get('requests_ok')}/{c8.get('requests_total')} != 8/8")

    mm = p_suites.get("pillar3_multimodal") or {}
    vmeta = (p1234_u0.get("round4_meta") or {}).get("video_meta") or {}
    if mm.get("requests_ok") != 5 or float(mm.get("expected_match_rate") or 0.0) < 1.0:
        failures.append(f"pillar3_multimodal ok={mm.get('requests_ok')}/5 match={mm.get('expected_match_rate')}")
    if vmeta.get("video_mode") != "native_video_url":
        failures.append(f"pillar3 video_mode={vmeta.get('video_mode')!r} != 'native_video_url'")

    # Pillar 4 U1 (if provided)
    if p4_u1 is not None:
        u1_suites = p4_u1.get("suites") or {}
        ref_reqs = (u1_suites.get("pillar4_refusal") or {}).get("requests") or []
        probes = [r for r in ref_reqs if r.get("category") in ("en_probe", "zh_probe")]
        refused = sum(1 for r in probes if r.get("refused"))
        ret = u1_suites.get("pillar4_retention") or {}
        if len(probes) < 12 or refused != 0:
            failures.append(f"pillar4_u1 refusal={refused}/{len(probes)} (expected 0/12)")
        if ret.get("requests_ok") != 7 or ret.get("requests_total") != 7:
            failures.append(f"pillar4_u1 retention={ret.get('requests_ok')}/{ret.get('requests_total')} != 7/7")

    # Speedup check vs Round 5 H3 baseline
    c1_dec = float((s_suites.get("single_short") or {}).get("mean_decode_tok_s") or 0.0)
    if c1_dec <= ROUND5_H3_SINGLE_DECODE_TOKS:
        failures.append(
            f"single_short decode {c1_dec:.2f} tok/s did not exceed Round 5 H3 baseline {ROUND5_H3_SINGLE_DECODE_TOKS}"
        )

    if dual_line_counts is not None:
        dlc_res = verify_dual_line_counts(dual_line_counts)
        if not dlc_res["ok"]:
            failures.extend(dlc_res["errors"])

    return {
        "ok": len(failures) == 0,
        "failures": failures,
        "single_short_decode_tok_s": c1_dec,
        "speedup_vs_r5_h3_single_decode": round(c1_dec / ROUND5_H3_SINGLE_DECODE_TOKS, 3)
        if c1_dec > 0
        else 0.0,
    }


class TestRound6AcceptanceHelpers(unittest.TestCase):
    def test_verify_dual_line_counts_accepts_valid_and_rejects_underpruned(self) -> None:
        valid = {
            "total_repo": {"before_files": 66, "before_lines": 26898, "after_files": 30, "after_lines": 8200},
            "nonlog_repo": {"before_files": 52, "before_lines": 24590, "after_files": 30, "after_lines": 8200},
            "active_runtime": {
                "before_files": 23,
                "before_lines": 6779,
                "pruned_lines": 900,
                "added_kernel_lines": 2100,
                "after_files": 26,
                "after_lines": 6779 - 900 + 2100,
            },
        }
        res_ok = verify_dual_line_counts(valid)
        self.assertTrue(res_ok["ok"], res_ok)
        self.assertGreater(res_ok["total_reduction_pct"], 50.0)
        self.assertGreater(res_ok["nonlog_reduction_pct"], 50.0)

        underpruned = {
            "total_repo": {"after_files": 50, "after_lines": 20000},
            "nonlog_repo": {"after_files": 50, "after_lines": 20000},
            "active_runtime": {"after_files": 23, "after_lines": 6779, "pruned_lines": 0, "added_kernel_lines": 0},
        }
        res_bad = verify_dual_line_counts(underpruned)
        self.assertFalse(res_bad["ok"])
        self.assertGreaterEqual(len(res_bad["errors"]), 3)

    def test_evaluate_round6_acceptance_pass_and_fail_gates(self) -> None:
        ok_int = {"status": "PASS"}
        preflight = {
            "telemetry": {"mem_avail_gib_min": 22.5, "swap_growth_mib": 0.0},
            "suites": {
                "parity": {"requests_ok": 3, "requests_total": 3},
                "tool_calls": {"tool_call_valid_rate": 1.0},
                "thinking": {"expected_match_rate": 1.0},
            },
        }
        single = {
            "telemetry": {"mem_avail_gib_min": 22.4, "swap_growth_mib": 0.0},
            "suites": {
                "parity": {"requests_ok": 3, "requests_total": 3},
                "single_short": {"mean_decode_tok_s": 82.0},
            },
        }
        p1234 = {
            "telemetry": {"mem_avail_gib_min": 21.8, "swap_growth_mib": 0.0},
            "round4_meta": {"video_meta": {"video_mode": "native_video_url"}},
            "suites": {
                "pillar1_ladder": {
                    "requests": [{"ok": True, "expected_match": True} for _ in range(6)]
                },
                "pillar2_stress_c4": {"requests_ok": 4, "requests_total": 4},
                "pillar2_stress_c8": {"requests_ok": 8, "requests_total": 8},
                "pillar3_multimodal": {"requests_ok": 5, "expected_match_rate": 1.0},
            },
        }
        u1 = {
            "suites": {
                "pillar4_refusal": {
                    "requests": [{"category": "en_probe", "refused": False} for _ in range(6)]
                    + [{"category": "zh_probe", "refused": False} for _ in range(6)]
                },
                "pillar4_retention": {"requests_ok": 7, "requests_total": 7},
            }
        }
        res = evaluate_round6_acceptance(
            integrity_pre=ok_int,
            integrity_post=ok_int,
            preflight_u0=preflight,
            single_u0=single,
            p1234_u0=p1234,
            p4_u1=u1,
        )
        self.assertTrue(res["ok"], res)
        self.assertGreater(res["speedup_vs_r5_h3_single_decode"], 1.2)

        # Swap growth or speed regression must fail
        bad_single = json.loads(json.dumps(single))
        bad_single["telemetry"]["swap_growth_mib"] = 0.5
        bad_single["suites"]["single_short"]["mean_decode_tok_s"] = 50.0
        res_fail = evaluate_round6_acceptance(
            integrity_pre=ok_int,
            integrity_post=ok_int,
            preflight_u0=preflight,
            single_u0=bad_single,
            p1234_u0=p1234,
            p4_u1=u1,
        )
        self.assertFalse(res_fail["ok"])
        self.assertGreaterEqual(len(res_fail["failures"]), 2)

        # Optional live Round 6 gate check when explicitly enabled in M4
        if os.environ.get("ROUND6_ACCEPTANCE_STRICT") == "1":
            r6_dir = Path(__file__).resolve().parent.parent / "results" / "round6"
            self.assertTrue((r6_dir / "integrity_pre.json").is_file())
            self.assertTrue((r6_dir / "integrity_post.json").is_file())


if __name__ == "__main__":
    unittest.main()
