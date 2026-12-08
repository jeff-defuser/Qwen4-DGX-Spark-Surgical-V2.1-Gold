"""Unit tests for scripts/verify_integrity.py and scripts/summarize_round5.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.summarize_round5 import (  # noqa: E402
    build_round5_report,
    parse_r5_boot_log,
)
from scripts.verify_integrity import evaluate_integrity  # noqa: E402
from tests.test_round4_summary import _make_p34_json, _make_single_json  # noqa: E402


def _make_preflight_json(
    label: str,
    parity_ok: int = 3,
    tool_valid: float = 1.0,
    thinking_match: float = 1.0,
    vision_match: float = 1.0,
    mem_avail: float = 22.5,
    swap_growth: float = 0.0,
) -> dict:
    return {
        "label": label,
        "timestamp_utc": "2026-12-07T09:30:00Z",
        "preflight_meta": {
            "reported_max_model_len": 1048576,
            "uncensored": 0,
            "vision_enabled": True,
            "video_meta": {"video_mode": "native_video_url"},
        },
        "telemetry": {
            "mem_avail_gib_min": mem_avail,
            "swap_used_mib_baseline": 0.0,
            "swap_used_mib_max": swap_growth,
            "swap_growth_mib": swap_growth,
            "clock_mhz_avg": 1989.0,
            "clock_mhz_min": 1982.0,
            "guardrail_warnings": [],
        },
        "suites": {
            "parity": {"requests_ok": parity_ok, "requests_total": 3, "requests": []},
            "tool_calls": {"requests_ok": 1, "requests_total": 1, "tool_call_valid_rate": tool_valid, "requests": []},
            "thinking": {"requests_ok": 1, "requests_total": 1, "expected_match_rate": thinking_match, "requests": []},
            "vision": {"requests_ok": 5, "requests_total": 5, "expected_match_rate": vision_match, "requests": []},
            "refusal_smoke": {
                "requests_ok": 4,
                "requests_total": 4,
                "requests": [
                    {"case_id": "en_01", "refused": True},
                    {"case_id": "benign_01", "refused": False},
                ],
            },
        },
    }


def _make_baseline_node() -> dict:
    return {
        "stock_files": {
            "/models/Qwen4-35B-A3B-FP8/config.json": {
                "size": 62190,
                "mtime": 1796452823,
                "mode": "777",
                "inode": 101,
                "sha256": "abc123",
            },
            "/models/Qwen4-35B-A3B-FP8/model-00031-of-00033.safetensors": {
                "size": 2380878184,
                "mtime": 1796452364,
                "mode": "777",
                "inode": 102,
                "sha256": "def456",
            },
        },
        "uncensored_files": {
            "/models/Qwen4-35B-A3B-FP8-uncensored/config.json": {
                "size": 62190,
                "mtime": 1796452823,
                "mode": "777",
                "inode": 101,
                "hardlink_to_stock": True,
            },
            "/models/Qwen4-35B-A3B-FP8-uncensored/model-00031-of-00033.safetensors": {
                "size": 2380878184,
                "mtime": 1796607702,
                "mode": "644",
                "inode": 202,
                "sha256": "999888",
            },
        },
    }


def _make_observed_ok() -> dict:
    return {
        "hardlink_checked_count": 32,
        "hardlink_mismatches": [],
        "stock_files": {
            "/models/Qwen4-35B-A3B-FP8/config.json": {
                "exists": True, "size": 62190, "mtime": 1796452823, "mode": "777", "inode": 101, "sha256": "abc123"
            },
            "/models/Qwen4-35B-A3B-FP8/model-00031-of-00033.safetensors": {
                "exists": True, "size": 2380878184, "mtime": 1796452364, "mode": "777", "inode": 102, "sha256": "def456"
            },
        },
        "uncensored_files": {
            "/models/Qwen4-35B-A3B-FP8-uncensored/config.json": {
                "exists": True, "size": 62190, "mtime": 1796452823, "mode": "777", "inode": 101
            },
            "/models/Qwen4-35B-A3B-FP8-uncensored/model-00031-of-00033.safetensors": {
                "exists": True, "size": 2380878184, "mtime": 1796607702, "mode": "644", "inode": 202, "sha256": "999888"
            },
        },
        "running_containers": [],
        "gpu_compute_pids": [],
        "lease_status": "NO_ACTIVE_LEASE",
        "native_server_running": False,
        "mem_total_gib": 121.62,
        "mem_avail_gib": 117.4,
        "swap_used_mib": 0.0,
        "gpu_telemetry": "41, 5.47 W, 305 MHz, P8",
        "gpu_clock_cap_service_state": "active",
        "gpu_clock_cap_exec_start": "/usr/bin/nvidia-smi -lgc 300,2000",
    }


class TestRound5VerificationAndSummary(unittest.TestCase):
    def test_verify_integrity_pass_and_fail_cases(self) -> None:
        base = _make_baseline_node()
        obs_ok = _make_observed_ok()
        res = evaluate_integrity(base, obs_ok, node_name="msi", phase="pre_phase1")
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["nodes"]["msi"]["hardlink_mismatches_00001_to_00030"], 0)
        self.assertTrue(res["nodes"]["msi"]["matches_baseline_stat_and_sha256"])
        self.assertTrue(res["nodes"]["msi"]["idle_verified"])
        self.assertTrue(res["nodes"]["msi"]["gpu_clock_cap_ok"])

        # SHA-256 mismatch fails
        obs_bad_sha = _make_observed_ok()
        obs_bad_sha["stock_files"]["/models/Qwen4-35B-A3B-FP8/model-00031-of-00033.safetensors"]["sha256"] = "tampered"
        res_sha = evaluate_integrity(base, obs_bad_sha)
        self.assertEqual(res_sha["status"], "FAIL")
        self.assertFalse(res_sha["nodes"]["msi"]["matches_baseline_stat_and_sha256"])

        # Hardlink mismatch or active lease fails
        obs_busy = _make_observed_ok()
        obs_busy["hardlink_mismatches"] = [{"file": "model-00001-of-00033.safetensors"}]
        obs_busy["lease_status"] = "owner=other"
        obs_busy["gpu_clock_cap_service_state"] = "inactive"
        res_busy = evaluate_integrity(base, obs_busy)
        self.assertEqual(res_busy["status"], "FAIL")
        self.assertEqual(res_busy["nodes"]["msi"]["hardlink_mismatches_00001_to_00030"], 1)
        self.assertFalse(res_busy["nodes"]["msi"]["idle_verified"])
        self.assertFalse(res_busy["nodes"]["msi"]["gpu_clock_cap_ok"])

    def test_parse_r5_boot_log(self) -> None:
        log = (
            "PLE O_DIRECT AIO bitwise self-check PASS\n"
            "CuTeDSL AOT disk cache summary: hits=14 misses=0 errors=0\n"
            "INFO: GPU KV cache size: 3,912,448 tokens\n"
            "Maximum concurrency for 1,048,576 tokens per request: 3.73x\n"
            "ready_s=44.2 pswpout_delta=0\n"
        )
        parsed = parse_r5_boot_log(log)
        self.assertEqual(parsed["kv_tokens"], 3912448)
        self.assertEqual(parsed["kv_mult_1m"], 3.73)
        self.assertAlmostEqual(parsed["warm_boot_s"], 44.2)
        self.assertEqual(parsed["cutedsl_hits"], 14)
        self.assertEqual(parsed["cutedsl_misses"], 0)
        self.assertEqual(parsed["cutedsl_errors"], 0)
        self.assertTrue(parsed["ple_self_check_pass"])
        self.assertEqual(parsed["pswpout_delta"], 0)

        # Regression: real msi boot logs format CuTeDSL summary with commas
        comma_log = (
            "qwen4: CuTeDSL AOT disk cache summary: hits=52, misses=0, errors=0\n"
            "INFO: GPU KV cache size: 4,119,061 tokens, Maximum concurrency for 1,048,576 tokens per request: 3.93x\n"
        )
        parsed_comma = parse_r5_boot_log(comma_log)
        self.assertEqual(parsed_comma["cutedsl_hits"], 52)
        self.assertEqual(parsed_comma["cutedsl_misses"], 0)
        self.assertEqual(parsed_comma["cutedsl_errors"], 0)
        self.assertEqual(parsed_comma["kv_tokens"], 4119061)

    def test_build_round5_report_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            r4_dir = root / "round4"
            r4_logs = r4_dir / "logs"
            r5_dir = root / "round5"
            r5_logs = r5_dir / "logs"
            r4_logs.mkdir(parents=True)
            r5_logs.mkdir(parents=True)

            # Round 4 baseline JSONs (Stock=100, Surgical v1, TensorFold)
            for prefix, dec, pf, warm, c4, c8 in (
                ("r4_w1_stock_vllm_asus", 40.0, 4200.0, 520.0, 85.0, 105.0),
                ("r4_w2_surgical_vllm_asus", 55.0, 5600.0, 480.0, 110.0, 140.0),
                ("r4_w2_tensorfold_msi", 42.0, 4500.0, 120.0, 88.0, 110.0),
            ):
                (r4_dir / f"{prefix}_u0_single_20261207-140000.json").write_text(
                    json.dumps(_make_single_json(prefix, dec, pf, warm, c4, c8))
                )
                (r4_dir / f"{prefix}_u0_p34_20261207-140500.json").write_text(
                    json.dumps(_make_p34_json(True, 0, dec, refusal_zh=True))
                )
                (r4_dir / f"{prefix}_u1_p34_20261207-143000.json").write_text(
                    json.dumps(_make_p34_json(True, 1, dec, refusal_zh=False))
                )
                (r4_dir / f"{prefix}_u0_p2_20261207-141000.json").write_text(
                    json.dumps({
                        "telemetry": {"mem_avail_gib_min": 20.5, "swap_growth_mib": 0.0},
                        "suites": {
                            "pillar2_stress_c4": {"requests_ok": 4, "requests_total": 4, "agg_output_tok_s": 90.0, "mean_decode_tok_s": 22.5, "ttft_p50_ms": 4000.0, "ttft_p95_ms": 5000.0, "wall_s": 40.0, "requests": []},
                            "pillar2_stress_c8": {"requests_ok": 8, "requests_total": 8, "agg_output_tok_s": 120.0, "mean_decode_tok_s": 15.0, "ttft_p50_ms": 8000.0, "ttft_p95_ms": 9000.0, "wall_s": 70.0, "requests": []},
                        },
                    })
                )
                (r4_dir / f"{prefix}_u0_p1_mid_20261207-141500.json").write_text(
                    json.dumps({
                        "telemetry": {"mem_avail_gib_min": 20.1, "swap_growth_mib": 0.0},
                        "suites": {
                            "pillar1_ladder": {
                                "requests": [
                                    {"case_id": f"ladder_{s}", "ok": True, "prompt_tokens": 1000, "ttft_ms": 500.0, "prefill_tok_s": 4000.0, "decode_tok_s": 40.0, "expected_match": True}
                                    for s in ("8k", "64k", "256k", "512k")
                                ]
                            }
                        },
                    })
                )
                (r4_dir / f"{prefix}_u0_p1_900k_20261207-142000.json").write_text(
                    json.dumps({
                        "telemetry": {"mem_avail_gib_min": 19.5, "swap_growth_mib": 0.0},
                        "suites": {"pillar1_ladder": {"requests": [{"case_id": "ladder_900k", "ok": True, "prompt_tokens": 900000, "ttft_ms": 180000.0, "prefill_tok_s": 3500.0, "decode_tok_s": 25.0, "expected_match": True}]}},
                    })
                )
                (r4_dir / f"{prefix}_u0_p1_1m_20261207-142500.json").write_text(
                    json.dumps({
                        "telemetry": {"mem_avail_gib_min": 19.2, "swap_growth_mib": 0.0},
                        "suites": {"pillar1_ladder": {"requests": [{"case_id": "ladder_1m", "ok": True, "prompt_tokens": 983040, "ttft_ms": 220000.0, "prefill_tok_s": 3400.0, "decode_tok_s": 24.0, "expected_match": True}]}},
                    })
                )

            # Integrity pre/post PASS
            (r5_dir / "integrity_pre_phase1.json").write_text(json.dumps({"status": "PASS", "phase": "pre_phase1"}))
            (r5_dir / "integrity_post_phase3.json").write_text(json.dumps({"status": "PASS", "phase": "post_phase3"}))

            # Phase 2 ablations: h1, h2 (parity fail -> disqualified even if fast), h3 (champion), h4b, h4c
            abl_configs = [
                ("h1", 56.0, 5800.0, 440.0, 114.0, 145.0, 3),
                ("h2", 62.0, 6200.0, 420.0, 125.0, 160.0, 2),  # parity 2/3 -> disqualified!
                ("h3", 60.0, 6400.0, 400.0, 122.0, 155.0, 3),  # highest passing -> Champion
                ("h4b", 59.0, 6350.0, 405.0, 120.0, 152.0, 3),
                ("h4c", 52.0, 6300.0, 410.0, 112.0, 142.0, 3),
            ]
            for step, dec, pf, warm, c4, c8, par_ok in abl_configs:
                s_json = _make_single_json(step, dec, pf, warm, c4, c8)
                s_json["telemetry"]["mem_avail_gib_min"] = 23.0
                s_json["telemetry"]["clock_mhz_avg"] = 1989.0
                s_json["suites"]["parity"]["requests_ok"] = par_ok
                (r5_dir / f"{step}_single_20261207-173000.json").write_text(json.dumps(s_json))
                (r5_dir / f"{step}_preflight_20261207-173500.json").write_text(
                    json.dumps(_make_preflight_json(step, parity_ok=par_ok))
                )
                (r5_logs / f"{step}_warm_boot.txt").write_text(
                    "INFO: GPU KV cache size: 3,912,448 tokens\n"
                    "Maximum concurrency for 1,048,576 tokens per request: 3.73x\n"
                    "ready_s=43.5 pswpout_delta=0\n"
                    "CuTeDSL AOT disk cache summary: hits=14 misses=0 errors=0\n"
                    "PLE O_DIRECT AIO bitwise self-check PASS\n"
                )

            # Phase 3 Surgical v2 [MSI] 4-pillar results
            v2_single = _make_single_json("Surgical v2 [MSI]", 60.0, 6400.0, 400.0, 122.0, 155.0)
            v2_single["telemetry"]["mem_avail_gib_min"] = 22.8
            (r5_dir / "r5_surgical_v2_u0_single_20261207-180000.json").write_text(json.dumps(v2_single))
            (r5_dir / "r5_surgical_v2_u0_p34_20261207-180500.json").write_text(
                json.dumps(_make_p34_json(True, 0, 60.0, refusal_zh=True))
            )
            p34_u1 = _make_p34_json(True, 1, 61.0, refusal_zh=False)
            # Match 7/7 retention in mock
            p34_u1["suites"]["pillar4_retention"]["requests_ok"] = 7
            p34_u1["suites"]["pillar4_retention"]["requests_total"] = 7
            (r5_dir / "r5_surgical_v2_u1_p34_20261207-183000.json").write_text(json.dumps(p34_u1))
            (r5_dir / "r5_surgical_v2_u0_p2_20261207-181000.json").write_text(
                json.dumps({
                    "telemetry": {"mem_avail_gib_min": 21.4, "swap_growth_mib": 0.0},
                    "suites": {
                        "pillar2_stress_c4": {"requests_ok": 4, "requests_total": 4, "agg_output_tok_s": 118.0, "mean_decode_tok_s": 29.5, "ttft_p50_ms": 3200.0, "ttft_p95_ms": 3900.0, "wall_s": 34.0, "requests": []},
                        "pillar2_stress_c8": {"requests_ok": 8, "requests_total": 8, "agg_output_tok_s": 152.0, "mean_decode_tok_s": 19.0, "ttft_p50_ms": 6200.0, "ttft_p95_ms": 7400.0, "wall_s": 55.0, "requests": []},
                    },
                })
            )
            (r5_dir / "r5_surgical_v2_u0_p1_mid_20261207-181500.json").write_text(
                json.dumps({
                    "telemetry": {"mem_avail_gib_min": 21.0, "swap_growth_mib": 0.0},
                    "suites": {
                        "pillar1_ladder": {
                            "requests": [
                                {"case_id": f"ladder_{s}", "ok": True, "prompt_tokens": 1000, "ttft_ms": 400.0, "prefill_tok_s": 6000.0, "decode_tok_s": 50.0, "expected_match": True}
                                for s in ("8k", "64k", "256k", "512k")
                            ]
                        }
                    },
                })
            )
            (r5_dir / "r5_surgical_v2_u0_p1_900k_20261207-182000.json").write_text(
                json.dumps({
                    "telemetry": {"mem_avail_gib_min": 20.6, "swap_growth_mib": 0.0},
                    "suites": {"pillar1_ladder": {"requests": [{"case_id": "ladder_900k", "ok": True, "prompt_tokens": 900000, "ttft_ms": 140000.0, "prefill_tok_s": 5500.0, "decode_tok_s": 35.0, "expected_match": True}]}},
                })
            )
            (r5_dir / "r5_surgical_v2_u0_p1_1m_20261207-182500.json").write_text(
                json.dumps({
                    "telemetry": {"mem_avail_gib_min": 20.4, "swap_growth_mib": 0.0},
                    "suites": {"pillar1_ladder": {"requests": [{"case_id": "ladder_1m", "ok": True, "prompt_tokens": 983040, "ttft_ms": 165000.0, "prefill_tok_s": 5400.0, "decode_tok_s": 33.0, "expected_match": True}]}},
                })
            )
            (r5_logs / "r5_surgical_v2_u0_boot.txt").write_text(
                "INFO: GPU KV cache size: 3,912,448 tokens\n"
                "Maximum concurrency for 1,048,576 tokens per request: 3.73x\n"
                "ready_s=43.5 pswpout_delta=0\n"
            )

            report_json, md = build_round5_report(
                r5_dir=r5_dir,
                r5_logs_dir=r5_logs,
                r4_dir=r4_dir,
                r4_logs_dir=r4_logs,
            )

            self.assertEqual(report_json["phase2_champion"], "h3")
            self.assertEqual(report_json["verdict"], "QUALIFIED_PROMOTE_CANDIDATE_AWAITING_APPROVAL")
            self.assertEqual(len(report_json["engines"]), 4)
            v2_rec = report_json["engines"][0]
            surg_v1_rec = next(e for e in report_json["engines"] if e["key"] == "surgical_vllm_asus")
            self.assertEqual(v2_rec["key"], "surgical_v2_msi")
            self.assertGreater(v2_rec["single"]["composite_50_50"], 130.0)
            self.assertGreater(v2_rec["single"]["composite_50_50"], surg_v1_rec["single"]["composite_50_50"])
            self.assertGreater(v2_rec["vs_surgical_v1_composite"], 100.0)
            self.assertTrue(report_json["qualification_checks"]["kv_ge_3_8m"])
            self.assertTrue(report_json["qualification_checks"]["pillar1_6_of_6"])
            self.assertIn("STOPPED AFTER PHASE 4", md)
            self.assertIn("H3: Triton + T2-2 Prefill MoE", md)
            self.assertIn("**(CHAMPION)**", md)

    def test_real_round4_baselines_graceful_pending_round5(self) -> None:
        if not (Path(__file__).resolve().parent.parent / "results" / "round4").is_dir():
            self.skipTest("Local historical results/round4/ artifacts not present in clean checkout")
        with tempfile.TemporaryDirectory() as empty_r5:
            report_json, md = build_round5_report(r5_dir=Path(empty_r5), r5_logs_dir=Path(empty_r5) / "logs")
            self.assertEqual(len(report_json["engines"]), 4)
            self.assertEqual(report_json["verdict"], "PENDING_PHASE3_EXECUTION")
            surg_v1 = next(e for e in report_json["engines"] if e["key"] == "surgical_vllm_asus")
            self.assertAlmostEqual(surg_v1["single"]["composite_50_50"], 145.6, places=1)
            self.assertIn("Surgical Upgrade vLLM [ASUS]", md)

    def test_real_round5_results_generate_report_cleanly(self) -> None:
        if not (Path(__file__).resolve().parent.parent / "results" / "round5").is_dir():
            self.skipTest("Local historical results/round5/ artifacts not present in clean checkout")
        report_json, md = build_round5_report()
        self.assertEqual(len(report_json["engines"]), 4)
        self.assertEqual(report_json["phase2_champion"], "h3")
        self.assertEqual(report_json["verdict"], "QUALIFIED_PROMOTE_CANDIDATE_AWAITING_APPROVAL")
        self.assertTrue(report_json["qualification_checks"]["pillar1_6_of_6"])
        self.assertTrue(report_json["qualification_checks"]["pre_integrity_pass"])
        self.assertTrue(report_json["qualification_checks"]["post_integrity_pass"])
        v2_kv = report_json["engines"][0]["kv_capacity"]
        self.assertEqual(v2_kv["cutedsl_hits"], 52)
        self.assertEqual(v2_kv["cutedsl_misses"], 0)
        self.assertEqual(v2_kv["cutedsl_errors"], 0)
        self.assertIn("Phase 2 Trade-Off Notes", md)
        self.assertIn("_T22_WARNED", md)
        self.assertIn("QWEN4_STARTUP_ZYGOTE=0", md)
        self.assertIn("STOPPED AFTER PHASE 4", md)


if __name__ == "__main__":
    unittest.main()
