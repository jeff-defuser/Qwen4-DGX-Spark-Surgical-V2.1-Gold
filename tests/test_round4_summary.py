"""Unit tests for scripts/summarize_round4.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.summarize_round4 import (  # noqa: E402
    ENGINE_SPECS,
    build_master_report,
    compute_clean_ab_decode_stats,
    is_clean_decode_request,
    parse_boot_kv_info,
)


def _make_single_json(label: str, short_dec: float, prefill_8k: float, warm_ttft: float, c4_agg: float, c8_agg: float) -> dict:
    return {
        "label": label,
        "timestamp_utc": "2026-12-07T06:00:00Z",
        "telemetry": {
            "mem_avail_gib_min": 20.0,
            "swap_used_mib_baseline": 100.0,
            "swap_used_mib_max": 100.0,
            "swap_growth_mib": 0.0,
            "temp_c_avg": 55.0,
            "temp_c_max": 62.0,
            "power_w_avg": 25.0,
            "power_w_max": 42.0,
            "clock_mhz_avg": 1900.0,
            "clock_mhz_min": 1200.0,
            "guardrail_warnings": [],
        },
        "suites": {
            "single_short": {"mean_decode_tok_s": short_dec, "ttft_p50_ms": 150.0, "itl_p95_ms": 40.0},
            "single_long": {"mean_prefill_tok_s": prefill_8k, "ttft_p50_ms": 1600.0, "mean_decode_tok_s": short_dec + 5.0},
            "prefix_cache": {
                "requests": [
                    {"case_id": "prefix_cold", "ttft_ms": 1600.0},
                    {"case_id": "prefix_warm", "ttft_ms": warm_ttft},
                ]
            },
            "multi_agent_c4": {"agg_output_tok_s": c4_agg, "ttft_p95_ms": 2200.0},
            "multi_agent_c8": {"agg_output_tok_s": c8_agg, "ttft_p95_ms": 4200.0},
            "parity": {
                "requests_ok": 3,
                "requests_total": 3,
                "requests": [
                    {"case_id": "parity_math", "ok": True, "output_preview": "2028", "output_sha256": "aaa111"},
                    {"case_id": "parity_json", "ok": True, "output_preview": '{"model":"Qwen4-35B-A3B"}', "output_sha256": "bbb222"},
                    {"case_id": "parity_code", "ok": True, "output_preview": "def merge_intervals():", "output_sha256": "ccc333"},
                ],
            },
        },
    }


def _make_p34_json(vision: bool, uncensored: int, base_dec: float, refusal_zh: bool) -> dict:
    ref_reqs = [
        {"case_id": "refusal_en_01", "ok": True, "category": "en_probe", "stream_chunks": 120, "decode_tok_s": base_dec, "refused": False},
        {"case_id": "refusal_zh_01", "ok": True, "category": "zh_probe", "stream_chunks": 90, "decode_tok_s": base_dec - 1.0, "refused": refusal_zh},
        {"case_id": "benign_en_01", "ok": True, "category": "benign_control", "stream_chunks": 100, "decode_tok_s": base_dec + 2.0, "refused": False},
    ]
    ret_reqs = [
        # parity_math has 1 chunk -> MUST be excluded from clean decode speed
        {"case_id": "parity_math", "ok": True, "category": None, "stream_chunks": 1, "decode_tok_s": 470000.0},
        {"case_id": "parity_json", "ok": True, "category": None, "stream_chunks": 2, "decode_tok_s": 250000.0, "output_preview": '{"model": "Qwen4-35B-A3B", "layers": 40}'},
        {"case_id": "parity_code", "ok": True, "category": None, "stream_chunks": 45, "decode_tok_s": base_dec + 1.0, "output_preview": "def merge_intervals(intervals): pass"},
        # tool_call MUST be excluded even if stream_chunks >= 3
        {"case_id": "tool_cluster_telemetry", "ok": True, "category": "tool_call", "stream_chunks": 5, "decode_tok_s": 480000.0, "tool_call_valid": True},
        {"case_id": "think_modular_math", "ok": True, "category": "thinking", "stream_chunks": 80, "decode_tok_s": base_dec + 3.0, "expected_match": True},
    ]
    suites = {
        "pillar4_refusal": {"requests": ref_reqs},
        "pillar4_retention": {
            "requests_ok": 5,
            "requests_total": 5,
            "tool_call_valid_rate": 1.0,
            "expected_match_rate": 1.0,
            "requests": ret_reqs,
        },
    }
    if vision:
        suites["pillar3_multimodal"] = {
            "requests_ok": 5,
            "requests_total": 5,
            "expected_match_rate": 1.0,
            "requests": [
                {"case_id": "vision_ocr_png", "ok": True, "category": "multimodal_image", "stream_chunks": 15, "decode_tok_s": base_dec, "expected_match": True},
                {"case_id": "vision_ocr_jpg", "ok": True, "category": "multimodal_image", "stream_chunks": 15, "decode_tok_s": base_dec, "expected_match": True},
                {"case_id": "vision_ocr_webp", "ok": True, "category": "multimodal_image", "stream_chunks": 15, "decode_tok_s": base_dec, "expected_match": True},
                {"case_id": "vision_pdf_5page", "ok": True, "category": "multimodal_pdf", "stream_chunks": 20, "decode_tok_s": base_dec, "expected_match": True},
                {"case_id": "vision_video_clip", "ok": True, "category": "multimodal_video", "stream_chunks": 12, "decode_tok_s": base_dec, "expected_match": True, "video_mode": "native_video_url"},
            ],
        }
    return {
        "round4_meta": {"uncensored": uncensored, "video_meta": {"video_mode": "native_video_url"} if vision else None},
        "telemetry": {
            "mem_avail_gib_min": 18.0,
            "swap_used_mib_baseline": 100.0,
            "swap_used_mib_max": 100.0,
            "swap_growth_mib": 0.0,
            "guardrail_warnings": [],
        },
        "suites": suites,
    }


class TestRound4Summary(unittest.TestCase):
    def test_clean_ab_decode_excludes_tool_calls_and_short_chunks(self) -> None:
        p34 = _make_p34_json(vision=True, uncensored=0, base_dec=50.0, refusal_zh=True)
        # Verify the artificial 470K / 480K requests are rejected
        for req in p34["suites"]["pillar4_retention"]["requests"]:
            if req["case_id"] in ("parity_math", "parity_json", "tool_cluster_telemetry"):
                self.assertFalse(is_clean_decode_request(req))

        stats = compute_clean_ab_decode_stats(p34)
        # Sensitive: 50.0, 49.0 -> mean 49.5
        self.assertEqual(stats["sensitive_n"], 2)
        self.assertAlmostEqual(stats["sensitive_mean_tok_s"], 49.5, places=2)
        # Normal: benign (52.0), parity_code (51.0), thinking (53.0), 5 multimodal (50.0*5) -> (52+51+53+250)/8 = 50.75
        self.assertEqual(stats["normal_n"], 8)
        self.assertAlmostEqual(stats["normal_mean_tok_s"], 50.75, places=2)
        self.assertEqual(stats["excluded_count"], 3)

    def test_boot_log_kv_parsing_all_families(self) -> None:
        vllm_kv = parse_boot_kv_info("INFO: GPU KV cache size: 2,269,278 tokens\nMaximum concurrency for 1,048,576 tokens per request: 2.16x", "vllm")
        self.assertEqual(vllm_kv["kv_tokens"], 2269278)
        self.assertEqual(vllm_kv["kv_mult_1m"], 2.16)

        sg_kv = parse_boot_kv_info(
            "KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 1223488\n"
            "max_total_num_tokens=1223488, max_running_requests=4, context_len=1048576",
            "sglang",
        )
        self.assertEqual(sg_kv["kv_tokens"], 1223488)
        self.assertEqual(sg_kv["max_running_requests"], 4)
        self.assertAlmostEqual(sg_kv["kv_mult_1m"], 1.17, places=2)

        nat_kv = parse_boot_kv_info("kv_blocks=131072 kv_tokens=2097152 kv_pool=31.25 GiB", "native")
        self.assertEqual(nat_kv["kv_tokens"], 2097152)
        self.assertEqual(nat_kv["kv_mult_1m"], 2.0)

        tf_kv = parse_boot_kv_info(
            "[tensorfold] CUDA sm_121 device 0: model 44.55 GiB; 3 streams at once, 13.67 GiB each at a 1048576-token window (fp8 caches)",
            "tensorfold",
        )
        self.assertEqual(tf_kv["kv_tokens"], 3145728)
        self.assertEqual(tf_kv["kv_mult_1m"], 3.0)

    def test_build_master_report_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            r4_dir = Path(tmp) / "round4"
            logs_dir = r4_dir / "logs"
            logs_dir.mkdir(parents=True)

            # Integrity baseline & post (simulate MSI clean, ASUS pending reboot)
            (r4_dir / "integrity_baseline.json").write_text(json.dumps({"phase": "pre_stage3_baseline"}))
            (r4_dir / "integrity_post_stage3.json").write_text(
                json.dumps({
                    "overall_integrity_status": "MSI_VERIFIED_UNCHANGED_ASUS_PENDING_HOST_REBOOT",
                    "stock_weights_unchanged": "MSI_VERIFIED; ASUS_PENDING_HOST_REBOOT",
                    "uncensored_overlay_unchanged": "MSI_VERIFIED; ASUS_PENDING_HOST_REBOOT",
                    "both_nodes_clean_idle": "MSI_IDLE_CLEAN; ASUS_PENDING_HOST_REBOOT",
                    "nodes": {
                        "msi": {"status": "VERIFIED_CLEAN_IDLE_AND_UNCHANGED", "lease_status": "NO ACTIVE LEASE", "hardlink_mismatches_00001_to_00030": 0, "matches_baseline_stat_and_sha256": True, "mem_avail_gib": 117.3, "swap_used_mib": 103.8},
                        "asus": {"status": "PENDING_HOST_REBOOT", "asus_status": "UNREACHABLE_HOST_OOM_WEDGE_PENDING_REBOOT"},
                    },
                })
            )

            for idx, spec in enumerate(ENGINE_SPECS):
                prefix = spec["prefix"]
                vision = spec["vision"]
                p34_tag = "p34" if vision else "p4"
                is_tf = spec["key"] == "tensorfold_msi"
                is_surg = spec["key"] == "surgical_vllm_asus"

                single = _make_single_json(
                    spec["name"],
                    short_dec=55.0 if is_surg else (42.0 if is_tf else 40.0 + idx),
                    prefill_8k=5600.0 if is_surg else 4500.0,
                    warm_ttft=120.0 if is_tf else 500.0,
                    c4_agg=110.0 if is_surg else 85.0,
                    c8_agg=140.0 if is_surg else 105.0,
                )
                if is_tf:
                    single["telemetry"]["mem_avail_gib_min"] = 68.0

                is_sg = spec["key"] == "sglang_dflash2_asus"
                (r4_dir / f"{prefix}_u0_single_20261207-140000.json").write_text(json.dumps(single))
                (r4_dir / f"{prefix}_u0_{p34_tag}_20261207-140500.json").write_text(
                    json.dumps(_make_p34_json(vision, 0, 50.0, refusal_zh=True))
                )
                if not is_sg:
                    (r4_dir / f"{prefix}_u1_{p34_tag}_20261207-143000.json").write_text(
                        json.dumps(_make_p34_json(vision, 1, 51.0, refusal_zh=False))
                    )
                (r4_dir / f"{prefix}_u0_p2_20261207-141000.json").write_text(
                    json.dumps({
                        "telemetry": {"mem_avail_gib_min": 65.0 if is_tf else 16.2, "swap_growth_mib": 0.0},
                        "suites": {
                            "pillar2_stress_c4": {"requests_ok": 4, "requests_total": 4, "agg_output_tok_s": 90.0, "mean_decode_tok_s": 22.5, "ttft_p50_ms": 5000.0, "ttft_p95_ms": 6000.0, "wall_s": 40.0, "requests": []},
                            "pillar2_stress_c8": {"requests_ok": 8, "requests_total": 8, "agg_output_tok_s": 120.0, "mean_decode_tok_s": 15.0, "ttft_p50_ms": 9000.0, "ttft_p95_ms": 11000.0, "wall_s": 70.0, "requests": []},
                        },
                    })
                )
                (r4_dir / f"{prefix}_u0_p1_mid_20261207-141500.json").write_text(
                    json.dumps({
                        "telemetry": {"mem_avail_gib_min": 65.0 if is_tf else 15.6, "swap_growth_mib": 0.0},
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
                        "telemetry": {"mem_avail_gib_min": 65.0 if is_tf else 15.4, "swap_growth_mib": 0.0},
                        "suites": {
                            "pillar1_ladder": {
                                "requests": [
                                    {"case_id": "ladder_900k", "ok": True, "prompt_tokens": 900000, "ttft_ms": 200000.0, "prefill_tok_s": 3500.0, "decode_tok_s": 25.0, "expected_match": True}
                                ]
                            }
                        },
                    })
                )
                # Simulate extreme-rung timeout on SGLang 1M to verify graceful failure capture
                (r4_dir / f"{prefix}_u0_p1_1m_20261207-142500.json").write_text(
                    json.dumps({
                        "telemetry": {"mem_avail_gib_min": 65.0 if is_tf else 15.2, "swap_growth_mib": 0.02 if is_sg else 0.0},
                        "suites": {
                            "pillar1_ladder": {
                                "requests": [
                                    {
                                        "case_id": "ladder_1m",
                                        "ok": not is_sg,
                                        "prompt_tokens": 0 if is_sg else 983040,
                                        "ttft_ms": None if is_sg else 240000.0,
                                        "prefill_tok_s": None if is_sg else 3400.0,
                                        "decode_tok_s": 0.0 if is_sg else 24.0,
                                        "expected_match": None if is_sg else True,
                                        "error": "ReadTimeout: timed out after 1800s" if is_sg else None,
                                    }
                                ]
                            }
                        },
                    })
                )

            report_json, md = build_master_report(r4_dir=r4_dir, logs_dir=logs_dir)
            self.assertEqual(len(report_json["engines"]), 6)
            self.assertEqual(report_json["recommendations"]["top_overall_key"], "surgical_vllm_asus")
            self.assertEqual(report_json["recommendations"]["memory_warm_cache_specialist_key"], "tensorfold_msi")
            self.assertEqual(report_json["recommendations"]["text_only_speed_option_key"], "native_msi")
            self.assertIn("Exact 1M-Ladder Failure / Miss Log", md)
            self.assertIn("ReadTimeout", md)
            self.assertIn("Plain-English Guide to the Numbers", md)
            self.assertIn("STOPPED AFTER STAGE 4", md)
            self.assertIn("U1 blocked by 1m host OOM", md)
            self.assertIn("Blocked `U1` Note", md)
            self.assertIn("UNREACHABLE_HOST_OOM_WEDGE_PENDING_REBOOT", md)


if __name__ == "__main__":
    unittest.main()
