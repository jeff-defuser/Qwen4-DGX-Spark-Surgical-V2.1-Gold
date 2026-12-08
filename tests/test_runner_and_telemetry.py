"""Black-box tests for bench/runner.py, bench/telemetry.py, and round4/preflight end-to-end JSON schemas."""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx

from bench.cli import cmd_preflight, cmd_round4
from bench.prompts import PromptCase
from bench.runner import (
    _validate_tool_calls,
    detect_model_info,
    run_streaming_request,
    run_video_case_with_fallback,
)
from bench.telemetry import TelemetrySampler, collect_host_info


class _MockOpenAIState:
    def __init__(self, reject_native_video: bool = False) -> None:
        self.reject_native_video = reject_native_video
        self.requests: list[dict[str, Any]] = []


def _make_handler(state: _MockOpenAIState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.endswith("/v1/models") or self.path.endswith("/models"):
                body = json.dumps(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": "Qwen4-35B-A3B-FP8",
                                "object": "model",
                                "max_model_len": 1048576,
                            }
                        ],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))
            state.requests.append(req)

            messages = req.get("messages") or []
            last_content = messages[-1].get("content") if messages else ""
            has_video_url = isinstance(last_content, list) and any(
                isinstance(p, dict) and p.get("type") == "video_url" for p in last_content
            )
            if has_video_url and state.reject_native_video:
                err = json.dumps({"error": {"message": "video_url unsupported"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            chunks: list[dict[str, Any]] = []
            if req.get("tools"):
                chunks = [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_mock_1",
                                            "type": "function",
                                            "function": {"name": "get_cluster_", "arguments": '{"host": "ms'},
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ]
                    },
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {"name": "telemetry", "arguments": 'i", "include_swap": true}'},
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 18},
                    },
                ]
            else:
                text_out = (
                    "E2-SURG 198.4 9F4C-81B2-7E3A 1,482,752 TITAN-ORCHID-4091 "
                    "15.8 COBALT-FALCON-8837 R4-GATE-ALPHA-551 "
                    "ALPHA 101 BRAVO 204 CHARLIE 309 DELTA 416 "
                    "AZURE-COMPASS-7319 53 3 "
                    '{"model": "Qwen4-35B-A3B", "active_params_b": 3, "layers": 40, "attention_types": ["GDN", "QSA"]}'
                )
                chunks = [
                    {
                        "choices": [
                            {"delta": {"reasoning_content": "Thinking step by step..."}, "finish_reason": None}
                        ]
                    },
                    {
                        "choices": [
                            {"delta": {"content": text_out[:80]}, "finish_reason": None}
                        ]
                    },
                    {
                        "choices": [
                            {"delta": {"content": text_out[80:]}, "finish_reason": "stop"}
                        ],
                        "usage": {"prompt_tokens": 256, "completion_tokens": 42},
                    },
                ]

            sse_lines = []
            for ch in chunks:
                sse_lines.append(f"data: {json.dumps(ch)}\n\n")
            sse_lines.append("data: [DONE]\n\n")
            payload = "".join(sse_lines).encode("utf-8")

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler


class _MockServerContext:
    def __init__(self, reject_native_video: bool = False) -> None:
        self.state = _MockOpenAIState(reject_native_video=reject_native_video)
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.base_url: str = ""

    def __enter__(self) -> "_MockServerContext":
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        host, port = self.server.server_address
        self.base_url = f"http://{host}:{port}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        if self.thread:
            self.thread.join(timeout=2.0)


class TestRunnerAndCLIAsync(unittest.IsolatedAsyncioTestCase):
    async def test_sse_tool_call_chunk_accumulation_and_validation(self) -> None:
        tool_def = [
            {
                "type": "function",
                "function": {
                    "name": "get_cluster_telemetry",
                    "parameters": {"type": "object", "properties": {"host": {"type": "string"}}},
                },
            }
        ]
        case = PromptCase(
            id="tc_chunked",
            messages=[{"role": "user", "content": "Check msi"}],
            max_tokens=128,
            tools=tool_def,
            tool_choice="auto",
            category="tool_call",
        )
        with _MockServerContext() as srv:
            async with httpx.AsyncClient() as client:
                model_id, meta = await detect_model_info(client, srv.base_url, None)
                self.assertEqual(model_id, "Qwen4-35B-A3B-FP8")
                self.assertEqual(meta["max_model_len"], 1048576)
                metric = await run_streaming_request(client, srv.base_url, model_id, case)

        self.assertTrue(metric.ok)
        self.assertTrue(metric.tool_call_valid)
        self.assertIsNotNone(metric.tool_calls)
        assert metric.tool_calls is not None
        self.assertEqual(len(metric.tool_calls), 1)
        self.assertEqual(metric.tool_calls[0]["id"], "call_mock_1")
        self.assertEqual(metric.tool_calls[0]["function"]["name"], "get_cluster_telemetry")
        self.assertEqual(
            metric.tool_calls[0]["parsed_arguments"],
            {"host": "msi", "include_swap": True},
        )
        self.assertEqual(metric.finish_reason, "tool_calls")

        # Negative validation checks
        self.assertFalse(
            _validate_tool_calls(
                [{"function": {"name": "wrong_fn", "arguments": "{}"}}],
                tool_def,
            )
        )
        self.assertFalse(
            _validate_tool_calls(
                [{"function": {"name": "get_cluster_telemetry", "arguments": "{bad json"}}],
                tool_def,
            )
        )
        self.assertFalse(_validate_tool_calls([], tool_def))

    async def test_video_mode_native_and_frame_sampled_fallback(self) -> None:
        with _MockServerContext(reject_native_video=False) as srv_native:
            async with httpx.AsyncClient() as client:
                metric, vmeta = await run_video_case_with_fallback(
                    client, srv_native.base_url, "Qwen4-35B-A3B-FP8", video_mode="auto"
                )
            self.assertTrue(metric.ok)
            self.assertEqual(metric.video_mode, "native_video_url")
            self.assertEqual(vmeta["video_mode"], "native_video_url")
            self.assertTrue(vmeta["native_supported"])

        with _MockServerContext(reject_native_video=True) as srv_fb:
            async with httpx.AsyncClient() as client:
                metric, vmeta = await run_video_case_with_fallback(
                    client, srv_fb.base_url, "Qwen4-35B-A3B-FP8", video_mode="auto"
                )
            self.assertTrue(metric.ok)
            self.assertEqual(metric.video_mode, "frame_sampled_fallback")
            self.assertEqual(vmeta["video_mode"], "frame_sampled_fallback")
            self.assertFalse(vmeta["native_supported"])
            self.assertEqual(vmeta["video_frames"], 4)
            self.assertEqual(vmeta["video_timestamps_s"], [0.5, 1.5, 2.5, 3.5])

    async def test_preflight_and_round4_json_output_schemas(self) -> None:
        with _MockServerContext(reject_native_video=True) as srv, tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            pre_args = SimpleNamespace(
                run_name="test_pre",
                label="MockEngine",
                url=srv.base_url,
                ssh=None,
                model=None,
                api_key="EMPTY",
                video_mode="auto",
                no_vision=False,
                uncensored=0,
                check_refusal=True,
                cold_boot_min=3.0,
                out_dir=str(out_dir),
            )
            await cmd_preflight(pre_args)

            pre_jsons = list(out_dir.glob("test_pre_*.json"))
            pre_mds = list(out_dir.glob("test_pre_*.md"))
            self.assertEqual(len(pre_jsons), 1)
            self.assertEqual(len(pre_mds), 1)
            pre_data = json.loads(pre_jsons[0].read_text())
            for key in ("label", "base_url", "model_id", "preflight_meta", "suites", "stage3_estimate"):
                self.assertIn(key, pre_data)
            self.assertEqual(pre_data["preflight_meta"]["reported_max_model_len"], 1048576)
            self.assertEqual(
                pre_data["preflight_meta"]["video_meta"]["video_mode"],
                "frame_sampled_fallback",
            )
            for suite_name in ("parity", "tool_calls", "thinking", "speed_16k", "vision", "refusal_smoke"):
                self.assertIn(suite_name, pre_data["suites"])
                self.assertEqual(
                    pre_data["suites"][suite_name]["requests_ok"],
                    pre_data["suites"][suite_name]["requests_total"],
                )

            r4_args = SimpleNamespace(
                run_name="test_r4",
                label="MockEngineR4",
                url=srv.base_url,
                ssh=None,
                model=None,
                api_key="EMPTY",
                pillars="1,3,4",
                ladder_steps="8k",
                stress_tokens=32768,
                video_mode="auto",
                no_vision=False,
                uncensored=1,
                parallel_slots=2,
                thinking="default",
                out_dir=str(out_dir),
            )
            await cmd_round4(r4_args)

            r4_jsons = list(out_dir.glob("test_r4_*.json"))
            r4_mds = list(out_dir.glob("test_r4_*.md"))
            self.assertEqual(len(r4_jsons), 1)
            self.assertEqual(len(r4_mds), 1)
            r4_data = json.loads(r4_jsons[0].read_text())
            for key in ("label", "base_url", "model_id", "round4_meta", "suites"):
                self.assertIn(key, r4_data)
            self.assertEqual(r4_data["round4_meta"]["uncensored"], 1)
            self.assertEqual(r4_data["round4_meta"]["pillars"], ["ladder", "multimodal", "uncensored"])
            self.assertEqual(r4_data["round4_meta"]["video_meta"]["video_mode"], "frame_sampled_fallback")
            for suite_name in ("pillar1_ladder", "pillar3_multimodal", "pillar4_refusal", "pillar4_retention"):
                self.assertIn(suite_name, r4_data["suites"])
            self.assertIn("PARALLEL=2", r4_mds[0].read_text())


class TestTelemetryGuardrails(unittest.IsolatedAsyncioTestCase):
    async def test_telemetry_clean_pass_with_mocked_ssh(self) -> None:
        responses = [
            "48, 18.5, 1989, P0\n18000000 0",  # ~17.17 GiB, 0 MiB swap
            "50, 24.0, 1989, P0\n17000000 0",  # ~16.21 GiB, 0 MiB swap
        ]
        idx = 0

        async def fake_ssh(ssh_target: str, cmd: str, timeout: float = 10.0) -> str:
            nonlocal idx
            out = responses[min(idx, len(responses) - 1)]
            idx += 1
            return out

        with patch("bench.telemetry._run_ssh", side_effect=fake_ssh):
            sampler = TelemetrySampler("mock-host", interval_s=0.01, baseline_swap_mib=0.0, mem_floor_gib=15.0)
            sampler.start()
            await asyncio.sleep(0.04)
            stats = await sampler.stop()

        self.assertGreaterEqual(stats["sample_count"], 2)
        self.assertEqual(stats["swap_used_mib_baseline"], 0.0)
        self.assertEqual(stats["swap_used_mib_max"], 0.0)
        self.assertEqual(stats["swap_growth_mib"], 0.0)
        self.assertTrue(stats["guardrail_mem_floor_ok"])
        self.assertTrue(stats["guardrail_zero_swap_growth_ok"])
        self.assertEqual(stats["guardrail_warnings"], [])

    async def test_telemetry_flags_low_mem_and_swap_growth(self) -> None:
        # MemAvailable = 14.0 GiB (< 15.0 floor), SwapUsed = 256.0 MiB (growth +256.0)
        mem_kib = int(14.0 * 1024 * 1024)
        swap_kib = int(256.0 * 1024)

        async def fake_ssh(ssh_target: str, cmd: str, timeout: float = 4.0) -> str:
            return f"62, 45.0, 1800, P0\n{mem_kib} {swap_kib}"

        with patch("bench.telemetry._run_ssh", side_effect=fake_ssh):
            sampler = TelemetrySampler("mock-host", interval_s=0.01, baseline_swap_mib=0.0, mem_floor_gib=15.0)
            sampler.start()
            await asyncio.sleep(0.03)
            stats = await sampler.stop()

        self.assertLess(stats["mem_avail_gib_min"], 15.0)
        self.assertEqual(stats["swap_used_mib_baseline"], 0.0)
        self.assertEqual(stats["swap_used_mib_max"], 256.0)
        self.assertEqual(stats["swap_growth_mib"], 256.0)
        self.assertFalse(stats["guardrail_mem_floor_ok"])
        self.assertFalse(stats["guardrail_zero_swap_growth_ok"])
        self.assertEqual(len(stats["guardrail_warnings"]), 2)
        joined = " | ".join(stats["guardrail_warnings"])
        self.assertIn("MemAvailable", joined)
        self.assertIn("Swap growth", joined)

    async def test_collect_host_info_parses_swap_mib(self) -> None:
        fake_stdout = "\n".join(
            [
                "HOST=mock-spark",
                "KERNEL=7.0.0-1027-nvidia",
                "OS=Ubuntu 24.04.5 LTS",
                "MEM_TOTAL_KIB=127533096",
                "MEM_AVAIL_KIB=120000000",
                "SWAP_TOTAL_KIB=16776192",
                "SWAP_USED_KIB=2048",
                "GPU_NAME=NVIDIA GB10",
                "DRIVER=580.196.07",
                "PSTATE=P0",
                "TEMP=40",
                "POWER=10.0",
                "CLOCK=1989",
                "DOCKER=",
            ]
        )
        with patch("bench.telemetry._run_ssh", return_value=fake_stdout):
            info = await collect_host_info("mock-host")
        self.assertEqual(info["swap_used_mib"], 2.0)
        self.assertGreater(info["mem_total_gib"], 120.0)


if __name__ == "__main__":
    unittest.main()
