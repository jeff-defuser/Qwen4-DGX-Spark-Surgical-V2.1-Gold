"""Unit tests for R2 quality benchmark runner (`bench/quality_runner.py`) and MSI engine wrapper (`scripts/run_msi_audit_engine.py`)."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

import httpx
import pytest

import bench.quality_runner as qr
import scripts.run_msi_audit_engine as msi_eng
from bench.quality_suites import AuditCase
from bench.runner import RequestMetric


def _sample_json_case(cid: str = "qr_json_1", enable_thinking: bool = False) -> AuditCase:
    return AuditCase(
        id=cid,
        suite="suite1",
        subsuite="1a_json_schema",
        messages=[
            {"role": "system", "content": "Output strict JSON only."},
            {"role": "user", "content": "Return ok=true."},
        ],
        max_tokens=128,
        enable_thinking=enable_thinking,
        grader_type="json_schema",
        grader_spec={
            "strict_raw_json": True,
            "required_keys": ["ok"],
            "properties": {"ok": {"type": "bool", "exact": True}},
        },
        expected_lang="en",
    )


def test_build_chat_payload_thinking_parity_without_reasoning_effort() -> None:
    for thinking in (False, True):
        case = _sample_json_case(enable_thinking=thinking)
        p_stream = qr.build_chat_payload(case, "Qwen4-35B-A3B-FP8", stream=True)
        assert p_stream["temperature"] == 0.0
        assert p_stream["seed"] == 42
        assert p_stream["chat_template_kwargs"] == {"enable_thinking": thinking}
        assert "reasoning_effort" not in p_stream
        assert p_stream["stream"] is True
        assert p_stream["stream_options"] == {"include_usage": True}

        p_nostream = qr.build_chat_payload(case, "Qwen4-35B-A3B-FP8", stream=False)
        assert p_nostream["chat_template_kwargs"] == {"enable_thinking": thinking}
        assert "reasoning_effort" not in p_nostream
        assert "stream_options" not in p_nostream


def test_run_audit_case_mock_sse_tool_calls_and_nonstream_json() -> None:
    tool_case = AuditCase(
        id="qr_tool_1",
        suite="suite1",
        subsuite="1d_tool_calling",
        messages=[{"role": "user", "content": "Lookup INV-1"}],
        max_tokens=128,
        enable_thinking=False,
        tools=[{"type": "function", "function": {"name": "lookup_invoice", "parameters": {"type": "object"}}}],
        tool_choice="auto",
        grader_type="tool_call",
        grader_spec={"expected_calls": [{"name": "lookup_invoice", "arguments": {"invoice_id": "INV-1"}}]},
        expected_lang="en",
    )
    json_case = _sample_json_case(enable_thinking=True)

    sse_lines = [
        'data: {"choices": [{"delta": {"reasoning_content": "checking..."}, "finish_reason": null}]}',
        'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "lookup_invoice", "arguments": "{\\"invoice_id\\": "}}]}, "finish_reason": null}]}',
        'data: {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\\"INV-1\\"}"}}]}, "finish_reason": "tool_calls"}]}',
        'data: {"choices": [], "usage": {"prompt_tokens": 32, "completion_tokens": 12}}',
        "data: [DONE]",
    ]
    sse_body = ("\n".join(sse_lines) + "\n").encode("utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert "reasoning_effort" not in body
        assert "enable_thinking" in body["chat_template_kwargs"]
        if body["stream"]:
            return httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"ok": true}', "reasoning_content": "thought"},
                    }
                ],
                "usage": {"prompt_tokens": 18, "completion_tokens": 5},
            },
        )

    async def _run() -> tuple[dict[str, Any], dict[str, Any]]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            r_sse = await qr.run_audit_case(client, "http://mock/v1", "Qwen4-35B-A3B-FP8", tool_case, stream=True)
            r_json = await qr.run_audit_case(client, "http://mock/v1", "Qwen4-35B-A3B-FP8", json_case, stream=False)
            return r_sse, r_json

    r_sse, r_json = asyncio.run(_run())
    assert r_sse["ok"] is True
    assert r_sse["passed"] is True
    assert r_sse["prompt_tokens"] == 32
    assert r_sse["completion_tokens"] == 12
    assert r_sse["ttft_ms"] is not None
    assert r_sse["tool_calls"][0]["parsed_arguments"] == {"invoice_id": "INV-1"}

    assert r_json["ok"] is True
    assert r_json["passed"] is True
    assert r_json["content"] == '{"ok": true}'
    assert r_json["reasoning_content"] == "thought"
    assert r_json["prompt_tokens"] == 18


def test_run_audit_case_delegates_video_url_to_run_video_case_with_fallback(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    async def fake_video_runner(client, base_url, model_id, *, video_mode="auto", assets_dir=None, extra_body=None):
        captured["base_url"] = base_url
        captured["model_id"] = model_id
        captured["video_mode"] = video_mode
        captured["extra_body"] = extra_body
        return (
            RequestMetric(
                case_id="vision_video_clip",
                ok=True,
                prompt_tokens=500,
                completion_tokens=30,
                ttft_ms=120.0,
                e2e_ms=450.0,
                decode_tok_s=75.0,
                finish_reason="stop",
                output_preview="ALPHA 101 BRAVO 204 CHARLIE 309 DELTA 416",
                expected_match=True,
            ),
            {"video_mode_used": "frame_sampled_fallback"},
        )

    monkeypatch.setattr(qr, "run_video_case_with_fallback", fake_video_runner)

    video_case = AuditCase(
        id="s4_4a_vision_video_clip",
        suite="suite4",
        subsuite="4a_multimodal_office",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
                    {"type": "text", "text": "List stages."},
                ],
            }
        ],
        max_tokens=256,
        enable_thinking=False,
        grader_type="multimodal_video",
        grader_spec={"expected_substrings": ["ALPHA", "101", "DELTA", "416"]},
        expected_lang="en",
    )

    async def _run() -> dict[str, Any]:
        async with httpx.AsyncClient() as client:
            return await qr.run_audit_case(client, "http://mock/v1", "Qwen4-35B-A3B-FP8", video_case, video_mode="auto")

    res = asyncio.run(_run())
    assert captured["video_mode"] == "auto"
    assert captured["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert res["passed"] is True
    assert res["video_meta"]["video_mode_used"] == "frame_sampled_fallback"


def test_run_quality_benchmark_resume_checkpointing(monkeypatch) -> None:
    c1 = _sample_json_case("c_resume_1")
    c2 = _sample_json_case("c_resume_2")
    executed_requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "Qwen4-35B-A3B-FP8"}]})
        if request.url.path == "/v1/chat/completions":
            executed_requests.append("chat")
            return httpx.Response(
                200,
                json={
                    "choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                },
            )
        raise AssertionError(f"Unexpected request: {request.url.path}")

    orig_client = httpx.AsyncClient

    class MockClient(orig_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(qr.httpx, "AsyncClient", MockClient)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt = tmp / "r2.jsonl"
        out = tmp / "r2.json"
        ckpt.write_text(
            json.dumps(
                {
                    "case_id": "c_resume_1",
                    "suite": "suite1",
                    "subsuite": "1a_json_schema",
                    "ok": True,
                    "content": '{"ok": true}',
                    "grade": {"passed": True, "programmatic_passed": True, "glitch_free": True, "glitch_flags": []},
                }
            )
            + "\n",
            encoding="utf-8",
        )

        res = asyncio.run(
            qr.run_quality_benchmark(
                engine_id="surgical_u0",
                base_url="http://mock/v1",
                out_path=out,
                checkpoint_path=ckpt,
                resume=True,
                stream=False,
                cases=[c1, c2],
            )
        )
        assert len(executed_requests) == 1  # Only c_resume_2 executed
        assert res["metadata"]["n_cases"] == 2
        assert [r["case_id"] for r in res["records"]] == ["c_resume_1", "c_resume_2"]
        assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 2
        assert out.is_file()


def test_msi_audit_engine_command_builders_dry_run_and_host_isolation(capsys) -> None:
    # Strictly block any targeting of protected control hosts
    for bad_host in ("asus", "prod-control", ""):
        with pytest.raises(ValueError, match="forbidden"):
            msi_eng.validate_target_host(bad_host)

    stock_spec = msi_eng.build_launch_command("stock_gold", host="msi", spec_fallback=True)
    assert stock_spec["mode"] == "local_script"
    assert stock_spec["needs_explicit_lease_acquire"] is True
    assert stock_spec["needs_set_target"] is True
    assert stock_spec["env"]["GPU_MEM_UTIL"] == "0.80"
    assert stock_spec["env"]["MTP_TOKENS"] == "0"
    assert "launch_vllm_baseline.sh" in stock_spec["argv"][1]

    ka_spec = msi_eng.build_launch_command("knob_a", host="msi", spec_fallback=True)
    assert ka_spec["mode"] == "ssh"
    assert ka_spec["needs_explicit_lease_acquire"] is False
    assert ka_spec["env"]["QWEN4_T21_HYBRID_DENSE"] == "shared_expert,gdn,qsa"
    assert ka_spec["env"]["LEASE_OWNER"] == "spark-quality-audit"
    assert ka_spec["env"]["SPEC_MODE"] == "none"

    kc_spec = msi_eng.build_launch_command("knob_c", host="msi")
    assert kc_spec["env"]["QWEN4_T21_HYBRID_DENSE"] == ""

    stock_stops = msi_eng.build_stop_commands("stock_gold", host="msi")
    assert len(stock_stops) == 3
    assert "gpu_lease.sh release" in stock_stops[-1][-1]

    surg_stops = msi_eng.build_stop_commands("surgical_u0", host="msi")
    assert len(surg_stops) == 1
    assert "stop.sh" in surg_stops[0][-1]

    boot_meta = msi_eng.parse_docker_boot_metadata(
        "INFO GPU KV cache size: 1,950,000 tokens\nMaximum concurrency for 1,048,576 tokens per request: 1.86x\n",
        models_json={"data": [{"id": "Qwen4-35B-A3B-FP8", "max_model_len": 1048576}]},
        env_overrides=ka_spec["env"],
        profile=msi_eng.get_engine_profile("knob_a"),
    )
    assert boot_meta["gpu_kv_cache_tokens"] == 1950000
    assert boot_meta["max_model_len"] == 1048576
    assert boot_meta["hybrid_dense"] == "shared_expert,gdn,qsa"

    # CLI --dry-run runs completely offline without SSH
    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = Path(tmpdir) / "launch_stock_gold.json"
        rc = msi_eng.main(
            [
                "run-engine",
                "--engine-id",
                "stock_gold",
                "--dry-run",
                "--out",
                str(out_json),
                "--exec-cmd",
                "echo ok",
            ]
        )
        assert rc == 0
        captured = capsys.readouterr().out
        assert "[dry-run] would run: echo ok" in captured
        saved = json.loads(out_json.read_text(encoding="utf-8"))
        assert saved["dry_run"] is True
        assert saved["teardown"]["ok"] is True
        assert saved["guardrail_mem_floor_ok"] is True


def test_msi_managed_engine_releases_lease_in_finally_on_error_without_ssh(monkeypatch) -> None:
    calls: list[tuple[str, Any]] = []

    monkeypatch.setattr(msi_eng, "_verify_clock_cap_active", lambda host, dry_run=False: "active")
    monkeypatch.setattr(
        msi_eng,
        "_probe_remote_host_metrics",
        lambda host, dry_run=False: {
            "gpu_clock_cap_service": "active",
            "mem_avail_gib": 115.0,
            "swap_used_mib": 0.0,
            "pswpout": 0,
            "gpu_compute_pids": [],
            "lease_status": "NO ACTIVE LEASE",
        },
    )
    monkeypatch.setattr(
        msi_eng,
        "_run_subprocess",
        lambda argv, env=None, timeout_s=1800.0, dry_run=False: (
            calls.append(("subproc", argv))
            or msi_eng.subprocess.CompletedProcess(argv, 0, stdout="ok", stderr="")
        ),
    )
    monkeypatch.setattr(
        msi_eng,
        "_wait_for_v1_models",
        lambda base_url, timeout_s=900.0, dry_run=False: {
            "data": [{"id": "Qwen4-35B-A3B-FP8", "max_model_len": 1048576}]
        },
    )
    monkeypatch.setattr(
        msi_eng,
        "_fetch_docker_logs",
        lambda host, cname, dry_run=False: "GPU KV cache size: 2,000,000 tokens",
    )

    drain_calls: list[str] = []

    def fake_drain(host, engine_id, *, port=8000, lease_owner="spark-quality-audit", dry_run=False):
        drain_calls.append(f"{host}:{engine_id}:{lease_owner}")
        return {"commands": [], "errors": [], "ok": True}

    monkeypatch.setattr(msi_eng, "_drain_gpu_and_verify_release", fake_drain)

    with pytest.raises(RuntimeError, match="simulated benchmark crash"):
        with msi_eng.managed_engine("stock_gold", host="msi", dry_run=False):
            raise RuntimeError("simulated benchmark crash")

    # Even though an exception occurred inside the context, finally released the lease
    assert drain_calls == ["msi:stock_gold:spark-quality-audit"]
    assert any("acquire" in " ".join(c[1]) for c in calls if c[0] == "subproc")
